"""Tokenization with sliding windows, and per-text inference.

Texts are often longer than the encoder's window. Training takes one random
window per text per step; inference averages the class probabilities of up to
`eval_windows` evenly spaced windows of the same text. Each text's prediction
depends on that text alone (competition rule: one text per prediction); batching
several texts on the GPU only runs independent predictions in parallel.
"""
import math

import numpy as np
import torch


def tokenize_all(tokenizer, texts, chunk=2000):
    tokenizer.model_max_length = int(1e9)  # silence the "too long" warning; we window ourselves
    out = []
    for i in range(0, len(texts), chunk):
        enc = tokenizer(texts[i:i + chunk], add_special_tokens=False, truncation=False)
        out.extend(enc["input_ids"])
    return out


_TEMPLATES = {}


def special_template(tokenizer):
    """(prefix, suffix) ids the tokenizer itself puts around a single text.

    Read from the tokenizer's own encoding rather than build_inputs_with_special_tokens, which the
    generic PreTrainedTokenizerFast (e.g. mmBERT) implements as a no-op even though its post-processor
    adds tokens. For XLM-R and mDeBERTa this gives the same [CLS]/<s> ... [SEP]/</s> as before.
    """
    key = id(tokenizer)
    if key not in _TEMPLATES:
        probe = "hello world"
        body = tokenizer(probe, add_special_tokens=False)["input_ids"]
        full = tokenizer(probe, add_special_tokens=True)["input_ids"]
        for k in range(len(full) - len(body) + 1):
            if full[k:k + len(body)] == body:
                _TEMPLATES[key] = (list(full[:k]), list(full[k + len(body):]))
                break
        else:
            raise ValueError(f"cannot locate the text inside the tokenizer's template: {full} vs {body}")
    return _TEMPLATES[key]


def add_specials(tokenizer, ids):
    prefix, suffix = special_template(tokenizer)
    return prefix + list(ids) + suffix


def body_len(tokenizer, max_len):
    prefix, suffix = special_template(tokenizer)
    return max_len - len(prefix) - len(suffix)


def window_starts(n, blen, k):
    if n <= blen:
        return [0]
    k = max(1, min(k, math.ceil(n / blen)))
    return sorted(set(np.linspace(0, n - blen, k).round().astype(int).tolist()))


def pad_batch(tokenizer, seqs):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), tokenizer.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        mask[i, : len(s)] = 1
    return ids, mask


def train_window(tokenizer, ids, blen, rng, mode="random"):
    if len(ids) > blen:
        st = rng.randint(0, len(ids) - blen) if mode == "random" else 0
        ids = ids[st: st + blen]
    return add_specials(tokenizer, ids)


@torch.no_grad()
def predict_probs(model, tokenizer, token_lists, max_len, eval_windows=4, batch_size=64,
                  device="cuda", dtype=torch.bfloat16):
    """Return an (n_texts, n_labels) array of probabilities averaged over windows."""
    model.eval()
    blen = body_len(tokenizer, max_len)
    items = []  # (text_index, window_ids)
    for ti, ids in enumerate(token_lists):
        for st in window_starts(len(ids), blen, eval_windows):
            items.append((ti, add_specials(tokenizer, ids[st: st + blen])))
    order = sorted(range(len(items)), key=lambda j: len(items[j][1]))
    n_labels = model.config.num_labels
    sums = np.zeros((len(token_lists), n_labels), dtype=np.float64)
    counts = np.zeros(len(token_lists), dtype=np.int64)
    for b in range(0, len(order), batch_size):
        idx = order[b: b + batch_size]
        ids, mask = pad_batch(tokenizer, [items[j][1] for j in idx])
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=device == "cuda"):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        for j, row in zip(idx, p):
            sums[items[j][0]] += row
            counts[items[j][0]] += 1
    return sums / np.maximum(counts, 1)[:, None]
