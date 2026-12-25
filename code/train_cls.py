#!/usr/bin/env python
"""Fine-tune a multilingual encoder for 3-way HWT / LGT / HLT classification on one fold.

Example:
  CUDA_VISIBLE_DEVICES=1 python code/train_cls.py --model FacebookAI/xlm-roberta-base \
      --fold 0 --out outputs/runs/xlmr-base_L512_f0

Writes into --out:
  train_args.json, metrics.json, log lines on stdout,
  best/ (model + tokenizer at the best validation epoch; final/ when --fold -1),
  val_predictions.jsonl (out-of-fold probabilities for every text of the fold)
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import LABELS, compute_metrics, normalize_text, write_jsonl
from modeling import body_len, pad_batch, predict_probs, tokenize_all, train_window


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def param_groups(model, lr, head_lr, wd):
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = n.startswith("classifier") or n.startswith("score") or ".classifier." in n
        key = ("head" if is_head else "body", "nd" if n.endswith(no_decay) else "d")
        groups.setdefault(key, []).append(p)
    out = []
    for (part, d), ps in groups.items():
        out.append({"params": ps, "lr": (head_lr or lr) if part == "head" else lr,
                    "weight_decay": 0.0 if d == "nd" else wd})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    ap.add_argument("--flat", default="data/processed/flat.jsonl")
    ap.add_argument("--extra_train", default="",
                    help="extra TRAINING rows, e.g. machine-translated official groups from "
                         "translate_aug.py. A row is kept only when its src_group_id is in this "
                         "run's training set, so nothing derived from the validation side leaks in.")
    ap.add_argument("--aug_flat", default="",
                    help="a flat.jsonl built by make_augment.py: TRAINING rows take their text from "
                         "this file, validation rows always keep the official text")
    ap.add_argument("--splits", default="splits/splits_v1.csv")
    ap.add_argument("--fold", type=int, default=0, help="-1: train on all kept texts, no validation")
    ap.add_argument("--holdout_lang", default="",
                    help="comma list of languages (group_lang), e.g. ar or ar,zh: train on every OTHER "
                         "language and validate on these. Simulates the unseen languages of the test set. "
                         "Overrides --fold.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model_version", default=None)
    ap.add_argument("--text_norm", choices=["basic", "clean"], default="basic",
                    help="basic: whitespace only; clean: also remove PDF-extraction traces (see common.py)")
    ap.add_argument("--eval_views", default="basic,clean", help="text views to score validation under")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--train_crop", choices=["random", "head"], default="random")
    ap.add_argument("--eval_windows", type=int, default=4)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--head_lr", type=float, default=None)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.06)
    ap.add_argument("--label_smoothing", type=float, default=0.0)
    ap.add_argument("--class_weights", default=None, help="comma list, e.g. 1,1,1.5")
    ap.add_argument("--evals_per_epoch", type=int, default=1)
    ap.add_argument("--eval_bs", type=int, default=128)
    ap.add_argument("--grad_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_train", type=int, default=0, help="debug: subsample training texts")
    ap.add_argument("--max_val", type=int, default=0, help="debug: subsample validation texts")
    ap.add_argument("--save_model", type=int, default=1)
    ap.add_argument("--device", default="cuda", help="cuda, or cpu for a quick smoke test")
    args = ap.parse_args()
    if args.model_version is None:
        args.model_version = os.path.basename(os.path.normpath(args.out))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)
    set_seed(args.seed)
    device = args.device
    use_amp = device == "cuda"

    flat = pd.read_json(args.flat, lines=True)[["id", "text"]]
    sp = pd.read_csv(args.splits, keep_default_na=False)
    df = sp.merge(flat, on="id", how="left")
    df["raw"] = df.text.fillna("")
    df["text"] = df.raw.map(lambda t: normalize_text(t, args.text_norm))
    if args.holdout_lang:
        held = [x for x in args.holdout_lang.split(",") if x]
        unknown = [x for x in held if x not in set(df.group_lang)]
        if unknown:
            raise SystemExit(f"--holdout_lang: no such language in splits: {unknown}")
        is_held = df.group_lang.isin(held)
        tr = df[(~is_held) & (df.keep == 1)]
        va = df[is_held]
        print(f"leave-one-language-out: holding out {held}; "
              f"training languages {sorted(set(df.group_lang[~is_held]))}", flush=True)
    elif args.fold >= 0:
        tr = df[(df.fold != args.fold) & (df.keep == 1)]
        va = df[df.fold == args.fold]
    else:
        tr, va = df[df.keep == 1], df.iloc[0:0]
    if args.aug_flat:
        aug = pd.read_json(args.aug_flat, lines=True)[["id", "text"]].set_index("id")["text"]
        new_raw = tr.id.map(aug).fillna(tr.raw)
        n_changed = int((new_raw != tr.raw).sum())
        tr = tr.assign(raw=new_raw)
        tr = tr.assign(text=tr.raw.map(lambda t: normalize_text(t, args.text_norm)))
        print(f"augmentation {args.aug_flat}: {n_changed}/{len(tr)} training texts replaced "
              f"(validation untouched)", flush=True)
    if args.extra_train:
        ex = pd.read_json(args.extra_train, lines=True)
        n_all = len(ex)
        ex = ex[ex.src_group_id.isin(set(tr.group_id))]
        ex_df = pd.DataFrame({
            "id": ex.id, "group_id": ex.group_id, "split_group": ex.group_id,
            "label": ex.label.astype(int), "lang": ex.lang, "group_lang": ex.lang,
            "text_lang": ex.lang, "keep": 1, "fold": -3, "n_chars": ex.text.str.len(),
            "noise_flags": "", "label_name": ex.label.map(lambda i: LABELS[int(i)]),
            "raw": ex.text, "text": ex.text.map(lambda t: normalize_text(t, args.text_norm)),
        })
        tr = pd.concat([tr, ex_df], ignore_index=True)
        print(f"extra training rows from {args.extra_train}: kept {len(ex_df)} of {n_all} "
              f"(the rest come from groups this run validates on); "
              f"languages added {sorted(set(ex_df.lang))}", flush=True)
    if args.max_train:
        tr = tr.sample(n=min(args.max_train, len(tr)), random_state=args.seed)
    if args.max_val and len(va):
        va = va.sample(n=min(args.max_val, len(va)), random_state=args.seed)
    tr, va = tr.reset_index(drop=True), va.reset_index(drop=True)
    print(f"train {len(tr)}  val {len(va)}  (val keep {int(va.keep.sum()) if len(va) else 0})", flush=True)
    print("train label counts", tr.label.value_counts().sort_index().tolist(), flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.time()
    tr_ids = tokenize_all(tok, tr.text.tolist())
    # validation is scored under every text view in --eval_views: the view the model was trained
    # with (selects the best epoch) and the others (how much the model leans on PDF traces)
    va_views = {}
    if len(va):
        views = list(dict.fromkeys([args.text_norm] + args.eval_views.split(",")))
        for v in views:
            va_views[v] = tokenize_all(tok, va.raw.map(lambda t, v=v: normalize_text(t, v)).tolist())
    lens = np.array([len(x) for x in tr_ids])
    print(f"tokenized in {time.time()-t0:.0f}s; train tokens median {np.median(lens):.0f} "
          f"p90 {np.percentile(lens, 90):.0f}; >{body_len(tok, args.max_len)}: {(lens > body_len(tok, args.max_len)).mean():.1%}",
          flush=True)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=3, id2label=dict(enumerate(LABELS)), label2id={l: i for i, l in enumerate(LABELS)})
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tok.pad_token_id
    if args.grad_ckpt:
        model.gradient_checkpointing_enable()
    model.to(device)

    n = len(tr_ids)
    batches_per_epoch = math.ceil(n / args.bs)
    total_batches = int(math.ceil(args.epochs * batches_per_epoch))
    total_steps = math.ceil(total_batches / args.grad_accum)
    opt = torch.optim.AdamW(param_groups(model, args.lr, args.head_lr, args.wd), lr=args.lr, betas=(0.9, 0.98), eps=1e-6)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    cw = torch.tensor([float(x) for x in args.class_weights.split(",")], device=device) if args.class_weights else None
    loss_fn = nn.CrossEntropyLoss(weight=cw, label_smoothing=args.label_smoothing)
    eval_every = max(1, math.ceil(batches_per_epoch / args.evals_per_epoch))
    blen = body_len(tok, args.max_len)
    rng = random.Random(args.seed)
    labels = tr.label.values

    history, best = [], {"macro_f1": -1.0}

    def evaluate(step_tag):
        nonlocal best
        if not len(va):
            return
        t = time.time()
        keep = va.keep.values == 1
        rec, probs = {"at": step_tag}, None
        for v, ids in va_views.items():
            p_v = predict_probs(model, tok, ids, args.max_len, args.eval_windows, args.eval_bs, device=device)
            pred = p_v.argmax(1)
            rec[v] = {"keep": compute_metrics(va.label.values[keep], pred[keep], va.lang.values[keep]),
                      "all": compute_metrics(va.label.values, pred, va.lang.values)}
            if v == args.text_norm:
                probs = p_v
        rec["eval_sec"] = round(time.time() - t, 1)
        history.append(rec)

        def fmt(m):
            return (f"macroF1 {m['macro_f1']:.4f} per-class "
                    f"{json.dumps({k: round(x, 4) for k, x in m['per_class_f1'].items()})}")
        m = rec[args.text_norm]["keep"]
        print(f"[eval {step_tag}] view={args.text_norm} {fmt(m)} | incl. noisy "
              f"{rec[args.text_norm]['all']['macro_f1']:.4f} | {rec['eval_sec']}s", flush=True)
        for v in va_views:
            if v != args.text_norm:
                print(f"   view={v} {fmt(rec[v]['keep'])}", flush=True)
        print(f"   per-lang {json.dumps({k: round(x, 4) for k, x in m['per_lang_macro_f1'].items()})}", flush=True)
        if m["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": m["macro_f1"], "at": step_tag,
                    "views": {v: rec[v]["keep"]["macro_f1"] for v in va_views}}
            rows = [{"id": i, "probabilities": [round(float(x), 6) for x in p], "predicted_label": int(p.argmax()),
                     "model_version": args.model_version, "label": int(y), "lang": lg,
                     "fold": (-2 if args.holdout_lang else args.fold), "keep": int(k)}
                    for i, p, y, lg, k in zip(va.id, probs, va.label, va.lang, va.keep)]
            write_jsonl(os.path.join(args.out, "val_predictions.jsonl"), rows)
            if args.save_model:
                model.save_pretrained(os.path.join(args.out, "best"))
                tok.save_pretrained(os.path.join(args.out, "best"))
        model.train()

    model.train()
    t_start, run_loss, run_n, step = time.time(), 0.0, 0, 0
    epoch, pos, perm = 0, 0, np.random.RandomState(args.seed).permutation(n)
    for b in range(total_batches):
        if pos >= n:
            epoch += 1
            pos, perm = 0, np.random.RandomState(args.seed + epoch).permutation(n)
        idx = perm[pos: pos + args.bs]
        pos += args.bs
        seqs = [train_window(tok, tr_ids[i], blen, rng, args.train_crop) for i in idx]
        ids, mask = pad_batch(tok, seqs)
        y = torch.tensor(labels[idx], dtype=torch.long, device=device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        loss = loss_fn(logits.float(), y)
        (loss / args.grad_accum).backward()
        run_loss += loss.item()
        run_n += 1
        if (b + 1) % args.grad_accum == 0 or b + 1 == total_batches:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % 50 == 0:
                el = time.time() - t_start
                print(f"step {step}/{total_steps} ep {epoch} loss {run_loss / run_n:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {el/60:.1f}min eta {el/(b+1)*(total_batches-b-1)/60:.1f}min",
                      flush=True)
                run_loss, run_n = 0.0, 0
        if (b + 1) % eval_every == 0 or b + 1 == total_batches:
            evaluate(f"ep{(b + 1) / batches_per_epoch:.2f}")

    if args.fold < 0 and args.save_model:
        model.save_pretrained(os.path.join(args.out, "final"))
        tok.save_pretrained(os.path.join(args.out, "final"))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump({"best": best, "history": history, "train_minutes": round((time.time() - t_start) / 60, 1),
                   "n_train": len(tr), "n_val": len(va)}, f, indent=1)
    print("BEST", json.dumps(best), flush=True)


if __name__ == "__main__":
    main()
