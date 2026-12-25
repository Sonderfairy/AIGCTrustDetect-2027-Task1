#!/usr/bin/env python
"""Per-window predictions under several text views, to study when the model can be trusted.

The usual prediction (predict.py) averages the probabilities of up to --eval_windows windows of a
text and keeps only the average. This script keeps every window, and runs each text under several
text views (basic = whitespace only, clean = also PDF traces removed and the trailing unfinished
sentence cut; see common.normalize_text). The models are not retrained: a model trained on clean
text also reads the basic view, which shows what the cleaning takes away.

Out-of-fold, on the training data (each text is predicted by the fold model that did not train on it):
  python code/predict_windows.py --oof --runs outputs/runs/mmbert-base_clean_L512_f{0,1,2,3,4} \
      --out_dir outputs/preds/windows_oof --model_version mmbert-base_clean_L512_oof5

On new texts (official test format: JSON array of {"id", "lang", "text"}); every run predicts every
text, and probabilities are averaged over runs (each run's own probabilities are kept too):
  python code/predict_windows.py --runs outputs/runs/mmbert-base_clean_L512_f{0,1,2,3,4} \
      --input data/raw/testp1.json --out_dir outputs/preds/windows_test --model_version mmbert-base-5fold

Writes into --out_dir, for each view V of --views:
  windows_V.jsonl            one row per text, in input order:
      id, view, n_chars (length of the view text), n_tokens (whole text, no special tokens),
      window_tokens (text tokens per window), n_windows, covered_tokens (tokens inside some window),
      windows: [{start, end, char_start, char_end, probabilities}]  (token span [start, end) and the
               character span [char_start, char_end) in normalize_text(text, V); in --input mode
               each window also has run_probabilities, one triple per run in --runs order)
      probabilities (mean over windows, then over runs: what predict.py outputs), predicted_label,
      clean_changed (normalize_text gives a different text for basic and clean),
      model_version; --oof adds run, label, lang, fold, keep; --input adds lang (if given) and
      run_probabilities (text level, one triple per run)
  model_predictions_V.jsonl  the delivery format (id, probabilities, predicted_label, model_version;
                             --oof adds label, lang, fold, keep)
  metrics.json               --oof only: Macro-F1 per view on keep=1 texts, pooled and per fold
"""
import argparse
import json
import os
import statistics

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import LABELS, compute_metrics, normalize_text, read_json_any, write_jsonl
from modeling import add_specials, body_len, pad_batch, window_starts


def load_run(run):
    with open(os.path.join(run, "train_args.json")) as f:
        targs = json.load(f)
    mdir = next(os.path.join(run, d) for d in ("best", "final") if os.path.isdir(os.path.join(run, d)))
    return targs, mdir


def tokenize_with_offsets(tok, texts, chunk=2000):
    """Token ids exactly as modeling.tokenize_all gives them, plus each token's character span."""
    assert tok.is_fast, "character offsets need a fast tokenizer"
    tok.model_max_length = int(1e9)
    ids, offs = [], []
    for i in range(0, len(texts), chunk):
        enc = tok(texts[i:i + chunk], add_special_tokens=False, truncation=False, return_offsets_mapping=True)
        ids.extend(enc["input_ids"])
        offs.extend(enc["offset_mapping"])
    return ids, offs


@torch.no_grad()
def window_probs(model, tok, token_lists, max_len, eval_windows, batch_size, device="cuda", dtype=torch.bfloat16):
    """Same windows and arithmetic as modeling.predict_probs, but every window's probabilities are returned.

    Returns, per text, (starts, probs) with probs of shape (n_windows, n_labels)."""
    model.eval()
    blen = body_len(tok, max_len)
    items, starts = [], []
    for ti, ids in enumerate(token_lists):
        st = window_starts(len(ids), blen, eval_windows)
        starts.append(st)
        for wi, s in enumerate(st):
            items.append((ti, wi, add_specials(tok, ids[s: s + blen])))
    out = [np.zeros((len(st), model.config.num_labels)) for st in starts]
    order = sorted(range(len(items)), key=lambda j: len(items[j][2]))
    for b in range(0, len(order), batch_size):
        idx = order[b: b + batch_size]
        ids, mask = pad_batch(tok, [items[j][2] for j in idx])
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=device == "cuda"):
            logits = model(input_ids=ids.to(device), attention_mask=mask.to(device)).logits
        p = torch.softmax(logits.float(), dim=-1).cpu().numpy()
        for j, row in zip(idx, p):
            out[items[j][0]][items[j][1]] = row
    return list(zip(starts, out)), blen


def r6(a):
    return [round(float(x), 6) for x in a]


def window_rows(texts, ids, offs, res, blen):
    """Per text: token / character spans of each window and coverage."""
    rows = []
    for text, tids, toff, (st, _) in zip(texts, ids, offs, res):
        n = len(tids)
        wins = []
        covered = np.zeros(n, dtype=bool)
        for s in st:
            e = min(s + blen, n)
            covered[s:e] = True
            wins.append({"start": int(s), "end": int(e),
                         "char_start": int(toff[s][0]) if n else 0, "char_end": int(toff[e - 1][1]) if n else 0})
        rows.append({"n_chars": len(text), "n_tokens": n, "window_tokens": blen, "n_windows": len(st),
                     "covered_tokens": int(covered.sum()), "windows": wins})
    return rows


def predict_view(run, recs, view, args):
    """One run, one view: window rows (spans + per-window probabilities) for recs."""
    targs, mdir = load_run(run)
    tok = AutoTokenizer.from_pretrained(mdir)
    model = AutoModelForSequenceClassification.from_pretrained(mdir).to(args.device)
    texts = [normalize_text(r["text"], view) for r in recs]
    ids, offs = tokenize_with_offsets(tok, texts)
    res, blen = window_probs(model, tok, ids, targs["max_len"], args.eval_windows or targs["eval_windows"], args.bs,
                             device=args.device)
    del model
    if args.device == "cuda":
        torch.cuda.empty_cache()
    rows = window_rows(texts, ids, offs, res, blen)
    for row, (_, p) in zip(rows, res):
        row["_p"] = p
    return rows, targs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--oof", action="store_true", help="training data, each text by the run of its own fold")
    ap.add_argument("--input", default=None, help="file in the official test format")
    ap.add_argument("--flat", default="data/processed/flat.jsonl")
    ap.add_argument("--splits", default="splits/splits_v1.csv")
    ap.add_argument("--views", default="basic,clean")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_version", required=True)
    ap.add_argument("--eval_windows", type=int, default=None, help="default: value used in training")
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    assert args.oof != (args.input is not None), "give exactly one of --oof / --input"
    views = args.views.split(",")
    os.makedirs(args.out_dir, exist_ok=True)

    if args.oof:
        flat = pd.read_json(args.flat, lines=True)[["id", "text"]]
        sp = pd.read_csv(args.splits, keep_default_na=False)
        df = sp.merge(flat, on="id", how="left")
        df["text"] = df.text.fillna("")
        recs = df[["id", "text", "label", "lang", "fold", "keep"]].to_dict("records")
    else:
        recs = read_json_any(args.input)
        for r in recs:
            r["text"] = r.get("text") or ""
    changed = [normalize_text(r["text"], "basic") != normalize_text(r["text"], "clean") for r in recs]
    print(f"{len(recs)} texts; clean view differs from basic for {sum(changed)} ({np.mean(changed):.1%})", flush=True)

    trained_norm = {load_run(run)[0].get("text_norm", "basic") for run in args.runs}
    assert len(trained_norm) == 1, f"runs trained on different text views: {trained_norm}"
    trained_norm = trained_norm.pop()

    metrics = {}
    for view in views:
        mv = args.model_version if view == trained_norm else f"{args.model_version}_{view}-input"
        out = [None] * len(recs)
        if args.oof:
            seen = set()
            for run in args.runs:
                k = load_run(run)[0]["fold"]
                assert k >= 0 and k not in seen, f"{run}: fold {k} is not a new validation fold"
                seen.add(k)
                pos = [i for i, r in enumerate(recs) if r["fold"] == k]
                rows, _ = predict_view(run, [recs[i] for i in pos], view, args)
                name = os.path.basename(os.path.normpath(run))
                for i, row in zip(pos, rows):
                    row["run"] = name
                    out[i] = row
                print(f"[{view}] fold {k}: {len(pos)} texts", flush=True)
            assert all(o is not None for o in out), "the runs' folds do not cover every text"
        else:
            per_run = []
            for run in args.runs:
                rows, _ = predict_view(run, recs, view, args)
                per_run.append(rows)
                print(f"[{view}] {os.path.basename(os.path.normpath(run))}: {len(rows)} texts", flush=True)
            for i in range(len(recs)):
                rows_i = [pr[i] for pr in per_run]
                assert all(r["windows"] == rows_i[0]["windows"] for r in rows_i), "runs cut different windows"
                row = {k: v for k, v in rows_i[0].items() if k != "_p"}
                stack = np.stack([r["_p"] for r in rows_i])  # (runs, windows, labels)
                for w, win in enumerate(row["windows"]):
                    win["run_probabilities"] = [r6(stack[m, w]) for m in range(len(rows_i))]
                row["_p"] = stack.mean(0)
                row["run_probabilities"] = [r6(stack[m].mean(0)) for m in range(len(rows_i))]
                out[i] = row

        wrows, prows = [], []
        for r, row, ch in zip(recs, out, changed):
            p_win = row.pop("_p")
            p = p_win.mean(0)
            for win, pw in zip(row["windows"], p_win):
                win["probabilities"] = r6(pw)
            pred = {"id": r["id"], "probabilities": r6(p), "predicted_label": int(p.argmax()), "model_version": mv}
            extra = ({"label": int(r["label"]), "lang": r["lang"], "fold": int(r["fold"]), "keep": int(r["keep"])}
                     if args.oof else ({"lang": r["lang"]} if "lang" in r else {}))
            wrows.append({"id": r["id"], "view": view, **{k: v for k, v in row.items() if k != "run_probabilities"},
                          "probabilities": pred["probabilities"], "predicted_label": pred["predicted_label"],
                          "clean_changed": bool(ch), "model_version": mv, **extra,
                          **({"run_probabilities": row["run_probabilities"]} if "run_probabilities" in row else {})})
            prows.append({**pred, **(extra if args.oof else {})})
        write_jsonl(os.path.join(args.out_dir, f"windows_{view}.jsonl"), wrows)
        write_jsonl(os.path.join(args.out_dir, f"model_predictions_{view}.jsonl"), prows)
        print(f"[{view}] wrote {len(wrows)} rows; mean windows per text "
              f"{np.mean([w['n_windows'] for w in wrows]):.2f}", flush=True)

        if args.oof:
            keep = [p for p in prows if p["keep"] == 1]
            pooled = compute_metrics([p["label"] for p in keep], [p["predicted_label"] for p in keep],
                                     [p["lang"] for p in keep])
            per_fold = {}
            for k in sorted({p["fold"] for p in keep}):
                kk = [p for p in keep if p["fold"] == k]
                per_fold[str(k)] = compute_metrics([p["label"] for p in kk], [p["predicted_label"] for p in kk])["macro_f1"]
            f1s = list(per_fold.values())
            metrics[view] = {"model_version": mv, "pooled": pooled, "per_fold_macro_f1": per_fold,
                             "fold_macro_f1_mean": statistics.mean(f1s),
                             "fold_macro_f1_std": statistics.stdev(f1s) if len(f1s) > 1 else 0.0}
            print(f"[{view}] pooled OOF macro-F1 {pooled['macro_f1']:.4f}  " +
                  "  ".join(f"{c} {pooled['per_class_f1'][c]:.4f}" for c in LABELS) +
                  f"  | folds {statistics.mean(f1s):.4f} ± {metrics[view]['fold_macro_f1_std']:.4f}", flush=True)
    if args.oof:
        with open(os.path.join(args.out_dir, "metrics.json"), "w") as f:
            json.dump(metrics, f, indent=1)


if __name__ == "__main__":
    main()
