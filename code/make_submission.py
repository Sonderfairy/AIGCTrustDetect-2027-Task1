#!/usr/bin/env python
"""Turn one or more windows_*.jsonl prediction files into the Phase 2 submission prediction.json.

Checks every requirement the organisers state before writing: one entry per official record, the
official ids in the official order, an integer label in {0,1,2}. Averages the probabilities when
several prediction files are given (e.g. the clean and basic views of the same ensemble).

usage:
  python code/make_submission.py --test data/raw/testp2.json \
      --preds outputs/preds/windows_testp2/model_predictions_clean.jsonl --out prediction.json
"""
import argparse
import collections
import json
import os
import zipfile

LABELS = ["HWT", "LGT", "HLT"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, help="the official test file (for ids and their order)")
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--weights", default="", help="comma list, one per --preds file; default equal")
    ap.add_argument("--out", required=True, help="path of prediction.json")
    ap.add_argument("--zip", default="", help="also write this zip holding prediction.json")
    args = ap.parse_args()

    official = json.load(open(args.test, encoding="utf-8"))
    ids = [r["id"] for r in official]
    assert len(ids) == len(set(ids)), "duplicate ids in the official test file"

    ws = [float(x) for x in args.weights.split(",")] if args.weights else [1.0] * len(args.preds)
    assert len(ws) == len(args.preds), "--weights must have one value per --preds file"
    tot = sum(ws)

    acc = {}
    for path, w in zip(args.preds, ws):
        seen = set()
        for line in open(path, encoding="utf-8"):
            r = json.loads(line)
            p = r["probabilities"]
            assert abs(sum(p) - 1) < 1e-3, f"{path}: probabilities do not sum to 1 for {r['id']}"
            assert r["id"] not in seen, f"{path}: duplicate id {r['id']}"
            seen.add(r["id"])
            a = acc.setdefault(r["id"], [0.0, 0.0, 0.0])
            for i in range(3):
                a[i] += w * p[i] / tot
        missing = set(ids) - seen
        assert not missing, f"{path}: missing {len(missing)} ids, e.g. {sorted(missing)[:3]}"
        assert not (seen - set(ids)), f"{path}: has ids that are not in the official test file"

    rows = [{"id": i, "label": int(max(range(3), key=lambda c: acc[i][c]))} for i in ids]
    assert [r["id"] for r in rows] == ids
    assert all(isinstance(r["label"], int) and r["label"] in (0, 1, 2) for r in rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False)

    c = collections.Counter(r["label"] for r in rows)
    print(f"wrote {args.out}: {len(rows)} predictions from {len(args.preds)} file(s)")
    print("  label counts " + "  ".join(f"{LABELS[i]} {c[i]} ({c[i]/len(rows):.1%})" for i in range(3)))
    if args.zip:
        with zipfile.ZipFile(args.zip, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(args.out, "prediction.json")
        print(f"wrote {args.zip} (prediction.json only -- the Phase 2 archive also needs "
              f"technical_report.pdf and github_url.txt at its root)")


if __name__ == "__main__":
    main()
