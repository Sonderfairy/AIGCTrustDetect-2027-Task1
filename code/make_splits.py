#!/usr/bin/env python
"""Build the shared K-fold split file from data/processed/flat.jsonl.

- Folds are assigned per group, so the HWT/LGT/HLT of one group always share a fold.
- Groups that share an identical (normalized) text are merged first, so a
  duplicated text can never sit in both a training and a validation fold.
- Folds are stratified by language.
- Every text stays in the file; noisy ones get keep=0 and a reason in noise_flags,
  so teammates can decide for themselves whether to use them.

Output columns: id, group_id, split_group, label, label_name,
                lang (this text's detected language, group's if undetected),
                group_lang (majority of the group; folds are stratified on it), text_lang,
                n_chars, fold, keep, noise_flags
"""
import argparse
import collections
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from common import LABELS


class DSU:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--flat", default="data/processed/flat.jsonl")
    ap.add_argument("--groups", default="outputs/audit/group_stats.csv")
    ap.add_argument("--out", default="splits/splits_v1.csv")
    ap.add_argument("--n_folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--min_chars", type=int, default=50)
    ap.add_argument("--hlt_copy_sim", type=float, default=0.99,
                    help="HLT whose similarity to its HWT is >= this is treated as an unrefined copy")
    args = ap.parse_args()

    df = pd.read_json(args.flat, lines=True)
    g = pd.read_csv(args.groups).set_index("group_id")
    # flat.jsonl's "lang" is the group majority; per-text language is more accurate for reporting
    df = df.rename(columns={"lang": "group_lang"})
    df["lang"] = [t if t != "unk" else gl for t, gl in zip(df.text_lang, df.group_lang)]
    hwt_lang = df[df.label == 0].set_index("group_id").text_lang

    flags = collections.defaultdict(list)
    for r in df.itertuples():
        if r.n_chars == 0:
            flags[r.id].append("empty")
        elif r.n_chars < args.min_chars:
            flags[r.id].append("short")
        # an HLT in another language than its HWT is a translation, not a refinement: label unreliable.
        # HWT/LGT in an odd language keep a correct label, so they stay.
        if r.label == 2 and "unk" not in (r.text_lang, hwt_lang[r.group_id]) and r.text_lang != hwt_lang[r.group_id]:
            flags[r.id].append("hlt_lang_changed")
        if r.dup_label_conflict:
            flags[r.id].append("dup_label_conflict")
        if r.label == 2 and g.loc[r.group_id, "sim_hwt_hlt"] >= args.hlt_copy_sim:
            flags[r.id].append("hlt_copy_of_hwt")
    # among same-label exact duplicates, keep the first occurrence only
    seen = set()
    for r in df.itertuples():
        if r.dup_count > 1 and not r.dup_label_conflict:
            if r.text_hash in seen:
                flags[r.id].append("dup_repeat")
            seen.add(r.text_hash)

    df["noise_flags"] = df.id.map(lambda i: "|".join(flags.get(i, [])))
    df["keep"] = (df.noise_flags == "").astype(int)
    df["label_name"] = df.label.map(lambda x: LABELS[x])

    dsu = DSU()
    for gid in df.group_id.unique():
        dsu.find(gid)
    first_group = {}
    for r in df[df.text_hash.notna() & (df.text_hash != "")].itertuples():
        if r.text_hash in first_group:
            dsu.union(first_group[r.text_hash], r.group_id)
        else:
            first_group[r.text_hash] = r.group_id
    df["split_group"] = df.group_id.map(dsu.find)

    sgkf = StratifiedGroupKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    df["fold"] = -1
    for k, (_, va) in enumerate(sgkf.split(df, y=df.group_lang, groups=df.split_group)):
        df.loc[df.index[va], "fold"] = k
    assert (df.fold >= 0).all()
    assert df.groupby("split_group").fold.nunique().max() == 1

    cols = ["id", "group_id", "split_group", "label", "label_name", "lang", "group_lang", "text_lang",
            "n_chars", "fold", "keep", "noise_flags"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df[cols].to_csv(args.out, index=False)

    summary = {
        "args": vars(args),
        "n_texts": int(len(df)),
        "n_keep": int(df.keep.sum()),
        "flag_counts": collections.Counter(f for s in df.noise_flags for f in s.split("|") if f),
        "dropped_by_label": df[df.keep == 0].label_name.value_counts().to_dict(),
        "merged_split_groups": int(df.group_id.nunique() - df.split_group.nunique()),
        "fold_sizes_keep": df[df.keep == 1].groupby("fold").size().to_dict(),
        "fold_label_keep": {int(k): v.label_name.value_counts().to_dict() for k, v in df[df.keep == 1].groupby("fold")},
        "fold_lang_keep": {int(k): v.lang.value_counts().to_dict() for k, v in df[df.keep == 1].groupby("fold")},
    }
    with open(os.path.splitext(args.out)[0] + "_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    print(json.dumps(summary, ensure_ascii=False, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


if __name__ == "__main__":
    main()
