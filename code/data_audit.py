#!/usr/bin/env python
"""Audit the official train.json.

Flattens each group into three labelled texts, detects language, and measures
what could make the data noisy or let a model take a shortcut: empty or short
texts, HLT that is a near-copy of its HWT, texts in a different language from
the rest of their group, duplicates, and formatting artifacts per class.

Writes:
  data/processed/flat.jsonl      one row per text (raw text kept)
  outputs/audit/group_stats.csv  one row per group
  outputs/audit/audit_report.json
"""
import argparse
import collections
import hashlib
import json
import os
import re

import numpy as np
import pandas as pd
from lingua import Language, LanguageDetectorBuilder
from rapidfuzz.distance import Indel

from common import FIELD2LABEL, LABELS, make_id, normalize_text, write_jsonl

LINGUA = {
    Language.ARABIC: "ar", Language.CHINESE: "zh", Language.ENGLISH: "en",
    Language.FRENCH: "fr", Language.GERMAN: "de", Language.PORTUGUESE: "pt",
    Language.RUSSIAN: "ru", Language.SPANISH: "es",
}

MARKERS = {
    "newline": re.compile(r"\n"),
    "double_newline": re.compile(r"\n\s*\n"),
    "md_bold": re.compile(r"\*\*"),
    "md_heading": re.compile(r"(^|\n)#{1,6} "),
    "md_bullet": re.compile(r"(^|\n)\s*[-*•] "),
    "md_numbered": re.compile(r"(^|\n)\s*\d+[.)] "),
    "assistant_opening": re.compile(
        r"^\s*(sure|certainly|of course|here is|here's|below is|以下是|当然|好的|voici|bien sûr|"
        r"claro|aquí|aqui|hier ist|natürlich|вот|конечно|إليك|بالطبع)", re.I),
    "trailing_digits": re.compile(r"\d{3,}\s*$"),
    "ellipsis_end": re.compile(r"(\.\.\.|…)\s*$"),
    "no_final_punct": re.compile(r"[^.!?。！？؟»\"”')\]]\s*$"),
    # PDF-extraction traces (human texts scraped from papers can carry them; an LLM rewrite removes them)
    "ar_pdf_garble": re.compile(r"(^|\s)(يف|عىل|إىل|حت(?!ى|م)\S+|األ\S*|اإل\S*|اآل\S*)(?=\s|$)"),
    "latin_hyphen_break": re.compile(r"[a-zà-öø-ÿ]- [a-zà-öø-ÿ]"),
    "ligature_chars": re.compile(r"[ﬀ-ﬆ]"),
    "zh_space_in_han": re.compile(r"[一-鿿] [一-鿿]"),
    "space_before_comma_dot": re.compile(r"\w [,.](\s|$)"),
    "citation_brackets": re.compile(r"\[\d+(?:\s*[,–-]\s*\d+)*\]"),
    "citation_author_year": re.compile(r"\(\w[^()]{0,60}\d{4}\)"),
    "cid_or_replacement": re.compile(r"\(cid:\d+\)|�"),
}


def _native(o):
    return o.item() if hasattr(o, "item") else str(o)


def qs(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return {}
    return {k: round(float(v), 4) for k, v in zip(
        ["min", "p5", "p25", "median", "p75", "p95", "max", "mean"],
        list(np.percentile(x, [0, 5, 25, 50, 75, 95, 100])) + [x.mean()])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/raw/train.json")
    ap.add_argument("--flat_out", default="data/processed/flat.jsonl")
    ap.add_argument("--audit_dir", default="outputs/audit")
    ap.add_argument("--lang_chars", type=int, default=800)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.flat_out), exist_ok=True)
    os.makedirs(args.audit_dir, exist_ok=True)

    with open(args.train, encoding="utf-8") as f:
        groups = json.load(f)
    print(f"groups: {len(groups)}")
    extra_keys = collections.Counter(k for g in groups for k in g if k not in FIELD2LABEL and k != "group_id")

    rows = []
    for g in groups:
        for field, label in FIELD2LABEL.items():
            raw = g.get(field)
            rows.append({
                "id": make_id(g["group_id"], label),
                "group_id": g["group_id"],
                "label": label,
                "text": raw if isinstance(raw, str) else "",
            })
    norm = [normalize_text(r["text"]) for r in rows]

    detector = LanguageDetectorBuilder.from_languages(*LINGUA).with_preloaded_language_models().build()
    det = detector.detect_languages_in_parallel_of([t[: args.lang_chars] for t in norm])
    for r, d, t in zip(rows, det, norm):
        r["text_lang"] = LINGUA.get(d, "unk") if t else "unk"
        r["n_chars"] = len(t)

    # group language = majority of its three texts
    by_group = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_group[r["group_id"]].append(i)
    for gid, idx in by_group.items():
        langs = [rows[i]["text_lang"] for i in idx if rows[i]["text_lang"] != "unk"]
        glang = collections.Counter(langs).most_common(1)[0][0] if langs else "unk"
        for i in idx:
            rows[i]["lang"] = glang

    # exact duplicates on normalized text
    h = [hashlib.md5(t.encode("utf-8")).hexdigest() if t else "" for t in norm]
    hcount = collections.Counter(x for x in h if x)
    hlabels = collections.defaultdict(set)
    for r, x in zip(rows, h):
        if x:
            hlabels[x].add(r["label"])
    for r, x in zip(rows, h):
        r["text_hash"] = x
        r["dup_count"] = hcount.get(x, 0)
        r["dup_label_conflict"] = bool(x) and len(hlabels[x]) > 1

    # artifact markers on the raw text
    for r in rows:
        for name, rx in MARKERS.items():
            r[f"m_{name}"] = bool(rx.search(r["text"])) if r["text"] else False

    # pairwise similarity inside each group
    gstats = []
    for gid, idx in by_group.items():
        t = {rows[i]["label"]: norm[i] for i in idx}
        hwt, lgt, hlt = t.get(0, ""), t.get(1, ""), t.get(2, "")

        def sim(a, b):
            return Indel.normalized_similarity(a, b) if a and b else 0.0

        def pref(a, b):
            return len(os.path.commonprefix([a, b])) / max(1, len(a)) if a and b else 0.0

        gstats.append({
            "group_id": gid,
            "lang": rows[idx[0]]["lang"],
            "langs": "/".join(rows[i]["text_lang"] for i in idx),
            "lang_agree": len({rows[i]["text_lang"] for i in idx}) == 1,
            "len_hwt": len(hwt), "len_lgt": len(lgt), "len_hlt": len(hlt),
            "sim_hwt_hlt": sim(hwt, hlt),
            "sim_hwt_lgt": sim(hwt, lgt),
            "sim_lgt_hlt": sim(lgt, hlt),
            "prefix_hwt_lgt": pref(hwt, lgt),
            "prefix_hwt_hlt": pref(hwt, hlt),
        })
    gdf = pd.DataFrame(gstats)
    gdf.to_csv(os.path.join(args.audit_dir, "group_stats.csv"), index=False)
    write_jsonl(args.flat_out, rows)

    df = pd.DataFrame(rows)
    report = {
        "n_groups": len(groups),
        "n_texts": len(rows),
        "extra_keys": dict(extra_keys),
        "empty_texts_by_label": {LABELS[k]: int(v) for k, v in df[df.n_chars == 0].label.value_counts().items()},
        "short_lt50_by_label": {LABELS[k]: int(v) for k, v in df[(df.n_chars > 0) & (df.n_chars < 50)].label.value_counts().items()},
        "group_lang_counts": gdf.lang.value_counts().to_dict(),
        "text_lang_by_label": {LABELS[k]: v.text_lang.value_counts().to_dict() for k, v in df.groupby("label")},
        "groups_lang_disagree": int((~gdf.lang_agree).sum()),
        "lang_disagree_patterns_top": gdf[~gdf.lang_agree].langs.value_counts().head(15).to_dict(),
        "chars_by_label": {LABELS[k]: qs(v.n_chars) for k, v in df.groupby("label")},
        "chars_by_lang_label": {f"{l}/{LABELS[k]}": round(float(v.n_chars.median()), 1)
                                for (l, k), v in df.groupby(["lang", "label"])},
        "dup_texts": int((df.dup_count > 1).sum()),
        "dup_texts_label_conflict": int(df.dup_label_conflict.sum()),
        "sim_hwt_hlt": qs(gdf.sim_hwt_hlt),
        "sim_hwt_lgt": qs(gdf.sim_hwt_lgt),
        "sim_lgt_hlt": qs(gdf.sim_lgt_hlt),
        "hlt_eq_hwt": int((gdf.sim_hwt_hlt >= 0.9999).sum()),
        "hlt_sim_ge_0.99": int((gdf.sim_hwt_hlt >= 0.99).sum()),
        "hlt_sim_ge_0.97": int((gdf.sim_hwt_hlt >= 0.97).sum()),
        "hlt_sim_ge_0.95": int((gdf.sim_hwt_hlt >= 0.95).sum()),
        "hlt_sim_lt_0.3": int((gdf.sim_hwt_hlt < 0.3).sum()),
        "prefix_hwt_lgt": qs(gdf.prefix_hwt_lgt),
        "prefix_hwt_hlt": qs(gdf.prefix_hwt_hlt),
        "sim_hwt_hlt_by_lang_median": gdf.groupby("lang").sim_hwt_hlt.median().round(4).to_dict(),
        "marker_rate_by_label": {
            name: {LABELS[k]: round(float(v[f"m_{name}"].mean()), 4) for k, v in df.groupby("label")}
            for name in MARKERS
        },
        "marker_rate_by_lang": {
            name: {lang: [round(float(v[v.label == k][f"m_{name}"].mean()), 3) for k in range(3)]
                   for lang, v in df.groupby("lang")}
            for name in MARKERS
        },
    }
    with open(os.path.join(args.audit_dir, "audit_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1, default=_native)
    brief = {k: v for k, v in report.items() if k not in ("marker_rate_by_lang", "chars_by_lang_label")}
    print(json.dumps(brief, ensure_ascii=False, indent=1, default=_native))
    print("\nmarker rates per language as [HWT, LGT, HLT] (only markers with any hit):")
    for name, per_lang in report["marker_rate_by_lang"].items():
        if any(max(x) > 0.005 for x in per_lang.values()):
            print(f"  {name:24s} " + "  ".join(f"{l}:{x}" for l, x in per_lang.items()))
    print("\nmedian chars per language [HWT, LGT, HLT]:")
    for lang in sorted(df.lang.unique()):
        print(f"  {lang}: " + str([report["chars_by_lang_label"].get(f"{lang}/{LABELS[k]}") for k in range(3)]))


if __name__ == "__main__":
    main()
