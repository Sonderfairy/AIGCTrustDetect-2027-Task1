"""Rebuild the development evidence for the frozen rule. No test paths or fitting at inference."""
import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from hashlib import sha256
from math import comb
from pathlib import Path

from fusion_v2 import COVERED, FAMILIES, PERMITTED, best, decide, proposals, require, scores, unique


def development_groups(groups):
    # Recreate the pre-existing project split for the official release. Every
    # exact-duplicate component in the raw data belongs to a single source group.
    order = sorted(groups)
    require(len(order) == 19200, "Unexpected training release")
    random.Random(2027).shuffle(order)
    remaining = [15360, 1920, 1920]
    selected = set()
    for group in order:
        role = max(range(3), key=remaining.__getitem__)
        remaining[role] -= 1
        if role != 2:
            selected.add(group)
    digest = sha256("\n".join(sorted(selected)).encode()).hexdigest()
    require(digest == "2447405db811bd9ee091734bc5d89f23fa23e9e06e3eca1f81957be395e3ae9b",
            "Unexpected development groups")
    return selected


def load_index():
    with Path("splits/splits_v1.csv").open(encoding="utf-8-sig", newline="") as stream:
        index = unique((r["id"], r) for r in csv.DictReader(stream))
    folds = {}
    for r in index.values():
        f = int(r["fold"])
        require(f in range(5) and folds.setdefault(r["group_id"], f) == f and
                int(r["label"]) in range(3) and r["keep"] in ("0", "1"), "Invalid group split")
    require(len(index) == 57600, "Incomplete training index")
    return index, development_groups(folds)


def family_scores(family, expected, index, fold, held):
    if held:
        folder = Path("outputs/lolo") / f"{family}_{held}"
        versions = {folder.name, f"lolo-{held}_{family}_clean"}
    else:
        folder = Path("outputs/runs") / f"{family}_clean_L512_f{fold}"
        versions = {folder.name, f"{family}_clean_L512_oof5"}
    predictions = {}
    with (folder/"val_predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line, object_pairs_hook=unique)
            key = r["id"]
            require(key in expected and key not in predictions, "Misaligned development ID")
            entry = index[key]
            require((r["fold"], r["keep"], r["label"]) ==
                    (fold, int(entry["keep"]), int(entry["label"])), "Fold, keep or class mismatch")
            predictions[key] = scores(r, versions)
    require(predictions.keys() == expected, "Incomplete development scores")
    return predictions


def rows(index, allowed, held=None):
    covered = COVERED - {held}
    for fold in ([-2] if held else range(5)):
        expected = {k for k, r in index.items()
                    if (r["group_lang"] == held if held else int(r["fold"]) == fold)}
        m, x = (family_scores(f, expected, index, fold, held) for f in FAMILIES)
        for k in sorted(expected):
            r = index[k]
            if r["keep"] != "1" or r["group_id"] not in allowed:
                continue
            lang = r["text_lang"]
            old, new = proposals(m[k], x[k], lang, covered)
            yield dict(group=r["group_id"], fold=fold, lang=lang, gold=int(r["label"]),
                       known=lang in covered, equal=old, routed=new,
                       uniform75=best([.75*a+.25*b for a,b in zip(m[k], x[k])]),
                       agreement=best(m[k]) == best(x[k]),
                       frozen=decide(m[k], x[k], lang, covered))


def screen(records):
    counts = defaultdict(Counter)
    for r in records:
        i, j, y = r["equal"], r["routed"], r["gold"]
        if i != j and r["known"]:
            counts[i, j][r["group"]] += int(y == j) - int(y == i)
    allow, stats = set(), {}
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            votes = counts[i, j]
            wins = sum(s > 0 for s in votes.values())
            losses = sum(s < 0 for s in votes.values())
            n = wins+losses
            tail = sum(comb(n, t) for t in range(wins, n+1))/(2**n)
            if tail <= .05:
                allow.add((i, j))
            stats[f"{i}->{j}"] = dict(wins=wins, losses=losses, ties=len(votes)-n, tail=tail)
    return allow, stats


def apply_screen(records, directions):
    for r in records:
        pair = (r["equal"], r["routed"])
        r["screened"] = pair[1] if not r["known"] or pair in directions else pair[0]


def metrics(records, name):
    cm = Counter((r["gold"], r[name]) for r in records)
    f1 = [2*cm[i,i]/max(1, sum(cm[i,j]+cm[j,i] for j in range(3))) for i in range(3)]
    return dict(macro_f1=sum(f1)/3, class_f1=f1,
                fixes=sum(r["equal"] != r["gold"] == r[name] for r in records),
                harms=sum(r["equal"] == r["gold"] != r[name] for r in records),
                changed=sum(r["equal"] != r[name] for r in records))


def summarize(records):
    return dict(n=len(records), text_languages=Counter(r["lang"] for r in records),
                agreements=sum(r["agreement"] for r in records),
                wrong_agreements=sum(r["agreement"] and r["gold"] != r["equal"] for r in records),
                **{k: metrics(records, k) for k in ("equal","uniform75","routed","screened","frozen")})


def audit(languages):
    index, allowed = load_index()
    data = list(rows(index, allowed))
    fitted, stats = screen(data)
    report = dict(directions=stats, matches_frozen=fitted == PERMITTED, folds={})
    for fold in range(5):
        target = [r for r in data if r["fold"] == fold]
        selected, _ = screen(r for r in data if r["fold"] != fold)
        apply_screen(target, selected)
        report["folds"][str(fold)] = dict(allowed=sorted(selected), **summarize(target))
    report["pooled"] = summarize(data)
    if languages:
        for lang in ("ar", "pt"):
            target = list(rows(index, allowed, lang))
            blocked = {r["group"] for r in target}
            selected, _ = screen(r for r in data if r["group"] not in blocked)
            apply_screen(target, selected)
            report[lang] = dict(allowed=sorted(selected), **summarize(target))
    path = Path("outputs/audit") / ("rules_languages.json" if languages else "rules.json")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(f"Wrote {path}. Screening matches frozen permissions: {report['matches_frozen']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--languages", action="store_true")
    audit(parser.parse_args().languages)
