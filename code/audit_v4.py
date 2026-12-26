"""Training-only replication of the V4 pairwise review and its negative flips."""
import json
from pathlib import Path

from audit_review import (estimate, compare_params, load_data, load_index, metrics, set_windows,
                          set_text_features, FROZEN, review)
from fusion_v2 import require
from risk_review import odds12, apply
from merge_v4 import parameters
from transfer_review import decide_shift


def summarize(rows):
    result = dict(n=len(rows), v2=metrics(rows, "equal"), v3=metrics(rows, "prior"),
                  v4=metrics(rows, "final"))
    result["v4_over_v3"] = metrics([dict(r, equal=r["prior"]) for r in rows], "final")
    for name in ("v2", "v3", "v4"):
        field = {"v2": "equal", "v3": "prior", "v4": "final"}[name]
        result[name]["accuracy"] = sum(r[field] == r["gold"] for r in rows) / len(rows)
    return result


def compute_v4(index, allowed, contrast=None, markers=None):
    records = load_data(index, allowed)
    set_text_features(records, markers)
    for row in records:
        row["transfer"] = row.pop("h")
    set_windows(records, index, contrast)
    pair_rows = {}
    for r in records:
        r["pair"] = (odds12(r["m"]) + odds12(r["x"]) + odds12(r["basic"]) + r["transfer"][4:])
        # Map 1 vs 2 to the existing binary fitter. Original class 0 is excluded.
        pair_rows[r["key"]] = dict(group=r["group"], gold=[1, 0, 2][r["gold"]], h=r["pair"])
    checks = {}
    for fold in range(5):
        target = [r for r in records if r["fold"] == fold]
        source = [r for r in records if r["fold"] not in {4, fold}]
        window = estimate(source, target, FROZEN)
        pair = estimate([pair_rows[r["key"]] for r in source], target, {})
        for r in target:
            old, lang = r["equal"], r["lang"]
            prior = review(old, r["m"], r["x"], lang, r["h"], window)
            if lang in {"ru", "es"}:
                prior = decide_shift(prior, r["m"], r["x"], r["transfer"])
            r["prior"] = prior
            r["final"] = apply(old, prior, lang, r["h"], r["basic"], r["pair"], pair["params"], window)
        checks[fold] = summarize(target)
    report = dict(folds=checks, pooled=summarize(records),
                  development=summarize([r for r in records if r["fold"] != 4]),
                  window_error=compare_params(window, FROZEN),
                  pair_error=compare_params(pair, dict(params=parameters())))
    return records, report


def run():
    _, report = compute_v4(*load_index())
    path = Path("outputs/audit/review_v4.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(path, report["pooled"]["v4_over_v3"], report["pair_error"])


if __name__ == "__main__":
    run()
