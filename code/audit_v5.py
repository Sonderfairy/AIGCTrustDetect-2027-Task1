"""Group-disjoint training audits for V5 and its unchanged V4 reference."""
import argparse
import json
from pathlib import Path
import numpy as np

from audit_review import load_index, load_data, metrics, set_text_features, estimate, compare_params
from audit_v4 import compute_v4
from merge_v5 import parameters
from review_v5 import contrast, decide_v5, markers
from risk_review import linear
from transfer_review import CONFIG, decide_shift


def paired(rows):
    report = {"n": len(rows)}
    for method in ("final", "v5"):
        report[method] = metrics(rows, method)
        report[method]["accuracy"] = sum(r[method] == r["gold"] for r in rows) / len(rows)
    report["change"] = metrics([dict(r, equal=r["final"]) for r in rows], "v5")
    return report


def fitted(source, target, name):
    rows = []
    for r in source:
        label = [1, 0, 2][r["gold"]] if name == "from_generated" else r["gold"]
        rows.append(dict(group=r["group"], gold=label, h=r[name]))
    return estimate(rows, target, {})["params"]


def audit():
    records, v4 = compute_v4(*load_index(), contrast=contrast, markers=markers)
    for r in records:
        r["from_generated"] = r["pair"][:6] + r["extra"]
        r["from_refined"] = r["h"] + r["extra"]
    reference = parameters()
    checks = {}
    for fold in range(5):
        target = [r for r in records if r["fold"] == fold]
        source = [r for r in records if r["fold"] not in {4, fold}]
        params = {key: fitted(source, target, key) for key in reference}
        for r in target:
            z = {key: linear(r[key], value) for key, value in params.items()}
            r["v5"] = decide_v5(r["equal"], r["final"], r["m"], r["x"], r["lang"],
                                r["marked"], z["from_refined"], z["from_generated"])
        checks[fold] = paired(target)
    error = {k:compare_params(dict(params=v), dict(params=reference[k])) for k,v in params.items()}
    return dict(pooled=paired(records), development=paired([r for r in records if r["fold"] != 4]),
                folds=checks, observed_markers=paired([r for r in records if r["marked"]]),
                max_parameter_error=error, v4=v4["pooled"])


def transfer():
    index, allowed = load_index()
    cases = {key: load_data(index, allowed, key) for key in ("ar", "pt")}
    set_text_features(cases["ar"] + cases["pt"], markers)
    result = {}
    for lang, src in (("ar", "pt"), ("pt", "ar")):
        rows = cases[lang]
        fit = estimate(cases[src], rows, CONFIG)
        for r in rows:
            r["final"] = r["v5"] = r["equal"]
            if r["lang"] == lang:
                r["final"] = decide_shift(r["equal"], r["m"], r["x"], r["h"], fit)
                # Use the same policy as the two languages absent from training.
                r["v5"] = decide_v5(r["equal"], r["final"], r["m"], r["x"], "es", r["marked"])
        result[lang] = paired(rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer", action="store_true")
    args = parser.parse_args()
    report = transfer() if args.transfer else audit()
    name = "v5_transfer.json" if args.transfer else "review_v5.json"
    out = Path("outputs/audit") / name
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(out, report.get("max_parameter_error", "held language checks"))
