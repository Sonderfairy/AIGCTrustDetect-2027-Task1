"""Count both marker rules on official training data. No model or test file required."""
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
import json
from common import FIELD2LABEL, make_id
from fusion_v2 import require
from review_v5 import markers


def frequencies(rows, index=None, allowed=None):
    result = defaultdict(Counter)
    for row in rows:
        for field, label in FIELD2LABEL.items():
            names = [str(label)]
            if index is not None:
                split = index[make_id(row["group_id"], label)]
                if split["keep"] != "1" or split["group_id"] not in allowed:
                    continue
                names += [split["group_lang"]+"/"+str(label), "fold"+split["fold"]+"/"+str(label)]
            bold, heading = markers(row[field])
            for name in names:
                result[name].update(n=1, bold=int(bold), heading=int(heading),
                                    both=int(bold and heading), either=int(bold or heading))
    return dict(result)


def run():
    payload = Path("data/raw/train.json").read_bytes()
    require(sha256(payload).hexdigest() == "621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b",
            "Unexpected training data")
    rows = json.loads(payload)
    report = {"all_training": frequencies(rows)}
    if Path("splits/splits_v1.csv").is_file():
        from audit_rules import load_index
        report["merger_development"] = frequencies(rows, *load_index())
    out = Path("outputs/audit/v5_markers.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, sort_keys=True, indent=2), encoding="utf8")
    print(out, report["all_training"])


if __name__ == "__main__":
    run()
