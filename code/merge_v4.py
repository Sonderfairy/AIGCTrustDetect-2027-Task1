"""Frozen V4 CPU replay. Requires the same inputs as V3 Plus."""
from hashlib import sha256
from pathlib import Path
import json
from fusion_v2 import FAMILIES, unique, require, read_family, language_detector
from window_review import read_windows
from risk_review import predict_one


def parameters():
    raw = Path(__file__).with_name("refined.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == "84e65e2cbc473c8f280cd038304136bb032de60a09cdb0509dc1870f0a26a392",
            "Unexpected V4 parameters")
    return json.loads(raw, object_pairs_hook=unique)


def merge(test, folder, target, predict=predict_one, version="V4"):
    model = parameters()
    records = json.loads(test.read_bytes(), object_pairs_hook=unique)
    require(type(records) is list and len(records) and all(
            set(r) == {"id", "text"} and type(r["id"]) is str and type(r["text"]) is str
            for r in records), "Bad test input")
    texts = unique((r["id"], r["text"]) for r in records)
    m, x = [read_family(folder/f/"model_predictions_clean.jsonl", f) for f in FAMILIES]
    require(texts.keys() == m.keys() == x.keys(), "Unaligned IDs")
    clean, basic = [read_windows(folder/FAMILIES[0]/f"windows_{view}.jsonl", view,
                                "mmbert-base-5fold"+suffix, m.keys())
                    for view, suffix in (("clean", ""), ("basic", "_basic-input"))]
    identify = language_detector()
    rows = []
    for k, text in texts.items():
        require(m[k] == clean[k][0], "Clean score mismatch")
        b, windows = basic[k]
        _, label = predict(m[k], x[k], b, clean[k][1], windows, identify(text), text, model)
        rows.append({"id": k, "label": label})
    payload = json.dumps(rows, ensure_ascii=False).encode("utf-8")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    print(version, len(rows), sha256(payload).hexdigest())


if __name__ == "__main__":
    raw = Path("data/raw/testp2.json")
    require(sha256(raw.read_bytes()).hexdigest() == "755e97c91a1feaa4b8bd9215b3c35f1cef3f1e7ba2407e0b26e86c07250f1139",
            "Unexpected Phase 2 data")
    merge(raw, Path("outputs/predictions"), Path("outputs/v4/prediction.json"))
