"""Frozen V3 review of V2's human/refined boundary. Independent per document."""
from hashlib import sha256
import json
from math import log
from pathlib import Path

from fusion_v2 import COVERED, FLOOR, FAMILIES, best, decide, language_detector, read_family, require, scores, unique


def load_parameters():
    raw = Path(__file__).with_name("calibration.json").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == "bba5f8a6d826e36291915cd9ca8b0bc93f5ad41ef24900dee90f89abba32e878",
            "Unexpected V3 parameters")
    return json.loads(raw, object_pairs_hook=unique)


FROZEN = load_parameters()


def check_triple(p):
    require(type(p) is list and len(p) == 3 and
            all(type(v) in (int,float) and 0 <= v <= 1 for v in p) and
            abs(sum(p)-1) < 2e-6, "Bad window probability vector")
    return p


def pair(p):
    a, b, c = [log(max(v,FLOOR)) for v in p]
    return [c-a, b-(a+c)*.5]


def window_summary(windows):
    require(1 <= len(windows) <= 4, "Unexpected window count")
    ratios = [log(max(p[2],FLOOR)/max(p[0],FLOOR)) for p in windows]
    return [sum(ratios)/len(ratios), max(ratios)-min(ratios), ratios[0]-ratios[-1], len(ratios)]


def features(m, x, b, clean, basic):
    return pair(m) + window_summary(clean) + pair(x) + pair(b) + window_summary(basic)


def review(old, m, x, language, values, model=FROZEN):
    if language not in COVERED or old == 1:
        return old
    if best(m) == best(x) and min(max(m),max(x)) >= model["agreement"]:
        return old
    p = model["params"]
    z = p["beta"][0]
    for value, center, scale, weight in zip(values,p["center"],p["scale"],p["beta"][1:],strict=True):
        z += weight * max(-5., min(5., (value-center)/scale))
    if abs(z) <= model["threshold"]:
        return old
    return 2 if z > 0 else 0


def predict(m, x, b, clean, basic, language):
    old = decide(m,x,language)
    return review(old,m,x,language,features(m,x,b,clean,basic))


def read_windows(path, view, version, expected, index=None):
    data = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line, object_pairs_hook=unique)
            k = r["id"]
            require(k in expected and k not in data and view == r["view"], "Window ID or view mismatch")
            if index is not None:
                row = index[k]
                require((r["fold"],r["keep"],r["label"]) ==
                        (int(row["fold"]),int(row["keep"]),int(row["label"])), "Window split mismatch")
            else:
                require(len(r["run_probabilities"]) == 5, "Missing fold outputs")
            doc = scores(r,{version})
            spans = r["windows"]
            require(1 <= r["n_windows"] == len(spans) <= 4 and spans[0]["start"] == 0 and
                    spans[-1]["end"] == r["n_tokens"] and
                    all(a["start"] < b["start"] for a,b in zip(spans,spans[1:])), "Bad window order")
            for w in spans:
                require(0 <= w["start"] <= w["end"] <= r["n_tokens"] and
                        w["end"]-w["start"] <= r["window_tokens"], "Bad window bounds")
                if index is None:
                    runs = [check_triple(p) for p in w["run_probabilities"]]
                    require(len(runs) == 5 and all(abs(sum(col)/5-v) < 1.3e-6
                            for col,v in zip(zip(*runs),w["probabilities"])), "Bad five-fold mean")
            values = [check_triple(w["probabilities"]) for w in spans]
            require(all(abs(sum(col)/len(col)-v) < 1.3e-6 for col,v in zip(zip(*values),doc)),
                    "Window and document scores differ")
            data[k] = (doc,values)
    require(expected == data.keys(), "Missing windows")
    return data


def merge(test, folder, target, use_transfer=False):
    if use_transfer:
        from transfer_review import transfer
    raw = json.loads(test.read_bytes(),object_pairs_hook=unique)
    require(type(raw) is list and len(raw) > 0 and all(set(r) == {"id","text"} and
            isinstance(r["id"],str) and isinstance(r["text"],str) for r in raw), "Bad test input")
    texts = unique((r["id"],r["text"]) for r in raw)
    m,x = [read_family(folder/f/"model_predictions_clean.jsonl",f) for f in FAMILIES]
    require(m.keys() == x.keys() == texts.keys(), "Unaligned IDs")
    base = folder/FAMILIES[0]
    clean = read_windows(base/"windows_clean.jsonl","clean","mmbert-base-5fold",m.keys())
    basic = read_windows(base/"windows_basic.jsonl","basic","mmbert-base-5fold_basic-input",m.keys())
    identify = language_detector()
    rows = []
    for key,text in texts.items():
        require(clean[key][0] == m[key], "Clean family scores do not match")
        b, bw = basic[key]
        language = identify(text)
        label = predict(m[key],x[key],b,clean[key][1],bw,language)
        if use_transfer:
            label = transfer(label,m[key],x[key],language,text)
        rows.append(dict(id=key,label=label))
    target.parent.mkdir(parents=True,exist_ok=True)
    target.write_bytes(json.dumps(rows,ensure_ascii=False).encode("utf8"))
    print(f"Wrote {len(rows)} predictions to {target}")
