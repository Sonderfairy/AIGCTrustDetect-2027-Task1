"""Development-only reconstruction of the V3 and optional transfer rules."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from audit_rules import load_index, family_scores, metrics
from common import FIELD2LABEL, make_id
from fusion_v2 import COVERED, FAMILIES, decide, require
from window_review import FROZEN, read_windows, features, review, pair
from transfer_review import CONFIG, decide_shift
from style import extract, CORE


def load_data(index, allowed, held=None):
    pair_scores = [{},{}]
    for fold in ([-2] if held else range(5)):
        expected = {k for k,r in index.items() if
                    (r["group_lang"] == held if held else int(r["fold"]) == fold)}
        for store, family in zip(pair_scores,FAMILIES):
            store.update(family_scores(family,expected,index,fold,held))
    mm, xl = pair_scores
    records = []
    for k in sorted(mm):
        s = index[k]
        if s["group_id"] not in allowed or s["keep"] != "1":
            continue
        lang = s["text_lang"]
        records.append(dict(key=k, group=s["group_id"], fold=int(s["fold"]), group_lang=s["group_lang"],
                            gold=int(s["label"]), lang=lang, m=mm[k], x=xl[k],
                            equal=decide(mm[k],xl[k],lang,COVERED-{held})))
    return records


def set_windows(data, index, contrast=None):
    version = "mmbert-base_clean_L512_oof5"
    files = Path("outputs/oof_windows")
    clean = read_windows(files/"windows_clean.jsonl","clean",version,index.keys(),index)
    basic = read_windows(files/"windows_basic.jsonl","basic",version+"_basic-input",index.keys(),index)
    for d in data:
        k = d["key"]
        b,bw = basic[k]
        d["basic"] = b
        if contrast is not None:
            require(d["m"] == clean[k][0], "Window and family scores disagree")
            d["extra"] = contrast(clean[k][1]) + contrast(bw)
        d["h"] = features(d["m"], d["x"], b, clean[k][1], bw)


def set_text_features(data, markers=None):
    raw = Path("data/raw/train.json").read_bytes()
    require(sha256(raw).hexdigest()=="621a4648674b1674b5258fe1ec459aa7543291ed0150d6cb12051bcfefa5aa9b",
            "Unknown training data")
    index = {d["key"]:d for d in data}
    for row in json.loads(raw):
        for field,label in FIELD2LABEL.items():
            k = make_id(row["group_id"], label)
            if k in index:
                d = index[k]
                if markers is not None:
                    d["marked"] = any(markers(row[field]))
                d["h"] = pair(d["m"])+pair(d["x"])+extract(row[field])


def fit(features,y,penalty=12.):
    # One common coefficient vector. Scale with training-fold data only.
    keep=y!=1
    z=features[keep]
    target=(y[keep]==2).astype(float)
    center=z.mean(0)
    scale=np.maximum(z.std(0),1e-5)
    h=np.column_stack([np.ones(len(z)), np.clip((z-center)/scale,-5,5)])
    beta=np.zeros(h.shape[1])
    ridge=np.eye(h.shape[1])*penalty
    ridge[0,0]=0.
    for _ in range(30):
        odds=np.clip(h@beta,-40.,40.)
        p=1/(1+np.exp(-odds))
        gradient=h.T@(p-target)+ridge@beta
        hess=h.T@(h*(p*(1-p))[:,None])+ridge
        step=np.linalg.solve(hess,gradient)
        beta-=step
        if np.max(abs(step))<1e-8:
            break
    if not np.all(np.isfinite(beta)) or np.max(abs(step))>=1e-6:
        raise ValueError("fit failed")
    return dict(center=center.tolist(),scale=scale.tolist(),beta=beta.tolist())


def estimate(train, target, config):
    require({r["group"] for r in train}.isdisjoint(r["group"] for r in target),"Group overlap")
    params = fit(np.array([r["h"] for r in train]), np.array([r["gold"] for r in train]))
    return dict(config, params=params)


def compare_params(fitted, frozen):
    return {k: float(np.max(np.abs(np.array(x)-frozen["params"][k])))
            for k,x in fitted["params"].items()}


def result(data, field="prediction"):
    return dict(n=len(data), baseline=metrics(data,"equal"), candidate=metrics(data,field))


def audit_known(index, allowed):
    records = load_data(index,allowed)
    set_windows(records,index)
    dev = [r for r in records if r["fold"]!=4]
    checks = {}
    for fold in range(5):
        target = [r for r in records if r["fold"]==fold]
        source = [r for r in dev if r["fold"]!=fold]
        model = estimate(source,target,FROZEN)
        for r in target:
            r["prediction"] = review(r["equal"],r["m"],r["x"],r["lang"],r["h"],model)
        checks[fold] = result(target)
    return dict(folds=checks, pooled=result(records), development=result(dev),
                max_parameter_difference=compare_params(model,FROZEN))


def audit_transfer(index, allowed):
    by_lang = {key:load_data(index,allowed,key) for key in ("ar","pt")}
    both = by_lang["ar"]+by_lang["pt"]
    stress = [r for r in load_data(index,allowed) if r["group_lang"] in {"de","en","fr","zh"}]
    set_text_features(both+stress)
    pooled = estimate(both,stress,CONFIG)
    def classify(rows,model,held,field):
        for r in rows:
            # No transfer rule on mismatched language tags in the diagnostic.
            if held and r["lang"] != held:
                r[field] = r["equal"]
            else:
                r[field] = decide_shift(r["equal"],r["m"],r["x"],r["h"],model)
    report = dict(max_parameter_difference=compare_params(pooled,CONFIG))
    for key, other in (("ar","pt"),("pt","ar")):
        target = by_lang[key]
        model = estimate(by_lang[other],target,CONFIG)
        classify(target,model,key,"exchange")
        report[key] = dict(exchange=result(target,"exchange"),
                           unmatched=sum(r["lang"]!=key for r in target))
    for fold in range(5):
        target = [r for r in both if r["fold"]==fold]
        model = estimate([r for r in both if r["fold"]!=fold],target,CONFIG)
        for lang in by_lang:
            classify([r for r in target if r["group_lang"]==lang],model,lang,"pooled")
    for lang, data in by_lang.items():
        report[lang]["pooled"] = result(data,"pooled")
    # The encoders saw these languages during training. This is a sensitivity check only.
    for r in stress:
        r["equal"] = decide(r["m"],r["x"],r["lang"],covered=set())
    classify(stress,pooled,None,"prediction")
    report["stress"] = result(stress)
    report["style_columns"] = list(CORE)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfer",action="store_true")
    args = parser.parse_args()
    fn = audit_transfer if args.transfer else audit_known
    report = fn(*load_index())
    path = Path("outputs/audit") / ("review_transfer.json" if args.transfer else "review.json")
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf8")
    print(path, report["max_parameter_difference"])
