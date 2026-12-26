"""Restricted transfer check. Only used for the optional V3 Plus prediction path."""
from hashlib import sha256
from pathlib import Path
import json

from fusion_v2 import best, require
from style import extract
from window_review import pair

def parameters():
    data = Path(__file__).with_name("transfer.json").read_bytes().replace(b"\r\n",b"\n")
    require(sha256(data).hexdigest()=="677e96f048d5604457ab40ec08d9792f0b867e1fb1387a97280afdf45bc8a255",
            "Unexpected transfer parameters")
    return json.loads(data)


CONFIG = parameters()


def decide_shift(old, m, x, values, model=CONFIG):
    if old == 1 or {best(m),best(x)} != {0,2}:
        return old
    p = model["params"]
    parts = [weight * min(5.,max(-5.,(v-center)/scale)) for v,center,scale,weight in
             zip(values,p["center"],p["scale"],p["beta"][1:],strict=True)]
    z = p["beta"][0] + sum(parts)
    if abs(z) <= model["threshold"] or z * sum(parts[4:]) <= 0:
        return old
    return 2 if z > 0 else 0


def transfer(old, m, x, language, text):
    if language not in {"ru","es"} or old==1 or {best(m),best(x)} != {0,2}:
        return old
    return decide_shift(old,m,x,pair(m)+pair(x)+extract(text))
