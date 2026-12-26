"""Frozen V5 policy. Every input belongs to one document."""
from math import log
import re

from fusion_v2 import COVERED, FLOOR, best, decide
from risk_review import linear, odds12, predict_one as previous
from window_review import features
from common import normalize_text

BOLD = re.compile(r"\*\*[^*]{1,160}\*\*")
HEADING = re.compile(r"(?:^|\s)#{1,6}\s")
TRANSFER = frozenset({"es", "ru"})
LIMIT = log(2.)


def markers(text):
    t = normalize_text(text, "basic")
    return bool(BOLD.search(t)), bool(HEADING.search(t))


def contrast(windows):
    """Class 2 vs class 1 window evidence for one mmBERT view."""
    if not 1 <= len(windows) <= 4:
        raise ValueError("Window count")
    z = [log(max(p[2], FLOOR) / max(p[1], FLOOR)) for p in windows]
    return [sum(z)/len(z), max(z)-min(z), z[0]-z[-1], len(z)]


def strong(m, x):
    return best(m) == best(x) and min(max(m), max(x)) >= .90


def decide_v5(old, prior, m, x, lang, marked, s02=None, s12=None):
    if old != prior or strong(m, x) or lang not in COVERED | TRANSFER:
        return prior
    if marked:
        return 2 if max(m[2], x[2]) >= .10 else prior
    if lang not in COVERED:
        return prior
    if prior == 1 and s12 is not None and s12 > LIMIT:
        return 2
    if prior == 2 and s02 is not None and s02 < -LIMIT:
        return 0
    return prior


def predict_one(m, x, basic, clean_windows, basic_windows, language, text, v4_params, params):
    _, prior = previous(m, x, basic, clean_windows, basic_windows, language, text, v4_params)
    old = decide(m, x, language)
    marked = any(markers(text))
    s02 = s12 = None
    if not marked and language in COVERED and old == prior and not strong(m, x):
        extra = contrast(clean_windows) + contrast(basic_windows)
        if prior == 1:
            h = odds12(m) + odds12(x) + odds12(basic)
            s12 = linear(h + extra, params["from_generated"])
        if prior == 2:
            h = features(m, x, basic, clean_windows, basic_windows)
            s02 = linear(h + extra, params["from_refined"])
    return prior, decide_v5(old, prior, m, x, language, marked, s02, s12)
