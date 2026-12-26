"""One-document addendum to V3 Plus. No test-time fitting or batch state."""
from math import isfinite
from fusion_v2 import COVERED, decide, require
from window_review import FROZEN, check_triple, features, pair, review
from transfer_review import transfer
from style import extract


def linear(h, params, stop=None):
    score = params["beta"][0]
    for j, (x, mean, std, weight) in enumerate(zip(
            h, params["center"], params["scale"], params["beta"][1:], strict=True)):
        require(isfinite(x) and std > 0, "Invalid feature or scale")
        if stop is None or j < stop:
            score += max(-5., min(5., (x - mean) / std)) * weight
    require(isfinite(score), "Invalid review score")
    return score


def odds12(scores):
    # Put class 1 in the reference position for the existing pair() function.
    return pair([scores[1], scores[0], scores[2]])


def apply(old, prior, language, h, basic, pair_features, params12, window=FROZEN):
    """The two paths are exclusive. A veto restores V2, never a third label."""
    if language not in COVERED:
        return prior
    if old == 0 and prior == 2:
        # Center the six basic-view contributions, keeping the other eight.
        return 2 if linear(h, window["params"], stop=8) > 0. else 0
    if old == prior == 1 and basic[2] > .5:
        return 2 if linear(pair_features, params12) > 0. else 1
    return prior


def predict_one(m, x, basic, clean_windows, basic_windows, language, text, params12):
    for values in (m, x, basic):
        check_triple(values)
    old = decide(m, x, language)
    h = features(m, x, basic, clean_windows, basic_windows)
    prior = transfer(review(old, m, x, language, h), m, x, language, text)
    v = []
    if language in COVERED and old == prior == 1 and basic[2] > .5:
        v = odds12(m) + odds12(x) + odds12(basic) + extract(text)
    return prior, apply(old, prior, language, h, basic, v, params12)
