"""Frozen Phase 2 decision rule. Only one document enters decide()."""
import json
from common import normalize_text

FAMILIES = ("mmbert-base", "xlmr-large")
COVERED = frozenset({"ar", "de", "en", "fr", "pt", "zh"})
PERMITTED = frozenset({(1, 2), (2, 0)})
FLOOR = 5e-7


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique(fields):
    record = {}
    for key, value in fields:
        require(key not in record, "Duplicate key or ID")
        record[key] = value
    return record


def scores(record, versions):
    require(record["model_version"] in versions, "Unexpected family, fold or view")
    values = record["probabilities"]
    require(isinstance(values, list) and len(values) == 3 and
            all(type(x) in (int, float) and 0 <= x <= 1 for x in values) and
            abs(sum(values) - 1) < 2e-6, "Invalid probability triple")
    label = record["predicted_label"]
    # The model takes argmax before exporting scores to six decimal places.
    require(type(label) is int and label in range(3) and values[label] == max(values),
            "Family label conflicts with scores")
    return values


def language_detector():
    from lingua import Language, LanguageDetectorBuilder
    codes = {Language.ARABIC: "ar", Language.CHINESE: "zh", Language.ENGLISH: "en",
             Language.FRENCH: "fr", Language.GERMAN: "de", Language.PORTUGUESE: "pt",
             Language.RUSSIAN: "ru", Language.SPANISH: "es"}
    detector = LanguageDetectorBuilder.from_languages(*codes).with_preloaded_language_models().build()

    def identify(text):
        prefix = normalize_text(text, "basic")[:800]
        return codes.get(detector.detect_language_of(prefix), "unk") if prefix else "unk"

    return identify


def best(values):
    return max(range(3), key=values.__getitem__)


def proposals(mm, xlmr, language, covered=COVERED):
    """Return the equal-weight baseline and the language-dependent proposal."""
    baseline = best([a+b for a, b in zip(mm, xlmr, strict=True)])
    if best(mm) == best(xlmr):
        return baseline, baseline
    if language in covered:
        return baseline, best([.75*a + .25*b for a, b in zip(mm, xlmr, strict=True)])
    # Argmax of a geometric mean, with a floor for rounded zeros.
    products = [max(a, FLOOR)*max(b, FLOOR) for a, b in zip(mm, xlmr, strict=True)]
    return baseline, best(products)


def decide(mm, xlmr, language, covered=COVERED, permitted=PERMITTED):
    old, new = proposals(mm, xlmr, language, covered)
    if language not in covered or (old, new) in permitted:
        return new
    return old


def read_family(path, expected):
    with path.open(encoding="utf-8") as stream:
        rows = (json.loads(line, object_pairs_hook=unique) for line in stream)
        return unique((r["id"], scores(r, {expected+"-5fold"})) for r in rows)


def merge(test, mmbert, xlmr, output, identify=None):
    documents = json.loads(test.read_bytes(), object_pairs_hook=unique)
    require(type(documents) is list and documents and
            all(type(r) is dict and set(r) == {"id", "text"} and
                type(r["id"]) is str and r["id"] and type(r["text"]) is str
                for r in documents), "Invalid official input")
    texts = unique((r["id"], r["text"]) for r in documents)
    a, b = (read_family(p, family) for p, family in zip((mmbert, xlmr), FAMILIES))
    require(texts.keys() == a.keys() == b.keys(), "Family IDs differ from official IDs")
    if identify is None:
        identify = language_detector()
    rows = [{"id": key, "label": decide(a[key], b[key], identify(text))}
            for key, text in texts.items()]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(json.dumps(rows, ensure_ascii=False).encode("utf-8"))
    print(f"Wrote {len(rows)} predictions to {output}")
