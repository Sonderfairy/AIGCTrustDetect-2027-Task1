"""Shared constants and helpers (no torch import, so data scripts stay light)."""
import html
import json
import re
import unicodedata

LABELS = ["HWT", "LGT", "HLT"]  # label ids 0, 1, 2 (official order)
FIELD2LABEL = {
    "human_written_text": 0,
    "llm_generated_text": 1,
    "llm_refined_text": 2,
}
LANGS = ["ar", "de", "en", "es", "fr", "pt", "ru", "zh"]

_WS = re.compile(r"\s+")

# --- "clean" mode: undo PDF-extraction traces --------------------------------
# The audit (outputs/audit/audit_report.json) found these traces mostly in HWT, partly
# kept in HLT, and almost never in LGT, so a model trained on raw text can classify
# by them. The organizers describe the test texts as preprocessed, so these cues
# may not exist there. "clean" removes what can be removed, the same way for
# every class, in training and in prediction.
_HAN = "㐀-䶿一-鿿豈-﫿"
_CJKP = "　-〿＀-￯"
_RE_HAN_SPACE = re.compile(rf"(?<=[{_HAN}{_CJKP}]) +(?=[{_HAN}{_CJKP}])")
_RE_SPACE_BEFORE = re.compile(r"(?<=\S) +(?=[,.)\]،](\s|$))")
_RE_HYPHEN_BREAK = re.compile(r"(?<=[a-zà-öø-ÿ])- (?=([a-zà-öø-ÿ]+))")
_KEEP_HYPHEN_BEFORE = {"und", "oder", "bzw", "sowie", "bis", "and", "or", "to", "et", "ou", "e", "y", "o"}
_LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
                            "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"})
_RE_CID = re.compile(r"\(cid:\d+\)|�")
_RE_MD = re.compile(r"\*\*|(?<!\S)#{1,6} ")
_AR_WORDS = {"يف": "في", "عىل": "على", "إىل": "إلى", "حىت": "حتى", "اليت": "التي", "ىف": "في"}
_RE_AR_WORD = re.compile(r"(?<!\S)(" + "|".join(map(re.escape, _AR_WORDS)) + r")(?!\S)")
_RE_AR_ARTICLE = re.compile(r"(?<!\S)(و|ب|ف|ك|وب)?ا([أإآ])ل")  # "األ" -> "الأ" (lam-alef ligature reversed)
_RE_SENT_END = re.compile(r"[.!?。！？؟…][\"'”’»)\]」』]*")


def _fix_hyphen(m):
    return "" if m.group(1) not in _KEEP_HYPHEN_BEFORE else m.group(0)


def clean_artifacts(t: str) -> str:
    t = html.unescape(t)
    t = t.translate(_LIGATURES)
    t = _RE_CID.sub("", t)
    t = _RE_MD.sub("", t)
    t = _RE_HAN_SPACE.sub("", t)
    t = _RE_SPACE_BEFORE.sub("", t)
    t = _RE_HYPHEN_BREAK.sub(_fix_hyphen, t)
    t = _RE_AR_WORD.sub(lambda m: _AR_WORDS[m.group(1)], t)
    t = _RE_AR_ARTICLE.sub(lambda m: (m.group(1) or "") + "ال" + m.group(2), t)
    return _WS.sub(" ", t).strip()


def trim_to_sentence_end(t: str, min_keep: float = 0.5) -> str:
    """Cut a trailing unfinished sentence (39% of HWT end mid-sentence vs 4% of LGT).
    Keeps the text unchanged if the last sentence end is in its first half."""
    last = None
    for m in _RE_SENT_END.finditer(t):
        last = m
    if last is None or last.end() == len(t) or last.end() < min_keep * len(t):
        return t
    return t[: last.end()]


def normalize_text(t: str, mode: str = "basic") -> str:
    """basic: NFC, drop zero-width chars, collapse all whitespace to one space.
    clean: basic + clean_artifacts + trim_to_sentence_end."""
    if t is None:
        return ""
    t = unicodedata.normalize("NFC", t)
    t = t.replace("​", "").replace("﻿", "").replace(" ", " ")
    t = _WS.sub(" ", t).strip()
    if mode == "clean":
        t = trim_to_sentence_end(clean_artifacts(t))
    elif mode != "basic":
        raise ValueError(mode)
    return t


def make_id(group_id: str, label: int) -> str:
    return f"{group_id}_{label}"


def read_json_any(path):
    """Read a JSON array file or a JSONL file."""
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            return json.load(f)
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def compute_metrics(y_true, y_pred, langs=None):
    import numpy as np
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "n": int(len(y_true)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }
    per = f1_score(y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0)
    out["per_class_f1"] = {LABELS[i]: float(per[i]) for i in range(3)}
    out["confusion"] = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()
    if langs is not None:
        langs = np.asarray(langs)
        out["per_lang_macro_f1"] = {}
        for lang in sorted(set(langs.tolist())):
            m = langs == lang
            out["per_lang_macro_f1"][lang] = float(
                f1_score(y_true[m], y_pred[m], average="macro", labels=[0, 1, 2], zero_division=0)
            )
    return out
