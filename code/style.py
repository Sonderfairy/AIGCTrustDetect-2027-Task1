"""Single-document measurements. Basic typography is removed by the encoder's clean view."""
from collections import Counter
from math import log, log1p, sqrt
import re
import zlib
from common import normalize_text

UNIT = re.compile(r"[\u3400-\u9fff]|[^\W\d_\u3400-\u9fff]+|\d+")
STOP = re.compile(r"[.!?。！？؟…]+(?:\s+|$)|[。！？]")
CORE = ("type_share","singleton_share","squared_mass","top5","adjacent_repeat","lexical_turnover",
        "mean_unit","unit_cv","sentence_cv","local_burst","gzip","trigram_repeat")
def extract(text):
    t = normalize_text(text, "clean")
    words = UNIT.findall(t.casefold())
    n = max(1,len(words))
    counts = Counter(words)
    freq = sorted(counts.values(),reverse=True)
    lens = list(map(len,words)) or [0]
    def avg(values):
        return sum(values)/max(len(values),1)
    def cv(vals):
        mean=avg(vals)
        return sqrt(avg([(v-mean)**2 for v in vals]))/max(1,mean)
    sentences = [len(s.strip()) for s in STOP.split(t) if s.strip()] or [0]
    raw = t.casefold().encode("utf8")
    tri = len({t[i:i+3] for i in range(len(t)-2)})
    k = max(1,len(t))
    features = [
        len(counts)/n, freq.count(1)/n, log1p(1000*sum(f*f for f in freq)/(n*n)),
        sum(freq[:5])/n, 1-len(set(zip(words,words[1:])))/max(1,n-1),
        avg([len(set(words[i:i+50]))/50 for i in range(0,n-49,25)] or [len(counts)/n]),
        log1p(avg(lens)), cv(lens), cv(sentences),
        avg([abs(b-a) for a,b in zip(sentences,sentences[1:])])/max(1,avg(sentences)),
        len(zlib.compress(raw,1))/max(1,len(raw)), 1-tri/max(1,k-2)]
    return features
