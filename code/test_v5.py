"""Synthetic checks on V5, including conflicting evidence and abstention."""
import unittest
from math import log

from audit_markers import frequencies
from common import FIELD2LABEL
from merge_v4 import parameters as prior
from merge_v5 import parameters
from review_v5 import markers, contrast, decide_v5, predict_one, LIMIT

M = [.76, .12, .12]
X = [.84, .15, .01]


class TestBoundary(unittest.TestCase):
    def test_markup(self):
        self.assertEqual(markers("**Title** here"), (True, False))
        self.assertEqual(markers("Intro\n## Heading"), (False, True))
        for t in ["#hashtag", "some**", "****", "A# B", "####### H", "**"+"x"*161+"**"]:
            self.assertEqual(markers(t), (False, False))

    def test_count_once(self):
        raw = {f:t for f,t in zip(FIELD2LABEL, ("xxx", "## H", "**A** ## B"))}
        c = frequencies([raw])
        self.assertEqual(c["2"]["either"], 1)
        self.assertEqual(c["2"]["both"], 1)
        self.assertEqual(c["0"]["either"], 0)

    def test_threshold(self):
        self.assertEqual(decide_v5(0, 0, M, X, "ar", True), 2)
        self.assertEqual(decide_v5(0, 0, X, X, "en", True), 0)
        self.assertEqual(decide_v5(0, 0, M, X, "en", False, 10., 10.), 0)

    def test_strong_agreement(self):
        a = [.90, 0., .10]
        self.assertEqual(decide_v5(0, 0, a, a, "en", True), 0)
        b = [0., .90, .10]
        self.assertEqual(decide_v5(1, 1, b, b, "en", False, 0., 2.), 1)

    def test_preserve_previous_change(self):
        for old, prior_label in ((0, 2), (2, 0), (1, 2)):
            for flag in (True, False):
                self.assertEqual(decide_v5(old, prior_label, M, X, "de", flag, -2., 2.), prior_label)

    def test_unseen_and_unknown(self):
        for lang in ("ru", "es"):
            self.assertEqual(decide_v5(1, 1, M, X, lang, True), 2)
            self.assertEqual(decide_v5(2, 2, M, X, lang, False, -10., 0.), 2)
        self.assertEqual(decide_v5(1, 1, M, X, "unk", True), 1)

    def test_strict_limits(self):
        for s, label in ((LIMIT, 1), (LIMIT+.001, 2)):
            self.assertEqual(decide_v5(1, 1, M, X, "pt", False, None, s), label)
        for s, label in ((-LIMIT, 2), (-LIMIT-.001, 0)):
            self.assertEqual(decide_v5(2, 2, M, X, "zh", False, s, None), label)

    def test_window_order(self):
        self.assertEqual(contrast([M]), [0., 0., 0., 1])
        a = contrast([[0., .25, .75], [0., .75, .25]])
        self.assertAlmostEqual(a[2], 2*log(3.))
        self.assertAlmostEqual(a[0], 0.)
        with self.assertRaises(ValueError):
            contrast([])

    def test_input_order(self):
        examples = [(M, X, M, [M], [M], "fr", "**titre**"),
                    (X, M, X, [X], [X], "es", "Texto.")]
        def run(example):
            return predict_one(*example, prior(), parameters())
        self.assertEqual(list(map(run, examples)), list(map(run, reversed(examples)))[::-1])

    def test_model_dimensions(self):
        params = parameters()
        self.assertEqual(len(params["from_generated"]["beta"]), 15)
        self.assertEqual(len(params["from_refined"]["beta"]), 23)


if __name__ == "__main__":
    unittest.main()
