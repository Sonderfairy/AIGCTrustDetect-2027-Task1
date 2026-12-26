"""Synthetic decision boundary and independence checks."""
import unittest
from risk_review import apply, linear, predict_one, odds12
from merge_v4 import parameters
from window_review import pair
from fusion_v2 import decide


def weights(bias, *values):
    return dict(center=[0.] * len(values), scale=[1.] * len(values), beta=[bias, *values])


class TestRisk(unittest.TestCase):
    def test_ablation_removes_basic_only(self):
        # Eight clean inputs, followed by six basic-view inputs.
        w = weights(0., *([1.] * 14))
        for first, expected in [(-1., 0), (0., 0), (.001, 2)]:
            h = [0.]*7 + [first, 4.] + [0.]*5
            self.assertGreater(linear(h, w), 0.)
            self.assertEqual(apply(0, 2, "en", h, [], [], {}, dict(params=w)), expected)

    def test_both_checks_must_pass(self):
        for prob, bias, new in ((.5, 2., 1), (.9, 0., 1), (.8, -.2, 1), (.6, .2, 2)):
            b = [0., 1.-prob, prob]
            self.assertEqual(apply(1, 1, "ar", [], b, [], weights(bias)), new)

    def test_keep_other_decisions(self):
        for old, prior in ((2, 0), (2, 2), (0, 0)):
            self.assertEqual(apply(old, prior, "fr", [], [], [], {}), prior)

    def test_languages_without_support(self):
        for lang in ("ru", "es", "unk"):
            for old, prior in ((0, 2), (1, 1), (2, 0)):
                self.assertEqual(apply(old, prior, lang, [], [], [], {}), prior)

    def test_pair_order(self):
        self.assertEqual(odds12([.1, .7, .2]), pair([.7, .1, .2]))

    def test_single_text_order(self):
        m, x = [.05, .8, .15], [.01, .9, .09]
        b = [.1, .1, .8]
        cases = [(m, x, b, [m], [b], "de", "Ein kurzer Text."),
                 (x, m, m, [x], [m], "ru", "Один пример.")]
        params = parameters()
        first = [predict_one(*row, params) for row in cases]
        self.assertEqual(first, [predict_one(*row, params) for row in reversed(cases)][::-1])
        self.assertEqual(first[1][1], decide(x, m, "ru"))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            linear([float("nan")], weights(0., 1.))
        with self.assertRaises(ValueError):
            linear([1.], weights(1., 2., 3.))

    def test_config(self):
        p = parameters()
        self.assertEqual(len(p["beta"]), 19)
        self.assertTrue(all(v > 0 for v in p["scale"]))


if __name__ == "__main__":
    unittest.main()
