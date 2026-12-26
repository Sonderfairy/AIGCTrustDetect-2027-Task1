"""Run with python code/test_fusion_v2.py. All examples are synthetic."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from audit_rules import screen
from fusion_v2 import FAMILIES, decide, language_detector, merge, scores


def conflict(i, j):
    m, x = [0.]*3, [0.]*3
    m[i], m[j], x[i], x[j] = .25, .75, .95, .05
    return m, x


class TestDecision(unittest.TestCase):
    def test_no_chaining_or_reverse_override(self):
        for i in range(3):
            for j in range(3):
                if i != j:
                    a, b = conflict(i, j)
                    self.assertEqual(decide(a, b, "de"), j if (i,j) in {(1,2),(2,0)} else i)

    def test_symmetry_and_agreement(self):
        for lang in ("es", "ru", "unk"):
            a, b = conflict(2, 0)
            self.assertEqual(decide(a, b, lang), decide(b, a, lang))
            self.assertEqual(decide(a, b, lang), 2)
            self.assertEqual(decide(b, b, lang), 2)
            self.assertEqual(decide([1,0,0], [0,1,0], lang), 0)
            # Geometric choice differs from the arithmetic winner.
            self.assertEqual(decide([.80,.19,.01], [.01,.36,.63], lang), 1)

    def test_single_language(self):
        identify = language_detector()
        self.assertEqual(identify(""), "unk")
        self.assertEqual(identify("这是中文测试。"), "zh")
        self.assertEqual(identify("Это проверка языка."), "ru")
        self.assertEqual(identify("这是中文测试。" * 151 + " English" * 800), "zh")

    def test_group_votes(self):
        rows = [dict(group="g", known=True, equal=0, routed=1, gold=1)]*10
        self.assertEqual(screen(rows)[0], set())
        self.assertEqual(screen([dict(r, group=str(i)) for i,r in enumerate(rows)])[0], {(0,1)})

    def test_reject_invalid(self):
        for p in ([1, 0], [1, 1, 1], [True,0,0], [float("nan"),0,0], [-1,1,1]):
            with self.assertRaises(ValueError):
                scores(dict(probabilities=p, predicted_label=0, model_version="m"), {"m"})

    def test_order_singleton_and_alignment(self):
        with TemporaryDirectory() as folder:
            test, m, x, out = (Path(folder)/s for s in ("test","m","x","out"))
            docs = [dict(id="a", text="A"), dict(id="b", text="B")]
            def save_subset(subset):
                test.write_text(json.dumps(subset), encoding="utf8")
                for family, path, p in zip(FAMILIES, (m,x), conflict(2,0)):
                    version = family+"-5fold"
                    path.write_text("".join(json.dumps(dict(id=r["id"], probabilities=p,
                        model_version=version, predicted_label=p.index(max(p))))+"\n"
                        for r in reversed(subset)), encoding="utf8")
            def run():
                merge(test, m, x, out, identify={"A":"ar", "B":"es"}.__getitem__)
                return json.loads(out.read_bytes())
            expected = [dict(id="a",label=0),dict(id="b",label=2)]
            for subset, truth in ((docs,expected), (docs[::-1],expected[::-1]), (docs[:1],expected[:1])):
                save_subset(subset)
                self.assertEqual(run(), truth)
            with self.assertRaises(ValueError):
                merge(test,x,m,out)
            save_subset(docs)
            line = m.read_text().splitlines()[0]
            for contents in (line, line+"\n"+line, line.replace('"b"', '"z"')):
                m.write_text(contents)
                with self.assertRaises(ValueError):
                    run()


if __name__ == "__main__":
    unittest.main()
