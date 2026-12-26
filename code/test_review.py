"""Unit tests with artificial triples, independent of the competition input."""
import unittest
from math import log
from window_review import review, window_summary, predict, features
from transfer_review import decide_shift, transfer
from style import extract


def fixed(value, style=0.):
    return dict(agreement=.9,threshold=log(2),
                params=dict(center=[0.]*5,scale=[1.]*5,beta=[value,0.,0.,0.,0.,style]))


class TestReview(unittest.TestCase):
    def test_gate(self):
        m, x = [.51,.01,.48],[.6,.03,.37]
        self.assertEqual(review(0,m,x,"fr",[0.]*5,fixed(1)),2)
        self.assertEqual(review(0,m,x,"es",[0.]*5,fixed(1)),0)
        self.assertEqual(review(1,m,x,"de",[0.]*5,fixed(1)),1)
        self.assertEqual(review(0,m,x,"zh",[0.]*5,fixed(log(2))),0)
        high=[.93,.05,.02]
        self.assertEqual(review(0,high,high,"de",[0.]*5,fixed(1)),0)

    def test_transfer_needs_conflict_and_support(self):
        m,x=[.4,.05,.55],[.72,.03,.25]
        self.assertEqual(decide_shift(0,m,x,[1.]*5,fixed(0,1)),2)
        self.assertEqual(decide_shift(0,m,x,[1.]*5,fixed(2,-1)),0)
        self.assertEqual(decide_shift(0,m,m,[1.]*5,fixed(0,1)),0)
        self.assertEqual(decide_shift(1,m,x,[1.]*5,fixed(0,1)),1)
        self.assertEqual(transfer(0,m,x,"unk","x"),0)
        self.assertEqual(transfer(0,m,x,"de","x"),0)

    def test_features(self):
        a,b=[.1,.0,.9],[.9,.0,.1]
        self.assertEqual(len(features(a,b,a,[a,b],[a])),14)
        self.assertEqual(len(extract("")),12)
        self.assertGreater(window_summary([a,b])[2],0)
        self.assertEqual(window_summary([a])[1:],[0.,0.,1])
        for invalid in ([],[a]*5):
            with self.assertRaises(ValueError):
                window_summary(invalid)

    def test_determinism(self):
        a,b=[.1,.0,.9],[.9,.0,.1]
        def one(lang):
            old=predict(a,b,b,[a],[b],lang)
            return transfer(old,a,b,lang,"An independent synthetic text.")
        normal=[one(k) for k in ("en","ru","es")]
        self.assertEqual([one(k) for k in ("es","ru","en","es")],normal[::-1]+normal[2:])

if __name__=="__main__":
    unittest.main()
