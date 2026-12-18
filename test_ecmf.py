import unittest
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score
from data import load, splits, features
from metrics import evaluate
from verify import check, decide, gate
from retrieval import eligible, uncertainty
from vintage import asof


class Tests(unittest.TestCase):
    def test_alignment(self):
        q, x, y, s, h = load()
        self.assertEqual(x.shape, (197, 5, 11))
        self.assertEqual(str(q[166]), "2002Q1")
        np.testing.assert_allclose(x[1:, 0][:, [0, 9, 8]], y[:-1])
        np.testing.assert_array_equal(h[1:, 0], s[:-1])
        self.assertEqual(s[166:].sum(), 20)
        self.assertEqual(sum(len(q[t]) for _, _, _, t in splits(q, "cv")), 100)

    def test_scaling(self):
        q, x, *_ = load()
        _, tr, va, te = next(splits(q, "main"))
        a, _ = features(x, tr, te, "clean", 42)
        x[te] += 100
        b, _ = features(x, tr, te, "clean", 42)
        np.testing.assert_allclose(a[tr], b[tr])

    def test_metrics(self):
        s = np.array([1, 0, 0, 1, 1])
        p = np.array([0.5, 0.6, 0.5, 0.9, 0.4])
        m = {d["metric"]: d["value"] for d in evaluate(s, p, None, None, 100, 2)}
        self.assertAlmostEqual(m["auc"], roc_auc_score(s, p))
        self.assertAlmostEqual(m["f1"], f1_score(s, p >= 0.5))

    def test_veto(self):
        docs = [dict(id="a", text="forecast")]

        def report(n):
            return check(
                [dict(text=f"GDP {n}%", id="a", fields=["gdp"])], docs, {"gdp": 2}, lambda *_: 1.0
            )

        self.assertEqual(decide(report(2), 0.7), "full")
        self.assertEqual(decide(report(2), 0.45), "descriptive")
        self.assertFalse(report(2.25)["veto"])
        self.assertTrue(report(2.26)["veto"])
        self.assertEqual(decide(report(3), 1), "abstain")
        self.assertEqual(decide(check([], [], {}, None), 1), "abstain")

    def test_dates(self):
        docs = [dict(date=d, logit=0.0) for d in ["2001-01-01", "2002-01-01"]]
        hits = eligible(docs, "2001-02-01")
        self.assertEqual(len(hits), 1)
        self.assertEqual(uncertainty(hits, "2001-02-01"), (0.0, 1.0))
        df = pd.DataFrame(
            dict(
                series=["GDP"] * 2,
                period=["2000-01-01"] * 2,
                published=[d["date"] for d in docs],
                value=[1, 3],
            )
        )
        self.assertEqual(asof(df, "2001-05-01").iloc[0, 0], 1)
        self.assertEqual(asof(df, "2003-05-01", True).iloc[0, 0], 1)

    def test_gate(self):
        p = gate([[0], [1]], [0, 1]).predict_proba([[0], [1]])
        self.assertGreater(p[1, 1], p[0, 1])


if __name__ == "__main__":
    unittest.main()
