import unittest
from .feedback import compute, cp
from .demo import example


class TestFeedback(unittest.TestCase):
    def test_six_contrasts(self):
        terms, pairs = compute(*example())
        self.assertEqual(len(terms), 7)
        self.assertEqual(len(pairs), 6)
        self.assertAlmostEqual(pairs[0]["DV"]+pairs[1]["DV"], pairs[2]["DV"])
        self.assertAlmostEqual(pairs[3]["dI"], .8)
        self.assertIsNone(pairs[4]["dI"])
        self.assertAlmostEqual(cp(100, 100), 2.00491)
        for p in pairs:
            self.assertLess(abs(p["transport_error"]), 1e-9)

    def test_bad_inputs(self):
        for key, value in (("accepted", "0"), ("outer", "NaN"), ("oil", "12"), ("inlet", 60)):
            records, pairs = example()
            records[0][key] = value
            with self.assertRaises(ValueError):
                compute(records, pairs)

    def test_duplicate_and_missing(self):
        s, p = example()
        for r in (s[1:], s+s[:1], s[2:], s[:-1]):
            with self.assertRaises(ValueError):
                compute(r, p)

    def test_invalid_pairs(self):
        s, p = example()
        p[0]["end"] = "D"
        with self.assertRaises(ValueError):
            compute(s, p)


if __name__ == "__main__":
    unittest.main()
