"""Tests for the authoritative top-p selection logic."""

import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.topp import TopPError, softmax, top_p_select  # noqa: E402


class SoftmaxTests(unittest.TestCase):
    def test_sums_to_one_and_stable(self):
        probs = softmax([1000.0, 1001.0, 999.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=15)
        self.assertTrue(all(0.0 < q < 1.0 for q in probs))
        # Largest logit is index 1.
        self.assertEqual(max(range(3), key=lambda t: probs[t]), 1)

    def test_known_two_class(self):
        probs = softmax([0.0, math.log(3.0)])
        self.assertAlmostEqual(probs[0], 0.25, places=12)
        self.assertAlmostEqual(probs[1], 0.75, places=12)


class TopPTests(unittest.TestCase):
    def test_ordering_desc_with_tie_by_id(self):
        # token ids: 0=.1, 1=.3, 2=.3 (tie 1<2), 3=.2, 4=.1 (tie 0<4)
        probs = [0.1, 0.3, 0.3, 0.2, 0.1]
        r = top_p_select(probs, 0.5)
        self.assertEqual(r.order[:4], [1, 2, 3, 0])
        # cum after token1 = .3 < .5; after token2 = .6 >= .5 -> [1,2]
        self.assertEqual(r.selected, [1, 2])
        self.assertAlmostEqual(r.cumulative, 0.6, places=15)
        self.assertAlmostEqual(sum(r.normalized), 1.0, places=15)
        self.assertEqual(r.normalized, [0.5, 0.5])

    def test_tie_group_split_at_boundary_uses_id_order(self):
        # token 0 = 0.5 top; tokens 5 and 6 tie at 0.25. p=0.7 -> after 0 cum
        # .5; after token 5 cum .75 crosses -> prefix [0, 5] (lower tie id).
        probs = [0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.25]
        r = top_p_select(probs, 0.7)
        self.assertEqual(r.selected, [0, 5])
        self.assertEqual(r.top_token_id, 0)
        self.assertAlmostEqual(r.normalized[1], 0.25 / 0.75, places=15)

    def test_exact_binary_fraction_cut(self):
        probs = [0.5, 0.25, 0.25]
        r = top_p_select(probs, 0.75)
        self.assertEqual(r.selected, [0, 1])  # 0.5 + 0.25 == 0.75 exactly
        self.assertAlmostEqual(r.cumulative, 0.75, places=15)

    def test_p_one_returns_all(self):
        probs = [0.4, 0.3, 0.2, 0.1]
        r = top_p_select(probs, 1.0)
        self.assertEqual(r.selected, [0, 1, 2, 3])
        self.assertAlmostEqual(sum(r.normalized), 1.0, places=15)

    def test_single_token_nucleus_when_top_reaches_p(self):
        probs = [0.96, 0.01, 0.01, 0.01, 0.01]
        r = top_p_select(probs, 0.9)
        self.assertEqual(r.selected, [0])
        self.assertTrue(r.single_token_nucleus)
        self.assertTrue(r.first_token_reaches_p)
        self.assertAlmostEqual(r.normalized[0], 1.0, places=15)

    def test_normalized_probs_match_within_tolerance(self):
        probs = softmax([2.1, -0.7, 1.3, 0.0, -2.0, 0.5])
        p = 0.8
        r = top_p_select(probs, p)
        for tid, norm in zip(r.selected, r.normalized):
            self.assertLess(abs(norm - probs[tid] / r.candidate_mass), 1e-15)
        self.assertLessEqual(max(abs(a - b) for a, b in
                                 zip(r.normalized, [probs[t] / r.candidate_mass for t in r.selected])),
                             1e-8)

    def test_invalid_p(self):
        for bad in (0.0, -0.1, 1.01, float("nan"), float("inf"), "0.9"):
            with self.assertRaises(TopPError):
                top_p_select([0.5, 0.5], bad)  # type: ignore[arg-type]

    def test_empty_and_bad_probs(self):
        with self.assertRaises(TopPError):
            top_p_select([], 0.9)
        with self.assertRaises(TopPError):
            top_p_select([0.5, -0.1, 0.6], 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
