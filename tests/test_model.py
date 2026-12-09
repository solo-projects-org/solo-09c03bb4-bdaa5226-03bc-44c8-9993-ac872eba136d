"""Model loading and full-vs-shard numerical identity tests."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.model import TinySummaryModel, load_model  # noqa: E402
from app.sharding import plan_shards  # noqa: E402


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()

    def test_metadata_and_checksum(self):
        m = self.model
        self.assertEqual(m.vocab_size, 256)
        self.assertEqual(m.feature_dim, 16)
        self.assertEqual(m.hidden_dim, 32)
        self.assertEqual(len(m.weights_checksum), 64)
        self.assertEqual(m.peak_token, 0)
        self.assertEqual(m.tie_groups, [[20, 21]])

    def test_weights_shapes(self):
        m = self.model
        self.assertEqual(len(m.w1), m.hidden_dim)
        self.assertTrue(all(len(row) == m.feature_dim for row in m.w1))
        self.assertEqual(len(m.w2), m.vocab_size)
        self.assertTrue(all(len(row) == m.hidden_dim for row in m.w2))
        self.assertEqual(len(m.b1), m.hidden_dim)
        self.assertEqual(len(m.b2), m.vocab_size)

    def test_shard_logits_bit_identical_to_full(self):
        m = self.model
        # Deterministic varied context including the peak gate.
        x = [((i * 37) % 17 - 8) / 10.0 for i in range(m.feature_dim)]
        x[m.peak_feature] = 1.0
        full = m.score_full_logits(x)
        for kwargs in ({"shard_size": 32}, {"shard_size": 17}, {"shard_count": 7},
                       {"shard_size": 1}, {"shard_size": m.vocab_size}):
            shards = plan_shards(m.vocab_size, **kwargs)
            merged: list[float] = []
            for s in shards:
                merged.extend(v for _, v in m.logits_slice(x, s.token_start, s.token_end))
            self.assertEqual(len(merged), m.vocab_size)
            for t, (a, b) in enumerate(zip(full, merged)):
                self.assertEqual(a, b, f"cut={kwargs} token={t} logits differ")

    def test_tie_group_exact_equality(self):
        m = self.model
        x = [0.0] * m.feature_dim
        logits = m.score_full_logits(x)
        self.assertEqual(logits[20], logits[21])

    def test_checksum_tamper_detected(self):
        import json
        from pathlib import Path
        spec = json.loads(Path("model/tiny_summary_model.json").read_text(encoding="utf-8"))
        spec["weights"]["b2"][5] += 0.01
        with self.assertRaises(Exception):
            TinySummaryModel(spec)


if __name__ == "__main__":
    unittest.main(verbosity=2)
