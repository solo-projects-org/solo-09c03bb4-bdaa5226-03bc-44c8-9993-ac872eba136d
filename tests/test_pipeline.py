"""Pipeline tests: shard cuts, out-of-order collection, and batch errors."""

import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.model import load_model  # noqa: E402
from app.pipeline import (  # noqa: E402
    aggregate_reports,
    run_top_p_batch,
    score_positions_on_shard,
)
from app.sharding import BatchAggregationError, plan_shards  # noqa: E402
from app.topp import softmax, top_p_select  # noqa: E402


def make_items(model):
    return [
        {"id": 0, "index": 0, "p": 0.8, "label": "a",
         "features": [0.3 * ((i * 13) % 7 - 3) for i in range(model.feature_dim)]},
        {"id": 1, "index": 1, "p": 0.5, "label": "b",
         "features": [0.0] * model.feature_dim},
        {"id": 2, "index": 2, "p": 0.9, "label": "peak",
         "features": (lambda x: (x.__setitem__(model.peak_feature, 1.0), x)[1])(
             [0.0] * model.feature_dim)},
    ]


def norm_request(items, sharding=None, execution=None, options=None):
    return {
        "batch_id": "test-batch",
        "items": items,
        "sharding": sharding or {},
        "execution": execution or {},
        "options": options or {},
    }


def signature(body):
    """Canonical candidate signature for invariance comparisons."""
    return [
        (p["id"], [c["token_id"] for c in p["candidates"]],
         [round(c["normalized_probability"], 15) for c in p["candidates"]],
         round(p["top1_probability"], 15), p["scores_received"])
        for p in body["positions"]
    ]


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load_model()
        cls.items = make_items(cls.model)

    def test_shard_call_counts(self):
        cases = [
            ({"shard_size": 32}, 8),
            ({"shard_size": 17}, 16),   # ceil(256/17) = 16
            ({"shard_count": 7}, 7),
            ({"shard_size": 256}, 1),
            ({}, 8),                     # default width 32
        ]
        for sharding, expected_calls in cases:
            body = run_top_p_batch(self.model, norm_request(copy.deepcopy(self.items), sharding))
            self.assertEqual(body["shard_calls"], expected_calls, sharding)
            self.assertEqual(body["sharding"]["shard_count"], expected_calls, sharding)
            for p in body["positions"]:
                self.assertEqual(p["scores_received"], self.model.vocab_size)

    def test_recut_and_reorder_match_full_table_within_tol(self):
        full = run_top_p_batch(
            self.model, norm_request(copy.deepcopy(self.items), {"shard_size": 256})
        )
        full_sig = signature(full)

        # Independent reference: full logits -> softmax -> top-p in the test.
        for item, fp in zip(self.items, full["positions"]):
            probs = softmax(self.model.score_full_logits(item["features"]))
            ref = top_p_select(probs, item["p"])
            self.assertEqual(fp["candidates"] and [c["token_id"] for c in fp["candidates"]],
                             ref.selected)
            for c, np_ref in zip(fp["candidates"], ref.normalized):
                self.assertLess(abs(c["normalized_probability"] - np_ref), 1e-8)

        cuts = [
            {"shard_size": 32}, {"shard_size": 64}, {"shard_size": 128},
            {"shard_size": 17}, {"shard_count": 3}, {"shard_count": 7},
            {"shard_count": 256},
        ]
        orders = [
            {"order": "sorted"},
            {"order": "reverse"},
            {"order": "shuffle", "seed": 42},
            {"order": "completion", "concurrent": True},
        ]
        for sharding in cuts:
            for execution in orders:
                body = run_top_p_batch(
                    self.model,
                    norm_request(copy.deepcopy(self.items), sharding, execution),
                )
                sig = signature(body)
                self.assertEqual(sig[0][0], full_sig[0][0])
                for got, want in zip(sig, full_sig):
                    self.assertEqual(got[1], want[1],
                                     f"candidate ids differ cut={sharding} exec={execution}")
                    for a, b in zip(got[2], want[2]):
                        self.assertLessEqual(abs(a - b), 1e-8,
                                             f"prob diff cut={sharding} exec={execution}")
                    self.assertEqual(got[3], want[3])
                # Out-of-order evidence is recorded.
                self.assertEqual(len(body["shard_report_order"]), body["shard_calls"])

    def test_batch_order_preserved(self):
        items = [
            {"id": 7, "index": 0, "p": 0.9, "features": [0.0] * 16},
            {"id": 3, "index": 1, "p": 0.5, "features": [0.1] * 16},
            {"id": "str-id", "index": 2, "p": 0.7, "features": [-0.2] * 16},
        ]
        body = run_top_p_batch(self.model, norm_request(items, {"shard_size": 64}))
        self.assertEqual([p["id"] for p in body["positions"]], [7, 3, "str-id"])
        self.assertEqual(body["scores_received_by_position"]["7"], 256)
        self.assertEqual(body["scores_received_by_position"]["str-id"], 256)

    def test_missing_shard_fault_rejects_whole_batch(self):
        norm = norm_request(
            copy.deepcopy(self.items), {"shard_size": 32},
            options={"faults": {"missing_shards": [2, 5]}},
        )
        with self.assertRaises(BatchAggregationError) as ctx:
            run_top_p_batch(self.model, norm)
        self.assertEqual(ctx.exception.code, "MISSING_SHARD")
        env = ctx.exception.envelope("test-batch")
        self.assertFalse(env["ok"])
        self.assertNotIn("positions", env)

    def test_shard_call_failure_rejects_batch(self):
        norm = norm_request(
            copy.deepcopy(self.items), {"shard_size": 32},
            options={"faults": {"call_fails": [0]}},
        )
        with self.assertRaises(BatchAggregationError) as ctx:
            run_top_p_batch(self.model, norm)
        self.assertEqual(ctx.exception.code, "SHARD_CALL_FAILED")

    def test_drop_tokens_causes_incomplete_report(self):
        norm = norm_request(
            copy.deepcopy(self.items), {"shard_size": 32},
            options={"faults": {"drop_tokens": [
                {"shard_id": 1, "position_id": 0, "token_ids": [33, 34]}]}},
        )
        with self.assertRaises(BatchAggregationError) as ctx:
            run_top_p_batch(self.model, norm)
        self.assertEqual(ctx.exception.code, "INCOMPLETE_SHARD_REPORT")
        self.assertEqual(ctx.exception.details["received_scores"], 254)

    def test_two_hop_aggregate_scrambled_order_matches(self):
        items = copy.deepcopy(self.items)
        shards = plan_shards(self.model.vocab_size, shard_size=32)
        reports = [score_positions_on_shard(self.model, items, s) for s in shards]
        # Scramble shard report order (and reverse inside the list).
        scrambled = list(reversed(reports))
        req = {"batch_id": "two-hop", "items": items, "shard_reports": scrambled}
        body = aggregate_reports(self.model, req)
        self.assertEqual(body["shard_calls"], len(shards))
        direct = run_top_p_batch(
            self.model, norm_request(copy.deepcopy(items), {"shard_size": 32})
        )
        for a, b in zip(body["positions"], direct["positions"]):
            self.assertEqual([c["token_id"] for c in a["candidates"]],
                             [c["token_id"] for c in b["candidates"]])
            for ca, cb in zip(a["candidates"], b["candidates"]):
                self.assertLess(abs(ca["normalized_probability"] - cb["normalized_probability"]),
                                1e-12)

    def test_aggregate_missing_position_rejects_batch(self):
        items = copy.deepcopy(self.items)
        shards = plan_shards(self.model.vocab_size, shard_size=64)
        reports = [score_positions_on_shard(self.model, items, s) for s in shards]
        # Remove position id=1 from every report -> it is never reported.
        for r in reports:
            r["reports"] = [pr for pr in r["reports"] if pr["position_id"] != 1]
        with self.assertRaises(BatchAggregationError) as ctx:
            aggregate_reports(self.model, {"items": items, "shard_reports": reports})
        self.assertEqual(ctx.exception.code, "MISSING_POSITION")
        self.assertEqual(ctx.exception.details["position_id"], 1)

    def test_aggregate_duplicate_token_rejects_batch(self):
        items = copy.deepcopy(self.items)
        shards = plan_shards(self.model.vocab_size, shard_size=64)
        reports = [score_positions_on_shard(self.model, items, s) for s in shards]
        # Duplicate token 0 into shard 1's first position report.
        reports[1]["reports"][0]["scores"].append(
            {"token_id": 0, "logit": 1.234})
        with self.assertRaises(BatchAggregationError) as ctx:
            aggregate_reports(self.model, {"items": items, "shard_reports": reports})
        self.assertEqual(ctx.exception.code, "DUPLICATE_SCORE")

    def test_aggregate_unknown_position_rejects_batch(self):
        items = copy.deepcopy(self.items)
        shards = plan_shards(self.model.vocab_size, shard_size=64)
        reports = [score_positions_on_shard(self.model, items, s) for s in shards]
        reports[0]["reports"][0]["position_id"] = 99999
        with self.assertRaises(BatchAggregationError) as ctx:
            aggregate_reports(self.model, {"items": items, "shard_reports": reports})
        self.assertEqual(ctx.exception.code, "UNKNOWN_POSITION")

    def test_long_tail_peak_item_is_single_candidate(self):
        items = make_items(self.model)
        body = run_top_p_batch(self.model, norm_request(items, {"shard_size": 32}))
        peak = body["positions"][2]
        self.assertGreaterEqual(peak["top1_probability"], peak["p"])
        self.assertEqual(peak["candidate_count"], 1)
        self.assertEqual(peak["candidates"][0]["token_id"], 0)
        self.assertAlmostEqual(peak["candidates"][0]["normalized_probability"], 1.0, places=12)
        # Raw collection is still the full table; the downstream nucleus handoff
        # is shorter than the vocabulary.
        self.assertEqual(peak["scores_received"], self.model.vocab_size)
        self.assertLess(peak["downstream_score_count"], self.model.vocab_size)
        # Response alias carrying the same per-position list.
        self.assertEqual(body["results"], body["positions"])

    def test_sharding_parameter_aliases(self):
        items = copy.deepcopy(self.items)
        for opt, expected_calls in (
            ({"shards": 4}, 4),
            ({"num_shards": 8}, 8),
            ({"n_shards": 16}, 16),
            ({"shard_width": 64}, 4),
            ({"shard_size": "32"}, 8),
        ):
            body = run_top_p_batch(self.model, norm_request(items, opt))
            self.assertEqual(body["shard_calls"], expected_calls, opt)

    def test_stringified_position_ids_match_reports(self):
        # JSON clients may send ids as strings while shard reports echo them.
        items = [{"id": "pos-A", "index": 0, "p": 0.9,
                  "features": [0.0] * 15 + [1.0]}]
        shards = plan_shards(self.model.vocab_size, shard_size=64)
        reports = [score_positions_on_shard(self.model, items, s) for s in shards]
        body = aggregate_reports(self.model, {"items": items, "shard_reports": reports})
        self.assertEqual(body["positions"][0]["id"], "pos-A")
        self.assertEqual(body["positions"][0]["candidate_count"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
