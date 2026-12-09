"""End-to-end HTTP tests against a server bound to an ephemeral port."""

import json
import os
import sys
import threading
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.server import AppContext, build_server  # noqa: E402


def request(base, method, path, body=None):
    url = base + path
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


class ServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ctx = AppContext()
        cls.httpd = build_server("127.0.0.1", 0, ctx=cls.ctx)
        cls.port = cls.httpd.server_address[1]
        cls.base = f"http://127.0.0.1:{cls.port}"
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.thread.join(timeout=5)

    def _batch(self):
        return {
            "batch_id": "http-test",
            "items": [
                {"id": 0, "p": 0.9,
                 "features": [0.0] * 15 + [1.0]},  # peak gate open
                {"id": 1, "p": 0.6,
                 "features": [0.2, -0.3, 0.1, 0.0, 0.4, -0.2, 0.0, 0.1,
                              -0.5, 0.3, 0.0, -0.1, 0.2, 0.0, -0.2, 0.0]},
            ],
        }

    def test_health_and_model(self):
        status, body = request(self.base, "GET", "/health")
        self.assertEqual(status, 200)
        self.assertTrue(body["ok"])
        self.assertEqual(body["model"]["vocab_size"], 256)
        status, body = request(self.base, "GET", "/api/v1/model")
        self.assertEqual(status, 200)
        self.assertEqual(len(body["model"]["weights_checksum"]), 64)

    def test_top_p_happy_path_and_aliases(self):
        for path in ("/v1/top-p", "/api/v1/top_p", "/v1/topp"):
            status, body = request(self.base, "POST", path, self._batch())
            self.assertEqual(status, 200, body)
            self.assertTrue(body["ok"])
            self.assertEqual(body["shard_calls"], 8)  # default shard_size 32, V=256
            self.assertEqual(len(body["positions"]), 2)
            peak = body["positions"][0]
            self.assertEqual(peak["id"], 0)
            self.assertEqual(peak["scores_received"], 256)
            self.assertEqual(peak["candidate_count"], 1)
            self.assertEqual(peak["candidates"][0]["token_id"], 0)
            self.assertAlmostEqual(peak["candidates"][0]["normalized_probability"], 1.0)
            for p in body["positions"]:
                norms = [c["normalized_probability"] for c in p["candidates"]]
                self.assertAlmostEqual(sum(norms), 1.0, places=12)
                # candidate ordering invariant: probs descending
                probs = [c["probability"] for c in p["candidates"]]
                self.assertEqual(probs, sorted(probs, reverse=True))

    def test_received_counts_aligned(self):
        status, body = request(self.base, "POST", "/v1/top-p", self._batch())
        self.assertEqual(status, 200)
        self.assertEqual(body["position_score_counts"], [256, 256])
        self.assertEqual(body["scores_received_by_position"], {"0": 256, "1": 256})

    def test_invalid_json_and_bad_p(self):
        req = urllib.request.Request(
            self.base + "/v1/top-p", data=b"{not json",
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            urllib.request.urlopen(req, timeout=10)
            self.fail("expected 400")
        except urllib.error.HTTPError as exc:
            self.assertEqual(exc.code, 400)
            body = json.loads(exc.read().decode())
            self.assertFalse(body["ok"])
            self.assertEqual(body["error"]["code"], "INVALID_JSON")

        bad = self._batch()
        bad["items"][0]["p"] = 1.5
        status, body = request(self.base, "POST", "/v1/top-p", bad)
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"], "INVALID_REQUEST")

    def test_feature_dim_mismatch(self):
        bad = self._batch()
        bad["items"][0]["features"] = [0.0, 0.1]
        status, body = request(self.base, "POST", "/v1/top-p", bad)
        self.assertEqual(status, 400)
        self.assertIn("feature", body["error"]["message"])

    def test_shard_endpoint_and_full_reference(self):
        shard_req = {
            "shard_id": 0, "shard_count": 4,
            "positions": [{"id": "x", "p": 0.9, "features": [0.0] * 16}],
        }
        status, body = request(self.base, "POST", "/v1/shards/score", shard_req)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["shard"]["token_start"], 0)
        self.assertEqual(body["shard"]["token_end"], 64)
        self.assertEqual(len(body["reports"][0]["scores"]), 64)

        full_req = {"items": [{"id": "x", "p": 0.9, "features": [0.0] * 16}]}
        status, full = request(self.base, "POST", "/v1/score/full", full_req)
        self.assertEqual(status, 200)
        self.assertEqual(len(full["positions"][0]["probabilities"]), 256)

    def test_aggregate_missing_shard_is_batch_error(self):
        # Build real reports for 4 shards then drop shard 2 entirely.
        shard_req = {
            "shard_count": 4,
            "positions": self._batch()["items"],
        }
        reports = []
        for sid in range(4):
            sr = dict(shard_req, shard_id=sid)
            status, body = request(self.base, "POST", "/v1/shards/score", sr)
            self.assertEqual(status, 200, body)
            reports.append({"shard": body["shard"], "reports": body["reports"]})
        del reports[2]  # missing shard -> coverage gap
        agg = {"batch_id": "fault", "items": self._batch()["items"], "shard_reports": reports}
        status, body = request(self.base, "POST", "/v1/aggregate", agg)
        self.assertEqual(status, 422)
        self.assertFalse(body["ok"])
        self.assertIn(body["error"]["code"], {"MISSING_SHARD", "INCOMPLETE_SHARD_REPORT"})
        self.assertNotIn("positions", body)

    def test_aggregate_out_of_order_ok(self):
        items = self._batch()["items"]
        reports = []
        for sid in range(8):
            sr = {"shard_id": sid, "shard_size": 32, "positions": items}
            status, body = request(self.base, "POST", "/v1/shards/score", sr)
            self.assertEqual(status, 200, body)
            reports.append({"shard": body["shard"], "reports": body["reports"]})
        agg = {"items": items, "shard_reports": list(reversed(reports))}
        status, body = request(self.base, "POST", "/v1/aggregate", agg)
        self.assertEqual(status, 200, body)
        self.assertEqual(body["shard_calls"], 8)
        self.assertEqual([p["id"] for p in body["positions"]], [0, 1])

    def test_sample_fixture_endpoint(self):
        status, body = request(self.base, "GET", "/v1/samples/long-tail")
        self.assertEqual(status, 200)
        self.assertEqual(body["sample"]["sample_meta"]["special_position_id"], 2)

    def test_unknown_route_404(self):
        status, body = request(self.base, "GET", "/no/such/route")
        self.assertEqual(status, 404)
        self.assertFalse(body["ok"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
