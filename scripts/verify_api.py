#!/usr/bin/env python3
"""Black-box HTTP verification for the sharded top-p API.

Works against any running instance (local ``python -m app.server`` or the
Docker Compose service). Usage:

    python3 scripts/verify_api.py [--base-url http://127.0.0.1:8000]

It checks, over real HTTP:

  * health / model metadata;
  * the main ``/v1/top-p`` contract (shard_calls, per-position scores_received,
    candidates + normalized probabilities);
  * invariance across vocabulary re-sharding and out-of-order / concurrent
    shard collection, compared against the ``/v1/score/full`` reference with
    the promised 1e-8 absolute probability tolerance;
  * the two-hop shard -> aggregate flow with scrambled report order;
  * whole-batch errors for missing shards, missing positions and bad input.

Exits non-zero if any check fails.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.topp import softmax, top_p_select  # noqa: E402

TOL = 1e-8
_failures: list[str] = []
_passes = 0


def check(cond: bool, label: str, detail: str = "") -> None:
    global _passes
    if cond:
        _passes += 1
        print(f"  PASS  {label}")
    else:
        _failures.append(f"{label} {detail}".strip())
        print(f"  FAIL  {label} {detail}")


def http_call(base: str, method: str, path: str, body: Any = None,
              timeout: float = 30.0) -> tuple[int, Any]:
    data = None
    headers = {"Accept": "application/json"}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base.rstrip("/") + path, data=data,
                                headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw}


def wait_healthy(base: str, attempts: int = 60) -> dict[str, Any]:
    for i in range(attempts):
        try:
            status, body = http_call(base, "GET", "/health", timeout=3)
            if status == 200 and body.get("ok"):
                return body
        except Exception:
            pass
        time.sleep(0.5)
    raise SystemExit(f"service at {base} did not become healthy")


def reference_top_p(model_meta_v: int, full_body: dict[str, Any], p_by_id: dict[Any, float]):
    refs = {}
    for pos in full_body["positions"]:
        probs = pos["probabilities"]
        r = top_p_select(probs, p_by_id[pos["id"]])
        refs[pos["id"]] = r
    return refs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=os.environ.get("BASE_URL",
                                                            "http://127.0.0.1:8000"))
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    print(f"== verifying API at {base} ==")

    health = wait_healthy(base)
    V = health["model"]["vocab_size"]
    check(health["ok"] is True, "GET /health ok", str(health)[:200])
    check(V == 256, f"bundled model vocab_size={V}")

    status, model_body = http_call(base, "GET", "/v1/model")
    check(status == 200 and len(model_body["model"]["weights_checksum"]) == 64,
          "GET /v1/model returns checksum")

    # ---------------------------------------------------------------- batch
    batch = {
        "batch_id": "verify-batch",
        "items": [
            {"id": 0, "label": "peak", "p": 0.90,
             "features": [0.0] * 15 + [1.0]},
            {"id": 1, "label": "broad", "p": 0.80,
             "features": [0.2, -0.3, 0.1, 0.0, 0.4, -0.2, 0.0, 0.1,
                          -0.5, 0.3, 0.0, -0.1, 0.2, 0.0, -0.2, 0.0]},
            {"id": 2, "label": "tie-zero", "p": 0.061132383381167554,
             "features": [0.0] * 16},
        ],
    }
    p_by_id = {it["id"]: it["p"] for it in batch["items"]}

    status, full = http_call(base, "POST", "/v1/score/full", batch)
    check(status == 200, "POST /v1/score/full 200", f"status={status} body={full}")
    refs = reference_top_p(V, full, p_by_id)

    # ------------------------------------------------------- contract fields
    status, main_body = http_call(base, "POST", "/v1/top-p", batch)
    check(status == 200 and main_body.get("ok") is True, "POST /v1/top-p 200",
          f"status={status} body={str(main_body)[:300]}")
    if status != 200:
        print_summary()
        return 1
    check(main_body["shard_calls"] == 8, "default sharding makes 8 shard calls",
          f"got {main_body['shard_calls']}")
    check(main_body["shard_call_count"] == main_body["shard_calls"],
          "shard_call_count alias present")
    check(len(main_body["positions"]) == 3, "one result per input position")
    check([p["id"] for p in main_body["positions"]] == [0, 1, 2],
          "positions returned in request order with ids")
    for pos in main_body["positions"]:
        check(pos["scores_received"] == V,
              f"position {pos['id']} scores_received == vocab {V}",
              f"got {pos['scores_received']}")
        check(pos["score_count"] == V and pos["received_score_count"] == V,
              f"position {pos['id']} count aliases present")
        norms = [c["normalized_probability"] for c in pos["candidates"]]
        check(abs(sum(norms) - 1.0) < 1e-12,
              f"position {pos['id']} candidate normalized probs sum to 1",
              f"sum={sum(norms)!r}")
        cand_probs = [c["probability"] for c in pos["candidates"]]
        check(cand_probs == sorted(cand_probs, reverse=True),
              f"position {pos['id']} candidates sorted by full probability desc")
        check(all("token_id" in c and "normalized_probability" in c for c in pos["candidates"]),
              f"position {pos['id']} candidates carry token_id + normalized_probability")

    # The required long-tail edge inside this ad-hoc batch.
    peak_pos = main_body["positions"][0]
    check(peak_pos["top1_probability"] >= 0.90 - 1e-12,
          "peak position top1 full-table probability reaches p=0.90",
          f"top1={peak_pos['top1_probability']:.9f}")
    check(peak_pos["candidate_count"] == 1 and peak_pos["candidates"][0]["token_id"] == 0,
          "peak position shortest prefix is the single top token (id 0)",
          str([c["token_id"] for c in peak_pos["candidates"]]))
    check(peak_pos["downstream_score_count"] == 1 < V,
          "peak position downstream score handoff (nucleus) < full vocabulary")

    tie_pos = main_body["positions"][2]
    check([c["token_id"] for c in tie_pos["candidates"]] == [20, 21],
          "engineered exact tie at cutoff ordered by token id asc -> [20,21]",
          str([c["token_id"] for c in tie_pos["candidates"]]))

    # --------------------------------------------- re-cut / reorder invariance
    cuts = [
        {"shard_size": 32}, {"shard_size": 64}, {"shard_size": 128},
        {"shard_size": 17}, {"shard_count": 3}, {"shard_count": 7},
        {"shard_count": 256}, {"mode": "full"},
    ]
    exec_modes = [
        {"order": "sorted"},
        {"order": "reverse"},
        {"order": "shuffle", "seed": 7},
        {"order": "completion", "concurrent": True},
    ]
    max_abs_err = 0.0
    compared = 0
    for cut in cuts:
        for ex in exec_modes:
            req = dict(batch)
            req["sharding"] = cut
            req["execution"] = ex
            status, body = http_call(base, "POST", "/v1/top-p", req)
            if status != 200:
                check(False, f"cut={cut} exec={ex} returns 200", f"status={status} {body}")
                continue
            check(body["shard_calls"] == body["sharding"]["shard_count"],
                  f"cut={cut} shard_calls==plan count ({body['shard_calls']})")
            for pos in body["positions"]:
                ref = refs[pos["id"]]
                got_ids = [c["token_id"] for c in pos["candidates"]]
                check(got_ids == ref.selected,
                      f"cut={cut} exec={ex} pos={pos['id']} candidate ids match full table",
                      f"got={got_ids[:8]}... ref={ref.selected[:8]}...")
                got_norm = [c["normalized_probability"] for c in pos["candidates"]]
                for g, r in zip(got_norm, ref.normalized):
                    max_abs_err = max(max_abs_err, abs(g - r))
                    compared += 1
    check(max_abs_err <= TOL,
          f"all sharded/reordered normalized probs within {TOL:g} of full table "
          f"(max abs err={max_abs_err:.3e}, n={compared})")

    # ------------------------------------------- two-hop scrambled shard flow
    reports = []
    plan_req = {"shard_size": 32, "positions": batch["items"]}
    status, plan0 = http_call(base, "POST", "/v1/shards/score",
                              {"shard_id": 0, "shard_size": 32,
                               "positions": batch["items"]})
    # Discover number of shards from the default plan via a size-256? Instead
    # derive: V/32 = 8; query each shard id 0..7.
    for sid in range(V // 32):
        status, sb = http_call(base, "POST", "/v1/shards/score",
                               {"shard_id": sid, "shard_size": 32,
                                "positions": batch["items"]})
        check(status == 200, f"shard {sid} scored", str(sb)[:160])
        reports.append({"shard": sb["shard"], "reports": sb["reports"]})
    scrambled = list(reversed(reports))  # 乱序回传
    status, agg = http_call(base, "POST", "/v1/aggregate",
                            {"batch_id": "two-hop", "items": batch["items"],
                             "shard_reports": scrambled})
    check(status == 200, "POST /v1/aggregate with reversed reports 200", str(agg)[:200])
    if status == 200:
        check(agg["shard_calls"] == len(reports) == V // 32,
              "aggregate reports shard_calls == number of shard reports")
        for pos in agg["positions"]:
            ref = refs[pos["id"]]
            check([c["token_id"] for c in pos["candidates"]] == ref.selected,
                  f"scrambled aggregate pos={pos['id']} matches full table")
            err = max(abs(c["normalized_probability"] - r)
                      for c, r in zip(pos["candidates"], ref.normalized))
            check(err <= TOL, f"scrambled aggregate pos={pos['id']} prob err {err:.2e} <= 1e-8")

    # ------------------------------------------------------------- error paths
    # Missing shard (drop one report).
    bad_reports = [r for i, r in enumerate(reports) if i != 3]
    status, err_body = http_call(base, "POST", "/v1/aggregate",
                                 {"items": batch["items"], "shard_reports": bad_reports})
    check(status >= 400 and err_body.get("ok") is False,
          "missing shard report -> whole-batch HTTP error", f"status={status} code={err_body.get('error',{}).get('code')}")
    check("positions" not in err_body, "error response contains no partial positions")

    # Missing position: strip position id 1 from every report.
    stripped = copy_reports_without_position(reports, 1)
    status, err_body = http_call(base, "POST", "/v1/aggregate",
                                 {"items": batch["items"], "shard_reports": stripped})
    check(status >= 400 and err_body.get("ok") is False,
          "under-reported position -> whole-batch HTTP error",
          f"status={status} code={err_body.get('error',{}).get('code')}")
    check(err_body.get("error", {}).get("code") in
          ("MISSING_POSITION", "INCOMPLETE_SHARD_REPORT", "MISSING_SHARD"),
          "error code identifies completeness failure", str(err_body.get("error")))

    # Invalid p.
    bad_batch = json.loads(json.dumps(batch))
    bad_batch["items"][0]["p"] = 2.0
    status, err_body = http_call(base, "POST", "/v1/top-p", bad_batch)
    check(status == 400 and err_body.get("ok") is False,
          "p>1 -> 400 batch error", f"status={status}")

    # Malformed JSON.
    req = urllib.request.Request(base + "/v1/top-p", data=b"{bad",
                                 headers={"Content-Type": "application/json"}, method="POST")
    try:
        urllib.request.urlopen(req, timeout=10)
        check(False, "malformed JSON -> 400")
    except urllib.error.HTTPError as exc:
        check(exc.code == 400, "malformed JSON -> 400")

    print_summary()
    return 0 if not _failures else 1


def copy_reports_without_position(reports, pid):
    out = []
    for r in reports:
        nr = json.loads(json.dumps(r))
        nr["reports"] = [pr for pr in nr["reports"] if pr["position_id"] != pid]
        out.append(nr)
    return out


def print_summary() -> None:
    print(f"\n== {_passes} checks passed, {len(_failures)} failed ==")
    for f in _failures:
        print(f"  - {f}")


if __name__ == "__main__":
    raise SystemExit(main())
