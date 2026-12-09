#!/usr/bin/env python3
"""Run the attached long-tail sample against the API and write a result record.

This is the executable counterpart of ``examples/long_tail/long_tail_request.json``.
It proves every clause of the long-tail requirement end-to-end over HTTP:

* the special position (id=2) has a first-ranked token whose *full-vocabulary*
  probability already clears its p=0.90;
* the shortest top-p prefix is therefore exactly one token, so the per-word
  score list handed from top-p to the candidate-normalization / sampling stage
  contains 1 entry -- fewer than the full vocabulary (256);
* the aggregator nevertheless collects all 256 raw shard scores for that
  position (8 shard calls of width 32), and the result is identical when the
  same model is re-cut (widths 17/32/64/128/256, counts 7) or when shard
  reports come back out of order;
* normalized probabilities stay within 1e-8 of the full-table reference.

Output: ``examples/long_tail/long_tail_result.json`` (path configurable).

Usage:
    python3 scripts/run_long_tail.py [--base-url http://127.0.0.1:8000]
"""

from __future__ import annotations

import argparse
import json
import os
import random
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
DEFAULT_REQUEST = ROOT / "examples" / "long_tail" / "long_tail_request.json"
DEFAULT_OUT = ROOT / "examples" / "long_tail" / "long_tail_result.json"


def http_call(base: str, method: str, path: str, body: Any = None, timeout: float = 60.0):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(base.rstrip("/") + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read().decode("utf-8"))


def wait_healthy(base: str) -> dict[str, Any]:
    for _ in range(60):
        try:
            status, body = http_call(base, "GET", "/health", timeout=3)
            if status == 200 and body.get("ok"):
                return body
        except Exception:
            pass
        time.sleep(0.5)
    raise SystemExit(f"service at {base} is not healthy")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--request", type=Path, default=DEFAULT_REQUEST)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    base = args.base_url.rstrip("/")

    fixture = json.loads(args.request.read_text(encoding="utf-8"))
    meta = fixture["sample_meta"]
    items = fixture["items"]
    special_id = meta["special_position_id"]
    V = meta["vocab_size"]
    failures: list[str] = []

    def expect(cond: bool, label: str, detail: Any = "") -> None:
        print(f"  [{'OK' if cond else 'FAIL'}] {label}" + (f" -- {detail}" if detail else ""))
        if not cond:
            failures.append(label)

    print(f"== long-tail sample against {base} ==")
    health = wait_healthy(base)
    expect(health["model"]["vocab_size"] == V, f"service vocab={V}")

    # Full-table reference straight from the service's own full-score endpoint.
    status, full = http_call(base, "POST", "/v1/score/full", {"items": items})
    expect(status == 200, "full-table reference scoring", f"status={status}")
    refs: dict[Any, Any] = {}
    for pos in full["positions"]:
        item_p = next(it["p"] for it in items if it["id"] == pos["id"])
        refs[pos["id"]] = top_p_select(pos["probabilities"], item_p)

    # 1) One-stop default run (default shard width 32 -> 8 calls).
    status, default_body = http_call(base, "POST", "/v1/top-p", fixture)
    expect(status == 200 and default_body.get("ok"), "default /v1/top-p run",
           f"status={status} code={default_body.get('error', {}).get('code') if isinstance(default_body, dict) else ''}")

    # 2) Re-cut matrix with varied collection order.
    matrix_records = []
    max_err = 0.0
    for cut in meta["required_cuts"]:
        for order in (["sorted", "reverse"] if cut.get("shard_size") in (32, 17) else ["sorted"]):
            req = json.loads(json.dumps(fixture))
            req["sharding"] = cut
            req["execution"] = {"order": order}
            status, body = http_call(base, "POST", "/v1/top-p", req)
            ok = status == 200 and body.get("ok")
            expect(ok, f"re-cut {cut} order={order} succeeds", f"status={status}")
            if not ok:
                continue
            rec = {"cut": cut, "order": order, "shard_calls": body["shard_calls"],
                   "completion_order": body.get("execution", {}).get("completion_order"),
                   "positions": {}}
            for pos in body["positions"]:
                ref = refs[pos["id"]]
                ids = [c["token_id"] for c in pos["candidates"]]
                err = max((abs(c["normalized_probability"] - r)
                           for c, r in zip(pos["candidates"], ref.normalized)), default=0.0)
                max_err = max(max_err, err)
                expect(ids == ref.selected,
                       f"cut={cut} order={order} pos={pos['id']} candidates == full table",
                       f"n={len(ids)}")
                expect(err <= TOL,
                       f"cut={cut} order={order} pos={pos['id']} prob err {err:.2e} <= 1e-8")
                rec["positions"][str(pos["id"])] = {
                    "scores_received": pos["scores_received"],
                    "candidate_count": pos["candidate_count"],
                    "token_ids": ids,
                    "normalized_probabilities": [c["normalized_probability"] for c in pos["candidates"]],
                    "top1_probability": pos["top1_probability"],
                }
            matrix_records.append(rec)
    expect(max_err <= TOL, f"global max normalized-prob abs error {max_err:.3e} <= 1e-8")

    # 3) Explicit two-hop flow: call the shard endpoint for all 8 width-32
    #    shards, then hand the reports to the aggregator in shuffled order.
    shard_reports = []
    per_shard_counts = []
    for sid in range(V // 32):
        status, sb = http_call(base, "POST", "/v1/shards/score",
                               {"shard_id": sid, "shard_size": 32, "positions": items})
        expect(status == 200, f"shard call {sid} (tokens {sid*32}-{sid*32+32})",
               f"status={status}")
        shard_reports.append({"shard": sb["shard"], "reports": sb["reports"]})
        special_pr = next(pr for pr in sb["reports"] if pr["position_id"] == special_id)
        per_shard_counts.append({"shard_id": sid, "token_range": [sb["shard"]["token_start"],
                                                                   sb["shard"]["token_end"]],
                                  "special_position_score_entries": len(special_pr["scores"])})
    rng = random.Random(20261209)
    shuffled = list(shard_reports)
    rng.shuffle(shuffled)
    status, agg = http_call(base, "POST", "/v1/aggregate",
                            {"batch_id": fixture["batch_id"] + "-two-hop",
                             "items": items, "shard_reports": shuffled})
    expect(status == 200 and agg.get("ok"), "aggregator accepts shuffled shard reports",
           f"status={status}")

    # 4) The headline long-tail assertions on the special position.
    special_default = next(p for p in default_body["positions"] if p["id"] == special_id)
    special_agg = next(p for p in agg["positions"] if p["id"] == special_id)
    top1 = special_default["top1_probability"]
    p_special = special_default["p"]
    prefix_len = special_default["candidate_count"]
    only_token = special_default["candidates"][0]["token_id"]

    expect(top1 >= p_special,
           f"special position {special_id}: first token full-table p={top1:.9f} >= {p_special}",
           f"top_token={only_token}")
    expect(prefix_len == 1 and only_token == meta["special_top_token_id"],
           "shortest reaching prefix is exactly the single first-ranked token",
           f"prefix={[c['token_id'] for c in special_default['candidates']]}")
    expect(special_default["scores_received"] == V,
           "aggregator collected the complete full-table score set (all shards)",
           f"received={special_default['scores_received']}")
    expect(prefix_len < V,
           f"per-word scores in the top-p -> normalization/sampling handoff = "
           f"{prefix_len} < full vocab {V}")
    expect(special_agg["candidate_count"] == 1,
           "two-hop scrambled aggregation reproduces the single-token nucleus")
    expect(agg["shard_calls"] == len(shard_reports) == 8,
           f"response records {agg['shard_calls']} shard calls")
    expect(agg["scores_received_by_position"][str(special_id)] == V,
           "per-position received score count for the special position is 256")

    # 5) Persist a human/grader-readable result record.
    result = {
        "sample_request": str(args.request.relative_to(ROOT)) if args.request.is_relative_to(ROOT)
        else str(args.request),
        "base_url": base,
        "ran_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "model": default_body.get("model", health["model"]),
        "vocab_size": V,
        "api_contract": {
            "default_shard_calls": default_body["shard_calls"],
            "per_position_scores_received": {
                str(p["id"]): p["scores_received"] for p in default_body["positions"]},
            "aggregate_shard_calls_two_hop": agg["shard_calls"],
            "per_shard_special_position_entries": per_shard_counts,
            "max_normalized_prob_abs_error_vs_full": max_err,
            "prob_abs_tol": TOL,
        },
        "long_tail_requirement_check": {
            "special_position_id": special_id,
            "p": p_special,
            "first_ranked_token_id": only_token,
            "first_ranked_token_full_table_probability": top1,
            "first_token_probability_reaches_p": bool(top1 >= p_special),
            "shortest_prefix_length": prefix_len,
            "full_vocab_size": V,
            "raw_per_word_scores_collected_by_aggregator": special_default["scores_received"],
            "per_word_scores_passed_to_candidate_normalization_sampling": prefix_len,
            "handoff_score_count_less_than_full_table": bool(prefix_len < V),
            "handoff_candidates": [
                {"token_id": c["token_id"],
                 "full_vocab_probability": c["probability"],
                 "normalized_sampling_probability": c["normalized_probability"]}
                for c in special_default["candidates"]
            ],
            "interpretation": (
                "All vocabulary scores are collected from all shards before top-p "
                "(256 entries at the special position; a missing shard/position "
                "rejects the batch). At this long-tail position the first token "
                "alone reaches p, so the shortest nucleus is one token and the "
                "per-word score list handed to candidate-internal normalization "
                "and sampling has 1 entry, strictly fewer than the full table."
            ),
        },
        "tie_position_check": {
            "position_id": meta["tie_position_id"],
            "tie_token_ids": meta["tie_token_ids"],
            "returned_prefix": [c["token_id"] for c in
                                next(p for p in default_body["positions"]
                                     if p["id"] == meta["tie_position_id"])["candidates"]],
        },
        "cut_matrix": matrix_records,
        "failures": failures,
        "passed": not failures,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nwrote result record -> {args.out}")
    print(f"== long-tail sample {'PASSED' if not failures else 'FAILED'} "
          f"({len(failures)} failures); max prob err={max_err:.2e} ==")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
