"""Batch pipeline: shard scoring -> collection/validation -> full-table top-p.

Two entry points share one aggregation core:

* :func:`run_top_p_batch` implements the one-stop API: it plans vocabulary
  shards, invokes the bundled model once per shard (counted as *shard calls*),
  supports deterministic out-of-order / concurrent dispatch and verification
  fault injection, then aggregates.
* :func:`aggregate_reports` implements the standalone 汇总端 (aggregator): it
  accepts shard score reports produced by any shard scorer (the bundled
  ``/v1/shards/score`` endpoint in the long-tail sample) and enforces the same
  completeness invariants.

In both paths a missing shard, a position omitted by a shard, or any missing /
duplicate token score raises :class:`BatchAggregationError`, and the whole
batch is rejected with an error envelope -- no partial candidates are returned.
"""

from __future__ import annotations

import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Sequence

from .model import TinySummaryModel
from .sharding import BatchAggregationError, Shard, describe_plan, plan_shards, resolve_shard_options
from .topp import softmax, top_p_select

MAX_BATCH_ITEMS = 256


# --------------------------------------------------------------------------- #
# Shard scoring (the "分片打分" side)
# --------------------------------------------------------------------------- #

def score_positions_on_shard(
    model: TinySummaryModel,
    items: Sequence[dict[str, Any]],
    shard: Shard,
) -> dict[str, Any]:
    """Run the bundled model for every batch position on one vocab shard."""
    position_reports = []
    for item in items:
        entries = model.score_shard(item["features"], shard.token_start, shard.token_end)
        position_reports.append(
            {"position_id": item["id"], "score_count": len(entries), "scores": entries}
        )
    return {
        "shard": shard.to_dict(),
        "reports": position_reports,
        "model_checksum": model.weights_checksum,
    }


def shard_score_response(model: TinySummaryModel, req: dict[str, Any]) -> dict[str, Any]:
    shard = Shard(req["shard_id"], req["token_start"], req["token_end"])
    reports = score_positions_on_shard(model, req["positions"], shard)
    return {"ok": True, **reports}


def full_score_response(model: TinySummaryModel, req: dict[str, Any]) -> dict[str, Any]:
    """Independent full-vocabulary scoring (the 整表计算 reference)."""
    positions = []
    for item in req["positions"]:
        logits = model.score_full_logits(item["features"])
        probs = softmax(logits)
        positions.append(
            {
                "position_id": item["id"],
                "id": item["id"],
                "logits": [float(v) for v in logits],
                "probabilities": [float(v) for v in probs],
                "score_count": model.vocab_size,
            }
        )
    return {
        "ok": True,
        "model": model.metadata(),
        "vocab_size": model.vocab_size,
        "positions": positions,
    }


# --------------------------------------------------------------------------- #
# Report parsing / completeness validation / merge (the "汇总端" core)
# --------------------------------------------------------------------------- #

_SCORE_ID_KEYS = ("token_id", "token", "token_index", "id")
_SCORE_VALUE_KEYS = ("logit", "raw_logit", "score", "raw_score", "value")
_POS_ID_KEYS = ("position_id", "id", "position", "index")


def _score_entry(raw: Any, context: str) -> tuple[int, float]:
    if not isinstance(raw, dict):
        raise BatchAggregationError(
            "MALFORMED_SHARD_REPORT", f"{context}: score entry must be an object",
            {"entry": raw}, status=422,
        )
    tid = None
    for k in _SCORE_ID_KEYS:
        if k in raw and raw[k] is not None:
            tid = raw[k]
            break
    val = None
    for k in _SCORE_VALUE_KEYS:
        if k in raw and raw[k] is not None:
            val = raw[k]
            break
    if tid is None or val is None:
        raise BatchAggregationError(
            "MALFORMED_SHARD_REPORT",
            f"{context}: each score entry needs a token id and a logit/score",
            {"entry": raw}, status=422,
        )
    if isinstance(tid, bool) or not isinstance(tid, int):
        try:
            tid = int(tid)
        except (TypeError, ValueError):
            raise BatchAggregationError(
                "MALFORMED_SHARD_REPORT", f"{context}: token id must be an integer", status=422
            ) from None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise BatchAggregationError(
            "MALFORMED_SHARD_REPORT", f"{context}: score must be a number", status=422
        )
    fval = float(val)
    if not (fval == fval and abs(fval) != float("inf")):  # NaN / inf check
        raise BatchAggregationError(
            "MALFORMED_SHARD_REPORT", f"{context}: score must be finite", status=422
        )
    return tid, fval


def _iter_position_reports(report: Any, report_index: int):
    if not isinstance(report, dict):
        raise BatchAggregationError(
            "MALFORMED_SHARD_REPORT", f"shard_reports[{report_index}] must be an object", status=422
        )
    wrapper = report.get("reports")
    if wrapper is None:
        wrapper = report.get("positions")
    if isinstance(wrapper, list):
        for pr in wrapper:
            yield pr
        return
    if "scores" in report:
        yield report
        return
    raise BatchAggregationError(
        "MALFORMED_SHARD_REPORT",
        f"shard_reports[{report_index}] has no 'reports'/'positions'/'scores' payload",
        status=422,
    )


def merge_and_aggregate(
    model: TinySummaryModel,
    items: Sequence[dict[str, Any]],
    reports: Sequence[dict[str, Any]],
    *,
    shard_inventory: list[dict[str, Any]] | None = None,
    shard_calls: int | None = None,
    completion_order: Sequence[Any] | None = None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    """Validate collected shard reports and produce the top-p response body."""
    V = model.vocab_size
    item_by_id: dict[Any, dict[str, Any]] = {it["id"]: it for it in items}
    # Fallback matching when JSON stringifies numeric ids differently.
    str_index = {str(it["id"]): it for it in items}

    # position id -> (canonical item id, token id -> logit)
    merged: dict[Any, dict[int, float]] = {}
    received_counts: dict[Any, int] = {it["id"]: 0 for it in items}
    seen_report_shards: list[Any] = []

    for r_idx, report in enumerate(reports):
        desc = report.get("shard") if isinstance(report, dict) else None
        if isinstance(desc, dict):
            seen_report_shards.append(desc.get("shard_id", r_idx))
        else:
            seen_report_shards.append(r_idx)

        for p_idx, pr in enumerate(_iter_position_reports(report, r_idx)):
            if not isinstance(pr, dict):
                raise BatchAggregationError(
                    "MALFORMED_SHARD_REPORT",
                    f"shard report {r_idx} position {p_idx} must be an object", status=422,
                )
            pid = None
            for k in _POS_ID_KEYS:
                if k in pr and pr[k] is not None:
                    pid = pr[k]
                    break
            if pid is None:
                raise BatchAggregationError(
                    "MISSING_POSITION",
                    f"shard report {r_idx} position {p_idx} is missing its position id",
                    status=422,
                )
            item = item_by_id.get(pid)
            if item is None:
                item = str_index.get(str(pid))
            if item is None:
                raise BatchAggregationError(
                    "UNKNOWN_POSITION",
                    f"shard report references unknown position id {pid!r}",
                    {"known_ids": [it["id"] for it in items]}, status=422,
                )
            canonical_id = item["id"]
            scores = pr.get("scores")
            if scores is None:
                scores = pr.get("tokens") or pr.get("word_scores") or pr.get("entries")
            if not isinstance(scores, list):
                raise BatchAggregationError(
                    "MALFORMED_SHARD_REPORT",
                    f"position {canonical_id!r}: shard report has no 'scores' list",
                    status=422,
                )

            bucket = merged.setdefault(canonical_id, {})
            for e_idx, entry in enumerate(scores):
                tid, logit = _score_entry(
                    entry, f"shard {r_idx} position {canonical_id!r} score[{e_idx}]"
                )
                if not (0 <= tid < V):
                    raise BatchAggregationError(
                        "TOKEN_OUT_OF_RANGE",
                        f"position {canonical_id!r}: token_id {tid} outside vocabulary [0,{V})",
                        {"token_id": tid, "vocab_size": V}, status=422,
                    )
                if tid in bucket:
                    raise BatchAggregationError(
                        "DUPLICATE_SCORE",
                        f"position {canonical_id!r}: token {tid} was reported by more than one "
                        "shard / twice in one shard",
                        {"position_id": canonical_id, "token_id": tid}, status=422,
                    )
                bucket[tid] = logit
                received_counts[canonical_id] += 1

    # Whole-batch completeness checks (missing shards show up as missing tokens
    # or absent positions; produce the most specific code we can).
    position_results: list[dict[str, Any]] = []
    score_counts_by_position: dict[str, int] = {}
    single_token_ids: list[Any] = []

    for item in items:
        pid = item["id"]
        bucket = merged.get(pid)
        if bucket is None:
            raise BatchAggregationError(
                "MISSING_POSITION",
                f"position {pid!r} was not reported by any shard (漏报位置); "
                "the whole batch is rejected",
                {"position_id": pid, "expected_scores": V, "received_scores": 0},
                status=422,
            )
        received = len(bucket)
        if received != V:
            missing = [t for t in range(V) if t not in bucket]
            code = "MISSING_SHARD" if received == 0 else "INCOMPLETE_SHARD_REPORT"
            raise BatchAggregationError(
                code,
                f"position {pid!r}: received {received}/{V} word scores; "
                f"{len(missing)} token(s) missing (first missing token id {missing[0]}). "
                "A shard is missing or under-reported; the whole batch is rejected.",
                {
                    "position_id": pid,
                    "expected_scores": V,
                    "received_scores": received,
                    "missing_count": len(missing),
                    "first_missing_token_id": missing[0],
                    "missing_token_ids_sample": missing[:16],
                },
                status=422,
            )

        # Rebuild the full logit vector in token-id order (order-independent).
        logits = [bucket[t] for t in range(V)]
        probs = softmax(logits)
        result = top_p_select(probs, item["p"])

        candidates = []
        for rank, token_id in enumerate(result.selected, start=1):
            candidates.append(
                {
                    "rank": rank,
                    "token_id": int(token_id),
                    "logit": float(logits[token_id]),
                    "probability": float(probs[token_id]),
                    "normalized_probability": float(result.normalized[rank - 1]),
                    "sampling_probability": float(result.normalized[rank - 1]),
                }
            )

        pos_result = {
            "id": pid,
            "index": item["index"],
            "label": item.get("label"),
            "p": float(item["p"]),
            "vocab_size": V,
            # 逐位置收到的分数条数 (the explicitly required counter)
            "scores_received": received,
            "score_count": received,
            "received_score_count": received,
            "score_entries_received": received,
            "candidate_count": len(result.selected),
            "nucleus_size": len(result.selected),
            "candidates": candidates,
            "cumulative_probability": result.cumulative,
            "candidate_mass": result.candidate_mass,
            "normalization_sum": float(sum(result.normalized)),
            "top1_token_id": result.top_token_id,
            "top1_probability": result.top_probability,
            "first_token_reaches_p": result.first_token_reaches_p,
            "single_token_nucleus": result.single_token_nucleus,
            # The per-word score list handed to the sampling/normalization stage
            # is exactly the nucleus; for the long-tail edge case it is 1 < V.
            "downstream_score_count": len(result.selected),
            "sampling_score_count": len(result.selected),
        }
        if options_include_full(item):
            pos_result["full_logits"] = [float(v) for v in logits]
            pos_result["full_probabilities"] = [float(v) for v in probs]
        position_results.append(pos_result)
        score_counts_by_position[str(pid)] = received
        if result.single_token_nucleus:
            single_token_ids.append(pid)

    inventory = shard_inventory if shard_inventory is not None else _inventory_from_reports(reports)
    body = {
        "ok": True,
        "service": "sharded-top-p-aggregator",
        "version": "1.0.0",
        "batch_id": batch_id,
        "model": model.metadata(),
        "vocab_size": V,
        "sharding": {
            "strategy": "contiguous",
            "shard_count": len(inventory),
            "shards": inventory,
        },
        # 分片调用次数
        "shard_calls": shard_calls if shard_calls is not None else len(reports),
        "shard_call_count": shard_calls if shard_calls is not None else len(reports),
        "shard_reports_received": len(reports),
        "shard_report_order": [str(x) for x in completion_order]
        if completion_order is not None else [str(x) for x in seen_report_shards],
        # 逐位置收到的分数条数 (also as a aligned map)
        "scores_received_by_position": score_counts_by_position,
        "position_score_counts": [r["scores_received"] for r in position_results],
        "positions": position_results,
        # Conventional alias for clients that look for ``results``.
        "results": position_results,
        "edge_cases": {
            "single_token_nucleus_positions": single_token_ids,
            "long_tail_edge_positions": [
                r["id"] for r in position_results if r["first_token_reaches_p"]
            ],
        },
    }
    return body


def options_include_full(item: dict[str, Any]) -> bool:
    return bool(item.get("_include_full"))


def _inventory_from_reports(reports: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for i, report in enumerate(reports):
        desc = report.get("shard") if isinstance(report, dict) else None
        if isinstance(desc, dict) and {"token_start", "token_end"} <= set(desc):
            out.append(
                {
                    "shard_id": desc.get("shard_id", i),
                    "token_start": desc["token_start"],
                    "token_end": desc["token_end"],
                    "token_count": desc.get("token_count", desc["token_end"] - desc["token_start"]),
                }
            )
        else:
            out.append({"shard_id": i, "token_start": None, "token_end": None, "token_count": None})
    return out


def aggregate_reports(model: TinySummaryModel, req: dict[str, Any]) -> dict[str, Any]:
    options = req.get("options") or {}
    include_full = bool(options.get("include_full_probs") or options.get("include_full_scores"))
    items = []
    for it in req["items"]:
        it2 = dict(it)
        it2["_include_full"] = include_full
        items.append(it2)
    return merge_and_aggregate(
        model,
        items,
        req["shard_reports"],
        shard_calls=len(req["shard_reports"]),
        batch_id=req.get("batch_id"),
    )


# --------------------------------------------------------------------------- #
# One-stop sharded batch endpoint
# --------------------------------------------------------------------------- #

def _apply_faults(
    model: TinySummaryModel,
    items: Sequence[dict[str, Any]],
    shard: Shard,
    report: dict[str, Any],
    faults: dict[str, Any],
) -> dict[str, Any]:
    drop_positions = faults.get("drop_positions") or []
    drop_tokens = faults.get("drop_tokens") or []
    for spec in drop_positions:
        if not isinstance(spec, dict):
            continue
        sid = spec.get("shard_id", spec.get("shard"))
        if sid is not None and int(sid) != shard.shard_id:
            continue
        target_pid = spec.get("position_id", spec.get("id"))
        report["reports"] = [
            pr for pr in report["reports"] if str(pr["position_id"]) != str(target_pid)
        ]
    for spec in drop_tokens:
        if not isinstance(spec, dict):
            continue
        sid = spec.get("shard_id", spec.get("shard"))
        if sid is not None and int(sid) != shard.shard_id:
            continue
        target_pid = spec.get("position_id", spec.get("id"))
        token_ids = spec.get("token_ids")
        count = spec.get("count")
        for pr in report["reports"]:
            if str(pr["position_id"]) != str(target_pid):
                continue
            if isinstance(token_ids, list):
                drop_set = {int(t) for t in token_ids}
                pr["scores"] = [s for s in pr["scores"] if s["token_id"] not in drop_set]
            elif isinstance(count, int):
                pr["scores"] = pr["scores"][: max(0, len(pr["scores"]) - count)]
            pr["score_count"] = len(pr["scores"])
    return report


def run_top_p_batch(model: TinySummaryModel, norm: dict[str, Any]) -> dict[str, Any]:
    items = norm["items"]
    if len(items) > MAX_BATCH_ITEMS:
        raise BatchAggregationError(
            "BATCH_TOO_LARGE", f"batch contains {len(items)} items; limit is {MAX_BATCH_ITEMS}",
            status=400,
        )

    sh_opt = norm["sharding"]
    shard_size, shard_count, shard_mode = resolve_shard_options(sh_opt)
    if shard_mode == "full":
        shard_size = model.vocab_size
        shard_count = None
    shards = plan_shards(model.vocab_size, shard_size=shard_size, shard_count=shard_count)
    inventory = [s.to_dict() for s in shards]

    ex = norm["execution"]
    order = str(ex.get("order", "sorted")).lower()
    concurrent = bool(ex.get("concurrent", False))
    seed = ex.get("seed", 1234)
    faults = norm["options"].get("faults") or {}
    include_full = bool(
        norm["options"].get("include_full_probs") or norm["options"].get("include_full_scores")
    )
    for it in items:
        it["_include_full"] = include_full

    missing_shards = {int(x) for x in (faults.get("missing_shards") or [])}
    fail_shards = {int(x) for x in (faults.get("call_fails") or [])}

    dispatch_ids = [s.shard_id for s in shards if s.shard_id not in missing_shards]
    if order == "reverse":
        dispatch_ids = list(reversed(dispatch_ids))
    elif order == "shuffle":
        rng = random.Random(int(seed) if isinstance(seed, (int, float)) else 1234)
        rng.shuffle(dispatch_ids)
    elif order in ("sorted", "completion"):
        pass
    else:
        raise BatchAggregationError(
            "INVALID_EXECUTION_ORDER",
            f"execution.order must be one of sorted|reverse|completion|shuffle, got {order!r}",
            status=400,
        )

    shard_by_id = {s.shard_id: s for s in shards}
    started = time.perf_counter()
    reports_by_id: dict[int, dict[str, Any]] = {}
    completion_order: list[int] = []
    shard_calls = 0

    def invoke(sid: int) -> tuple[int, dict[str, Any]]:
        shard = shard_by_id[sid]
        if sid in fail_shards:
            raise BatchAggregationError(
                "SHARD_CALL_FAILED",
                f"simulated shard call failure for shard {sid}",
                {"shard_id": sid}, status=502,
            )
        report = score_positions_on_shard(model, items, shard)
        report = _apply_faults(model, items, shard, report, faults)
        return sid, report

    if concurrent and order == "completion":
        with ThreadPoolExecutor(max_workers=min(8, max(1, len(dispatch_ids)))) as pool:
            futures = {pool.submit(invoke, sid): sid for sid in dispatch_ids}
            for fut in as_completed(futures):
                sid, report = fut.result()  # raises -> whole batch error
                reports_by_id[sid] = report
                completion_order.append(sid)
    else:
        for sid in dispatch_ids:
            sid_done, report = invoke(sid)
            reports_by_id[sid_done] = report
            completion_order.append(sid_done)

    # Every dispatched shard that returned contributes exactly one shard call;
    # derive the count from the collected completion list so concurrent
    # dispatch cannot race on a shared counter.
    shard_calls = len(completion_order)

    # Missing planned shards -> explicit batch error before aggregation.
    absent = [s.shard_id for s in shards if s.shard_id not in reports_by_id]
    if absent:
        raise BatchAggregationError(
            "MISSING_SHARD",
            f"shard(s) {absent} did not return a report; the whole batch is rejected",
            {"missing_shard_ids": absent, "planned_shard_ids": [s.shard_id for s in shards]},
            status=422,
        )

    # Merge in a deterministic shard-id order; the merge itself re-orders by
    # token id, so transport order cannot influence the result.
    ordered_reports = [reports_by_id[s.shard_id] for s in shards]
    body = merge_and_aggregate(
        model,
        items,
        ordered_reports,
        shard_inventory=inventory,
        shard_calls=shard_calls,
        completion_order=completion_order,
        batch_id=norm.get("batch_id"),
    )
    body["sharding"]["requested"] = {
        "shard_size": shard_size,
        "shard_count": shard_count,
        "mode": norm["sharding"].get("mode"),
    }
    body["execution"] = {
        "order": order,
        "concurrent": concurrent,
        "dispatch_order": dispatch_ids,
        "completion_order": completion_order,
    }
    body["timing_ms"] = round((time.perf_counter() - started) * 1000.0, 3)
    if faults:
        body["verification_faults"] = faults
    return body
