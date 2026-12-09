"""Request parsing / normalization.

The task statement is language-level rather than a fixed wire schema, so the
API accepts the canonical schema plus a small set of conventional aliases
(``top_p``/``topp``, ``context``/``embedding``, ``position_id``/``index`` ...).
Everything is validated into a tight internal shape; malformed input raises
``ApiError`` with HTTP 400.
"""

from __future__ import annotations

import math
from typing import Any

from .sharding import BatchAggregationError


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message
        self.details = details or {}

    def envelope(self, batch_id: Any = None) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {"code": self.code, "message": self.message, "details": self.details},
            "batch_id": batch_id,
        }


_ID_KEYS = ("id", "position_id", "position", "index", "seq", "编号")
_FEATURE_KEYS = (
    "features", "context_features", "context", "feature_vector", "feature_vec",
    "vector", "vec", "embedding", "embeddings", "x",
)
_P_KEYS = ("p", "top_p", "topp", "topP", "top_probability", "cumulative_probability")
_LABEL_KEYS = ("label", "name", "tag", "description")
_ITEMS_KEYS = ("items", "contexts", "positions", "batch", "requests", "queries")


def _first_key(obj: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for k in keys:
        if k in obj and obj[k] is not None:
            return obj[k]
    return None


def _as_number_list(value: Any, field: str) -> list[float]:
    if not isinstance(value, list) or not value:
        raise ApiError(400, "INVALID_REQUEST",
                       f"field '{field}' must be a non-empty list of numbers")
    out: list[float] = []
    for i, v in enumerate(value):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ApiError(400, "INVALID_REQUEST",
                           f"field '{field}[{i}]' must be a number, got {type(v).__name__}")
        fv = float(v)
        if not math.isfinite(fv):
            raise ApiError(400, "INVALID_REQUEST", f"field '{field}[{i}]' must be finite")
        out.append(fv)
    return out


def normalize_item(raw: Any, index: int, feature_dim: int) -> dict[str, Any]:
    if not isinstance(raw, dict):
        raise ApiError(400, "INVALID_REQUEST", f"items[{index}] must be an object")

    raw_id = _first_key(raw, _ID_KEYS)
    if raw_id is None:
        raw_id = index  # numbered batch: fall back to the batch position
    if isinstance(raw_id, bool) or not isinstance(raw_id, (int, str)):
        raise ApiError(400, "INVALID_REQUEST",
                       f"items[{index}].id must be an integer or string, got {type(raw_id).__name__}")

    p_raw = _first_key(raw, _P_KEYS)
    if p_raw is None:
        raise ApiError(400, "INVALID_REQUEST",
                       f"position id={raw_id!r} is missing its top-p value ('p')")
    if isinstance(p_raw, bool) or not isinstance(p_raw, (int, float)):
        raise ApiError(400, "INVALID_REQUEST", f"position id={raw_id!r} p must be a number")
    p = float(p_raw)
    if not math.isfinite(p) or p <= 0.0 or p > 1.0:
        raise ApiError(400, "INVALID_REQUEST",
                       f"position id={raw_id!r} p must be in (0, 1], got {p!r}")

    features_raw = _first_key(raw, _FEATURE_KEYS)
    if features_raw is None:
        raise ApiError(400, "INVALID_REQUEST",
                       f"position id={raw_id!r} is missing context features")
    features = _as_number_list(features_raw, f"items[{index}].features")
    if len(features) != feature_dim:
        raise ApiError(400, "INVALID_REQUEST",
                       f"position id={raw_id!r} has {len(features)} features but the model "
                       f"expects {feature_dim}")

    label = _first_key(raw, _LABEL_KEYS)
    return {
        "id": raw_id,
        "index": index,
        "p": p,
        "features": features,
        "label": str(label) if label is not None else None,
    }


def _extract_items(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if not isinstance(payload, dict):
        raise ApiError(400, "INVALID_JSON", "request body must be a JSON object or array")
    for key in _ITEMS_KEYS:
        if key in payload and isinstance(payload[key], list):
            return payload[key]
    # Maybe the payload is a single item.
    if _first_key(payload, _FEATURE_KEYS) is not None and _first_key(payload, _P_KEYS) is not None:
        return [payload]
    raise ApiError(400, "INVALID_REQUEST",
                   "request must contain an 'items' list of {id, features, p}")


def normalize_topp_request(payload: Any, feature_dim: int) -> dict[str, Any]:
    raw_items = _extract_items(payload)
    if not raw_items:
        raise ApiError(400, "INVALID_REQUEST", "batch 'items' must not be empty")
    items = [normalize_item(raw, i, feature_dim) for i, raw in enumerate(raw_items)]

    ids = [it["id"] for it in items]
    if len(set(map(_id_sort_key, ids))) != len(ids):
        raise ApiError(400, "INVALID_REQUEST", f"duplicate position ids in batch: {ids!r}")

    batch_id = payload.get("batch_id") if isinstance(payload, dict) else None
    if batch_id is not None and not isinstance(batch_id, str):
        batch_id = str(batch_id)

    sharding_opt: dict[str, Any] = {}
    if isinstance(payload, dict):
        sh = payload.get("sharding")
        if isinstance(sh, dict):
            sharding_opt.update(sh)
        # Top-level convenience aliases.
        for k in ("shard_size", "shard_count", "shards"):
            if k in payload and payload[k] is not None:
                sharding_opt[k] = payload[k]

    execution_opt: dict[str, Any] = {}
    options_opt: dict[str, Any] = {}
    if isinstance(payload, dict):
        ex = payload.get("execution")
        if isinstance(ex, dict):
            execution_opt.update(ex)
        op = payload.get("options")
        if isinstance(op, dict):
            options_opt.update(op)
        # Fault injection / verification hooks may also live at top level.
        if "faults" in payload and isinstance(payload["faults"], dict):
            options_opt["faults"] = payload["faults"]
        if "test_hooks" in payload and isinstance(payload["test_hooks"], dict):
            options_opt.update(payload["test_hooks"])

    return {
        "batch_id": batch_id,
        "items": items,
        "sharding": sharding_opt,
        "execution": execution_opt,
        "options": options_opt,
    }


def _id_sort_key(raw_id: Any) -> tuple[int, str]:
    # For duplicate detection only: compare ints and strings in separate spaces.
    if isinstance(raw_id, int):
        return (0, f"i:{raw_id}")
    return (1, f"s:{raw_id}")


def parse_shard_request(payload: Any, vocab_size: int, feature_dim: int) -> dict[str, Any]:
    """Normalize a ``/v1/shards/score`` request."""
    if not isinstance(payload, dict):
        raise ApiError(400, "INVALID_JSON", "shard request must be a JSON object")

    positions_raw = payload.get("positions") or payload.get("items") or payload.get("contexts")
    if not isinstance(positions_raw, list) or not positions_raw:
        raise ApiError(400, "INVALID_REQUEST", "shard request requires a non-empty 'positions' list")
    positions = [normalize_item(raw, i, feature_dim) for i, raw in enumerate(positions_raw)]

    token_start = payload.get("token_start")
    token_end = payload.get("token_end")
    shard_id = payload.get("shard_id")
    shard_count = payload.get("shard_count")
    shard_size = payload.get("shard_size")

    if token_start is not None and token_end is not None:
        try:
            ts, te = int(token_start), int(token_end)
        except (TypeError, ValueError):
            raise ApiError(400, "INVALID_REQUEST", "token_start/token_end must be integers") from None
        if not (0 <= ts <= te <= vocab_size):
            raise ApiError(400, "INVALID_SHARD_RANGE",
                           f"token range [{ts},{te}) outside [0,{vocab_size})")
        sid = int(shard_id) if shard_id is not None else -1
    else:
        # Derive the range from shard_id + shard_count / shard_size using the
        # same planner as the orchestrator (accepts common parameter aliases).
        from .sharding import plan_shards, resolve_shard_options
        opt = {
            "shard_count": shard_count,
            "shard_size": shard_size,
            "shards": payload.get("shards"),
            "num_shards": payload.get("num_shards"),
            "shard_width": payload.get("shard_width"),
        }
        ss, sc, _mode = resolve_shard_options(opt)
        shards = plan_shards(vocab_size, shard_size=ss, shard_count=sc)
        if shard_id is None:
            raise ApiError(400, "INVALID_REQUEST",
                           "shard request needs token_start/token_end or shard_id")
        try:
            sid = int(shard_id)
        except (TypeError, ValueError):
            raise ApiError(400, "INVALID_REQUEST", "shard_id must be an integer") from None
        if not (0 <= sid < len(shards)):
            raise ApiError(400, "INVALID_SHARD_ID",
                           f"shard_id {sid} out of range for plan with {len(shards)} shards")
        shard = shards[sid]
        ts, te = shard.token_start, shard.token_end

    return {
        "batch_id": payload.get("batch_id"),
        "shard_id": sid,
        "token_start": ts,
        "token_end": te,
        "positions": positions,
    }


def parse_aggregate_request(payload: Any, feature_dim: int) -> dict[str, Any]:
    """Normalize a ``/v1/aggregate`` request carrying shard score reports."""
    if not isinstance(payload, dict):
        raise ApiError(400, "INVALID_JSON", "aggregate request must be a JSON object")

    items_raw = _extract_items(payload)
    if not items_raw:
        raise ApiError(400, "INVALID_REQUEST", "aggregate request requires an 'items' list")
    # Aggregation needs id + p; features are optional because reports carry
    # the raw scores. We still validate features when present.
    items: list[dict[str, Any]] = []
    for i, raw in enumerate(items_raw):
        if not isinstance(raw, dict):
            raise ApiError(400, "INVALID_REQUEST", f"items[{i}] must be an object")
        raw_id = _first_key(raw, _ID_KEYS)
        if raw_id is None:
            raw_id = i
        p_raw = _first_key(raw, _P_KEYS)
        if p_raw is None:
            p_map = payload.get("p_by_position") or payload.get("p")
            if isinstance(p_map, dict) and str(raw_id) in p_map:
                p_raw = p_map[str(raw_id)]
            elif isinstance(p_map, dict) and raw_id in p_map:
                p_raw = p_map[raw_id]
        if p_raw is None:
            raise ApiError(400, "INVALID_REQUEST",
                           f"position id={raw_id!r} is missing p")
        item = normalize_item(
            {
                "id": raw_id,
                "p": p_raw,
                "features": _first_key(raw, _FEATURE_KEYS)
                if _first_key(raw, _FEATURE_KEYS) is not None else [0.0] * feature_dim,
            },
            i, feature_dim,
        )
        if _first_key(raw, _FEATURE_KEYS) is None:
            item["features"] = None  # not needed for aggregation
        items.append(item)

    reports = payload.get("shard_reports")
    if reports is None:
        reports = payload.get("reports") or payload.get("shards")
    if not isinstance(reports, list) or not reports:
        raise ApiError(400, "INVALID_REQUEST",
                       "aggregate request requires a non-empty 'shard_reports' list")

    options = payload.get("options") if isinstance(payload.get("options"), dict) else {}
    return {
        "batch_id": payload.get("batch_id"),
        "items": items,
        "shard_reports": reports,
        "options": options,
    }


def error_from_exception(exc: Exception) -> ApiError:
    if isinstance(exc, ApiError):
        return exc
    if isinstance(exc, BatchAggregationError):
        return ApiError(exc.status, exc.code, exc.message, exc.details)
    return ApiError(500, "INTERNAL_ERROR", f"{type(exc).__name__}: {exc}")
