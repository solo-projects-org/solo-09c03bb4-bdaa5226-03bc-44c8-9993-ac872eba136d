"""Vocabulary shard planning and batch-level completeness errors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from . import config


class BatchAggregationError(Exception):
    """Raised when a batch cannot be aggregated faithfully.

    Every such error invalidates the *whole batch*: the API returns an error
    envelope and never returns partial per-position candidates.
    """

    def __init__(self, code: str, message: str, details: dict[str, Any] | None = None,
                 status: int = 422):
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}
        self.status = status

    def envelope(self, batch_id: str | None = None) -> dict[str, Any]:
        return {
            "ok": False,
            "error": {"code": self.code, "message": self.message, "details": self.details},
            "batch_id": batch_id,
        }


@dataclass(frozen=True)
class Shard:
    shard_id: int
    token_start: int  # inclusive
    token_end: int    # exclusive

    @property
    def token_count(self) -> int:
        return self.token_end - self.token_start

    def to_dict(self) -> dict[str, Any]:
        return {
            "shard_id": self.shard_id,
            "token_start": self.token_start,
            "token_end": self.token_end,
            "token_count": self.token_count,
        }


def plan_shards(
    vocab_size: int,
    shard_size: int | None = None,
    shard_count: int | None = None,
) -> list[Shard]:
    """Partition ``[0, vocab_size)`` into contiguous, disjoint shards.

    Either ``shard_count`` (as-even-as-possible ranges) or ``shard_size``
    (fixed-width ranges, last one shorter) may be given. With neither, the
    service default width is used. A single shard covering the whole table is
    just ``shard_size == vocab_size``.
    """
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        raise BatchAggregationError(
            "INVALID_SHARD_PLAN", f"vocab_size must be a positive integer, got {vocab_size!r}",
            status=400,
        )

    if shard_count is not None and shard_size is not None:
        raise BatchAggregationError(
            "INVALID_SHARD_PLAN",
            "provide at most one of shard_count and shard_size", status=400,
        )

    if shard_count is not None:
        try:
            count = int(shard_count)
        except (TypeError, ValueError):
            raise BatchAggregationError("INVALID_SHARD_PLAN", "shard_count must be an integer",
                                        status=400) from None
        if not (1 <= count <= vocab_size):
            raise BatchAggregationError(
                "INVALID_SHARD_PLAN",
                f"shard_count must be in [1, {vocab_size}], got {count}", status=400,
            )
        base, remainder = divmod(vocab_size, count)
        shards: list[Shard] = []
        start = 0
        for i in range(count):
            width = base + (1 if i < remainder else 0)
            shards.append(Shard(i, start, start + width))
            start += width
        return shards

    width = int(shard_size) if shard_size is not None else config.DEFAULT_SHARD_SIZE
    if not (1 <= width <= vocab_size):
        raise BatchAggregationError(
            "INVALID_SHARD_PLAN",
            f"shard_size must be in [1, {vocab_size}], got {width}", status=400,
        )
    ranges = [(start, min(start + width, vocab_size)) for start in range(0, vocab_size, width)]
    return [Shard(i, a, b) for i, (a, b) in enumerate(ranges)]


def describe_plan(shards: Sequence[Shard]) -> dict[str, Any]:
    return {
        "strategy": "contiguous",
        "shard_count": len(shards),
        "shard_size": shards[0].token_count if len({s.token_count for s in shards}) == 1
        else None,
        "shards": [s.to_dict() for s in shards],
    }


def resolve_shard_options(opt: Any) -> tuple[int | None, int | None, str | None]:
    """Normalize the various sharding parameter names accepted by the API.

    Returns ``(shard_size, shard_count, mode)``; unknown/absent values are
    ``None`` and the planner applies its default width.
    """
    if not isinstance(opt, dict):
        return None, None, None

    def _int(value: Any) -> int | None:
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return None
        return None

    count = None
    for key in ("shard_count", "num_shards", "n_shards", "shard_num", "nshards"):
        if key in opt:
            count = _int(opt[key])
            if count is not None:
                break
    if count is None and "shards" in opt:
        count = _int(opt["shards"])  # a list of explicit boundaries is not a count

    size = None
    for key in ("shard_size", "shard_width", "chunk_size", "shard_length", "shard_len"):
        if key in opt:
            size = _int(opt[key])
            if size is not None:
                break

    mode = opt.get("mode") if isinstance(opt.get("mode"), str) else None
    return size, count, mode
