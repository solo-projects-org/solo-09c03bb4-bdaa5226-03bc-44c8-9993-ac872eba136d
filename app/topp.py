"""Top-p (nucleus) selection over a full-vocabulary probability vector.

The algorithm is intentionally the single, authoritative implementation used by
both the sharded pipeline and the HTTP aggregation endpoint:

1. Sort token ids by ``probability descending``; exact ties broken by
   ``token id ascending``.
2. Walk the sorted order accumulating probability.
3. Stop at the *shortest* prefix whose cumulative mass reaches ``p``.
4. Renormalize the probabilities inside the selected candidate set.

All arithmetic is float64 (Python ``float``) with max-subtracted softmax and
``math.fsum`` where aggregation order matters. Because every token's logit is
produced by the same deterministic per-token operations regardless of how the
vocabulary is cut into shards, the merged vectors are bit-identical across
re-sharding and shard reordering.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


class TopPError(ValueError):
    """Raised when p or the probability vector is invalid."""


def softmax(logits: Sequence[float]) -> list[float]:
    """Numerically stable softmax in float64."""
    n = len(logits)
    if n == 0:
        raise TopPError("cannot softmax an empty vocabulary slice")
    m = max(logits)
    # Subtracting the max keeps every exp argument <= 0.
    exps = [math.exp(x - m) for x in logits]
    total = math.fsum(exps)
    if total <= 0.0 or not math.isfinite(total):
        raise TopPError("softmax denominator is not a positive finite number")
    return [e / total for e in exps]


def sorted_token_order(probs: Sequence[float]) -> list[int]:
    """Token ids ordered by probability desc, then token id asc on ties."""
    return sorted(range(len(probs)), key=lambda t: (-float(probs[t]), t))


@dataclass(frozen=True)
class TopPResult:
    order: list[int]
    selected: list[int]
    cumulative: float
    candidate_mass: float
    normalized: list[float]
    top_token_id: int
    top_probability: float
    first_token_reaches_p: bool
    single_token_nucleus: bool

    def to_candidate_dicts(self, probs: Sequence[float]) -> list[dict]:
        out = []
        mass = self.candidate_mass
        for rank, (token_id, norm) in enumerate(zip(self.selected, self.normalized), start=1):
            out.append(
                {
                    "rank": rank,
                    "token_id": int(token_id),
                    "probability": float(probs[token_id]),
                    "normalized_probability": float(norm),
                    # kept for convenience; normalized sums to 1 over candidates
                    "sampling_probability": float(norm),
                    "candidate_mass_share": float(probs[token_id] / mass) if mass else 0.0,
                }
            )
        return out


def top_p_select(probs: Sequence[float], p: float) -> TopPResult:
    """Compute the shortest top-p prefix for one decoding position.

    Parameters
    ----------
    probs:
        Full-vocabulary probabilities indexed by token id (length == vocab size).
    p:
        Cumulative mass target in ``(0, 1]``.
    """
    if not isinstance(p, (int, float)) or isinstance(p, bool):
        raise TopPError("p must be a number")
    p = float(p)
    if not math.isfinite(p) or p <= 0.0 or p > 1.0:
        raise TopPError(f"p must be in (0, 1], got {p!r}")
    if not probs:
        raise TopPError("probability vector is empty")
    for q in probs:
        if not math.isfinite(q) or q < 0.0:
            raise TopPError("probabilities must be finite and non-negative")

    order = sorted_token_order(probs)

    selected: list[int] = []
    acc = 0.0
    for token_id in order:
        selected.append(int(token_id))
        acc += float(probs[token_id])
        if acc >= p:
            break
    # p == 1 (or rounding near 1) naturally consumes the whole table.

    candidate_probs = [float(probs[t]) for t in selected]
    mass = math.fsum(candidate_probs)
    if mass <= 0.0:
        raise TopPError("selected candidate mass is zero")
    normalized = [q / mass for q in candidate_probs]

    top_token = int(order[0])
    top_prob = float(probs[top_token])
    return TopPResult(
        order=[int(t) for t in order],
        selected=selected,
        cumulative=float(math.fsum(candidate_probs)),
        candidate_mass=float(mass),
        normalized=normalized,
        top_token_id=top_token,
        top_probability=top_prob,
        first_token_reaches_p=bool(top_prob >= p),
        single_token_nucleus=len(selected) == 1,
    )
