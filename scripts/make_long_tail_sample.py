#!/usr/bin/env python3
"""Generate the attached long-tail sample request fixture.

Writes ``examples/long_tail/long_tail_request.json`` -- a ready-to-POST batch
with four numbered decoding positions:

* id 0 / ``context-broad``   : random context, p=0.80 (multi-token nucleus)
* id 1 / ``context-medium``  : another context, p=0.60 (multi-token nucleus)
* id 2 / ``long-tail-peak``  : the required long-tail edge case. The dedicated
  peak gate is open (feature 15 = 1.0); the first-ranked token (id 0) alone
  has full-vocabulary probability ~0.964 >= p=0.90, so the shortest prefix is
  exactly one token. The per-word score list handed to the sampling/normalization
  stage therefore has 1 entry < vocab_size (256), even though the aggregator
  still collects all 256 raw shard scores.
* id 3 / ``tie-order``       : all-zero context where the engineered exact tie
  pair (tokens 20, 21) is the top pair. p is chosen between the first and the
  second tied token's cumulative mass so the shortest prefix is [20, 21] with
  tie-break by token id ascending.

Run after ``python3 scripts/build_model.py``:

    python3 scripts/make_long_tail_sample.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.model import load_model  # noqa: E402
from app.topp import softmax, top_p_select  # noqa: E402

OUT = ROOT / "examples" / "long_tail" / "long_tail_request.json"

PEAK_POSITION_ID = 2
PEAK_P = 0.90
TIE_POSITION_ID = 3


class LCG64:
    def __init__(self, seed: int):
        self.state = seed & 0xFFFFFFFFFFFFFFFF

    def u(self) -> float:
        self.state = (self.state * 6364136223846793005 + 1442695040888963407) & 0xFFFFFFFFFFFFFFFF
        return self.state / float(1 << 64)

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.u()


def random_context(seed: int) -> list[float]:
    rng = LCG64(seed)
    x = [round(rng.uniform(-0.9, 0.9), 6) for _ in range(15)]  # coords 0..14
    x.append(0.0)  # coordinate 15 is the peak gate, closed for normal contexts
    assert len(x) == 16
    return x


def main() -> int:
    model = load_model()
    V = model.vocab_size

    # --- Special peak position ------------------------------------------------
    x_peak = [0.0] * model.feature_dim
    x_peak[model.peak_feature] = 1.0
    p_peak = softmax(model.score_full_logits(x_peak))
    peak_top = max(range(V), key=lambda t: (p_peak[t], -t))
    peak_result = top_p_select(p_peak, PEAK_P)
    if not peak_result.first_token_reaches_p or len(peak_result.selected) != 1:
        raise SystemExit(
            f"peak fixture not valid: top={peak_top} p_top={p_peak[peak_top]:.6f} "
            f"nucleus={peak_result.selected}"
        )
    if peak_top != model.peak_token:
        raise SystemExit(f"peak top token {peak_top} != engineered {model.peak_token}")

    # --- Tie position: choose p between q and 2q for the exact top tie pair ----
    x_tie = [0.0] * model.feature_dim
    p_tie = softmax(model.score_full_logits(x_tie))
    order_tie = sorted(range(V), key=lambda t: (-p_tie[t], t))
    t_a, t_b = model.tie_groups[0]
    if order_tie[:2] != [t_a, t_b] or p_tie[t_a] != p_tie[t_b]:
        raise SystemExit(
            f"tie fixture invalid: top order {order_tie[:4]}, "
            f"equal={p_tie[t_a] == p_tie[t_b]}"
        )
    q = float(p_tie[t_a])
    tie_p = q + 0.5 * q  # strictly inside (q, 2q); shortest prefix == [t_a, t_b]
    tie_result = top_p_select(p_tie, tie_p)
    if tie_result.selected != [t_a, t_b]:
        raise SystemExit(f"tie p choice failed: selected={tie_result.selected}")

    items = [
        {
            "id": 0,
            "label": "context-broad",
            "p": 0.80,
            "features": random_context(101),
        },
        {
            "id": 1,
            "label": "context-medium",
            "p": 0.60,
            "features": random_context(202),
        },
        {
            "id": PEAK_POSITION_ID,
            "label": "long-tail-peak",
            "p": PEAK_P,
            "features": x_peak,
        },
        {
            "id": TIE_POSITION_ID,
            "label": "tie-order",
            "p": tie_p,
            "features": x_tie,
        },
    ]

    fixture = {
        "batch_id": "long-tail-sample-20261209",
        "sample_meta": {
            "kind": "long-tail-edge-case",
            "description": (
                "Batch with a decoding position (id=2) whose first-ranked token "
                "(token 0) already has full-vocabulary probability >= p=0.90. "
                "Its top-p nucleus is a single token, so the per-word scores "
                "passed from top-p to the sampling/normalization stage number 1, "
                "fewer than the full vocabulary (256); the aggregator still "
                "receives all 256 raw shard scores for the position."
            ),
            "special_position_id": PEAK_POSITION_ID,
            "special_label": "long-tail-peak",
            "special_p": PEAK_P,
            "special_top_token_id": int(peak_top),
            "special_top1_probability": p_peak[peak_top],
            "special_nucleus_size": 1,
            "tie_position_id": TIE_POSITION_ID,
            "tie_token_ids": [t_a, t_b],
            "tie_p": tie_p,
            "vocab_size": V,
            "required_cuts": [
                {"shard_size": 32},
                {"shard_size": 64},
                {"shard_size": 128},
                {"shard_size": 17},
                {"shard_count": 7},
                {"shard_size": V},
            ],
            "order_modes": ["sorted", "reverse", "completion", "shuffle"],
            "prob_abs_tol": 1e-8,
        },
        "items": items,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")
    print(f"peak position id={PEAK_POSITION_ID}: top token {peak_top} "
          f"p_top={p_peak[peak_top]:.9f} >= p={PEAK_P}; nucleus=1")
    print(f"tie position id={TIE_POSITION_ID}: tokens {t_a},{t_b} q={q:.9f} "
          f"chosen p={tie_p:.12f}; nucleus={tie_result.selected}")
    for it in items[:2]:
        pr = softmax(model.score_full_logits(it["features"]))
        r = top_p_select(pr, it["p"])
        print(f"normal id={it['id']}: nucleus={len(r.selected)} cum={r.cumulative:.4f}")


if __name__ == "__main__":
    raise SystemExit(main())
