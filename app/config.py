"""Runtime configuration resolved from environment variables / layout."""

from __future__ import annotations

import os
from pathlib import Path

# Repository root (parent of the ``app`` package). Inside the container this is
# /srv because the Dockerfile copies ``app/`` and ``model/`` next to each other.
ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = Path(os.environ.get("MODEL_PATH", str(ROOT / "model" / "tiny_summary_model.json")))
SAMPLE_REQUEST_PATH = ROOT / "examples" / "long_tail" / "long_tail_request.json"

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8000"))

# Default vocabulary shard width. V=256 -> 8 shard calls per batch.
DEFAULT_SHARD_SIZE = int(os.environ.get("DEFAULT_SHARD_SIZE", "32"))

# Hard cap on request body size (16 MiB) to keep the threaded server safe.
MAX_BODY_BYTES = 16 * 1024 * 1024

# Probability tolerance promised by the task (sharded / reordered vs full table).
PROB_ABS_TOL = 1e-8
