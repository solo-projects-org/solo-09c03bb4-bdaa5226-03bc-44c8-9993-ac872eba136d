#!/usr/bin/env bash
# One-command local verification: unit tests + live HTTP contract checks +
# the attached long-tail sample. Requires only Python 3.11+ (stdlib).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
PORT="${PORT:-8000}"

echo "== [1/3] unit / integration tests =="
python3 -m unittest discover -s tests -v

echo "== [2/3] starting API on port ${PORT} =="
PORT="$PORT" HOST=127.0.0.1 python3 -m app.server >/tmp/gsb-topp-server.log 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

python3 - "$BASE_URL" <<'PY'
import sys, time, urllib.request
base = sys.argv[1]
for _ in range(60):
    try:
        with urllib.request.urlopen(base + "/health", timeout=2) as r:
            if r.status == 200:
                print("server healthy")
                break
    except Exception:
        time.sleep(0.5)
else:
    raise SystemExit("server did not become healthy; see /tmp/gsb-topp-server.log")
PY

echo "== [3/3] HTTP verification + long-tail sample =="
python3 scripts/verify_api.py --base-url "$BASE_URL"
python3 scripts/run_long_tail.py --base-url "$BASE_URL"

echo "ALL CHECKS PASSED"
