"""Zero-dependency HTTP API for sharded top-p aggregation.

Run locally:  ``python -m app.server``
Via Docker:    ``docker compose up --build``  (serves on :8000)

Routes (each available under both ``/v1/...`` and ``/api/v1/...``):

* ``GET  /health``                 liveness + model summary
* ``GET  /v1/model``               bundled model metadata / checksums
* ``POST /v1/shards/score``        score one vocabulary shard (raw logits)
* ``POST /v1/score/full``          full-vocabulary reference scoring
* ``POST /v1/top-p``               one-stop batch: plan shards, score, aggregate
* ``POST /v1/aggregate``           aggregator: validate + merge shard reports
* ``GET  /v1/samples/long-tail``   bundled long-tail sample request fixture
"""

from __future__ import annotations

import json
import logging
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from . import __version__, config, pipeline
from .model import ModelError, load_model
from .schemas import ApiError, normalize_topp_request, parse_aggregate_request, parse_shard_request

LOG = logging.getLogger("sharded-topp")

_ROUTE_ALIASES = {
    "/health": "health",
    "/healthz": "health",
    "/v1/health": "health",
    "/api/v1/health": "health",
    "/": "index",
    "/index": "index",
    "/v1": "index",
    "/api/v1": "index",
    "/v1/model": "model",
    "/api/v1/model": "model",
    "/model": "model",
    "/v1/shards/score": "shard_score",
    "/api/v1/shards/score": "shard_score",
    "/v1/shard/score": "shard_score",
    "/api/v1/shard/score": "shard_score",
    "/shards/score": "shard_score",
    "/shard/score": "shard_score",
    "/v1/score/full": "full_score",
    "/api/v1/score/full": "full_score",
    "/v1/full": "full_score",
    "/api/v1/full": "full_score",
    "/score/full": "full_score",
    "/full": "full_score",
    "/v1/top-p": "topp",
    "/api/v1/top-p": "topp",
    "/v1/top_p": "topp",
    "/api/v1/top_p": "topp",
    "/v1/topp": "topp",
    "/api/v1/topp": "topp",
    "/top-p": "topp",
    "/top_p": "topp",
    "/topp": "topp",
    "/api/top-p": "topp",
    "/api/topp": "topp",
    "/v1/aggregate": "aggregate",
    "/api/v1/aggregate": "aggregate",
    "/v1/aggregator": "aggregate",
    "/api/v1/aggregator": "aggregate",
    "/aggregate": "aggregate",
    "/aggregator": "aggregate",
    "/v1/samples/long-tail": "sample_long_tail",
    "/api/v1/samples/long-tail": "sample_long_tail",
    "/v1/sample/long_tail": "sample_long_tail",
    "/api/v1/sample/long_tail": "sample_long_tail",
    "/samples/long-tail": "sample_long_tail",
}


class AppContext:
    def __init__(self) -> None:
        self.model = load_model()
        LOG.info(
            "loaded model %s %s vocab=%d dim=%d checksum=%s",
            self.model.name, self.model.version, self.model.vocab_size,
            self.model.feature_dim, self.model.weights_checksum[:16],
        )


def _read_fixture() -> dict[str, Any] | None:
    try:
        return json.loads(config.SAMPLE_REQUEST_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def make_handler(ctx: AppContext):
    class Handler(BaseHTTPRequestHandler):
        server_version = f"ShardedTopP/{__version__}"
        protocol_version = "HTTP/1.1"

        # Quiet the default access log; we emit structured lines ourselves.
        def log_message(self, fmt: str, *args: Any) -> None:
            LOG.info("%s - %s", self.address_string(), fmt % args)

        # ------------------------------------------------------------- helpers
        def _send_json(self, status: int, obj: Any) -> None:
            try:
                body = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode("utf-8")
            except (ValueError, TypeError) as exc:
                LOG.exception("failed to serialize response")
                body = json.dumps(
                    {"ok": False, "error": {"code": "SERIALIZATION_ERROR", "message": str(exc)}},
                ).encode("utf-8")
                status = 500
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass

        def _read_json(self) -> Any:
            length_header = self.headers.get("Content-Length", "0")
            try:
                length = int(length_header)
            except ValueError:
                raise ApiError(400, "INVALID_REQUEST", "invalid Content-Length header")
            if length <= 0:
                # Some clients POST with chunked encoding; the benchmark client
                # uses Content-Length, so an empty body is a hard error.
                raise ApiError(400, "INVALID_JSON", "request body is empty")
            if length > config.MAX_BODY_BYTES:
                raise ApiError(413, "PAYLOAD_TOO_LARGE",
                               f"request body exceeds {config.MAX_BODY_BYTES} bytes")
            raw = self.rfile.read(length)
            try:
                return json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ApiError(400, "INVALID_JSON", f"body is not valid JSON: {exc}") from exc

        def _route(self) -> str | None:
            path = urlparse(self.path).path
            if len(path) > 1 and path.endswith("/"):
                path = path[:-1]
            return _ROUTE_ALIASES.get(path)

        def _handle_api_error(self, exc: ApiError, batch_id: Any = None) -> None:
            LOG.warning("api error %s %s: %s", exc.code, exc.status, exc.message)
            self._send_json(exc.status, exc.envelope(batch_id))

        # ---------------------------------------------------------------- GET
        def do_GET(self) -> None:  # noqa: N802
            route = self._route()
            try:
                if route == "health":
                    self._send_json(200, {
                        "ok": True,
                        "status": "ok",
                        "service": "sharded-top-p-aggregator",
                        "version": __version__,
                        "model": ctx.model.metadata(),
                        "endpoints": sorted({p for p, r in _ROUTE_ALIASES.items() if r != "index"}),
                    })
                elif route == "model":
                    self._send_json(200, {"ok": True, "model": ctx.model.metadata()})
                elif route == "sample_long_tail":
                    fixture = _read_fixture()
                    if fixture is None:
                        raise ApiError(404, "SAMPLE_NOT_FOUND",
                                       "long-tail sample fixture is not bundled in this image")
                    self._send_json(200, {"ok": True, "sample": fixture})
                elif route == "index":
                    self._send_json(200, {
                        "ok": True,
                        "service": "sharded-top-p-aggregator",
                        "version": __version__,
                        "usage": {
                            "main": "POST /v1/top-p with {batch_id?, items:[{id, features, p}], "
                                    "sharding?:{shard_size|shard_count}, execution?:{order,...}}",
                            "shard": "POST /v1/shards/score",
                            "aggregate": "POST /v1/aggregate",
                            "full_reference": "POST /v1/score/full",
                            "long_tail_sample": "GET /v1/samples/long-tail",
                        },
                        "notes": [
                            "Candidates sort full-vocabulary probabilities desc; ties by token id asc.",
                            "The shortest prefix reaching p is returned with within-candidate normalized probs.",
                            "Every response reports shard_calls and per-position scores_received.",
                            "Missing shards or under-reported positions reject the whole batch (HTTP 4xx).",
                        ],
                    })
                else:
                    self._send_json(404, {"ok": False, "error": {
                        "code": "NOT_FOUND", "message": f"unknown route: {urlparse(self.path).path}",
                        "details": {"available": sorted(set(_ROUTE_ALIASES.values()))}}})
            except ApiError as exc:
                self._handle_api_error(exc)
            except Exception as exc:  # pragma: no cover - defensive
                LOG.exception("GET handler failure")
                self._send_json(500, {"ok": False, "error": {
                    "code": "INTERNAL_ERROR", "message": f"{type(exc).__name__}: {exc}"}})

        # --------------------------------------------------------------- POST
        def do_POST(self) -> None:  # noqa: N802
            route = self._route()
            if route is None:
                # Drain the request body so HTTP/1.1 keep-alive connections
                # stay in sync for the next request on the same socket.
                try:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    if 0 < length <= config.MAX_BODY_BYTES:
                        self.rfile.read(length)
                except (ValueError, OSError):
                    pass
                self._send_json(404, {"ok": False, "error": {
                    "code": "NOT_FOUND", "message": f"unknown route: {urlparse(self.path).path}"}})
                return
            batch_id: Any = None
            try:
                payload = self._read_json()
                if isinstance(payload, dict):
                    batch_id = payload.get("batch_id")

                if route == "shard_score":
                    req = parse_shard_request(payload, ctx.model.vocab_size, ctx.model.feature_dim)
                    body = pipeline.shard_score_response(ctx.model, req)
                    self._send_json(200, body)

                elif route == "full_score":
                    norm = normalize_topp_request(payload, ctx.model.feature_dim)
                    # full score only needs positions with features/p; reuse items
                    body = pipeline.full_score_response(ctx.model, {"positions": norm["items"]})
                    body["batch_id"] = norm.get("batch_id")
                    self._send_json(200, body)

                elif route == "topp":
                    norm = normalize_topp_request(payload, ctx.model.feature_dim)
                    body = pipeline.run_top_p_batch(ctx.model, norm)
                    self._send_json(200, body)

                elif route == "aggregate":
                    req = parse_aggregate_request(payload, ctx.model.feature_dim)
                    body = pipeline.aggregate_reports(ctx.model, req)
                    self._send_json(200, body)

                else:  # pragma: no cover - route table guards this
                    self._send_json(404, {"ok": False, "error": {"code": "NOT_FOUND"}})

            except ApiError as exc:
                self._handle_api_error(exc, batch_id)
            except Exception as exc:
                # BatchAggregationError is converted via schemas.error_from_exception
                from .schemas import error_from_exception
                api_exc = error_from_exception(exc)
                if isinstance(exc, (ModelError,)):
                    LOG.exception("model failure")
                else:
                    LOG.warning("request failed: %s: %s", type(exc).__name__, exc)
                self._handle_api_error(api_exc, batch_id)

    return Handler


def build_server(host: str | None = None, port: int | None = None,
                  ctx: AppContext | None = None) -> ThreadingHTTPServer:
    ctx = ctx or AppContext()
    handler_cls = make_handler(ctx)
    httpd = ThreadingHTTPServer((host or config.HOST, port if port is not None else config.PORT),
                               handler_cls)
    httpd.daemon_threads = True
    httpd.ctx = ctx  # type: ignore[attr-defined]
    return httpd


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    ctx = AppContext()
    httpd = build_server(ctx=ctx)
    host, port = httpd.server_address[:2]
    LOG.info("sharded top-p API listening on http://%s:%d (vocab=%d)",
             host, port, ctx.model.vocab_size)
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        LOG.info("shutting down")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
