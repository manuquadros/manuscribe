"""OCR seam: OCR one page image to the model's raw response via a vLLM server.

The GPU work runs in a vLLM OpenAI-compatible server (see ``deploy/vllm/``), so
this module is a thin HTTP client rather than an in-process model load.  It keeps
the seam contract the rest of the pipeline depends on — ``load_ocr_model()``
returns an ``OcrModel`` bundle and ``_ocr_page(image, ocr) -> str`` — so nothing
downstream changes, and the package no longer depends on torch or transformers.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import random
import re
import threading
import time
import warnings
from collections.abc import Callable  # noqa: TC003 — beartype reads annotations
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from enum import Enum

import httpx
from PIL import Image  # noqa: TC002 — beartype reads annotations at runtime

from manuscribe.pipeline.errors import (
    ManuscribeError,
    OcrResponseError,
    OcrUnavailableError,
)
from manuscribe.pipeline.text import (
    _MAX_IDENTICAL_ELEMENT_RUN,
    _collapse_repeated_elements,
)

_log = logging.getLogger(__name__)

_DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
_DEFAULT_MODEL = "lightonocr"
# The first pass claims this share of the window, leaving the rest for the page
# image.  Derived rather than fixed per model because the window is already the
# per-model value (``deploy/vllm/model-defaults.sh``), so one table governs both
# and an operator's ``MAX_MODEL_LEN`` carries through: a quarter is 2048 on
# LightOnOCR's 8192 and 8192 on chandra's 32768.  A page that needs more says so
# with ``finish_reason == "length"`` and is retried on the remaining window, so
# the cost of this being low is a second request, not a lost tail — but only
# while prompt+output stays inside the window, which a quarter guarantees for any
# page image up to three-quarters of it.
_FIRST_PASS_WINDOW_SHARE = 4
# Fallback context window — input (page-image) tokens plus generated tokens — used
# only when the server's ``/models`` response omits ``max_model_len`` *and* the
# ``MANUSCRIBE_VLLM_MAX_MODEL_LEN`` override is unset (see ``_resolve_context_len``).
# It sizes the retry budget when a page's generation truncates: a dense page (a large
# table plus prose) can exceed the first pass's budget and get cut off mid-output,
# silently dropping the rest of the table and everything after it.
_DEFAULT_MODEL_CONTEXT_LEN = 8192
# Leave a little of the window unclaimed so the retry's ``max_tokens`` can't tip
# prompt+output past the server limit (vLLM rejects such a request outright).
_CONTEXT_SAFETY_MARGIN = 64
# Pages OCR independently, so the client issues several requests at once to let
# the vLLM server's continuous batching engage — a serial caller pins
# ``num_requests_running`` at 1, leaving most of the GPU idle.  Sized for the
# GB10 deployment target; a small or shared card wants
# ``MANUSCRIBE_OCR_CONCURRENCY`` lower.  Overshooting degrades rather than
# fails — vLLM admits what its KV cache holds and queues the rest — so this
# errs high, where an idle GPU is the cost of being wrong the other way.
_DEFAULT_OCR_CONCURRENCY = 16
# A cold page can take tens of seconds on a small GPU; httpx's 5 s default would
# abort mid-decode, so OCR requests use a generous per-request budget.  Override
# per-deployment with ``MANUSCRIBE_OCR_TIMEOUT`` — a slow cold-start GPU may need
# longer (see ``_resolve_request_timeout``).
_DEFAULT_REQUEST_TIMEOUT_S = 600.0
# The reachability probe must fail fast — it shares the client but not the long
# generation budget, so a wedged server doesn't block startup for ten minutes.
# Override with ``MANUSCRIBE_OCR_HEALTH_TIMEOUT`` — a fast CI probe may want shorter.
_DEFAULT_HEALTH_TIMEOUT_S = 10.0
# A page POST runs concurrently against a small shared GPU, so a transient
# connection blip or vLLM overload status on any one page would otherwise abort the
# whole multi-page document via the propagated exception.  Absorb those with a
# bounded backoff retry.  Deliberately narrow (see _is_retryable_ocr_error): a 4xx
# is a caller bug that re-fails identically, and a *timeout* already spent the full
# per-request budget, so neither is retried.
_MAX_OCR_RETRIES = 2
_RETRY_BACKOFF_BASE_S = 0.5
_RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
# The 4xx that are *not* the server rejecting the request itself: 408 is a timeout
# and 429 a back-pressure hint, both transient.  Every other 4xx re-fails identically
# on the next lease (see _ocr_request_failure).
_TRANSIENT_CLIENT_STATUS = frozenset({408, 429})
# Cap a server-sent Retry-After so a pathological header can't pin a pool worker.
_MAX_RETRY_AFTER_S = 30.0
# The generic "any element" shape, matching chandra._ELEMENT_RE's decode-loop guard —
# duplicated rather than imported: this seam sees the raw response before either
# engine's parser runs, so it can't depend on the chandra ingestion module without
# inverting the layering (model.py is the foundation both engines sit on).
_ELEMENT_RE = re.compile(
    r"<(?P<tag>[a-zA-Z][\w-]*)\b[^>]*>.*?</(?P=tag)\s*>",
    re.DOTALL,
)
# A genuinely dense page collapses by at most a few incidentally-repeated rows or
# labels; a decode loop is what consumed the token budget in the first place, so
# collapsing it removes most of the response. A response that shrinks past this bar
# once collapsed is the loop, not dense content.
_DECODE_LOOP_SHRINK_RATIO = 0.5
# A bounded decode-loop retry's budget is the estimated tokens to reach the loop's
# onset plus this much headroom to finish the element the loop interrupted (a
# caption tail, a table's last cell) — small relative to a typical
# _first_pass_new_tokens budget so the bounded retry stays well short of the
# uncapped dense-page retry it is deliberately smaller than.
_DECODE_LOOP_RETRY_HEADROOM_TOKENS = 300


class OcrEngine(Enum):
    """Which model the server is running, i.e. which response *ingestion* path
    applies: LightOnOCR's markdown-with-inline-bbox or chandra-ocr-2's labeled
    div-tree (``pipeline.chandra``).  The request itself is identical for both."""

    LIGHTONOCR = "lightonocr"
    CHANDRA = "chandra"


# The weights each ingestion path was written against, keyed by the repository *name*
# vLLM reports as ``root`` (the model path it was launched with).  Keyed on the name
# rather than the full id so a local snapshot or a mirror of the same weights
# (``/srv/models/chandra-ocr-2``) is recognised alongside the canonical
# ``datalab-to/chandra-ocr-2``; anything else is left to the default (see
# ``_parse_server_engine``).
_ENGINE_BY_WEIGHTS = {
    "lightonocr-2-1b-bbox": OcrEngine.LIGHTONOCR,
    "chandra-ocr-2": OcrEngine.CHANDRA,
}


@dataclass
class OcrModel:
    """Open connection to a vLLM server hosting the OCR model + the served name.

    Holds an ``httpx.Client`` (a connection pool), so close it when done — or use
    it as a context manager.  ``lightonocr_pdf_to_html`` closes the bundle it
    creates internally; a caller that passes its own ``ocr`` owns its lifecycle.

    ``context_len`` is the server's token window (input + output), resolved once at
    ``load_ocr_model`` time from the ``/models`` response (or the env override), so
    the truncation-retry budget in ``_ocr_page`` is correct for the actual server
    without a per-page ``os.environ`` re-read.

    ``concurrency`` is the resolved ``MANUSCRIBE_OCR_CONCURRENCY``, likewise read once
    at load time — it sizes *both* the httpx pool (``_client_limits``) and the
    ``_ocr_pages`` worker count, so reading it once here keeps the two in lock-step
    (a re-read at call time could desync the workers from the pool cap).

    ``request_timeout`` is the resolved per-request budget, retained so
    :meth:`reconnect` can rebuild the pool with the *same* timeout the caller chose
    (an explicit ``load_ocr_model(timeout=…)`` would otherwise be lost on reconnect).

    ``engine`` selects the response ingestion path (see :class:`OcrEngine`).  It is
    resolved once at load time from the explicit arg, ``MANUSCRIBE_OCR_ENGINE``, or
    the weights the server reports — never inferred from the served model *name*,
    which ``run-server.sh`` fixes at ``lightonocr`` whatever weights it loads.
    """

    client: httpx.Client
    base_url: str
    model: str
    context_len: int = _DEFAULT_MODEL_CONTEXT_LEN
    concurrency: int = _DEFAULT_OCR_CONCURRENCY
    request_timeout: float = _DEFAULT_REQUEST_TIMEOUT_S
    engine: OcrEngine = OcrEngine.LIGHTONOCR

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> OcrModel:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def reconnect(self) -> OcrModel:
        """Rebuild the connection pool and re-probe the server **in place**.

        For a long-lived worker (the annotation-hub batch ingester holds one
        ``OcrModel`` across many documents): if the vLLM server restarts, the pooled
        connections go stale and its config (the context window) may change.  Calling
        this on a persistent :class:`~manuscribe.pipeline.errors.OcrUnavailableError`
        swaps in a fresh pool and
        re-reads ``context_len``/``concurrency`` from the new server *without* dropping
        the bundle the worker threads around — every existing reference stays valid.

        The new pool is built and probed first; only on success is the stale pool
        closed and its fields swapped in, so a failed reconnect leaves the existing
        bundle intact and usable.  ``base_url``/``model``/``request_timeout``/
        ``engine`` are preserved — the resolved engine is passed back through as the
        explicit choice, so a restart cannot flip the ingestion path (and the parsed
        shape of every document) out from under a worker that already chose it.
        Returns ``self`` so the call can be chained.

        Raises:
            OcrUnavailableError: if the server is still unreachable (the freshly built
                pool is closed on that path by ``load_ocr_model``; ``self`` is left
                untouched).
        """
        fresh = load_ocr_model(
            self.base_url, self.model, self.request_timeout, self.engine
        )
        self.close()  # tear down the stale pool only once the new one is up
        self.client = fresh.client
        self.context_len = fresh.context_len
        self.concurrency = fresh.concurrency
        self.request_timeout = fresh.request_timeout
        return self


def _resolve_base_url(base_url: str | None) -> str:
    """The vLLM endpoint root: the explicit arg, else ``MANUSCRIBE_VLLM_URL``, else the
    built-in default; trailing slash stripped so ``f"{base_url}/…"`` stays clean."""
    return (
        base_url or os.environ.get("MANUSCRIBE_VLLM_URL", _DEFAULT_BASE_URL)
    ).rstrip("/")


def _client_limits(workers: int) -> httpx.Limits:
    """Size the connection pool to the resolved OCR concurrency so a raised
    ``MANUSCRIBE_OCR_CONCURRENCY`` isn't capped below the worker count by httpx's
    default ``max_connections`` — the page pass issues that many POSTs at once over
    the single shared client.  ``workers`` is resolved once in ``load_ocr_model`` and
    stored on ``OcrModel.concurrency`` so the pool cap and the worker count can't
    drift apart."""
    return httpx.Limits(max_connections=workers, max_keepalive_connections=workers)


def load_ocr_model(
    base_url: str | None = None,
    model: str | None = None,
    timeout: float | None = None,
    engine: OcrEngine | None = None,
) -> OcrModel:
    """Open a client to the vLLM server and verify it is reachable.

    Args:
        base_url: OpenAI-compatible endpoint root.  Defaults to the
            ``MANUSCRIBE_VLLM_URL`` env var, then ``http://127.0.0.1:8000/v1``.
        model: Served model name.  Defaults to ``MANUSCRIBE_VLLM_MODEL``, then
            ``lightonocr``.
        timeout: Per-request timeout in seconds.  ``None`` (the default) resolves
            ``MANUSCRIBE_OCR_TIMEOUT``, then ``_DEFAULT_REQUEST_TIMEOUT_S``.
        engine: Which model's response the server returns.  ``None`` (the default)
            resolves ``MANUSCRIBE_OCR_ENGINE``, then the weights the ``/models``
            probe reports (``root``), then ``OcrEngine.LIGHTONOCR``.

    Raises:
        OcrUnavailableError: If the server is unreachable or unhealthy (the probe's
            ``httpx.HTTPError`` is preserved as ``__cause__``).  Callers that want to
            degrade gracefully (e.g. the integration fixture) catch this.
        ValueError: If ``MANUSCRIBE_OCR_ENGINE`` names no known engine.
    """
    base_url = _resolve_base_url(base_url)
    model = model or os.environ.get("MANUSCRIBE_VLLM_MODEL", _DEFAULT_MODEL)
    concurrency = _resolve_ocr_concurrency()
    request_timeout = timeout if timeout is not None else _resolve_request_timeout()
    # Resolved before the pool exists so a rejected MANUSCRIBE_OCR_ENGINE can't leak
    # one; the probed tier below has to wait for the probe it reads.
    engine = engine if engine is not None else _env_ocr_engine()
    client = httpx.Client(timeout=request_timeout, limits=_client_limits(concurrency))
    try:
        response = client.get(f"{base_url}/models", timeout=_resolve_health_timeout())
        response.raise_for_status()
    except httpx.HTTPError as exc:
        client.close()  # don't leak the pool when the probe fails
        raise OcrUnavailableError(
            f"vLLM server at {base_url} is unreachable or unhealthy"
        ) from exc
    # The probe doubles as the context-window and weights query (vLLM reports both
    # max_model_len and root in /models), so the truncation-retry budget and the
    # ingestion path match the live server with no extra round trip.  A non-JSON body
    # (a bare-200 mock / non-vLLM endpoint) falls back.
    try:
        payload: object = response.json()
    except ValueError:
        payload = None
    context_len = _resolve_context_len(_parse_server_context_len(payload))
    if engine is None:
        probed = _parse_server_engine(payload)
        engine = probed if probed is not None else OcrEngine.LIGHTONOCR
    _log.info(
        "OCR seam ready: base_url=%s model=%s engine=%s context_len=%d "
        "concurrency=%d request_timeout=%.1fs",
        base_url,
        model,
        engine.value,
        context_len,
        concurrency,
        request_timeout,
    )
    return OcrModel(
        client=client,
        base_url=base_url,
        model=model,
        context_len=context_len,
        concurrency=concurrency,
        request_timeout=request_timeout,
        engine=engine,
    )


def _env_ocr_engine() -> OcrEngine | None:
    """``MANUSCRIBE_OCR_ENGINE``, or ``None`` when unset so the caller falls through to
    the probed weights.  An unknown value raises rather than falling back: silently
    parsing a chandra server's div-tree as markdown would produce a wrong document,
    not a crash.  The probed ``root`` is the opposite case — an unrecognised one is a
    deployment naming weights we don't know, not an instruction we can't honour."""
    raw = os.environ.get("MANUSCRIBE_OCR_ENGINE")
    if raw is None:
        return None
    try:
        return OcrEngine(raw.strip().lower())
    except ValueError:
        accepted = ", ".join(e.value for e in OcrEngine)
        raise ValueError(
            f"MANUSCRIBE_OCR_ENGINE={raw!r} is not an OCR engine; expected one of: "
            f"{accepted}"
        ) from None


def _env_int(name: str, default: int) -> int:
    """Read a positive-int env var, defaulting (with a warning) on a bad value."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return max(1, int(raw))
    except ValueError:
        # A misconfigured deployment should be visible, not silently defaulted.
        warnings.warn(
            f"{name}={raw!r} is not an integer; falling back to {default}",
            stacklevel=3,  # past this helper to the real caller
        )
        return default


def _env_float(name: str, default: float) -> float:
    """Read a positive-float env var, defaulting (with a warning) on a bad value.

    The float analogue of ``_env_int`` for the timeout knobs.  Unlike ``_env_int``
    (which floors a too-small value at 1), a zero/negative timeout is a
    misconfiguration with no sane clamp, so it warns and falls back rather than
    coercing.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        value = float(raw)
    except ValueError:
        # A misconfigured deployment should be visible, not silently defaulted.
        warnings.warn(
            f"{name}={raw!r} is not a number; falling back to {default}",
            stacklevel=3,  # past this helper to the real caller
        )
        return default
    if value <= 0:
        warnings.warn(
            f"{name}={raw!r} must be positive; falling back to {default}",
            stacklevel=3,
        )
        return default
    return value


def _parse_server_context_len(payload: object) -> int | None:
    """Extract ``max_model_len`` from a vLLM ``/models`` response body, or ``None`` if
    the shape doesn't carry it (an older server, or a non-vLLM OpenAI-compatible
    endpoint) so the caller falls back to the env override / default.  vLLM reports it
    per served model under ``data[0]``."""
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        return None
    first = data[0]
    if not isinstance(first, dict):
        return None
    value = first.get("max_model_len")
    return value if isinstance(value, int) and value > 0 else None


def _parse_server_engine(payload: object) -> OcrEngine | None:
    """Infer the ingestion path from the weights a vLLM ``/models`` response names in
    ``data[0].root`` (the model path the server was launched with), or ``None`` when
    the body carries no ``root`` or names weights outside ``_ENGINE_BY_WEIGHTS``.

    Returning ``None`` rather than raising is deliberate: a fine-tune, a mirror or a
    locally staged checkpoint legitimately names nothing known, and such a deployment
    must keep working on the default (``MANUSCRIBE_OCR_ENGINE`` is its override).
    ``id`` is not consulted: ``run-server.sh`` pins the served name to ``lightonocr``
    whatever weights it loads, and a live server restarted onto chandra weights was
    observed still reporting ``id: lightonocr`` with only ``root`` moved.
    """
    if not isinstance(payload, dict):
        return None
    data = payload.get("data")
    if not isinstance(data, list) or not data:
        return None
    first = data[0]
    if not isinstance(first, dict):
        return None
    root = first.get("root")
    if not isinstance(root, str):
        return None
    return _ENGINE_BY_WEIGHTS.get(root.strip().rstrip("/").rsplit("/", 1)[-1].lower())


def _resolve_context_len(reported: int | None) -> int:
    """The server context window (the truncation-retry token budget): the
    ``MANUSCRIBE_VLLM_MAX_MODEL_LEN`` override wins, else the value the server reported
    via ``/models`` (``reported``), else the built-in default.  The override lets a
    deployment whose server can't report ``max_model_len`` still tune the budget."""
    if os.environ.get("MANUSCRIBE_VLLM_MAX_MODEL_LEN") is not None:
        return _env_int(
            "MANUSCRIBE_VLLM_MAX_MODEL_LEN",
            reported if reported is not None else _DEFAULT_MODEL_CONTEXT_LEN,
        )
    return reported if reported is not None else _DEFAULT_MODEL_CONTEXT_LEN


def _is_retryable_ocr_error(exc: httpx.HTTPError) -> bool:
    """Whether a failed page POST is worth re-issuing.

    Retryable: a connection-level blip (``httpx.NetworkError`` — connect refused/reset,
    a dropped read), a peer disconnect mid-response (``httpx.RemoteProtocolError``:
    "server disconnected without sending a complete response" — the canonical transient
    on a busy shared vLLM, and a *sibling* of ``NetworkError`` under ``TransportError``,
    not a subclass, so it must be named explicitly or it falls through), or a vLLM
    overload/gateway status (``_RETRYABLE_STATUS``).  All are idempotent under greedy
    decode — the page reproduces.  A *timeout* (``httpx.TimeoutException``:
    read/connect/pool) is excluded on purpose — it already spent the full per-request
    budget, so retrying re-spends it, and ``_ocr_pages`` relies on a wedged page
    failing *without* retry so the pool tears down promptly rather than after ~3× the
    timeout.  A 4xx (caller bug) is excluded too — it re-fails identically — as is a
    *client*-side ``LocalProtocolError``: that exclusion is why the check names
    ``RemoteProtocolError`` explicitly, not the shared ``ProtocolError`` base.
    """
    if isinstance(exc, (httpx.NetworkError, httpx.RemoteProtocolError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRYABLE_STATUS
    return False


def _retry_delay(exc: httpx.HTTPError, attempt: int) -> float:
    """Seconds to wait before the next attempt: honor a server-sent ``Retry-After`` on
    an overload status (so the client doesn't pile load back onto a busy server),
    capped by ``_MAX_RETRY_AFTER_S``; otherwise exponential backoff with jitter.

    The jitter matters under concurrency: without it, several pages that hit the same
    503/connection blip in lockstep sleep the *identical* backoff and stampede back
    onto the just-overloaded server together — the very thing the backoff exists to
    prevent.  A small random offset decorrelates their retries."""
    if isinstance(exc, httpx.HTTPStatusError):
        raw = exc.response.headers.get("Retry-After")
        if raw is not None:
            try:
                return min(max(0.0, float(raw)), _MAX_RETRY_AFTER_S)
            except ValueError:
                pass  # HTTP-date form (rare from vLLM) → fall back to backoff
    return _RETRY_BACKOFF_BASE_S * (2.0**attempt) + random.uniform(
        0, _RETRY_BACKOFF_BASE_S
    )


def _ocr_request_failure(exc: httpx.HTTPError, base_url: str) -> ManuscribeError:
    """Classify a failed page POST for the *worker's* retry policy (docs/embedding.rst).

    A non-retryable 4xx is the server rejecting the request — an oversized
    ``max_tokens``, a page the vision tower won't take, a model name that doesn't
    exist.  It reproduces on every lease, so surfacing it as the uncapped-retry
    :class:`~manuscribe.pipeline.errors.OcrUnavailableError` makes the worker
    re-render and re-send the whole document forever;
    :class:`~manuscribe.pipeline.errors.OcrResponseError`'s low retry cap turns it
    into a failed job instead.  408/429 are excluded: they are a timeout and a
    back-pressure hint,
    genuinely transient despite their 4xx class.
    """
    if (
        isinstance(exc, httpx.HTTPStatusError)
        and 400 <= exc.response.status_code < 500
        and exc.response.status_code not in _TRANSIENT_CLIENT_STATUS
    ):
        return OcrResponseError(
            f"OCR server at {base_url} rejected the request "
            f"(HTTP {exc.response.status_code})"
        )
    return OcrUnavailableError(f"OCR request to {base_url} failed")


def _request_ocr(encoded: str, ocr: OcrModel, max_new_tokens: int) -> httpx.Response:
    """POST one page to the chat endpoint, retrying transient failures.

    A connection-level blip or a retryable vLLM status (see ``_is_retryable_ocr_error``)
    is retried with backoff (``_retry_delay``) up to ``_MAX_OCR_RETRIES`` times; any
    other error — and a final exhausted retry — surfaces promptly (so a slow-timeout
    wedge isn't re-spent), classified by ``_ocr_request_failure`` into the retryable
    ``OcrUnavailableError`` or, for a request the server rejects deterministically,
    the capped-retry ``OcrResponseError``.
    """
    body = {
        "model": ocr.model,
        "temperature": 0.0,
        "max_tokens": max_new_tokens,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}"},
                    }
                ],
            }
        ],
    }
    for attempt in range(_MAX_OCR_RETRIES + 1):
        try:
            response = ocr.client.post(f"{ocr.base_url}/chat/completions", json=body)
            response.raise_for_status()
            return response
        except httpx.HTTPError as exc:
            if not _is_retryable_ocr_error(exc) or attempt >= _MAX_OCR_RETRIES:
                raise _ocr_request_failure(exc, ocr.base_url) from exc
            delay = _retry_delay(exc, attempt)
            _log.debug(
                "OCR request to %s failed (%s); retrying in %.2fs (attempt %d/%d)",
                ocr.base_url,
                exc,
                delay,
                attempt + 1,
                _MAX_OCR_RETRIES,
            )
            time.sleep(delay)
    raise AssertionError("unreachable: OCR retry loop exited without return/raise")


def _post_ocr_page(
    encoded: str, ocr: OcrModel, max_new_tokens: int
) -> tuple[str, str | None, int | None]:
    """One OCR request; returns ``(markdown, finish_reason, prompt_tokens)``.

    ``finish_reason`` is ``"length"`` when the generation hit ``max_new_tokens``
    (the page was truncated) and ``"stop"`` on a natural end; ``prompt_tokens`` (the
    image's token cost, from the response ``usage``) sizes a retry.  Either may be
    ``None`` for a server/mock that omits them — the caller then skips the retry.
    """
    response = _request_ocr(encoded, ocr, max_new_tokens)
    payload = response.json()
    try:
        choice = payload["choices"][0]
        content = choice["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        # TypeError covers a null-valued key ("choices": null -> None[0]), not just
        # a missing one, so a malformed shape always surfaces as this clear error.
        raise OcrResponseError(f"unexpected OCR response shape: {payload}") from exc
    finish_reason = choice.get("finish_reason")
    usage = payload.get("usage")
    prompt_tokens = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    # A degenerate page yields null content; return "" (as the former in-process
    # decode did) rather than tripping the str return contract.  A non-string,
    # non-null content is a structurally different response (e.g. OpenAI content
    # parts) the pipeline can't consume — fail loudly rather than silently drop the
    # page's text as empty.
    if content is None:
        return "", finish_reason, prompt_tokens
    if not isinstance(content, str):
        raise OcrResponseError(f"unexpected OCR content type: {payload}")
    return content, finish_reason, prompt_tokens


def _first_pass_new_tokens(context_len: int) -> int:
    """The first pass's ``max_tokens`` for a server window of ``context_len``."""
    return context_len // _FIRST_PASS_WINDOW_SHARE


def _collapsed_len(content: str) -> int:
    """Length of ``content`` with decode-loop element repeats collapsed out."""
    return len(_collapse_repeated_elements(content, _ELEMENT_RE))


def _looks_like_decode_loop(content: str) -> bool:
    """Whether a truncated response is a decode repetition loop rather than dense
    content that legitimately filled the budget (see ``_DECODE_LOOP_SHRINK_RATIO``)."""
    if not content:
        return False
    return _collapsed_len(content) <= len(content) * _DECODE_LOOP_SHRINK_RATIO


def _decode_loop_onset(content: str) -> int | None:
    """Character offset in ``content`` where its decode-loop repeat run begins,
    or ``None`` when there is nothing worth recovering ahead of it.

    Walks the same ``_ELEMENT_RE`` matches ``_looks_like_decode_loop`` collapses
    to decide *whether* a response is a loop, but reports *where* an
    over-threshold run of identical adjacent elements starts instead of
    collapsing it — generalising to any repeated unit's shape or length, since
    it is driven entirely by what actually repeats in this response.

    A truncated response can carry more than one over-threshold run — e.g. a
    short-lived repeated table fragment followed, after more real content, by
    the much larger run that actually exhausted the token budget. Truncation
    happens where generation stopped, so the run that explains it is the one
    nearest the end of ``content``, not the first one encountered; among every
    qualifying run this picks the *last* one found scanning left to right.
    Since ``_ELEMENT_RE`` matches never overlap, each run starts strictly after
    the previous one ends, so the last qualifying run is also the one whose
    matches reach furthest toward the end of ``content``.

    Returns ``None`` both when no qualifying run exists (``content`` isn't a
    decode loop by this measure) and when the chosen run's onset is closer to
    the start of ``content`` than one instance of its repeated unit is long —
    i.e. under one full repeat separates "the start of the response" from "the
    loop", too little to call it real content distinct from the loop's own
    noise.
    """
    matches = list(_ELEMENT_RE.finditer(content))
    i = 0
    chosen: re.Match[str] | None = None
    while i < len(matches):
        key = matches[i].group()
        j = i + 1
        while j < len(matches) and matches[j].group() == key:
            j += 1
        if j - i > _MAX_IDENTICAL_ELEMENT_RUN:
            chosen = matches[i]
        i = j
    if chosen is None:
        return None
    onset = chosen.start()
    return onset if onset >= len(chosen.group()) else None


def _decode_loop_retry_budget(onset: int, content: str, first_pass_budget: int) -> int:
    """Token budget for a bounded decode-loop retry.

    Estimates a chars-per-token rate from the first pass's own budget vs. the
    truncated response it produced (the only calibration available without a
    real tokenizer — the response is what actually cost that many tokens),
    applies it to ``onset`` to estimate the tokens needed to reach the loop,
    and adds a small fixed headroom to finish the interrupted element.  The
    caller caps the result against the uncapped full-window retry budget.
    """
    chars_per_token = len(content) / first_pass_budget
    onset_tokens = round(onset / chars_per_token)
    return onset_tokens + _DECODE_LOOP_RETRY_HEADROOM_TOKENS


def _encode_png(image: Image.Image) -> str:
    """``image`` as the base64 PNG payload of an OCR request."""
    buffer = io.BytesIO()
    # compress_level=1 over the default 6: the upload destination is loopback
    # (127.0.0.1 -> vLLM), so zlib effort buys no transfer time but ~2x the encode
    # cost, which is GIL-bound across the concurrent _ocr_pages workers.  PNG is
    # lossless, so the server decodes pixel-identical input and the OCR is unchanged.
    image.save(buffer, format="PNG", compress_level=1)
    return base64.b64encode(buffer.getvalue()).decode()


def _ocr_line(image: Image.Image, ocr: OcrModel, max_new_tokens: int) -> str:
    """OCR one text-line crop: a single request, its response kept as-is.

    Unlike :func:`_ocr_page` there is no retry on ``finish_reason == "length"``:
    a single line that fills a small budget is a decode loop, not a dense page
    with a tail worth recovering, and a full-window retry would only spend the
    request timeout reproducing it."""
    return _post_ocr_page(_encode_png(image), ocr, max_new_tokens)[0]


def _ocr_page(
    image: Image.Image, ocr: OcrModel, max_new_tokens: int | None = None
) -> str:
    """OCR a single page image via the vLLM chat endpoint, returning the model's
    raw response text (LightOnOCR markdown, or chandra's div-tree — see
    ``OcrModel.engine``; the request is the same for both).

    Greedy (``temperature=0``) so the result is the most-likely transcription and
    reproducible run-to-run, matching the former in-process decode.  The model
    ignores any text prompt, so the request carries only the image.

    A page dense enough to exceed ``max_new_tokens`` (a large table plus prose)
    truncates mid-output, dropping the rest of the table and everything after it.
    On that signal (``finish_reason == "length"``) the page is re-OCR'd once with
    the entire remaining context window — greedy decode reproduces the prefix and
    continues past the cut.  But truncation is also what a decode loop (the model
    repeating one fragment until the budget runs out) looks like, and a re-roll at
    the same greedy temperature reproduces the loop, so a full-window retry would
    only raise the odds of burning the request timeout on a reproduced loop.  When
    the loop consumes (nearly) the whole response (``_decode_loop_onset`` finds no
    real content ahead of it), the retry is declined outright and the truncated
    first pass is kept.  When the loop clearly starts partway through — real
    content first, then the loop — one retry is still sent, but at a budget
    bounded to roughly "reach the onset and finish the element"
    (``_decode_loop_retry_budget``), not the full window, so recovering the tail
    carries only a bounded timeout risk rather than the dense-page retry's.  If
    even that retry times out (see below) or comes back degenerate (empty/shorter
    than the first response, once decode-loop repeats are collapsed out of both),
    the best-effort truncated text is kept rather than dropped.

    ``max_new_tokens`` defaults to the window's share (``_first_pass_new_tokens``).
    """
    budget = (
        _first_pass_new_tokens(ocr.context_len)
        if max_new_tokens is None
        else max_new_tokens
    )
    encoded = _encode_png(image)
    content, finish_reason, prompt_tokens = _post_ocr_page(encoded, ocr, budget)
    if finish_reason != "length" or prompt_tokens is None:
        return content
    full_window_budget = ocr.context_len - prompt_tokens - _CONTEXT_SAFETY_MARGIN
    if _looks_like_decode_loop(content):
        onset = _decode_loop_onset(content)
        if onset is None:
            _log.debug("page truncated in an unbounded decode loop; declining retry")
            return content
        retry_budget = min(
            _decode_loop_retry_budget(onset, content, budget), full_window_budget
        )
    else:
        retry_budget = full_window_budget
    if retry_budget <= budget:
        return content
    _log.info(
        "page truncated (finish_reason=length); re-OCRing with budget %d (first "
        "pass was %d)",
        retry_budget,
        budget,
    )
    try:
        retried, _, _ = _post_ocr_page(encoded, ocr, retry_budget)
    except OcrUnavailableError:
        _log.debug("length-retry failed; keeping truncated first pass", exc_info=True)
        # The retry's budget can be several times the first pass's, on the same
        # fixed request_timeout — so a page whose first pass was merely slow (not
        # looping) can time out here where it would have finished at the smaller
        # budget.  _request_ocr already reclassifies that httpx.TimeoutException
        # into this typed error, so there is no raw timeout to catch directly.
        # Falling back to the truncated-but-real first pass degrades this one page
        # instead of aborting the whole document.
        return content
    return retried if _collapsed_len(retried) >= _collapsed_len(content) else content


def _resolve_ocr_concurrency() -> int:
    return _env_int("MANUSCRIBE_OCR_CONCURRENCY", _DEFAULT_OCR_CONCURRENCY)


def _resolve_request_timeout() -> float:
    return _env_float("MANUSCRIBE_OCR_TIMEOUT", _DEFAULT_REQUEST_TIMEOUT_S)


def _resolve_health_timeout() -> float:
    return _env_float("MANUSCRIBE_OCR_HEALTH_TIMEOUT", _DEFAULT_HEALTH_TIMEOUT_S)


def _ocr_pages(
    images: list[Image.Image],
    ocr: OcrModel,
    max_new_tokens: int | None = None,
    concurrency: int | None = None,
    on_page_done: Callable[[int, int], None] | None = None,
) -> list[str]:
    """OCR page images via the vLLM server, returning their raw responses in page
    order.

    Requests are issued with up to ``concurrency`` in flight at once (``None`` ->
    ``ocr.concurrency``, the value resolved once at ``load_ocr_model`` time and used to
    size the httpx pool — so the worker count and the pool cap stay in lock-step; an
    explicit value is floored at 1, so ``concurrency=0`` means serial, not "use the
    default") over the shared, thread-safe ``httpx.Client``.  Per-page OCR is
    independent, so results are gathered back in input order and the page↔image
    alignment the pipeline depends on is preserved.

    On a per-page error, the failing page's exception propagates and the pool is torn
    down without waiting on still-running siblings (queued requests are cancelled), so
    one quick failure can't be stalled for minutes behind a slow sibling near the long
    per-request timeout.  This needs ``wait(..., FIRST_EXCEPTION)`` rather than
    ``[f.result() for f in futures]`` — the latter blocks in *submission* order, so a
    fast failure on a late page would wait out an earlier slow page first.

    :param on_page_done: Called as ``on_page_done(completed, total)`` from whichever
        worker thread finishes a page, after each page that OCRs successfully — never
        for one that raises. Fires from inside the submitted task, not from the
        ``wait`` loop above, so it never changes the fast-fail behaviour; the caller
        is responsible for making it thread-safe against concurrent calls.

    Output is semantically equivalent to the serial path but not byte-identical
    across runs: continuous batching means batch composition now varies with
    request timing, jittering the low-order bits (mostly figure bbox digits).  The
    acceptance gate is substring/structural for exactly this reason — see
    ``spike_results/vllm_determinism.md``.
    """
    if not images:
        return []
    limit = ocr.concurrency if concurrency is None else max(1, concurrency)
    total = len(images)
    lock = threading.Lock()
    completed = 0

    def ocr_one(img: Image.Image) -> str:
        result = _ocr_page(img, ocr, max_new_tokens)
        if on_page_done is not None:
            nonlocal completed
            with lock:
                completed += 1
                done_count = completed
            on_page_done(done_count, total)
        return result

    pool = ThreadPoolExecutor(max_workers=min(limit, len(images)))
    try:
        futures = [pool.submit(ocr_one, img) for img in images]
        done, _ = wait(futures, return_when=FIRST_EXCEPTION)
        for future in futures:
            # Only completed futures are inspected (.exception()/.result() on a
            # still-running one would block, re-defeating the fast-fail); the first
            # failure in submission order is re-raised deterministically.
            exc = future.exception() if future in done else None
            if exc is not None:
                raise exc
        # No failure ⇒ FIRST_EXCEPTION returned only once *all* completed, so these
        # .result() calls don't block.
        return [future.result() for future in futures]
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
