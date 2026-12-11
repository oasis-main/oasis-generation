"""POST /v1/chat/panel: the O-X AI model panel (one prompt, 2..N models in parallel).

Design: oasis-cloud .swarm/OX_AI_MODEL_PANEL_DESIGN.md (beta plan phase 3 step 7,
decisions D8, D11, D12).

One request carries N models. The gateway runs N upstream calls in parallel and
sends ONE SSE stream. Every frame of model i is a normal browser-stream frame
(BROWSER_STREAM_CONTRACT.md) plus `panel_id` and `panel_index`; each model has
its own request_id and its own seq from 0. Two panel frames frame the stream:
`panel_start` (first) and `panel_done` (last).

The gateway has no price table and no month charges, so it does not price the
panel. oasis-auth POST /capability/panel_token checks the spend cap against the
whole panel and signs a 180 s capability token with a `panel` claim:
{"models": [...], "input_tokens": {model: n}, "max_tokens": {model: n}, "estimate_credits": "x"}.
This route runs only with such a token, only the models in the claim, only a
prompt whose input count for each model is not larger than the count auth
priced, and each panel token only one time. All these checks happen before the
first upstream call.

Input count (Mike, 2026-12-09): the browser first calls POST /v1/chat/panel/count.
The gateway counts the input tokens of each model (token_count.py: Bedrock
CountTokens for Claude, else a labeled estimate) and auth prices exactly those
counts. This route counts again and refuses a larger count (403
panel_grant_mismatch). A count that fails refuses the panel (503
token_count_unavailable): fail closed.

Hard stop on output (Mike, 2026-12-08): auth prices max_tokens[model] output
tokens for each model at that model's own output rate, and this route sends
exactly that value upstream as the output limit. The value may not be larger
than the model's catalog default (CatalogEntry.default_max_tokens). So the
output cost of a panel cannot pass the estimate that passed the cap check.

Retry (P10): a model that fails before it sends any content, and whose failed
call billed zero tokens, is called one more time (frames carry attempt=2 and
retried_after=<error code>). A second failure is sent as the model's error
frame. A zero-token failure costs nothing, so the retry keeps the hard stop.

Billing: one usage event for each upstream call (status ok / error / stopped),
with `panel_id` and `panel_index`. Every response is billed, chosen or not.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

import anyio

from .catalog import CatalogEntry

MIN_MODELS = 2
PANEL_LIMIT_DEFAULT = 4
PANEL_LIMIT_BY_TIER = {"max": 10}
PAID_TIERS = frozenset({"payg", "personal", "pro", "max"})

def panel_limit(tier: str) -> int:
    if tier not in PAID_TIERS:
        return 0
    return PANEL_LIMIT_BY_TIER.get(tier, PANEL_LIMIT_DEFAULT)


class PanelGrants:
    """Panel-token jti values already used. In memory: correct for one gateway
    task (the beta). Entries are kept until the token expiry (plus a margin)."""

    def __init__(self, clock: Callable[[], float] = time.time):
        self._clock = clock
        self._used: dict[str, float] = {}
        self._lock = threading.Lock()

    def use(self, jti: str, exp: int) -> bool:
        """Mark `jti` used. False when it was already used."""
        now = self._clock()
        with self._lock:
            for j in [j for j, t in self._used.items() if t <= now]:
                del self._used[j]
            if jti in self._used:
                return False
            self._used[jti] = max(float(exp), now) + 120
            return True


def parse_count_body(body, ApiError) -> tuple[list[str], list[dict]]:
    """POST /v1/chat/panel/count: {"models": [..], "messages": [..]}."""
    from .browser_stream import _ROLES

    if not isinstance(body, dict):
        raise ApiError(400, "bad_request", "body must be a JSON object")
    models, messages = body.get("models"), body.get("messages")
    if not isinstance(models, list) or not all(isinstance(m, str) and m for m in models):
        raise ApiError(400, "bad_request", "models must be a list of model ids")
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "bad_request", "messages must be a non-empty list")
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in _ROLES:
            raise ApiError(400, "bad_request", f"each message needs a role in {list(_ROLES)}")
    return list(models), messages


def check_size(claims: dict, models: list[str], ApiError) -> None:
    limit = panel_limit(claims.get("tier", ""))
    if limit == 0:
        raise ApiError(402, "panel_requires_paid_plan", "the model panel is on paid plans only")
    if len(set(models)) != len(models) or not MIN_MODELS <= len(models) <= limit:
        raise ApiError(400, "panel_size", f"a panel has {MIN_MODELS} to {limit} different models on this plan",
                       extra={"min_models": MIN_MODELS, "max_models": limit})


@dataclass
class PanelRequest:
    models: list[str]
    messages: list[dict]
    client_request_id: str
    # model id -> the reasoning_effort the user set for it. A model that is not
    # a key runs at its profile default.
    reasoning_effort: dict[str, str] = field(default_factory=dict)


def parse_efforts(value, models: list[str], ApiError) -> dict[str, str]:
    """`reasoning_effort` of a panel: one string (the same level for every
    model; every model must accept it) or an object {model id: level} for
    some of the models."""
    from .browser_stream import parse_effort

    if value is None:
        return {}
    if isinstance(value, dict):
        if not set(value) <= set(models):
            raise ApiError(400, "bad_request", "reasoning_effort names a model that is not in the panel")
        return {m: lv for m, v in value.items() if (lv := parse_effort(v)) is not None}
    level = parse_effort(value)
    return {m: level for m in models}


def parse_body(body, ApiError) -> PanelRequest:
    from .browser_stream import MAX_CLIENT_REQUEST_ID, _ROLES

    if not isinstance(body, dict):
        raise ApiError(400, "bad_request", "body must be a JSON object")
    models, messages, crid = body.get("models"), body.get("messages"), body.get("client_request_id")
    if not isinstance(models, list) or not all(isinstance(m, str) and m for m in models):
        raise ApiError(400, "bad_request", "models must be a list of model ids")
    if body.get("tools"):
        raise ApiError(400, "bad_request", "a panel turn takes no tools")
    if not isinstance(messages, list) or not messages:
        raise ApiError(400, "bad_request", "messages must be a non-empty list")
    for msg in messages:
        if not isinstance(msg, dict) or msg.get("role") not in _ROLES:
            raise ApiError(400, "bad_request", f"each message needs a role in {list(_ROLES)}")
    if not isinstance(crid, str) or not crid or len(crid) > MAX_CLIENT_REQUEST_ID:
        raise ApiError(400, "bad_request", "client_request_id is required (a uuid)")
    return PanelRequest(list(models), messages, crid,
                        parse_efforts(body.get("reasoning_effort"), list(models), ApiError))


def check_grant(claims: dict, req: PanelRequest, ApiError) -> None:
    """The size rule and the auth grant. Raises ApiError; marks nothing used."""
    check_size(claims, req.models, ApiError)
    grant = claims.get("panel")
    if not isinstance(grant, dict):
        raise ApiError(403, "panel_grant_required",
                       "a panel needs a panel token from oasis-auth POST /capability/panel_token")
    granted = grant.get("models")
    if not isinstance(granted, list) or sorted(granted) != sorted(req.models):
        raise ApiError(403, "panel_grant_mismatch", "the models are not the models of the panel token")
    priced = grant.get("input_tokens")
    if (not isinstance(priced, dict) or sorted(priced) != sorted(req.models)
            or not all(type(v) is int and v >= 0 for v in priced.values())):
        raise ApiError(403, "panel_grant_mismatch", "the panel token has no input count for each model")


def check_counts(claims: dict, counts: dict, ApiError) -> None:
    """Each model's input count now must not be larger than the count auth priced."""
    priced = claims["panel"]["input_tokens"]
    for model, c in counts.items():
        if c.input_tokens > priced[model]:
            raise ApiError(403, "panel_grant_mismatch",
                           f"the prompt is larger than the panel token was priced for ({model})")


def output_limits(claims: dict, entries: list[CatalogEntry], ApiError) -> dict[str, int]:
    """max_tokens for each model from the panel claim. Each value must be an
    integer from 1 to the model's catalog default output limit."""
    limits = (claims.get("panel") or {}).get("max_tokens")
    if not isinstance(limits, dict):
        raise ApiError(403, "panel_grant_mismatch", "the panel token has no output limit for each model")
    out: dict[str, int] = {}
    for e in entries:
        v = limits.get(e.public_id)
        if type(v) is not int or not 1 <= v <= e.default_max_tokens():
            raise ApiError(403, "panel_grant_mismatch",
                           f"the output limit for {e.public_id} must be 1 to {e.default_max_tokens()}")
        out[e.public_id] = v
    return out


def _panel_frame(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def new_panel_id() -> str:
    return f"pnl_{uuid.uuid4().hex}"


_END = object()


def _error_code(frame: bytes) -> str:
    try:
        data = frame.split(b"\ndata: ", 1)[1].split(b"\n", 1)[0]
        return str(json.loads(data).get("code") or "error")
    except (IndexError, ValueError, AttributeError):
        return "error"


async def panel_session(
    *, rt, settings, entries: list[CatalogEntry], req: PanelRequest, claims: dict, panel_id: str,
    stream_session: Callable[..., AsyncIterator[bytes]], new_request_id: Callable[[], str],
    served_by: Callable[[CatalogEntry], str], max_tokens: dict[str, int],
) -> AsyncIterator[bytes]:
    """The multiplexed SSE body. Closing it (client disconnect, Stop) cancels every model."""
    from .browser_stream import StreamRequest

    n = len(entries)
    request_ids = [new_request_id() for _ in entries]
    queue: asyncio.Queue = asyncio.Queue()
    outcome = ["error"] * n

    async def pump(i: int) -> None:
        e = entries[i]
        rid = request_ids[i]
        attempt, retried_after = 1, None
        try:
            while True:
                report: dict = {}
                fx: dict = {"panel_id": panel_id, "panel_index": i}
                mx: dict = {"panel_id": panel_id, "panel_index": i, "panel_size": n}
                if attempt > 1:
                    fx.update(attempt=attempt, retried_after=retried_after)
                    mx.update(attempt=attempt, retried_after=retried_after)
                gen = stream_session(
                    rt=rt, settings=settings, entry=e,
                    req=StreamRequest(e.public_id, req.messages, [], req.client_request_id,
                                      req.reasoning_effort.get(e.public_id)),
                    claims=claims, request_id=rid, release=False, frame_extra=fx, meter_extra=mx,
                    max_tokens=max_tokens[e.public_id], report=report,
                )
                held: list[bytes] = []  # start (+ error) while the call has sent no content
                streaming, err = False, None
                try:
                    async for b in gen:
                        if not streaming:
                            if b.startswith(b"event: start"):
                                held.append(b)
                                continue
                            if b.startswith(b"event: error") and attempt == 1:
                                held.append(b)
                                err = _error_code(b)
                                continue
                            streaming = True
                            for h in held:
                                await queue.put(h)
                            held = []
                        if b.startswith(b"event: done"):
                            outcome[i] = "ok"
                        await queue.put(b)
                finally:
                    # A model cancelled while its frame waits in the queue: close it,
                    # so its own `finally` bills it as stopped.
                    with anyio.CancelScope(shield=True):
                        await gen.aclose()
                if not streaming and err is not None and report.get("billed_tokens") == 0:
                    attempt, retried_after, rid = 2, err, new_request_id()
                    continue
                for h in held:
                    await queue.put(h)
                return
        finally:
            queue.put_nowait(_END)

    tasks: list[asyncio.Task] = []
    try:
        yield _panel_frame("panel_start", {
            "panel_id": panel_id,
            "responses": [{"panel_index": i, "model": e.public_id, "provider": e.provider,
                           "served_by": served_by(e), "request_id": rid,
                           "max_tokens": max_tokens[e.public_id]}
                          for i, (e, rid) in enumerate(zip(entries, request_ids))],
        })
        tasks = [asyncio.create_task(pump(i)) for i in range(n)]
        remaining = len(tasks)
        while remaining:
            item = await queue.get()
            if item is _END:
                remaining -= 1
                continue
            yield item
        ok = sum(1 for o in outcome if o == "ok")
        yield _panel_frame("panel_done", {"panel_id": panel_id, "ok": ok, "failed": n - ok})
    finally:
        with anyio.CancelScope(shield=True):
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
        rt.release(claims["sub"], req.client_request_id)
