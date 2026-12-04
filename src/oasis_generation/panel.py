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
whole panel and signs a 120 s capability token with a `panel` claim:
{"models": [...], "prompt_tokens": n, "estimate_credits": "x"}. This route runs
only with such a token, only the models in the claim, only a prompt about the
size the claim was priced for, and each panel token only one time. All these
checks happen before the first upstream call.

Billing: one usage event for each model (status ok / error / stopped), with
`panel_id` and `panel_index`. Every response is billed, chosen or not.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

import anyio

from .catalog import CatalogEntry

MIN_MODELS = 2
PANEL_LIMIT_DEFAULT = 4
PANEL_LIMIT_BY_TIER = {"max": 10}
PAID_TIERS = frozenset({"payg", "personal", "pro", "max"})
# The prompt may be this much larger than the size auth priced (4 chars per
# token on both sides; the browser counts the same JSON).
PROMPT_SLACK_RATIO = 1.25
PROMPT_SLACK_TOKENS = 1000

# Model id prefix -> the lab that made the model (provenance for the export
# to O-X Scientific; not the host, which is `served_by`).
_PROVIDERS = (
    ("claude-", "anthropic"), ("gpt-", "openai"), ("o1", "openai"), ("o3", "openai"), ("o4", "openai"),
    ("glm-", "zhipu"), ("gemini-", "google"), ("gemma", "google"), ("llama", "meta"),
    ("mistral", "mistral"), ("deepseek", "deepseek"), ("qwen", "alibaba"), ("kimi", "moonshot"),
)


def provider_of(model: str) -> str:
    m = model.lower()
    for prefix, lab in _PROVIDERS:
        if m.startswith(prefix):
            return lab
    return "unknown"


def panel_limit(tier: str) -> int:
    if tier not in PAID_TIERS:
        return 0
    return PANEL_LIMIT_BY_TIER.get(tier, PANEL_LIMIT_DEFAULT)


def estimate_prompt_tokens(messages: list) -> int:
    """The same count the browser sends to auth: JSON characters / 4, rounded up."""
    return (len(json.dumps(messages, separators=(",", ":"), ensure_ascii=False)) + 3) // 4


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


@dataclass
class PanelRequest:
    models: list[str]
    messages: list[dict]
    client_request_id: str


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
    return PanelRequest(list(models), messages, crid)


def check_grant(claims: dict, req: PanelRequest, ApiError) -> None:
    """The size rule and the auth grant. Raises ApiError; marks nothing used."""
    limit = panel_limit(claims.get("tier", ""))
    if limit == 0:
        raise ApiError(402, "panel_requires_paid_plan", "the model panel is on paid plans only")
    if len(set(req.models)) != len(req.models) or not MIN_MODELS <= len(req.models) <= limit:
        raise ApiError(400, "panel_size", f"a panel has {MIN_MODELS} to {limit} different models on this plan",
                       extra={"min_models": MIN_MODELS, "max_models": limit})
    grant = claims.get("panel")
    if not isinstance(grant, dict):
        raise ApiError(403, "panel_grant_required",
                       "a panel needs a panel token from oasis-auth POST /capability/panel_token")
    granted = grant.get("models")
    if not isinstance(granted, list) or sorted(granted) != sorted(req.models):
        raise ApiError(403, "panel_grant_mismatch", "the models are not the models of the panel token")
    priced = grant.get("prompt_tokens")
    if type(priced) is not int:
        raise ApiError(403, "panel_grant_mismatch", "the panel token has no prompt size")
    if estimate_prompt_tokens(req.messages) > priced * PROMPT_SLACK_RATIO + PROMPT_SLACK_TOKENS:
        raise ApiError(403, "panel_grant_mismatch", "the prompt is larger than the panel token was priced for")


def _panel_frame(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def new_panel_id() -> str:
    return f"pnl_{uuid.uuid4().hex}"


_END = object()


async def panel_session(
    *, rt, settings, entries: list[CatalogEntry], req: PanelRequest, claims: dict, panel_id: str,
    stream_session: Callable[..., AsyncIterator[bytes]], new_request_id: Callable[[], str],
    served_by: Callable[[CatalogEntry], str],
) -> AsyncIterator[bytes]:
    """The multiplexed SSE body. Closing it (client disconnect, Stop) cancels every model."""
    from .browser_stream import StreamRequest

    request_ids = [new_request_id() for _ in entries]
    gens = [
        stream_session(
            rt=rt, settings=settings, entry=e,
            req=StreamRequest(e.public_id, req.messages, [], req.client_request_id),
            claims=claims, request_id=rid, release=False,
            frame_extra={"panel_id": panel_id, "panel_index": i},
            meter_extra={"panel_id": panel_id, "panel_index": i, "panel_size": len(entries)},
        )
        for i, (e, rid) in enumerate(zip(entries, request_ids))
    ]
    queue: asyncio.Queue = asyncio.Queue()
    outcome = ["error"] * len(gens)

    async def pump(i: int, gen: AsyncIterator[bytes]) -> None:
        try:
            async for b in gen:
                if b.startswith(b"event: done"):
                    outcome[i] = "ok"
                await queue.put(b)
        finally:
            # A model cancelled while its frame waits in the queue: close it, so its
            # own `finally` bills it as stopped.
            with anyio.CancelScope(shield=True):
                await gen.aclose()
            queue.put_nowait(_END)

    tasks: list[asyncio.Task] = []
    try:
        yield _panel_frame("panel_start", {
            "panel_id": panel_id,
            "responses": [{"panel_index": i, "model": e.public_id, "provider": provider_of(e.public_id),
                           "served_by": served_by(e), "request_id": rid}
                          for i, (e, rid) in enumerate(zip(entries, request_ids))],
        })
        tasks = [asyncio.create_task(pump(i, g)) for i, g in enumerate(gens)]
        remaining = len(tasks)
        while remaining:
            item = await queue.get()
            if item is _END:
                remaining -= 1
                continue
            yield item
        ok = sum(1 for o in outcome if o == "ok")
        yield _panel_frame("panel_done", {"panel_id": panel_id, "ok": ok, "failed": len(gens) - ok})
    finally:
        with anyio.CancelScope(shield=True):
            for t in tasks:
                t.cancel()
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=True)
            for g in gens if not tasks else []:
                await g.aclose()
        rt.release(claims["sub"], req.client_request_id)
