"""Input-token counts for the model panel's cap check (decided 2026-12-09: no
4-characters-per-token estimate where a real count exists).

Claude on Bedrock (provider "anthropic", backend "bedrock"): a real count, in
this order:
  1. bedrock-runtime CountTokens (boto3 `count_tokens`), Converse input with the
     same messages and system blocks as the real call, model = the foundation
     model id (the upstream inference profile id without its geography prefix).
     IAM: bedrock:CountTokens.
  2. When bedrock-runtime answers that the model does not support CountTokens
     (AWS: some Claude models offered only through cross-Region inference), the
     Anthropic count_tokens route on bedrock-mantle:
     POST https://bedrock-mantle.<region>.api.aws/anthropic/v1/messages/count_tokens
     (SigV4, service "bedrock-mantle"). IAM: bedrock-mantle:CountTokens.
  CountTokens has no charge (AWS user guide, "count-tokens").

A Claude model that AWS cannot count on either route names a sister model in the
catalog (`count_with`, for example Sonnet 5.5 and Haiku 5.5 -> Opus 5.5). The
count is then the sister's count (same order: runtime, then mantle), and the
method label says so: "<method>_via_<sister>", for example
"bedrock_mantle_count_tokens_via_opus_5_5". This is exact only when the two
models share a tokenizer: checked for the 5.5 models on 2026-12-09 (the Opus 5.5
count equals the billed Converse inputTokens of all three). Re-check it for each
new model that gets a `count_with`. A sister that is missing, disabled, not
Claude on Bedrock, or itself counted through a sister is refused (fail closed).

Every other model has no server count (dev probe 2026-12-09: bedrock-runtime
CountTokens "doesn't support counting tokens"; mantle /openai/v1/responses/
input_tokens HTTP 405). A model with a catalog `local_tokenizer` is counted in the
gateway (local_tokens.py: methods tiktoken_o200k, hf_tokenizer,
tokenizer_approx). The labeled estimate (method "estimate": the JSON characters
of the messages / 4, then x 1.25 + 1,000) is the last fall back: a model with no
local tokenizer, a tokenizer file missing from the image, or a non-text part.
These models never had a server count, so a local fault gives the estimate, not
a 503.

Gemini on Vertex AI (backend "vertex"): a real count from Vertex countTokens
(vertex.count_tokens; no charge), method "vertex_count_tokens". It equals the
billed promptTokenCount for Gemini 3.x. For Gemini 4 the billed count is higher
by a fixed part and 5 tokens per content (dev probe 2026-12-10), so the catalog
holds that overhead (`count_fixed`, `count_per_message`) and the method is
"vertex_count_tokens_calibrated". Fail closed like Claude: no estimate.

Fail closed: a count error (access denied, throttling, network, a content block
that the Anthropic route cannot take) raises CountUnavailable, and the panel is
refused (503 token_count_unavailable). There is no silent fall back to the
estimate for a model that has a real counter.

The panel route (`/v1/chat/panel`) counts again and refuses a model whose count is
larger than the count that auth priced. A count made by the count route is kept
for COUNT_CACHE_TTL_S (key: model + SHA-256 of the messages), so the second count
is usually free of an AWS call on the same gateway task.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from . import local_tokens
from .catalog import CatalogEntry

log = logging.getLogger(__name__)

METHOD_BEDROCK = "bedrock_count_tokens"
METHOD_MANTLE = "bedrock_mantle_count_tokens"
METHOD_VERTEX = "vertex_count_tokens"
METHOD_VERTEX_CALIBRATED = "vertex_count_tokens_calibrated"
METHOD_ESTIMATE = "estimate"
ESTIMATE_SLACK_RATIO = 1.25
ESTIMATE_SLACK_TOKENS = 1000
COUNT_CACHE_TTL_S = 300
_GEO_PREFIXES = ("us.", "eu.", "apac.", "global.", "jp.", "au.", "ca.", "us-gov.")
_UNSUPPORTED_HINTS = ("does not support", "doesn't support", "not supported", "unsupported")


class CountUnavailable(Exception):
    """A real count was needed and could not be made."""


@dataclass(frozen=True)
class TokenCount:
    model: str
    input_tokens: int
    method: str


def _claude_on_bedrock(entry: CatalogEntry) -> bool:
    return entry.provider == "anthropic" and entry.backend == "bedrock"


def _vertex_server_count(entry: CatalogEntry) -> bool:
    """Gemini on Vertex has countTokens. An open model that Google hosts there
    (Gemma: countTokens answers 404) has a local tokenizer rule instead."""
    return entry.backend == "vertex" and not entry.local_tokenizer


def has_real_count(entry: CatalogEntry) -> bool:
    """A server count exists: Claude on Bedrock (CountTokens) or Gemini on Vertex (countTokens)."""
    return _claude_on_bedrock(entry) or _vertex_server_count(entry)


def count_route(entry: CatalogEntry) -> CatalogEntry:
    """The catalog entry whose CountTokens route counts `entry`: the entry itself,
    or its `count_with` sister. Raises CountUnavailable for a bad sister."""
    if not entry.count_with:
        return entry
    from .catalog import resolve

    sister = resolve(entry.count_with)
    if sister is None or not _claude_on_bedrock(sister) or sister.count_with or sister.public_id == entry.public_id:
        raise CountUnavailable(f"{entry.public_id}: count_with {entry.count_with!r} is not a countable model")
    return sister


def via_label(method: str, sister: CatalogEntry) -> str:
    """bedrock_count_tokens + claude-opus-5-5 -> bedrock_count_tokens_via_opus_5_5."""
    name = sister.public_id.removeprefix("claude-")
    return f"{method}_via_" + "".join(c if c.isalnum() else "_" for c in name)


def foundation_id(upstream_id: str) -> str:
    for p in _GEO_PREFIXES:
        if upstream_id.startswith(p):
            return upstream_id[len(p):]
    return upstream_id


def estimate_tokens(messages: list) -> int:
    """JSON characters / 4 (rounded up), x 1.25, + 1,000."""
    chars = len(json.dumps(messages, separators=(",", ":"), ensure_ascii=False))
    return math.ceil(math.ceil(chars / 4) * ESTIMATE_SLACK_RATIO) + ESTIMATE_SLACK_TOKENS


def converse_count_input(entry: CatalogEntry, messages: list) -> dict:
    """The Converse input of the real call: messages and system blocks (the same
    conversion as bedrock.openai_to_converse, without cache points). Thinking and
    output settings do not change the input count, so they are left out."""
    from .bedrock import openai_to_converse

    kw = openai_to_converse({"model": entry.public_id, "messages": messages}, entry.inference, prompt_cache=False)
    out: dict[str, Any] = {"messages": kw["messages"]}
    if kw.get("system"):
        out["system"] = kw["system"]
    return out


def anthropic_count_body(model: str, conv: dict) -> dict:
    """Converse input -> Anthropic count_tokens body. Text blocks only."""
    def blocks(content: list) -> list[dict]:
        out = []
        for b in content:
            if set(b) != {"text"}:
                raise CountUnavailable("the Anthropic count route takes text blocks only in a panel turn")
            out.append({"type": "text", "text": b["text"]})
        return out

    body: dict[str, Any] = {"model": model,
                            "messages": [{"role": m["role"], "content": blocks(m["content"])} for m in conv["messages"]]}
    if conv.get("system"):
        body["system"] = "\n\n".join(s["text"] for s in conv["system"] if "text" in s)
    return body


# ---- the two AWS calls (replaced in tests) -------------------------------------------

def _runtime_count(region: str, model_id: str, conv: dict) -> int:
    from .bedrock import _client

    resp = _client(region).count_tokens(modelId=model_id, input={"converse": conv})
    return int(resp["inputTokens"])


def _mantle_count(region: str, body: dict) -> int:
    import httpx
    from botocore.auth import SigV4Auth
    from botocore.awsrequest import AWSRequest

    from .mantle import _session

    url = f"https://bedrock-mantle.{region}.api.aws/anthropic/v1/messages/count_tokens"
    data = json.dumps(body, separators=(",", ":"))
    creds = _session().get_credentials().get_frozen_credentials()
    req = AWSRequest(method="POST", url=url, data=data,
                     headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    SigV4Auth(creds, "bedrock-mantle", region).add_auth(req)
    r = httpx.post(url, content=data, headers=dict(req.headers), timeout=15.0)
    if r.status_code != 200:
        raise CountUnavailable(f"bedrock-mantle count_tokens answered HTTP {r.status_code}")
    return int(r.json()["input_tokens"])


def local_count(entry: CatalogEntry, messages: list) -> TokenCount:
    """Local tokenizer count, else the labeled estimate (never raises)."""
    if entry.local_tokenizer:
        try:
            n, method = local_tokens.count(entry.local_tokenizer, messages)
            return TokenCount(entry.public_id, n, method)
        except local_tokens.LocalCountUnavailable as exc:
            log.warning("local token count for %s fell back to the estimate: %s", entry.public_id, exc)
    return TokenCount(entry.public_id, estimate_tokens(messages), METHOD_ESTIMATE)


def _is_unsupported(exc: Exception) -> bool:
    code = getattr(exc, "response", {}).get("Error", {}).get("Code", "") if hasattr(exc, "response") else ""
    return code == "ValidationException" and any(h in str(exc).lower() for h in _UNSUPPORTED_HINTS)


def vertex_count(entry: CatalogEntry, messages: list, vertex_target: Any) -> TokenCount:
    """Vertex countTokens (plus the catalog overhead). Raises CountUnavailable."""
    from . import vertex

    if vertex_target is None:
        raise CountUnavailable(f"{entry.public_id}: Vertex AI is not configured on the gateway")
    try:
        n, calibrated = vertex.count_tokens(entry, messages, vertex_target)
    except Exception as exc:  # noqa: BLE001 - every failure is fail closed
        raise CountUnavailable(f"vertex countTokens failed for {entry.public_id}: {type(exc).__name__}") from exc
    return TokenCount(entry.public_id, n, METHOD_VERTEX_CALIBRATED if calibrated else METHOD_VERTEX)


def count_one(entry: CatalogEntry, messages: list, region: str,
              runtime_count: Callable[[str, str, dict], int] | None = None,
              mantle_count: Callable[[str, dict], int] | None = None,
              vertex_target: Any = None) -> TokenCount:
    """The count for one model (sync: boto3 is sync). Raises CountUnavailable."""
    if _vertex_server_count(entry):
        return vertex_count(entry, messages, vertex_target)
    if not has_real_count(entry):
        return local_count(entry, messages)
    runtime_count = runtime_count or _runtime_count
    mantle_count = mantle_count or _mantle_count
    route = count_route(entry)

    def label(method: str) -> str:
        return method if route is entry else via_label(method, route)

    conv = converse_count_input(route, messages)
    model = foundation_id(route.upstream_id)
    try:
        return TokenCount(entry.public_id, runtime_count(region, model, conv), label(METHOD_BEDROCK))
    except CountUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - every failure is fail closed, except "unsupported"
        if not _is_unsupported(exc):
            raise CountUnavailable(f"bedrock CountTokens failed for {entry.public_id}: {type(exc).__name__}") from exc
    try:
        return TokenCount(entry.public_id, mantle_count(region, anthropic_count_body(model, conv)), label(METHOD_MANTLE))
    except CountUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001
        raise CountUnavailable(f"bedrock-mantle count_tokens failed for {entry.public_id}: {type(exc).__name__}") from exc


class CountCache:
    """Recent counts: (model, sha256 of the messages) -> (count, expiry)."""

    def __init__(self, ttl: float = COUNT_CACHE_TTL_S, clock: Callable[[], float] = time.time, max_items: int = 4096):
        self._ttl, self._clock, self._max = ttl, clock, max_items
        self._items: dict[tuple[str, str], tuple[TokenCount, float]] = {}
        self._lock = threading.Lock()

    @staticmethod
    def key(model: str, messages: list) -> tuple[str, str]:
        raw = json.dumps(messages, separators=(",", ":"), ensure_ascii=False, sort_keys=True)
        return model, hashlib.sha256(raw.encode()).hexdigest()

    def get(self, model: str, messages: list) -> TokenCount | None:
        now = self._clock()
        with self._lock:
            hit = self._items.get(self.key(model, messages))
            return hit[0] if hit and hit[1] > now else None

    def put(self, c: TokenCount, messages: list) -> None:
        now = self._clock()
        with self._lock:
            if len(self._items) >= self._max:
                for k in [k for k, (_, t) in self._items.items() if t <= now] or list(self._items)[: self._max // 2]:
                    del self._items[k]
            self._items[self.key(c.model, messages)] = (c, now + self._ttl)


async def count_panel(entries: list[CatalogEntry], messages: list, region: str, cache: CountCache,
                      use_cache: bool = True, vertex_target: Any = None) -> dict[str, TokenCount]:
    """Counts for every model, in parallel. Raises CountUnavailable on any failure."""
    async def one(e: CatalogEntry) -> TokenCount:
        if use_cache:
            hit = cache.get(e.public_id, messages)
            if hit:
                return hit
        c = await asyncio.to_thread(count_one, e, messages, region, None, None, vertex_target)
        cache.put(c, messages)
        return c

    results = await asyncio.gather(*(one(e) for e in entries), return_exceptions=True)
    for r in results:
        if isinstance(r, BaseException):
            raise r if isinstance(r, CountUnavailable) else CountUnavailable(type(r).__name__)
    return {c.model: c for c in results}  # type: ignore[union-attr]
