"""Amazon Bedrock backend for the gateway (GEN-003).

Translates OpenAI chat-completions <-> Bedrock Converse so the gateway can front
Bedrock-hosted models (Claude, GLM, DeepSeek, Llama, Nova, GPT-OSS, …) behind
the same OpenAI-compatible surface as the self-hosted runners. Direct boto3
(not a proxy library) so brand-new 2026 model ids work regardless of any third
party's model map — the Converse API takes an arbitrary model/inference-profile
id and streams generically.

Auth is the AWS SDK default credential chain (env keys / profile / role): the
gateway process holds the key, the clients never do — which is the GEN-003 security
interlock (client egress collapses to the gateway).
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import boto3
from botocore.config import Config as BotoConfig

if TYPE_CHECKING:  # avoid a runtime import cycle; only used for typing.
    from .catalog import InferenceDefaults

logger = logging.getLogger(__name__)

# Bedrock Converse requires a maxTokens; use a generous default when the caller
# omits it (some clients only send it on demand).
_DEFAULT_MAX_TOKENS = 4096

# OpenAI-wire `reasoning_effort` -> Anthropic/Bedrock effort. openclaw emits
# minimal/low/medium/high; xhigh/max pass through if a caller uses them.
_EFFORT_ALIASES = {
    "minimal": "low",
    "low": "low",
    "medium": "medium",
    "high": "high",
    "xhigh": "xhigh",
    "max": "max",
}
_EFFORT_ORDER = ["low", "medium", "high", "xhigh", "max"]


def _wants_thinking_off(body: dict) -> bool:
    """True when the caller sent thinking={"type":"disabled"} (Anthropic shape,
    a gateway extension of the OpenAI wire)."""
    t = body.get("thinking")
    return isinstance(t, dict) and t.get("type") == "disabled"


def _cap_effort(effort: str | None, cap: str) -> str | None:
    """Lower `effort` to `cap` when it is above it. None stays None (the model
    default, medium on Haiku 5.5, is below every cap in the catalog)."""
    if effort in _EFFORT_ORDER and cap in _EFFORT_ORDER and _EFFORT_ORDER.index(effort) > _EFFORT_ORDER.index(cap):
        return cap
    return effort


def _resolve_inference(
    body: dict, defaults: "InferenceDefaults | None"
) -> tuple[str, str | None, int, bool, bool]:
    """Resolve the effective inference knobs for one request.

    Precedence (design doc §7.5): explicit request field > selected profile >
    per-model catalog default. Returns (thinking_mode, effort, max_tokens,
    allow_temperature, allow_sampling). With no catalog `inference` block this
    degrades to legacy behaviour (native thinking, sampling allowed, default
    max_tokens) so untyped models keep working unchanged.

    thinking_mode "disabled": the caller sent thinking={"type":"disabled"} and
    the model's policy allows it (thinking_off_max_effort set). The effort is
    then capped at that level, because the model 400s on thinking off above it.
    On any other model the request field is ignored and thinking stays on.
    """
    thinking = defaults.thinking if defaults else "native"
    allow_temp = defaults.allow_temperature if defaults else True
    allow_samp = defaults.allow_sampling if defaults else True

    effort: str | None = None
    profile_max: int | None = None
    if defaults and defaults.profiles:
        name = body.get("profile") or defaults.default_profile
        prof = defaults.profiles.get(name) or defaults.profiles.get(defaults.default_profile)
        if prof:
            effort = prof.effort
            profile_max = prof.max_tokens

    # An explicit reasoning_effort on the request overrides the profile's effort.
    requested_effort = body.get("reasoning_effort")
    if requested_effort:
        effort = _EFFORT_ALIASES.get(str(requested_effort).lower(), effort)
    else:
        # Anthropic-shaped output_config.effort, read when reasoning_effort is absent.
        oc = body.get("output_config")
        if isinstance(oc, dict) and oc.get("effort"):
            effort = _EFFORT_ALIASES.get(str(oc["effort"]).lower(), effort)

    if _wants_thinking_off(body):
        if defaults and thinking == "adaptive" and defaults.thinking_off_max_effort:
            thinking = "disabled"
            effort = _cap_effort(effort, defaults.thinking_off_max_effort)
        else:
            logger.info("thinking=disabled ignored: this model's policy does not allow it")

    # max_tokens: explicit request wins, else the profile, else the flat default.
    # openclaw sends `max_completion_tokens` to a custom OpenAI-compatible
    # endpoint (openai-completions-compat.ts maxTokensField), not `max_tokens`.
    # Reading only `max_tokens` silently dropped every bot to the 16000
    # balanced profile, and Opus 5.5 spent it all on thinking (2026-10-09).
    requested_max = body.get("max_tokens") or body.get("max_completion_tokens")
    max_tokens = int(requested_max or profile_max or _DEFAULT_MAX_TOKENS)
    return thinking, effort, max_tokens, allow_temp, allow_samp

# Converse stopReason -> OpenAI finish_reason. Every value in botocore's
# StopReason enum (1.43) is listed, plus "refusal" (the Anthropic API's own
# stop reason for a safety refusal, not in the enum but possible on newer
# Claude models). An unknown value still maps to "stop" so an OpenAI client
# is never handed a finish_reason it cannot parse, but it is logged (see
# _finish_reason) and the raw value rides on the response as
# "upstream_stop_reason".
#
# WHY (2026-10-17): a one-shot client got 4 empty replies in a row and
# denied 4 tool calls. Bedrock had returned stopReason
# "content_filtered" with 0 output tokens; the gateway mapped it correctly but
# recorded it nowhere, so the cause took a full replay to find.
_FINISH_REASON = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "content_filtered": "content_filter",
    "guardrail_intervened": "content_filter",
    "refusal": "content_filter",
    # No OpenAI equivalent: the model produced output Bedrock could not parse.
    # "stop" keeps clients working; the raw reason is logged and returned.
    "malformed_model_output": "stop",
    "malformed_tool_use": "stop",
}

# Stop reasons that end a turn normally. Anything else is logged at WARNING,
# and so is any turn that produced no output tokens.
_NORMAL_STOP = frozenset({"end_turn", "stop_sequence", "tool_use", "max_tokens"})


def _finish_reason(stop_reason: str | None) -> str:
    """Converse stopReason -> OpenAI finish_reason ("stop" when unknown)."""
    finish = _FINISH_REASON.get(stop_reason or "")
    if finish is None:
        logger.warning("bedrock unknown stopReason=%r mapped to finish_reason=stop", stop_reason)
        return "stop"
    return finish


def _log_outcome(
    model_id: str, public_id: str, stop_reason: str | None, usage: dict | None, streamed: bool,
) -> None:
    """One log line per completed call: raw stop reason and output tokens.

    WARNING when the turn did not end normally or produced nothing (the
    2026-10-17 empty-judge case: content_filtered, outputTokens=0), else INFO.
    """
    output_tokens = (usage or {}).get("completion_tokens")
    level = (
        logging.WARNING
        if stop_reason not in _NORMAL_STOP or not output_tokens
        else logging.INFO
    )
    logger.log(
        level,
        "bedrock done model_id=%s public_id=%s streamed=%s stop_reason=%s output_tokens=%s",
        model_id, public_id, streamed, stop_reason, output_tokens,
    )


@lru_cache(maxsize=8)
def _client(region: str):
    # Reuse one client per region across requests (thread-safe for calls).
    # "standard" mode retries transient errors (throttling, 5xx, timeouts) with
    # exponential backoff + full jitter *before* we ever see them — applies to
    # the initial request that opens converse_stream(), not to a stream already
    # in progress, so it can't duplicate partial output. max_attempts=4 (1
    # original + 3 retries) rides out a brief throttle without masking a real
    # outage for too long. The gateway wraps this in its own timeout.
    cfg = BotoConfig(retries={"max_attempts": 4, "mode": "standard"}, read_timeout=300)
    return boto3.client("bedrock-runtime", region_name=region, config=cfg)


def _content_to_text(content: Any) -> str:
    """Flatten OpenAI message content (str | list of parts) to plain text.

    Text-only projection (image parts dropped). Used for system messages and
    tool results; user turns go through `_content_to_converse_blocks`, which
    keeps images. Reasoning is handled on the response side, not here.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in (None, "text") and "text" in part:
                out.append(str(part["text"]))
            elif isinstance(part, str):
                out.append(part)
        return "".join(out)
    return "" if content is None else str(content)


# data:image/<fmt>;base64,<data>  — the self-contained image form (no fetch).
_DATA_URI_RE = re.compile(r"^data:image/(png|jpe?g|gif|webp);base64,(.+)$", re.IGNORECASE | re.DOTALL)


def _image_block(image_url: Any) -> dict | None:
    """OpenAI image_url -> Converse image content block, or None if unusable.

    Converse needs raw bytes, so only self-contained **data: URIs** are supported
    (decoded here, no network). Remote http(s) URLs are NOT fetched — that would
    add an SSRF surface on the gateway; supporting them (with egress guards) is a
    follow-up. mantle/Responses models handle remote URLs upstream instead.
    """
    if not isinstance(image_url, str):
        return None
    m = _DATA_URI_RE.match(image_url.strip())
    if not m:
        return None
    fmt = m.group(1).lower()
    if fmt == "jpg":
        fmt = "jpeg"
    try:
        raw = base64.b64decode(m.group(2), validate=True)
    except (ValueError, Exception):  # noqa: BLE001 — malformed base64 must not crash a request
        return None
    if not raw:
        return None
    return {"image": {"format": fmt, "source": {"bytes": raw}}}


def _content_to_converse_blocks(content: Any) -> list[dict]:
    """OpenAI message content (str | list) -> Converse content blocks (text +
    images). Used for user turns so vision-capable models (Claude) receive images.
    Consecutive text parts are merged into one block (preserving order around images)."""
    if isinstance(content, str):
        return [{"text": content}] if content else []
    if not isinstance(content, list):
        return [] if content is None else [{"text": str(content)}]

    blocks: list[dict] = []
    buf: list[str] = []

    def flush() -> None:
        if buf:
            joined = "".join(buf)
            buf.clear()
            if joined:
                blocks.append({"text": joined})

    for part in content:
        if isinstance(part, str):
            if part:
                buf.append(part)
        elif isinstance(part, dict):
            ptype = part.get("type")
            if ptype in (None, "text") and part.get("text"):
                buf.append(str(part["text"]))
            elif ptype == "image_url":
                iu = part.get("image_url")
                url = iu.get("url") if isinstance(iu, dict) else iu
                block = _image_block(url)
                if block:
                    flush()  # keep any preceding text before the image, in order
                    blocks.append(block)
    flush()
    return blocks


def _parse_tool_args(raw: Any) -> dict:
    """OpenAI carries tool-call arguments as a JSON *string*; Converse toolUse
    wants the parsed object. Tolerate dicts (already parsed), empty, and
    malformed JSON (model mid-stream fragments should never crash a request)."""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}
    return {}


def _tool_choice_to_converse(choice: Any) -> dict | None:
    """OpenAI tool_choice -> Converse toolChoice.

    "auto"/None -> None: Converse defaults to auto when tools are present, and
    omitting the field is the most cross-model-compatible option (some Bedrock
    models reject an explicit "any"/"tool" choice). "none" is handled upstream
    in _tools_to_converse (drop the tools entirely).
    """
    if choice == "required":
        return {"any": {}}
    if isinstance(choice, dict) and choice.get("type") == "function":
        name = (choice.get("function") or {}).get("name")
        if name:
            return {"tool": {"name": name}}
    return None


def _tools_to_converse(body: dict) -> dict | None:
    """OpenAI `tools` + `tool_choice` -> Converse `toolConfig`, or None when the
    caller sent no usable tools (or tool_choice="none")."""
    tools = body.get("tools")
    if not tools or body.get("tool_choice") == "none":
        return None
    specs: list[dict] = []
    for t in tools:
        if t.get("type") != "function":
            continue
        fn = t.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        spec: dict[str, Any] = {
            "name": name,
            # Converse nests the JSON Schema one level down under "json".
            "inputSchema": {"json": fn.get("parameters") or {"type": "object", "properties": {}}},
        }
        if fn.get("description"):
            spec["description"] = fn["description"]
        specs.append({"toolSpec": spec})
    if not specs:
        return None
    cfg: dict[str, Any] = {"tools": specs}
    choice = _tool_choice_to_converse(body.get("tool_choice"))
    if choice is not None:
        cfg["toolChoice"] = choice
    return cfg


def _message_to_blocks(msg: dict) -> tuple[str, list[dict]]:
    """Return (converse_role, content_blocks) for one non-system OpenAI message.

    Preserves tool structure so multi-turn tool loops survive the round-trip:
      assistant.tool_calls -> {"toolUse": ...} blocks
      role "tool"          -> a user-turn {"toolResult": ...} block
    """
    role = msg.get("role")
    if role == "tool":
        # A tool result is delivered to Converse inside a *user* turn.
        result_text = _content_to_text(msg.get("content"))
        return "user", [
            {
                "toolResult": {
                    "toolUseId": msg.get("tool_call_id") or "",
                    # Converse rejects an empty content list; keep a placeholder.
                    "content": [{"text": result_text or "(no content)"}],
                }
            }
        ]
    if role == "assistant":
        blocks: list[dict] = []
        text = _content_to_text(msg.get("content"))
        if text:
            blocks.append({"text": text})
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            blocks.append(
                {
                    "toolUse": {
                        "toolUseId": tc.get("id") or "",
                        "name": fn.get("name") or "",
                        "input": _parse_tool_args(fn.get("arguments")),
                    }
                }
            )
        return "assistant", blocks
    # user (and any other role) -> user text + image blocks (vision-capable models).
    return "user", _content_to_converse_blocks(msg.get("content"))


# Prompt caching (2026-10-01). Converse caches ONLY up to an explicit
# `cachePoint` block, and an OpenAI chat body carries no such marker, so before
# this the gateway sent every agent turn uncached: September dev Bedrock was
# ~$1,001 of input against $0.02 of cache reads (AWS Cost Explorer).
# Claude on Bedrock allows up to 4 cache points; the gateway places 3, matching
# Anthropic's prefix order tools -> system -> messages:
#   1. end of the tool list    (stable for a bot's whole life)
#   2. end of the system prompt (stable per session; the entrypoint sorts paths
#      so the bytes do not move)
#   3. end of the final user turn — the rolling point. The next agent-loop turn
#      re-sends this exact prefix plus a few new blocks, and Anthropic's 20-block
#      lookback finds the previous point, so each turn reads the history as a
#      cache hit and writes only the new tail.
# A prefix shorter than the model minimum is simply not cached (no error).
# Non-Anthropic Bedrock models (Nova, Llama, GLM, GPT) reject or ignore the
# block, so they never get one. OASIS_GENERATION_PROMPT_CACHE=0 turns it off.
#
# CACHE ONLY WHAT RECURS (same day, after the first deploy). A cache write
# costs 1.25x input and pays off only if the same prefix is READ within the
# ~5-minute TTL. Unconditional points made one-shot traffic dearer: a
# one-shot client that puts a per-call random nonce in its SYSTEM prompt
# wrote ~13k tokens at 1.25x on every call and none were ever read. So:
#   - tools / system points go on only when the same (model, prefix) hash was
#     seen before (within _RECUR_WINDOW_S) — a never-repeating prefix stays at 1x;
#   - the rolling message point goes on only for a continuing conversation
#     (an assistant turn exists) whose system prefix gets a point, because
#     history after a changing system prompt can never be read back either.
#
# RECURRENCE WINDOW != CACHE TTL (2026-12-03). Until then "seen before" meant
# "seen within the 300 s cache TTL". An agent's user often replies after more
# than 5 minutes; Bedrock's entry has expired by then (unavoidable), but the
# gate ALSO forgot the prefix, so the first call after the gap got no point
# (full prompt at 1x, nothing written) and the SECOND call wrote the full prompt
# at 1.25x; only the third read it. On 2 Dec those pairs were 64% and 81% of the
# uncached prompt tokens of two agent clients. Whether a prefix RECURS is a
# property of the client, not of the cache, so the gate now remembers prefixes
# for hours: after a gap the first call writes and the second reads.
#
# A NEW SYSTEM PROMPT IN A KNOWN AGENT CONVERSATION. Some agent clients rebuild
# the system prompt per inbound message, and now and then it changes (first turn of
# a session, inbound reply context). The tools prefix recurred and the request
# carries an assistant turn, so the agent loop will send this prefix again in
# seconds: the system and rolling points go on at once instead of one call
# later. A one-shot nonce prompt (no assistant turn) still never gets a point.
# In-process memory of hashes only (no prompt text); a restart just costs one
# uncached call per prefix.
_CACHE_POINT = {"cachePoint": {"type": "default"}}
_CACHE_TTL_S = 300.0  # Bedrock's default cache-entry lifetime (diagnostics only)
_RECUR_WINDOW_S = float(os.environ.get("OASIS_GENERATION_PROMPT_CACHE_RECUR_S", "21600"))
_PREFIX_SEEN_MAX = 4096
_prefix_seen: dict[str, float] = {}
_history_seen: dict[str, list] = {}
# (model, tools) -> per-chunk digests of the last system prompt sent with it,
# so a system change can be located (offset, size) without keeping its text.
_system_seen: dict[str, tuple[int, list[str]]] = {}
_SYSTEM_CHUNK = 1024
# A child of uvicorn's INFO-level logger: the app sets no logging config, so a
# plain module logger's INFO lines would be dropped.
_cache_log = logging.getLogger("uvicorn.error.prompt_cache")


def supports_prompt_cache(model_id: str) -> bool:
    if os.environ.get("OASIS_GENERATION_PROMPT_CACHE", "1") == "0":
        return False
    return "anthropic.claude" in (model_id or "")


def _recurred(key: str, now: float) -> bool:
    """True if `key` was seen within the recurrence window; records this sighting."""
    last = _prefix_seen.get(key)
    _prefix_seen[key] = now
    if len(_prefix_seen) > _PREFIX_SEEN_MAX:
        for old in sorted(_prefix_seen, key=_prefix_seen.get)[: _PREFIX_SEEN_MAX // 4]:
            del _prefix_seen[old]
    return last is not None and now - last <= _RECUR_WINDOW_S


def _system_change(key: str, system: list[dict]) -> str:
    """Where this system prompt differs from the last one sent with the same
    (model, tools): "" when unchanged or first seen, else
    "off~<first differing 1 KiB chunk offset> len=<old>-><new>" (characters).
    Hashes of 1 KiB chunks only; no prompt text is kept or logged."""
    text = "\n".join(b.get("text", "") for b in system if isinstance(b, dict))
    chunks = [_digest(text[i:i + _SYSTEM_CHUNK]) for i in range(0, len(text), _SYSTEM_CHUNK)]
    prev = _system_seen.get(key)
    _system_seen[key] = (len(text), chunks)
    if len(_system_seen) > _PREFIX_SEEN_MAX:
        for old in list(_system_seen)[: _PREFIX_SEEN_MAX // 4]:
            del _system_seen[old]
    if prev is None or prev[1] == chunks:
        return ""
    old_len, old_chunks = prev
    i = next((i for i, (a, b) in enumerate(zip(old_chunks, chunks)) if a != b),
             min(len(old_chunks), len(chunks)))
    return f"off~{i * _SYSTEM_CHUNK} len={old_len}->{len(text)}"


def _digest(*parts: Any) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _add_cache_points(kwargs: dict[str, Any], cache_key: str, now: float | None = None) -> dict:
    now = time.monotonic() if now is None else now
    tools = (kwargs.get("toolConfig") or {}).get("tools") or []
    system = kwargs.get("system") or []
    messages = kwargs.get("messages") or []
    tools_h = _digest(cache_key, tools)
    system_h = _digest(cache_key, tools, system)
    placed = []
    # An assistant turn before the latest message = an agent loop in progress,
    # which re-sends this prefix on its next call.
    continuing = any(m["role"] == "assistant" for m in messages[:-1])
    tools_recurred = bool(tools) and _recurred("t:" + tools_h, now)
    if tools_recurred:
        tools.append(dict(_CACHE_POINT))
        placed.append("tools")
    sysdiff = _system_change(_digest(cache_key, tools_h), system) if system else ""
    system_recurred = bool(system) and _recurred("s:" + system_h, now)
    # A known agent client (tools recurred) whose system prompt just changed
    # mid-conversation: cache the new prefix now, not one call later.
    system_point = system_recurred or (bool(system) and tools_recurred and continuing)
    if system_point:
        system.append(dict(_CACHE_POINT))
        placed.append("system")
    # Diagnostic: is the history up to the previous call (same system prefix)
    # byte-identical? "no" means the client rewrote earlier turns (pruning,
    # compaction), which no cache point can survive. On "no", `diverge` names
    # the first differing message and block — its index, the message's role,
    # the block's kind (text/toolUse/toolResult/image/...) and its old and new
    # sizes — so the rewrite can be traced to the client feature doing it.
    # Hashes and sizes only; no prompt text is kept or logged.
    history, diverge = "-", ""
    if system:
        profile = _history_profile(messages)
        prev = _history_seen.get(system_h)
        if prev:
            history, diverge = _compare_history(prev, profile)
        _history_seen[system_h] = profile
        if len(_history_seen) > _PREFIX_SEEN_MAX:
            for old in list(_history_seen)[: _PREFIX_SEEN_MAX // 4]:
                del _history_seen[old]
    # Rolling point: only after a user turn (a trailing assistant turn is a
    # prefill) in a conversation that already has an assistant turn.
    if (system_point and continuing and messages
            and messages[-1]["role"] == "user" and messages[-1]["content"]):
        # 4th point (Claude's maximum): the end of the user turn before the
        # latest assistant turn — exactly where the PREVIOUS call put its
        # rolling point. Anthropic only looks back 20 blocks from a cache
        # point, and one assistant turn with many parallel tool calls adds
        # more than that, so without this the previous cache entry is missed.
        last_asst = max(i for i, m in enumerate(messages[:-1]) if m["role"] == "assistant")
        if last_asst > 0 and messages[last_asst - 1]["role"] == "user":
            messages[last_asst - 1]["content"].append(dict(_CACHE_POINT))
            placed.append("previous")
        messages[-1]["content"].append(dict(_CACHE_POINT))
        placed.append("messages")
    return {"tools": tools_h if tools else "-", "system": system_h if system else "-",
            "n_messages": len(messages), "placed": placed, "history": history,
            "diverge": diverge, "sysdiff": sysdiff}


def _history_profile(messages: list[dict]) -> list[tuple[str, str, list[tuple[str, str, int]]]]:
    """Per message: (role, digest, [(block kind, block digest, block JSON size)])."""
    out = []
    for m in messages:
        blocks = []
        for b in m.get("content") or []:
            kind = next(iter(b), "?") if isinstance(b, dict) else type(b).__name__
            blocks.append((kind, _digest(b), len(json.dumps(b, default=str))))
        out.append((m.get("role", "?"), _digest(m), blocks))
    return out


def _compare_history(prev: list, cur: list) -> tuple[str, str]:
    """('yes'|'no'|'-', detail) for the previous call's messages vs this call's."""
    if len(cur) < len(prev):
        return "no", f"shorter {len(prev)}->{len(cur)}"
    for i, (p, c) in enumerate(zip(prev, cur)):
        if p[1] == c[1]:
            continue
        role, pb, cb = c[0], p[2], c[2]
        for j in range(max(len(pb), len(cb))):
            if j >= len(pb) or j >= len(cb) or pb[j][1] != cb[j][1]:
                kind = (cb[j] if j < len(cb) else pb[j])[0]
                old = pb[j][2] if j < len(pb) else 0
                new = cb[j][2] if j < len(cb) else 0
                return "no", (f"msg{i}/{len(prev)} role={role} block{j}/{len(cb)} "
                              f"kind={kind} size={old}->{new}")
        return "no", f"msg{i}/{len(prev)} role={role} (role or block count changed)"
    return "yes", ""


def openai_to_converse(
    body: dict, defaults: "InferenceDefaults | None" = None, prompt_cache: bool = False,
    cache_key: str = "",
) -> dict[str, Any]:
    """Build converse()/converse_stream() kwargs (minus modelId) from an OpenAI
    chat-completions body, applying the model's inference policy (`defaults`).

    The policy controls thinking/effort (via `additionalModelRequestFields`),
    the per-profile max_tokens, and whether temperature/top_p are allowed —
    keeping every request valid for the target model (e.g. no `temperature` on
    the adaptive-Claude removed-set, which 400s). `defaults=None` = legacy
    passthrough."""
    system_parts: list[dict] = []
    messages: list[dict] = []
    for msg in body.get("messages", []):
        if msg.get("role") == "system":
            text = _content_to_text(msg.get("content"))
            if text:
                system_parts.append({"text": text})
            continue
        conv_role, blocks = _message_to_blocks(msg)
        if not blocks:
            continue
        # Converse requires strictly alternating roles; merge consecutive same-role.
        if messages and messages[-1]["role"] == conv_role:
            messages[-1]["content"].extend(blocks)
        else:
            messages.append({"role": conv_role, "content": blocks})

    thinking_mode, effort, max_tokens, allow_temp, allow_samp = _resolve_inference(body, defaults)
    thinking_on = thinking_mode in ("adaptive", "always_on")

    inference: dict[str, Any] = {"maxTokens": max_tokens}
    # Temperature/top_p: honoured only if the model allows them AND thinking is
    # off (Anthropic rejects sampling params while extended thinking is active).
    if body.get("temperature") is not None and allow_temp and not thinking_on:
        inference["temperature"] = float(body["temperature"])
    if body.get("top_p") is not None and allow_samp and not thinking_on:
        inference["topP"] = float(body["top_p"])
    stop = body.get("stop")
    if stop:
        inference["stopSequences"] = [stop] if isinstance(stop, str) else list(stop)

    kwargs: dict[str, Any] = {"messages": messages, "inferenceConfig": inference}
    if system_parts:
        kwargs["system"] = system_parts
    tool_cfg = _tools_to_converse(body)
    if tool_cfg:
        kwargs["toolConfig"] = tool_cfg

    # Extended thinking + effort ride in additionalModelRequestFields (verified
    # accepted on Converse for opus-4-8 / sonnet-5, 2026-07-24). "off"/"native"
    # inject nothing so the model's own default behaviour stands.
    amrf: dict[str, Any] = {}
    if thinking_mode == "adaptive":
        # display "summarized": without it Bedrock returns NO thinking text, so
        # clients that show the reasoning text see an empty
        # reasoning block, and a long think streams nothing (idle watchdogs
        # fire). Accepted by every adaptive model in the catalog (live probe
        # 2026-10-08: opus 4.7/4.8/5/5.5, sonnet 4.6/5/5.5, haiku 5.5); output
        # tokens unchanged; the summary arrives as reasoningContent deltas.
        amrf["thinking"] = {"type": "adaptive", "display": "summarized"}
    elif thinking_mode == "disabled":
        # Caller turned thinking off on a model that allows it (see
        # _resolve_inference); effort is already capped for this model.
        amrf["thinking"] = {"type": "disabled"}
    if (thinking_on or thinking_mode == "disabled") and effort:
        amrf["output_config"] = {"effort": effort}
    if amrf:
        kwargs["additionalModelRequestFields"] = amrf
    if prompt_cache:
        info = _add_cache_points(kwargs, cache_key)
        # Hashes only, never prompt text: shows whether a client's tools/system
        # prefix is stable across turns, which decides whether caching can pay.
        _cache_log.info("prompt-cache model=%s tools=%s system=%s messages=%d history=%s placed=%s%s%s",
                    cache_key, info["tools"], info["system"], info["n_messages"],
                    info["history"], ",".join(info["placed"]) or "none",
                    f" diverge={info['diverge']}" if info["diverge"] else "",
                    f" sysdiff={info['sysdiff']}" if info["sysdiff"] else "")
    return kwargs


def _extract_content(content_blocks: list[dict]) -> tuple[str, str, list[dict]]:
    """Return (text, reasoning_text, tool_calls) from a Converse content list.

    tool_calls are already in OpenAI shape: Converse `input` (an object) is
    re-serialized to the JSON *string* OpenAI clients expect in `arguments`.
    """
    text_parts, reasoning_parts, tool_calls = [], [], []
    for block in content_blocks or []:
        if "text" in block:
            text_parts.append(block["text"])
        elif "reasoningContent" in block:
            rc = block["reasoningContent"]
            rt = (rc.get("reasoningText") or {}).get("text") if isinstance(rc, dict) else None
            if rt:
                reasoning_parts.append(rt)
        elif "toolUse" in block:
            tu = block["toolUse"] or {}
            tool_calls.append(
                {
                    "id": tu.get("toolUseId") or "",
                    "type": "function",
                    "function": {
                        "name": tu.get("name") or "",
                        "arguments": json.dumps(tu.get("input") or {}),
                    },
                }
            )
    return "".join(text_parts), "".join(reasoning_parts), tool_calls


def request_id_of_error(exc: BaseException) -> str | None:
    """The provider request id on a failed call (botocore ClientError.response), or None.

    A throttle or validation error is still a call the provider logged, so the
    id is what lets the daily reconciliation match it."""
    return request_id_of(getattr(exc, "response", None))


def request_id_of(resp: dict | None) -> str | None:
    """The provider's own id for one call (boto3 ResponseMetadata.RequestId), or None.

    Written onto the usage event as `upstream_request_id` so the daily
    reconciliation (ORG-171 backstop C) can match our record of a call against
    the provider's invocation log."""
    meta = (resp or {}).get("ResponseMetadata") or {}
    rid = meta.get("RequestId") or (meta.get("HTTPHeaders") or {}).get("x-amzn-requestid")
    return rid if isinstance(rid, str) and rid else None


def _usage(u: dict | None) -> dict:
    u = u or {}
    read = u.get("cacheReadInputTokens", 0) or 0
    write = u.get("cacheWriteInputTokens", 0) or 0
    # OpenAI convention: prompt_tokens INCLUDES cached tokens (Converse's
    # inputTokens excludes them), with the cached share in prompt_tokens_details.
    # openclaw reads only these two fields, so before 2026-10-03 a cached
    # 220K-token turn looked like a 6-token prompt to the sleep-cycle
    # context-nap, which therefore never fired (same fix as an earlier client-side shim).
    return {
        "prompt_tokens": (u.get("inputTokens", 0) or 0) + read + write,
        "completion_tokens": u.get("outputTokens", 0),
        "total_tokens": u.get("totalTokens", 0),
        "prompt_tokens_details": {"cached_tokens": read},
        "cache_read_input_tokens": read,
        "cache_write_input_tokens": write,
    }


def converse_to_openai(resp: dict, public_id: str, completion_id: str, created: int) -> dict:
    """Bedrock converse() response -> OpenAI chat.completion object."""
    message = (resp.get("output") or {}).get("message") or {}
    text, reasoning, tool_calls = _extract_content(message.get("content") or [])
    msg: dict[str, Any] = {"role": "assistant", "content": text}
    if reasoning:
        msg["reasoning_content"] = reasoning
    if tool_calls:
        msg["tool_calls"] = tool_calls
        # OpenAI convention: content is null on a pure tool-call turn.
        if not text:
            msg["content"] = None
    return {
        "id": completion_id,
        "object": "chat.completion",
        "created": created,
        "model": public_id,
        "choices": [
            {
                "index": 0,
                "message": msg,
                "finish_reason": _finish_reason(resp.get("stopReason")),
                # Raw Converse stopReason; finish_reason folds several into one.
                "upstream_stop_reason": resp.get("stopReason"),
            }
        ],
        "usage": _usage(resp.get("usage")),
    }


def _no_stream_for_model(exc: BaseException) -> bool:
    """True when the provider refused converse_stream() because this model (or
    this model with tools) has no stream. Nothing was generated in that case."""
    err = (getattr(exc, "response", None) or {}).get("Error") or {}
    return err.get("Code") == "ValidationException" and "stream" in str(err.get("Message", "")).lower()


def _converse_collected(client: Any, **kwargs: Any) -> dict:
    """One call as converse_stream(), returned in the shape of a converse() response.

    A call that is not streamed sends no byte until the answer is complete. Some
    network paths close a connection that is silent for 60 s (measured
    2026-12-29 through one consumer VPN service: a 100 s converse() call was
    closed on each attempt and the SDK repeated it 4 times, 305 s in total; the
    same request as a stream was complete, largest gap 4.6 s). This client is
    HTTP/1.1, which has no ping, so the stream is the only way to keep data on
    the connection. The caller still gets one complete response.

    A model with no stream falls back to converse()."""
    try:
        resp = client.converse_stream(**kwargs)
    except Exception as exc:  # noqa: BLE001 - only the "no stream" refusal is handled
        if not _no_stream_for_model(exc):
            raise
        logger.info("bedrock: model %s has no stream; converse() is used", kwargs.get("modelId"))
        return client.converse(**kwargs)
    blocks: dict[int, dict] = {}
    out: dict[str, Any] = {"output": {"message": {"role": "assistant", "content": []}}}
    if resp.get("ResponseMetadata"):
        out["ResponseMetadata"] = resp["ResponseMetadata"]
    for event in resp["stream"]:
        if "messageStart" in event:
            out["output"]["message"]["role"] = event["messageStart"].get("role") or "assistant"
        elif "contentBlockStart" in event:
            cbs = event["contentBlockStart"]
            tu = (cbs.get("start") or {}).get("toolUse")
            if tu:
                blocks[cbs.get("contentBlockIndex", 0)] = {
                    "kind": "tool", "id": tu.get("toolUseId") or "", "name": tu.get("name") or "", "input": []}
        elif "contentBlockDelta" in event:
            cbd = event["contentBlockDelta"]
            idx = cbd.get("contentBlockIndex", 0)
            delta = cbd.get("delta") or {}
            if "text" in delta:
                blocks.setdefault(idx, {"kind": "text", "text": []})["text"].append(delta["text"])
            elif "toolUse" in delta:
                block = blocks.setdefault(idx, {"kind": "tool", "id": "", "name": "", "input": []})
                block["input"].append((delta["toolUse"] or {}).get("input") or "")
            elif "reasoningContent" in delta:
                rc = delta["reasoningContent"] or {}
                block = blocks.setdefault(idx, {"kind": "reasoning", "text": [], "signature": None, "redacted": None})
                if rc.get("text"):
                    block["text"].append(rc["text"])
                if rc.get("signature"):
                    block["signature"] = rc["signature"]
                if rc.get("redactedContent"):
                    block["redacted"] = rc["redactedContent"]
        elif "messageStop" in event:
            stop = event["messageStop"]
            out["stopReason"] = stop.get("stopReason")
            if stop.get("additionalModelResponseFields") is not None:
                out["additionalModelResponseFields"] = stop["additionalModelResponseFields"]
        elif "metadata" in event:
            meta = event["metadata"]
            out["usage"] = meta.get("usage") or {}
            if meta.get("metrics"):
                out["metrics"] = meta["metrics"]
    content = out["output"]["message"]["content"]
    for idx in sorted(blocks):
        block = blocks[idx]
        if block["kind"] == "text":
            content.append({"text": "".join(block["text"])})
        elif block["kind"] == "tool":
            raw = "".join(block["input"])
            try:
                parsed = json.loads(raw) if raw.strip() else {}
            except ValueError:
                logger.warning("bedrock: tool input of %s is not complete JSON (%d characters)", block["name"], len(raw))
                parsed = {}
            content.append({"toolUse": {"toolUseId": block["id"], "name": block["name"], "input": parsed}})
        elif block["redacted"] is not None:
            content.append({"reasoningContent": {"redactedContent": block["redacted"]}})
        else:
            text: dict[str, Any] = {"text": "".join(block["text"])}
            if block["signature"]:
                text["signature"] = block["signature"]
            content.append({"reasoningContent": {"reasoningText": text}})
    return out


async def complete(
    model_id: str, body: dict, region: str, public_id: str,
    defaults: "InferenceDefaults | None" = None,
) -> dict:
    """Non-streaming completion for the caller; a stream to the provider
    (_converse_collected). boto3 is sync, so run it off the event loop."""
    kwargs = openai_to_converse(body, defaults, prompt_cache=supports_prompt_cache(model_id), cache_key=model_id)
    try:
        resp = await asyncio.to_thread(_converse_collected, _client(region), modelId=model_id, **kwargs)
    except Exception:
        logger.exception(
            "bedrock complete() failed model_id=%s public_id=%s region=%s",
            model_id, public_id, region,
        )
        raise
    out = converse_to_openai(
        resp, public_id, f"chatcmpl-{uuid.uuid4().hex}", int(time.time())
    )
    rid = request_id_of(resp)
    if rid:
        out["upstream_request_id"] = rid
    _log_outcome(model_id, public_id, resp.get("stopReason"), out["usage"], streamed=False)
    return out


def _sse(obj: dict) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


async def stream(
    model_id: str, body: dict, region: str, public_id: str,
    defaults: "InferenceDefaults | None" = None,
    outcome: dict | None = None,
) -> AsyncIterator[bytes]:
    """Streaming completion as OpenAI SSE chunks.

    boto3's converse_stream returns a synchronous EventStream; iterate it in a
    worker thread and hand chunks to the async generator via a queue so the
    FastAPI event loop is never blocked.

    `outcome`, when given, is filled as the stream ends with "stop_reason"
    (raw Converse), "finish_reason" and "usage" (always captured, whether or
    not the client asked for a usage frame) so the caller can write them to
    the usage ledger.
    """
    kwargs = openai_to_converse(body, defaults, prompt_cache=supports_prompt_cache(model_id), cache_key=model_id)
    completion_id = f"chatcmpl-{uuid.uuid4().hex}"
    created = int(time.time())
    include_usage = bool((body.get("stream_options") or {}).get("include_usage"))

    def base(delta: dict, finish: str | None = None) -> dict:
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": public_id,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }

    queue: asyncio.Queue = asyncio.Queue()
    loop = asyncio.get_running_loop()
    # Set when this generator is closed early (the client went away, ORG-171
    # browser stream). The worker then closes the Converse event stream, which
    # ends the upstream call instead of reading it to the end.
    stop = threading.Event()
    # Filled by the worker as soon as the call is accepted (or fails); _relay
    # puts it on the first content chunk, the error frame and the last chunk.
    meta: dict[str, str] = {}

    def worker() -> None:
        try:
            resp = _client(region).converse_stream(modelId=model_id, **kwargs)
            rid = request_id_of(resp)
            if rid:
                meta["upstream_request_id"] = rid
            events = resp["stream"]
            for event in events:
                if stop.is_set():
                    close = getattr(events, "close", None)
                    if close is not None:
                        close()
                    logger.info("bedrock stream() cancelled by the caller model_id=%s", model_id)
                    break
                loop.call_soon_threadsafe(queue.put_nowait, ("event", event))
        except Exception as exc:  # surface upstream errors into the stream
            # Previously this was swallowed with no server-side trace at all —
            # a throttled/erroring call would show as a clean "200 OK" in the
            # access log with an empty reply on the client end. Log it here so
            # a repeat is diagnosable from `docker logs` instead of guesswork.
            logger.exception(
                "bedrock stream() failed model_id=%s public_id=%s region=%s",
                model_id, public_id, region,
            )
            rid = request_id_of_error(exc)
            if rid and "upstream_request_id" not in meta:
                meta["upstream_request_id"] = rid
            loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
        finally:
            loop.call_soon_threadsafe(queue.put_nowait, ("done", None))

    loop.run_in_executor(None, worker)
    try:
        async for frame in _relay(queue, base, outcome, model_id, public_id, include_usage, meta):
            yield frame
    finally:
        stop.set()


async def _relay(queue, base, outcome, model_id, public_id, include_usage,
                 meta: dict | None = None) -> AsyncIterator[bytes]:
    """The queue -> OpenAI SSE half of stream(); split out so stream() can
    signal the worker in a finally block when its caller closes it early."""
    # Open with the assistant role so clients see a well-formed first chunk.
    yield _sse(base({"role": "assistant"}))
    rid_sent = False

    def stamp(chunk: dict) -> dict:
        """Add the provider request id to a chunk once it is known. The id rides
        the first chunk after the call is accepted, so a stream that is stopped
        or fails midway still carries it (the last chunk is never reached then)."""
        nonlocal rid_sent
        rid = (meta or {}).get("upstream_request_id")
        if rid and not rid_sent:
            chunk["upstream_request_id"] = rid
            rid_sent = True
        return chunk

    finish_reason = "stop"
    stop_reason: str | None = None
    usage: dict | None = None
    # A failed call, for the usage ledger: the error text and status 502.
    failure: dict = {}
    # Converse indexes content blocks (text and tool calls share one sequence);
    # OpenAI indexes tool_calls on their own. Map block index -> tool_call index.
    tool_index_by_block: dict[int, int] = {}
    next_tool_index = 0
    while True:
        kind, payload = await queue.get()
        if kind == "done":
            break
        if kind == "error":
            # Emit a terminal error frame, then close cleanly.
            stop_reason = "gateway_error"
            failure = {"error": f"{type(payload).__name__}: {payload}"[:500], "upstream_status": 502}
            err = base({}, "stop") | {"error": str(payload)}
            if (meta or {}).get("upstream_request_id"):
                err["upstream_request_id"] = meta["upstream_request_id"]
            yield _sse(err)
            break
        event = payload
        if "contentBlockStart" in event:
            # A tool call opens here: id + name arrive now, arguments stream as
            # toolUse.input deltas on the matching contentBlockIndex.
            start = event["contentBlockStart"].get("start") or {}
            tu = start.get("toolUse")
            if tu:
                block_idx = event["contentBlockStart"].get("contentBlockIndex")
                tool_index_by_block[block_idx] = next_tool_index
                yield _sse(stamp(base({"tool_calls": [{
                    "index": next_tool_index,
                    "id": tu.get("toolUseId") or "",
                    "type": "function",
                    "function": {"name": tu.get("name") or "", "arguments": ""},
                }]})))
                next_tool_index += 1
        elif "contentBlockDelta" in event:
            cbd = event["contentBlockDelta"]
            delta = cbd.get("delta", {})
            if "text" in delta:
                yield _sse(stamp(base({"content": delta["text"]})))
            elif "toolUse" in delta:
                # Partial JSON string fragment for the open tool call.
                tool_idx = tool_index_by_block.get(cbd.get("contentBlockIndex"), 0)
                yield _sse(stamp(base({"tool_calls": [{
                    "index": tool_idx,
                    "function": {"arguments": (delta["toolUse"] or {}).get("input", "")},
                }]})))
            elif "reasoningContent" in delta:
                rt = (delta["reasoningContent"] or {}).get("text")
                if rt:
                    yield _sse(stamp(base({"reasoning_content": rt})))
        elif "messageStop" in event:
            stop_reason = event["messageStop"].get("stopReason")
            finish_reason = _finish_reason(stop_reason)
        elif "metadata" in event:
            usage = _usage(event["metadata"].get("usage"))

    if outcome is not None:
        # The client's last chunk keeps finish_reason "stop"; the ledger row of
        # a failed call says "error" (same rule as vertex.stream).
        outcome.update(stop_reason=stop_reason, finish_reason="error" if failure else finish_reason,
                       usage=usage, **failure)
    _log_outcome(model_id, public_id, stop_reason, usage, streamed=True)
    final = base({}, finish_reason)
    if stop_reason:
        final["choices"][0]["upstream_stop_reason"] = stop_reason
    if meta and meta.get("upstream_request_id"):
        final["upstream_request_id"] = meta["upstream_request_id"]
    if include_usage and usage is not None:
        final["usage"] = usage
    yield _sse(final)
    yield b"data: [DONE]\n\n"
