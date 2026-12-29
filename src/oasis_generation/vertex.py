"""Vertex AI (Gemini) backend for the gateway (GEN-014 section 7.3).

Translates the gateway's OpenAI chat-completions surface <-> Gemini
GenerateContent through the `google-genai` SDK (`vertexai=True`), so the Gemini
models sit behind the same facade as Bedrock and the runner.

Project = provider cache setting (GEN-014 B1). Vertex caching is a PROJECT
setting, not a request setting, so the gateway holds two projects:
  cache on   VERTEX_PROJECT_CACHE_ON   (cacheConfig retentionType DURABLE)
  cache off  VERTEX_PROJECT_CACHE_OFF  (cacheConfig disableCache true)
`VERTEX_PROVIDER_CACHE` (on|off, default on) selects one for every call. The
per-user toggle is a later change: it passes `cache=` to `target()`. Fail closed:
"off" with no cache-off project is "not configured"; the gateway never falls
back to the cache-on project.

Credentials (no key file, in the image or anywhere else):
  1. Workload Identity Federation, when VERTEX_WIF_AUDIENCE and
     VERTEX_SERVICE_ACCOUNT are set. The gateway signs an AWS STS
     GetCallerIdentity request with its own AWS credentials, Google STS exchanges
     it for a federated token, and that token impersonates the service account.
     google-auth's built-in AWS source reads only EC2 instance metadata or the
     AWS_ACCESS_KEY_ID variables. An ECS/Fargate task has neither (its
     credentials come from the container endpoint 169.254.170.2), so the AWS
     credentials come from boto3 through a custom supplier (`_BotoSupplier`).
  2. Else Application Default Credentials (a developer's `gcloud auth
     application-default login`, or a GCP runtime).

Grounding: this module builds function-declaration tools only. Google Search,
Google Maps and every other Google-side tool are never sent (Search grounding
keeps data 3 days, Maps grounding 30 days; GEN-014 7.3). `_check_tools` refuses
any other tool key before a call.

Thought signatures: Gemini 3 and later return a `thought_signature` on a
function-call part and answer HTTP 400 when a later request has that call
without one (dev probe 2026-12-10). The signature rides on the OpenAI tool call
as `extra_content.google.thought_signature` (base64; the shape of Google's own
OpenAI-compatible surface). A caller that does not send it back gets Google's
documented placeholder `skip_thought_signature_validator` (probe: HTTP 200).

Usage (OpenAI shape, same contract as bedrock._usage):
  prompt_tokens      = promptTokenCount (includes cached tokens) + toolUsePromptTokenCount
  completion_tokens  = candidatesTokenCount + thoughtsTokenCount (Google bills
                       thinking tokens as output)
  cached share       = cachedContentTokenCount (implicit cache: read only, no
                       write charge before 2027-01-12)

Token count for the model panel: `count_tokens` (Vertex countTokens, no charge).
Exact for Gemini 3.x. For Gemini 4 the billed promptTokenCount is higher by a
fixed part plus 5 tokens per content; the catalog holds that overhead
(`count_fixed`, `count_per_message`).
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import logging
import os
import hashlib
import hmac
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .bedrock import _content_to_text, _resolve_inference

if TYPE_CHECKING:
    from .catalog import CatalogEntry, InferenceDefaults
    from .config import Settings

logger = logging.getLogger(__name__)

_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
_TIMEOUT_MS = 300_000
# Google's documented placeholder for a function call that has no signature.
SKIP_SIGNATURE = b"skip_thought_signature_validator"
# The only tool key this backend may send. See "Grounding" above.
_ALLOWED_TOOL_KEYS = frozenset({"function_declarations"})
_DATA_URI_RE = re.compile(r"^data:(image/(?:png|jpe?g|gif|webp|heic|heif));base64,(.+)$", re.IGNORECASE | re.DOTALL)


# ---- safety identifier ----------------------------------------------------------------

# Google "Abuse monitoring" page, "Pass an end-user safety identifier in API
# calls" (read 2026-12-10): labels.safety_identifier, 1 to 63 characters of
# [a-z0-9_-], no personal data. With it, a policy action hits one end user and
# not the whole project.
SAFETY_LABEL = "safety_identifier"
_SAFETY_DOMAIN = b"oasis-generation/vertex-safety-identifier/v1\0"
_SAFETY_KEY_MIN = 32
_safety_key_warned = False


def safety_identifier(settings: "Settings", subject: str | None) -> str | None:
    """A stable pseudonym of `subject` (a user id, or "svc:<client>") for Google.

    HMAC-SHA256 of the subject with the gateway key VERTEX_SAFETY_ID_KEY, first
    32 hex characters (128 bits). Without the key Google cannot go from the
    value to the subject, and cannot test a guessed subject. The raw subject is
    never sent. No key, a key under 32 characters, or no subject -> None: the
    request goes out with no label (fail closed to "no label")."""
    global _safety_key_warned
    key = settings.vertex_safety_id_key.get_secret_value().strip()
    if not subject or len(key) < _SAFETY_KEY_MIN:
        if key and not _safety_key_warned:
            _safety_key_warned = True
            logger.warning("VERTEX_SAFETY_ID_KEY is under %d characters: no safety_identifier is sent", _SAFETY_KEY_MIN)
        return None
    return hmac.new(key.encode(), _SAFETY_DOMAIN + subject.encode(), hashlib.sha256).hexdigest()[:32]


def service_subject(client: str, body: dict) -> str:
    """The subject of a service-token call: the client name, plus the end user
    the client names in `safety_identifier` or `user` (OpenAI fields), so a
    client with many end users gets one pseudonym for each. The value is only
    hashed (safety_identifier above); it is never sent to Google as it is."""
    for field in ("safety_identifier", "user"):
        end_user = body.get(field)
        if isinstance(end_user, str) and end_user.strip():
            return f"svc:{client}:{end_user.strip()}"
    return f"svc:{client}"


# ---- thinking level -------------------------------------------------------------------

_LEVEL_ORDER = ("minimal", "low", "medium", "high", "xhigh")
# reasoning_effort / output_config.effort values -> the level asked for.
_LEVEL_OF_EFFORT = {"none": "minimal", "minimal": "minimal", "low": "low", "medium": "medium",
                    "high": "high", "xhigh": "xhigh", "max": "xhigh"}


def _thinking_level(body: dict, defaults: "InferenceDefaults | None") -> str | None:
    """The Gemini `thinking_level` for one request, or None (send nothing).

    Explicit reasoning_effort (else output_config.effort) > the selected
    profile > the default profile. The wanted level is moved to the nearest
    level the model accepts: the next higher one when it exists, else the
    highest (a level outside the list gets HTTP 400 from Google). Gemini 3 and
    Gemini 4 take `thinking_level`; `thinking_budget` (Gemini 2.5) is never sent."""
    levels = tuple(defaults.thinking_levels) if defaults else ()
    if not levels:
        return None
    wanted: str | None = None
    asked = body.get("reasoning_effort")
    if not asked:
        oc = body.get("output_config")
        asked = oc.get("effort") if isinstance(oc, dict) else None
    if asked:
        wanted = _LEVEL_OF_EFFORT.get(str(asked).lower())
    if wanted is None and defaults.profiles:
        prof = defaults.profiles.get(body.get("profile") or defaults.default_profile) \
            or defaults.profiles.get(defaults.default_profile)
        wanted = _LEVEL_OF_EFFORT.get((prof.effort or "").lower()) if prof else None
    if wanted is None:
        return None
    rank = _LEVEL_ORDER.index(wanted)
    accepted = sorted((lv for lv in levels if lv in _LEVEL_ORDER), key=_LEVEL_ORDER.index)
    if not accepted:
        return None
    for lv in accepted:
        if _LEVEL_ORDER.index(lv) >= rank:
            return lv.upper()
    return accepted[-1].upper()


# Google counts thought tokens in max_output_tokens. Below this limit a request
# cannot pay for thinking above LOW.
_SMALL_OUTPUT_LIMIT = 8192


def _level_for_limit(level: str, max_tokens: int, defaults: "InferenceDefaults | None") -> str:
    """The thinking level a request with this output limit can pay for.

    Probe 2026-12-29, one summary request of about 1,500 words:
      - limit 4,000, MEDIUM or HIGH (gemini-4-carbon, gemini-4-neon,
        gemini-helium): 4,000 thought tokens, 0 characters of text, MAX_TOKENS.
      - limit 12,000, HIGH (gemini-4-carbon): 12,000 thought tokens, 0 characters.
      - limit 4,000, LOW (gemini-4-carbon): 0 thought tokens, 10,677 characters, STOP.
      - limit 32,000 (gemini-4-carbon): MEDIUM used 5,444 thought tokens, HIGH 16,889.
    So a caller that asks for a short answer (a summary step with a 4,000-token
    limit) got an empty answer on every call. Under _SMALL_OUTPUT_LIMIT the level
    is lowered to LOW, or to the highest accepted level under LOW; a model with
    no such level keeps its lowest level. A level is never raised."""
    if max_tokens >= _SMALL_OUTPUT_LIMIT:
        return level
    low = _LEVEL_ORDER.index("low")
    if _LEVEL_ORDER.index(level.lower()) <= low:
        return level
    accepted = sorted((lv for lv in (defaults.thinking_levels if defaults else ())
                       if lv in _LEVEL_ORDER), key=_LEVEL_ORDER.index)
    at_or_under = [lv for lv in accepted if _LEVEL_ORDER.index(lv) <= low]
    if at_or_under:
        return at_or_under[-1].upper()
    return accepted[0].upper() if accepted else level


class VertexNotConfigured(Exception):
    """No Vertex project for the selected cache setting."""


@dataclass(frozen=True)
class Target:
    """Where one call goes and how it authenticates."""

    project: str
    location: str = "global"
    wif_audience: str = ""
    service_account: str = ""
    aws_region: str = "us-east-1"
    http2_ping_seconds: float = 0.0


def configured(settings: "Settings", cache: bool | None = None) -> bool:
    return bool(_project(settings, cache))


def _project(settings: "Settings", cache: bool | None) -> str:
    use_cache = settings.vertex_provider_cache == "on" if cache is None else cache
    return (settings.vertex_project_cache_on if use_cache else settings.vertex_project_cache_off).strip()


def target(settings: "Settings", cache: bool | None = None) -> Target:
    """The Vertex target for one call. `cache`: None = VERTEX_PROVIDER_CACHE;
    True/False = the caller's own setting (the later per-user toggle).
    Raises VertexNotConfigured; never falls back to the other project."""
    project = _project(settings, cache)
    if not project:
        raise VertexNotConfigured("no Vertex AI project is configured for this cache setting")
    return Target(
        project=project,
        location=settings.vertex_location,
        wif_audience=settings.vertex_wif_audience.strip(),
        service_account=settings.vertex_service_account.strip(),
        aws_region=os.environ.get("AWS_REGION") or os.environ.get("AWS_DEFAULT_REGION") or settings.bedrock_region,
        http2_ping_seconds=_ping_seconds(settings.vertex_http2_ping_seconds),
    )


def _ping_seconds(raw: str) -> float:
    """VERTEX_HTTP2_PING_SECONDS as a number; 0 (off) for an empty, bad or negative value."""
    try:
        value = float((raw or "0").strip() or 0)
    except ValueError:
        logger.warning("VERTEX_HTTP2_PING_SECONDS=%r is not a number: HTTP/2 ping is off", raw)
        return 0.0
    return value if value > 0 else 0.0


# ---- credentials and client ---------------------------------------------------------

def _wif_credentials(audience: str, service_account: str, aws_region: str):
    """AWS -> GCP Workload Identity Federation with service account impersonation."""
    import boto3
    from google.auth import aws

    class _BotoSupplier(aws.AwsSecurityCredentialsSupplier):
        """AWS credentials from the boto3 default chain (ECS task role, profile, env)."""

        def get_aws_security_credentials(self, context, request):
            creds = boto3.Session().get_credentials()
            if creds is None:
                raise RuntimeError("no AWS credentials for Workload Identity Federation")
            frozen = creds.get_frozen_credentials()
            return aws.AwsSecurityCredentials(frozen.access_key, frozen.secret_key, frozen.token)

        def get_aws_region(self, context, request):
            return aws_region

    return aws.Credentials(
        audience=audience,
        subject_token_type="urn:ietf:params:aws:token-type:aws4_request",
        token_url="https://sts.googleapis.com/v1/token",
        service_account_impersonation_url=(
            "https://iamcredentials.googleapis.com/v1/projects/-/serviceAccounts/"
            f"{service_account}:generateAccessToken"
        ),
        aws_security_credentials_supplier=_BotoSupplier(),
        scopes=_SCOPES,
    )


def _credentials(tg: Target):
    if tg.wif_audience and tg.service_account:
        return _wif_credentials(tg.wif_audience, tg.service_account, tg.aws_region)
    if tg.wif_audience or tg.service_account:
        raise VertexNotConfigured("VERTEX_WIF_AUDIENCE and VERTEX_SERVICE_ACCOUNT must be set together")
    import google.auth

    creds, _ = google.auth.default(scopes=_SCOPES)
    return creds


# ---- HTTP/2 ping ------------------------------------------------------------------------
#
# Some network paths close a connection that carries no data byte for 60 s. A
# Gemini call can be silent for longer: before the first thought summary, and
# for the full time of a call that is not streamed. Measured 2026-12-29 through
# one consumer VPN service, the same call each time (about 100 s, not streamed):
#   - HTTP/1.1 or HTTP/2, no ping: closed at 60.1 s ("Server disconnected
#     without sending a response"; Google records 499).
#   - TCP keepalive each 15 s or 20 s: closed at 60.1 s.
#   - HTTP/2 with a PING frame each 20 s: complete (4 ping replies).
#   - The same call with the VPN off: complete after 151.6 s with no ping.
# A PING frame and its reply are data bytes on the connection, so the path sees
# traffic. The SDK and its HTTP library have no ping function, so the ping is
# written through the internal HTTP/2 objects of httpcore2. If those objects
# change, _ping_open_streams sends nothing and logs it once; calls still work.

_ping_warned = False


async def _ping_open_streams(pool: Any) -> int:
    """Send one PING frame on each HTTP/2 connection of `pool` that has an open
    call. Returns the number of connections that got a ping."""
    global _ping_warned
    sent = 0
    for conn in list(getattr(pool, "connections", None) or []):
        inner = getattr(conn, "_connection", None)
        state = getattr(inner, "_h2_state", None)
        if state is None or not getattr(inner, "_events", None):
            continue  # HTTP/1.1, not connected yet, or no open call
        try:
            async with inner._write_lock:
                state.ping(os.urandom(8))
                data = state.data_to_send()
                if data:
                    await inner._network_stream.write(data, timeout=5.0)
            sent += 1
        except Exception as exc:  # noqa: BLE001 - a ping must never break a call
            if not _ping_warned:
                _ping_warned = True
                logger.warning("vertex HTTP/2 ping failed (%s: %s); later failures are not logged",
                               type(exc).__name__, exc)
    return sent


async def _ping_loop(pool: Any, seconds: float) -> None:
    while True:
        await asyncio.sleep(seconds)
        await _ping_open_streams(pool)


def _ping_transport(seconds: float):
    """An HTTP/2 transport for the SDK's async client that pings open calls."""
    import httpx2

    class PingTransport(httpx2.AsyncHTTPTransport):
        def __init__(self) -> None:
            super().__init__(http2=True)
            self._ping_task: asyncio.Task | None = None

        async def handle_async_request(self, request):
            # Started on the first call, in the event loop that makes the calls.
            if self._ping_task is None or self._ping_task.done():
                self._ping_task = asyncio.get_running_loop().create_task(_ping_loop(self._pool, seconds))
            return await super().handle_async_request(request)

        async def aclose(self) -> None:
            if self._ping_task is not None:
                self._ping_task.cancel()
            await super().aclose()

    return PingTransport()


_clients: dict[Target, Any] = {}
_clients_lock = threading.Lock()


def _client(tg: Target):
    """One SDK client per target, kept for the life of the process (a client
    that is garbage collected closes its HTTP connections: probe 2026-12-10)."""
    with _clients_lock:
        client = _clients.get(tg)
        if client is None:
            from google import genai
            from google.genai import types

            options: dict[str, Any] = {"timeout": _TIMEOUT_MS}
            if tg.http2_ping_seconds > 0:
                options["async_client_args"] = {"transport": _ping_transport(tg.http2_ping_seconds)}
            client = genai.Client(
                vertexai=True, project=tg.project, location=tg.location, credentials=_credentials(tg),
                http_options=types.HttpOptions(**options),
            )
            _clients[tg] = client
        return client


# ---- request translation --------------------------------------------------------------

def _user_parts(content: Any) -> list[dict]:
    """OpenAI user content (str | list of parts) -> Gemini parts (text + inline images)."""
    if isinstance(content, str):
        return [{"text": content}] if content else []
    parts: list[dict] = []
    if isinstance(content, list):
        for p in content:
            if isinstance(p, str):
                if p:
                    parts.append({"text": p})
                continue
            if not isinstance(p, dict):
                continue
            ptype = p.get("type")
            if ptype in (None, "text", "input_text") and p.get("text"):
                parts.append({"text": str(p["text"])})
            elif ptype == "image_url":
                iu = p.get("image_url")
                url = iu.get("url") if isinstance(iu, dict) else iu
                m = _DATA_URI_RE.match(url) if isinstance(url, str) else None
                if not m:
                    # A remote URL would make Google fetch it; only inline data is sent.
                    logger.info("vertex: image part dropped (not a base64 data URI)")
                    continue
                try:
                    data = base64.b64decode(m.group(2), validate=False)
                except (binascii.Error, ValueError):
                    continue
                mime = m.group(1).lower().replace("image/jpg", "image/jpeg")
                parts.append({"inline_data": {"mime_type": mime, "data": data}})
    return parts


def _tool_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


def _signature_of(tool_call: dict) -> bytes:
    """The thought signature a caller sent back on a tool call, else the placeholder."""
    extra = tool_call.get("extra_content")
    sig = ((extra.get("google") or {}).get("thought_signature") if isinstance(extra, dict) else None)
    if isinstance(sig, str) and sig:
        try:
            return base64.b64decode(sig, validate=True)
        except (binascii.Error, ValueError):
            pass
    return SKIP_SIGNATURE


def _tools(body: dict) -> list[dict] | None:
    """OpenAI function tools -> one Gemini tool with function declarations.
    Any other tool type is dropped. tool_choice "none" sends no tools."""
    tools = body.get("tools")
    if not tools or body.get("tool_choice") == "none":
        return None
    decls: list[dict] = []
    for t in tools:
        if not isinstance(t, dict) or t.get("type") != "function":
            continue
        fn = t.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        decl: dict[str, Any] = {
            "name": name,
            "parameters_json_schema": fn.get("parameters") or {"type": "object", "properties": {}},
        }
        if fn.get("description"):
            decl["description"] = fn["description"]
        decls.append(decl)
    return [{"function_declarations": decls}] if decls else None


def _tool_config(choice: Any) -> dict | None:
    if choice == "required":
        return {"function_calling_config": {"mode": "ANY"}}
    if isinstance(choice, dict) and choice.get("type") == "function":
        name = (choice.get("function") or {}).get("name")
        if name:
            return {"function_calling_config": {"mode": "ANY", "allowed_function_names": [name]}}
    return None


def _check_tools(config: dict) -> None:
    """Refuse every tool that is not a function declaration (no Search grounding,
    no Maps grounding, no code execution, no URL context). Defence in depth:
    `_tools` builds function declarations only."""
    for tool in config.get("tools") or []:
        bad = set(tool) - _ALLOWED_TOOL_KEYS
        if bad:
            raise ValueError(f"vertex: tool type not allowed: {sorted(bad)}")


def openai_to_genai(
    body: dict, defaults: "InferenceDefaults | None" = None, safety_id: str | None = None,
) -> tuple[list[dict], dict]:
    """OpenAI chat-completions body -> (Gemini contents, GenerateContentConfig dict).

    system/developer -> system_instruction; user -> role "user"; assistant ->
    role "model" (text and function calls); role "tool" -> a function_response
    part in a user content. Neighbouring contents of one role are merged (the
    responses to parallel calls must be in one content), but a tool-result
    content and a text/media content are never merged: user text after the tool
    results goes in its own user content. Google answers HTTP 400 "Requests
    ending with a model turn are not supported." to a user content that holds
    function_response parts AND text (probe on gemini-4-neon 2026-12-23: results
    only -> 200; results + text in one content -> 400; results, then a separate
    text content -> 200). openclaw adds a text message after the tool results on
    each request, so every tool round trip failed before this split.

    `safety_id` (safety_identifier(): already a pseudonym) goes out as
    labels.safety_identifier. A `safety_identifier` or `user` field of the body
    is never copied to the request.
    """
    system: list[str] = []
    contents: list[dict] = []
    call_names: dict[str, str] = {}

    def tool_results(parts: list[dict]) -> bool:
        return any("function_response" in p for p in parts)

    def add(role: str, parts: list[dict]) -> None:
        if not parts:
            return
        if (contents and contents[-1]["role"] == role
                and tool_results(contents[-1]["parts"]) == tool_results(parts)):
            contents[-1]["parts"].extend(parts)
        else:
            contents.append({"role": role, "parts": parts})

    for msg in body.get("messages") or []:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role in ("system", "developer"):
            text = _content_to_text(msg.get("content"))
            if text:
                system.append(text)
        elif role == "assistant":
            parts: list[dict] = []
            text = _content_to_text(msg.get("content"))
            if text:
                parts.append({"text": text})
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                name = fn.get("name") or ""
                if tc.get("id"):
                    call_names[tc["id"]] = name
                parts.append({
                    "function_call": {"name": name, "args": _tool_args(fn.get("arguments"))},
                    "thought_signature": _signature_of(tc),
                })
            add("model", parts)
        elif role == "tool":
            name = msg.get("name") or call_names.get(msg.get("tool_call_id") or "", "") or "tool"
            add("user", [{"function_response": {
                "name": name,
                "response": {"result": _content_to_text(msg.get("content")) or "(no content)"},
            }}])
        else:
            add("user", _user_parts(msg.get("content")))

    _thinking, _effort, max_tokens, allow_temp, allow_samp = _resolve_inference(body, defaults)
    config: dict[str, Any] = {"max_output_tokens": max_tokens}
    level = _thinking_level(body, defaults)
    if level:
        # Only a limit that the request itself sends: a profile sets its own
        # level and limit together.
        if body.get("max_tokens") or body.get("max_completion_tokens"):
            level = _level_for_limit(level, max_tokens, defaults)
        # include_thoughts: Google then sends thought summaries while the model
        # thinks. Without them the connection carries no byte until the answer
        # starts, and it is closed after 60 s of silence ("Server disconnected
        # without sending a response"; probe 2026-12-20 on gemini-4-neon HIGH:
        # 60.1 s and 0 chunks without, 138.8 s and 32 chunks, largest gap 5.9 s,
        # with). The summaries go to the caller as reasoning_content (_Reader).
        config["thinking_config"] = {"thinking_level": level, "include_thoughts": True}
    if safety_id:
        config["labels"] = {SAFETY_LABEL: safety_id}
    if system:
        config["system_instruction"] = "\n\n".join(system)
    if body.get("temperature") is not None and allow_temp:
        config["temperature"] = float(body["temperature"])
    if body.get("top_p") is not None and allow_samp:
        config["top_p"] = float(body["top_p"])
    stop = body.get("stop")
    if stop:
        config["stop_sequences"] = [stop] if isinstance(stop, str) else [str(s) for s in stop][:5]
    tools = _tools(body)
    if tools:
        config["tools"] = tools
        # Streamed arguments. Without the flag Vertex sends a function call only
        # when its last argument is complete, so a long call (a file written in
        # one argument) sends no byte while it is generated, and the connection
        # is closed after 60 s of silence. Probe 2026-12-28 on gemini-4-neon,
        # one call of about 70,000 characters: flag off = closed 60.0 s after
        # the last thought chunk; flag on = complete, 294 chunks, largest gap
        # 5.3 s. All six enabled Gemini models accept the flag. _Reader folds
        # the fragments.
        tool_config = _tool_config(body.get("tool_choice")) or {"function_calling_config": {}}
        tool_config["function_calling_config"]["stream_function_call_arguments"] = True
        config["tool_config"] = tool_config
    _check_tools(config)
    return contents, config


# ---- response translation -------------------------------------------------------------

# Gemini finishReason -> OpenAI finish_reason. An unknown value maps to "stop"
# and is logged; the raw value rides on the response as upstream_stop_reason.
_FINISH_REASON = {
    "STOP": "stop",
    "MAX_TOKENS": "length",
    "SAFETY": "content_filter",
    "RECITATION": "content_filter",
    "LANGUAGE": "content_filter",
    "BLOCKLIST": "content_filter",
    "PROHIBITED_CONTENT": "content_filter",
    "SPII": "content_filter",
    "MODEL_ARMOR": "content_filter",
    "IMAGE_SAFETY": "content_filter",
    "IMAGE_PROHIBITED_CONTENT": "content_filter",
    # No OpenAI equivalent: the model made a call the API could not use.
    "MALFORMED_FUNCTION_CALL": "stop",
    "UNEXPECTED_TOOL_CALL": "stop",
    "TOO_MANY_TOOL_CALLS": "stop",
    "MISSING_THOUGHT_SIGNATURE": "stop",
    "MALFORMED_RESPONSE": "stop",
    "OTHER": "stop",
}
_NORMAL_STOP = frozenset({"STOP", "MAX_TOKENS"})


def _enum_name(value: Any) -> str | None:
    if value is None:
        return None
    return str(getattr(value, "name", None) or getattr(value, "value", None) or value)


def _finish_reason(stop_reason: str | None, has_tool_calls: bool) -> str:
    if stop_reason and stop_reason.startswith("blocked:"):
        return "content_filter"
    finish = _FINISH_REASON.get(stop_reason or "")
    if finish is None:
        logger.warning("vertex unknown finishReason=%r mapped to finish_reason=stop", stop_reason)
        finish = "stop"
    return "tool_calls" if has_tool_calls and finish == "stop" else finish


def _usage(meta: Any) -> dict | None:
    if meta is None:
        return None

    def num(name: str) -> int:
        v = getattr(meta, name, None)
        return v if isinstance(v, int) and v > 0 else 0

    prompt = num("prompt_token_count") + num("tool_use_prompt_token_count")
    thoughts = num("thoughts_token_count")
    completion = num("candidates_token_count") + thoughts
    cached = min(num("cached_content_token_count"), prompt)
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": thoughts},
        "cache_read_input_tokens": cached,
        "cache_write_input_tokens": 0,
    }


# ---- streamed function-call arguments ---------------------------------------------------

# One step of a `json_path` of a partial argument: `.name`, `['name']` or `[3]`.
_PATH_STEP = re.compile(r"""\.([^.\[\]{}]+)|\[(\d+)\]|\[(?:'([^']*)'|"([^"]*)")\]""")


def _path_steps(json_path: str) -> tuple[list[str | int], str]:
    """(`steps`, `kind`) of a partial-argument path. `$.edits[0].newText` gives
    (["edits", 0, "newText"], ""). A path that ends with `{}` or `[]` names an
    object or an array (kind "{}" or "[]"), which can be empty."""
    kind = ""
    path = json_path
    if path.endswith("{}") or path.endswith("[]"):
        path, kind = path[:-2], path[-2:]
    if not path.startswith("$"):
        raise ValueError(f"partial argument path not understood: {json_path!r}")
    steps: list[str | int] = []
    pos = 1
    while pos < len(path):
        m = _PATH_STEP.match(path, pos)
        if m is None:
            raise ValueError(f"partial argument path not understood: {json_path!r}")
        name, index, single, double = m.groups()
        steps.append(int(index) if index is not None else next(s for s in (name, single, double) if s is not None))
        pos = m.end()
    return steps, kind


def _apply_partial_arg(args: dict, partial: Any) -> None:
    """Fold one streamed fragment into `args` (wire format read on 2026-12-28):

    - `string_value` is one piece of a string; the pieces of one path join in
      the order of arrival, and an empty piece ends the string;
    - `number_value` and `bool_value` are whole values;
    - a path that ends with `{}` or `[]` is an object or an array;
    - a fragment with a path and no value is null.

    A path that cannot be read raises ValueError: a failed call is better than
    a tool call with wrong arguments."""
    json_path = str(getattr(partial, "json_path", None) or "")
    steps, kind = _path_steps(json_path)
    if not steps:
        return  # the root object: `args` is there already
    node: Any = args
    for step, following in zip(steps, steps[1:] + [None]):
        if isinstance(step, int):
            if not isinstance(node, list):
                raise ValueError(f"partial argument path does not fit the arguments: {json_path!r}")
            while len(node) <= step:
                node.append(None)
        elif not isinstance(node, dict):
            raise ValueError(f"partial argument path does not fit the arguments: {json_path!r}")
        if following is None:
            break
        child = node[step] if isinstance(step, int) else node.get(step)
        if not isinstance(child, (dict, list)):
            child = [] if isinstance(following, int) else {}
            node[step] = child
        node = child
    key = steps[-1]
    current = node[key] if isinstance(key, int) else node.get(key)
    string = getattr(partial, "string_value", None)
    number = getattr(partial, "number_value", None)
    boolean = getattr(partial, "bool_value", None)
    if kind:
        wanted = dict if kind == "{}" else list
        if not isinstance(current, wanted):
            node[key] = wanted()
    elif string is not None:
        node[key] = (current if isinstance(current, str) else "") + string
    elif boolean is not None:
        node[key] = bool(boolean)
    elif number is not None:
        node[key] = int(number) if float(number).is_integer() else float(number)
    else:
        node[key] = None


class _Reader:
    """Folds GenerateContent responses (one, or the chunks of a stream) into
    OpenAI deltas, and keeps the stop reason, the usage and the response id."""

    def __init__(self) -> None:
        self.stop_reason: str | None = None
        self.usage: dict | None = None
        self.response_id: str | None = None
        self.tool_calls = 0
        # The function call whose arguments are still arriving (streamed
        # arguments): {"id", "name", "sig", "args"}. None between calls.
        self._open: dict | None = None

    def _close_call(self) -> dict:
        """The OpenAI delta of the open function call. Ends the call."""
        open_call, self._open = self._open, None
        assert open_call is not None
        call: dict[str, Any] = {
            "index": self.tool_calls,
            "id": open_call["id"] or f"call_{uuid.uuid4().hex[:24]}",
            "type": "function",
            "function": {"name": open_call["name"], "arguments": json.dumps(open_call["args"])},
        }
        sig = open_call["sig"]
        if isinstance(sig, (bytes, bytearray)) and sig:
            call["extra_content"] = {"google": {"thought_signature": base64.b64encode(bytes(sig)).decode()}}
        self.tool_calls += 1
        return {"tool_calls": [call]}

    def _function_call(self, part: Any, fc: Any) -> list[dict]:
        """One function_call part. A call arrives whole (`args`), or in parts:
        the first part has the name, each part can have `partial_args`, and
        every part but the last has `will_continue`. The caller gets ONE delta
        with the complete arguments, when the call ends."""
        out: list[dict] = []
        name = getattr(fc, "name", None)
        if name:
            if self._open is not None:  # a new call ends the call before it
                out.append(self._close_call())
            self._open = {
                "id": getattr(fc, "id", None),
                "name": name,
                "sig": getattr(part, "thought_signature", None),
                "args": dict(getattr(fc, "args", None) or {}),
            }
        if self._open is None:
            return out  # a fragment with no call to belong to
        for partial in getattr(fc, "partial_args", None) or []:
            _apply_partial_arg(self._open["args"], partial)
        if not getattr(fc, "will_continue", None):
            out.append(self._close_call())
        return out

    def deltas(self, resp: Any) -> list[dict]:
        out: list[dict] = []
        rid = getattr(resp, "response_id", None)
        if isinstance(rid, str) and rid:
            self.response_id = rid
        usage = _usage(getattr(resp, "usage_metadata", None))
        if usage is not None:
            self.usage = usage
        feedback = getattr(resp, "prompt_feedback", None)
        block = _enum_name(getattr(feedback, "block_reason", None)) if feedback is not None else None
        if block:
            self.stop_reason = f"blocked:{block}"
        for cand in (getattr(resp, "candidates", None) or [])[:1]:
            content = getattr(cand, "content", None)
            for part in (getattr(content, "parts", None) or []):
                fc = getattr(part, "function_call", None)
                text = getattr(part, "text", None)
                if fc is not None:
                    out.extend(self._function_call(part, fc))
                elif text:
                    out.append({"reasoning_content": text} if getattr(part, "thought", None) else {"content": text})
            finish = _enum_name(getattr(cand, "finish_reason", None))
            if finish:
                self.stop_reason = finish
                if self._open is not None:
                    # The answer ended inside a call. After STOP the arguments
                    # are complete. After any other reason (MAX_TOKENS) they
                    # are cut, and a cut call must not reach the caller: a
                    # client would run it with half of a file.
                    if finish == "STOP":
                        out.append(self._close_call())
                    else:
                        self._open = None
        return out

    @property
    def finish_reason(self) -> str:
        return _finish_reason(self.stop_reason, self.tool_calls > 0)


# ---- failure record ---------------------------------------------------------------------

# Longest Google error text kept in the usage ledger. The text names the fault
# ("Requests ending with a model turn are not supported."); a cap keeps a long
# validation message from growing the ledger.
ERROR_TEXT_MAX = 500
# Part kinds that request_shape() names. Anything else is "other".
_SHAPE_KINDS = ("function_call", "function_response", "inline_data")


def upstream_status(exc: BaseException) -> int:
    """The HTTP status Google answered with (google.genai APIError.code), else
    502 for a failure with no upstream status (credentials, network, SDK)."""
    code = getattr(exc, "code", None)
    return code if isinstance(code, int) and 400 <= code <= 599 else 502


def error_text(exc: BaseException) -> str:
    return str(exc)[:ERROR_TEXT_MAX]


def request_shape(contents: list[dict] | None) -> list[dict]:
    """Role and part kinds of the Gemini `contents`, with part sizes only.

    For a failed request, so a shape fault ("Requests ending with a model turn")
    can be read after the fact. Never the text, tool names, tool arguments or
    tool results: a kind and a size (characters of text, bytes of JSON or of
    inline data) for each part."""
    shape: list[dict] = []
    for content in contents or []:
        parts: list[list] = []
        for part in content.get("parts") or []:
            if part.get("text") is not None:
                kind, size = ("thought" if part.get("thought") else "text"), len(str(part["text"]))
            else:
                kind = next((k for k in _SHAPE_KINDS if part.get(k) is not None), "other")
                value = part.get(kind) if kind != "other" else None
                if kind == "inline_data":
                    data = (value or {}).get("data") or b""
                    size = len(data)
                elif kind == "function_call":
                    size = len(json.dumps((value or {}).get("args") or {}, default=str))
                elif kind == "function_response":
                    size = len(json.dumps((value or {}).get("response") or {}, default=str))
                else:
                    size = 0
            parts.append([kind, size])
        shape.append({"role": str(content.get("role")), "parts": parts})
    return shape


def shape_text(shape: list[dict]) -> str:
    """One log field: `user[text:54] model[function_call:75,function_call:49]`."""
    return " ".join(
        f"{c['role']}[{','.join(f'{k}:{n}' for k, n in c['parts'])}]" for c in shape) or "-"


def _log_outcome(model_id: str, public_id: str, reader: _Reader, streamed: bool) -> None:
    output_tokens = (reader.usage or {}).get("completion_tokens")
    level = logging.INFO if reader.stop_reason in _NORMAL_STOP and output_tokens else logging.WARNING
    logger.log(
        level,
        "vertex done model_id=%s public_id=%s streamed=%s stop_reason=%s output_tokens=%s",
        model_id, public_id, streamed, reader.stop_reason, output_tokens,
    )


async def complete(
    model_id: str, body: dict, tg: Target, public_id: str,
    defaults: "InferenceDefaults | None" = None,
    safety_id: str | None = None,
) -> dict:
    """Non-streaming completion as an OpenAI chat.completion object.

    The upstream call is a STREAM that is folded here: a non-streamed
    generate_content sends no byte until the whole answer is ready, and a
    model that thinks for more than 60 s then loses the connection (see
    openai_to_genai, include_thoughts)."""
    contents, config = openai_to_genai(body, defaults, safety_id)
    reader = _Reader()
    deltas: list[dict] = []
    upstream = None
    try:
        upstream = await _client(tg).aio.models.generate_content_stream(
            model=model_id, contents=contents, config=config)
        async for resp in upstream:
            deltas.extend(reader.deltas(resp))
    except Exception as exc:
        logger.exception(
            "vertex complete() failed model_id=%s public_id=%s project=%s status=%s shape=%s",
            model_id, public_id, tg.project, upstream_status(exc), shape_text(request_shape(contents)))
        raise
    finally:
        aclose = getattr(upstream, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:  # noqa: BLE001 - closing a finished stream must not raise
                pass
    text: list[str] = []
    reasoning: list[str] = []
    tool_calls: list[dict] = []
    for delta in deltas:
        if "content" in delta:
            text.append(delta["content"])
        elif "reasoning_content" in delta:
            reasoning.append(delta["reasoning_content"])
        else:
            tool_calls.extend({k: v for k, v in tc.items() if k != "index"} for tc in delta["tool_calls"])
    message: dict[str, Any] = {"role": "assistant", "content": "".join(text)}
    if reasoning:
        message["reasoning_content"] = "".join(reasoning)
    if tool_calls:
        message["tool_calls"] = tool_calls
        if not text:
            message["content"] = None
    out: dict[str, Any] = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": public_id,
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": reader.finish_reason,
            "upstream_stop_reason": reader.stop_reason,
        }],
        "usage": reader.usage or _usage(object()),
    }
    if reader.response_id:
        out["upstream_request_id"] = reader.response_id
    _log_outcome(model_id, public_id, reader, streamed=False)
    return out


def _sse(obj: dict) -> bytes:
    return f"data: {json.dumps(obj)}\n\n".encode()


async def stream(
    model_id: str, body: dict, tg: Target, public_id: str,
    defaults: "InferenceDefaults | None" = None,
    outcome: dict | None = None,
    safety_id: str | None = None,
) -> AsyncIterator[bytes]:
    """Streaming completion as OpenAI SSE chunks (same contract as bedrock.stream).

    `outcome`, when given, gets "stop_reason" (raw Gemini finishReason),
    "finish_reason" and "usage" as the stream ends, for the usage ledger. An
    upstream error is one frame with "error", then the last chunk. When the
    caller closes this generator early, the SDK stream is closed too, which
    ends the upstream call."""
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

    reader = _Reader()
    rid_sent = False

    def stamp(chunk: dict) -> dict:
        nonlocal rid_sent
        if reader.response_id and not rid_sent:
            chunk["upstream_request_id"] = reader.response_id
            rid_sent = True
        return chunk

    yield _sse(base({"role": "assistant"}))
    failed = False
    failure: dict = {}
    upstream = None
    contents: list[dict] | None = None
    try:
        contents, config = openai_to_genai(body, defaults, safety_id)
        upstream = await _client(tg).aio.models.generate_content_stream(
            model=model_id, contents=contents, config=config)
        async for resp in upstream:
            for delta in reader.deltas(resp):
                yield _sse(stamp(base(delta)))
    except Exception as exc:  # noqa: BLE001 - surface upstream errors into the stream
        # For the usage ledger (main._logged_stream): Google's status and error
        # text, and the role/part shape of the request (no content). The HTTP
        # status of this response is already 200 (the role chunk went out), so
        # the ledger row is where the failure must be visible.
        shape = request_shape(contents)
        failure = {"upstream_status": upstream_status(exc), "error": error_text(exc), "request_shape": shape}
        logger.exception(
            "vertex stream() failed model_id=%s public_id=%s project=%s status=%s shape=%s",
            model_id, public_id, tg.project, failure["upstream_status"], shape_text(shape))
        failed = True
        reader.stop_reason = "gateway_error"
        err = base({}, "stop") | {"error": str(exc)}
        if reader.response_id:
            err["upstream_request_id"] = reader.response_id
        yield _sse(err)
    finally:
        aclose = getattr(upstream, "aclose", None)
        if aclose is not None:
            try:
                await aclose()
            except Exception:  # noqa: BLE001 - closing a finished stream must not raise
                pass

    finish = "stop" if failed else reader.finish_reason
    if outcome is not None:
        # The client's last chunk keeps finish_reason "stop" (openclaw and the
        # browser stream read it); the ledger row says "error".
        outcome.update(stop_reason=reader.stop_reason, finish_reason="error" if failed else finish,
                       usage=reader.usage, **failure)
    if not failed:
        _log_outcome(model_id, public_id, reader, streamed=True)
    final = base({}, finish)
    if reader.stop_reason:
        final["choices"][0]["upstream_stop_reason"] = reader.stop_reason
    if reader.response_id:
        final["upstream_request_id"] = reader.response_id
    if include_usage and reader.usage is not None:
        final["usage"] = reader.usage
    yield _sse(final)
    yield b"data: [DONE]\n\n"


# ---- token count (model panel) --------------------------------------------------------

def count_tokens(entry: "CatalogEntry", messages: list, tg: Target) -> tuple[int, bool]:
    """(input tokens, calibrated) for the panel. Sync: token_count runs it in a thread.

    Vertex countTokens on the contents and the system instruction of the real
    call, plus the catalog overhead of the model (`count_fixed` +
    `count_per_message` x messages). `calibrated` is True when an overhead was
    added. The overhead uses the number of OpenAI messages, which is never below
    the number of Gemini contents, so the count is not below the billed count."""
    contents, config = openai_to_genai({"messages": messages}, entry.inference)
    count_config = {"system_instruction": config["system_instruction"]} if config.get("system_instruction") else None
    resp = _client(tg).models.count_tokens(model=entry.upstream_id, contents=contents, config=count_config)
    total = int(resp.total_tokens)
    overhead = entry.count_fixed + entry.count_per_message * len(messages)
    return total + overhead, overhead > 0


def _reset_for_tests() -> None:
    with _clients_lock:
        _clients.clear()
