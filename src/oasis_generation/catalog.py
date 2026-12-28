"""Model catalog: public model ids -> upstream engine ids, by tier and backend.

Tier sizing and provider economics live in private planning notes.
Only `enabled` models are served; community fine-tunes stay disabled until
they clear the GEN-002 security/license review.

Backends (GEN-003 provider fanout):
  - "runner"       — self-hosted OpenAI-compatible engine (Docker Model Runner
                     locally, vLLM in the cloud). `upstream_id` is the engine's
                     model id; requests forward to `settings.upstream_base_url`.
  - "openai_compat"— any other OpenAI-compatible HTTP endpoint (OpenAI, direct
                     DeepSeek/Zhipu, Together, …). `upstream_id` is that
                     provider's model id; `base_url` + `api_key_env` name where
                     to send it and which env var holds the key.
  - "bedrock"      — Amazon Bedrock via the Converse API. `upstream_id` is the
                     Bedrock model id or inference-profile id (e.g.
                     `us.anthropic.claude-opus-4-8`). Auth is the AWS SDK
                     default credential chain (the gateway holds the key; bots
                     never do). See bedrock.py.
  - "bedrock_mantle"— Amazon Bedrock **mantle** endpoint via the OpenAI Responses
                     API (GPT-5.6-sol). NOT Converse. `base_url` is the mantle
                     endpoint. Backend module: mantle.py.
  - "vertex"       — Google Vertex AI through the `google-genai` SDK (Gemini).
                     `upstream_id` is the Vertex model id. Auth is Workload
                     Identity Federation from the gateway's AWS role, or
                     Application Default Credentials; no key file. Served only
                     when a Vertex project is configured. See vertex.py.

The frontier models below all resolve through Bedrock on a single AWS key, so
the catalog's aspirational self-hosted tiers (glm-5.2, deepseek-v4-*) can be
served NOW via proxying while their owned-runner path is still on the roadmap —
same product, cheaper backend until the economics justify self-hosting.
"""

import os
from typing import Literal

from pydantic import BaseModel, Field

Backend = Literal["runner", "openai_compat", "bedrock", "bedrock_mantle", "vertex"]

# GEN-014 section 3: the lowest retention class that the provider terms of a
# model allow. zero < delinked < contribute.
RetentionClass = Literal["zero", "delinked", "contribute"]


# The output-token limit when a model has no inference profile (bedrock.py
# _DEFAULT_MAX_TOKENS uses the same value).
FLAT_DEFAULT_MAX_TOKENS = 4096


class Profile(BaseModel):
    """Concrete inference params for one named profile (fast|balanced|deep).

    effort: reasoning-effort level passed to the model (Anthropic/Bedrock
      low|medium|high|xhigh|max; OpenAI Responses minimal|low|medium|high), or
      None when the model has no effort control (the gateway omits it).
    max_tokens: output-token ceiling for this profile (thinking shares it).
    """

    effort: str | None = None
    max_tokens: int = 4096


class InferenceDefaults(BaseModel):
    """Per-model inference policy the gateway enforces (param unification).

    Single source of truth for how each model is asked to think and sample, so
    every client inherits consistent, *valid* settings (every request funnels
    through the gateway).

    thinking:
      "adaptive"  — adaptive-thinking Claude (Opus 4.8, Sonnet 5): the gateway
                    sends thinking={"type":"adaptive"} + output_config.effort.
      "off"/"native" — no thinking field injected (native = intrinsic to the
                    engine, e.g. runner GGUFs or probe-pending Bedrock opens).
      "always_on" — thinking cannot be disabled (reserved; no roster model today).
    allow_temperature / allow_sampling:
      False strips temperature / top_p before the call. The adaptive-Claude
      removed-set (opus-4.8, sonnet-5) 400s on `temperature` (verified live
      2026-07-24); Anthropic also rejects sampling params while thinking is on.
    profiles / default_profile:
      fast|balanced|deep -> Profile. default_profile is applied when the caller
      sends neither a `profile` nor an explicit `reasoning_effort`.
    thinking_off_max_effort:
      Highest effort at which the model accepts thinking={"type":"disabled"}.
      None = a caller cannot turn thinking off on this model (the gateway
      ignores the request field). Set only where the model accepts it: Haiku
      5.5 takes it at low/medium/high and 400s at xhigh/max; Opus 5.5 and
      Sonnet 5.5 400 at every effort (claude-api model-migration notes).
    thinking_levels:
      Vertex backend only: the Gemini `thinking_level` values the model accepts,
      lowest first (Google "Thinking" page + live probe, 2026-12-10). The
      effort of the request or of the profile is sent as the nearest accepted
      level (vertex._thinking_level). Empty = no thinking level is sent.
    """

    thinking: Literal["off", "adaptive", "native", "always_on"] = "native"
    allow_temperature: bool = True
    allow_sampling: bool = True
    default_profile: str = "balanced"
    profiles: dict[str, Profile] = Field(default_factory=dict)
    thinking_off_max_effort: str | None = None
    thinking_levels: tuple[str, ...] = ()


def _adaptive_claude(deep_effort: str = "xhigh", thinking_off_max_effort: str | None = None) -> InferenceDefaults:
    """Inference policy for adaptive-thinking Claude on Bedrock (Opus 4.8,
    Sonnet 5). Temperature/sampling stripped — the removed-set 400s on them
    (verified live 2026-07-24)."""
    return InferenceDefaults(
        thinking="adaptive",
        allow_temperature=False,
        allow_sampling=False,
        default_profile="balanced",
        profiles={
            "fast": Profile(effort="low", max_tokens=4096),
            "balanced": Profile(effort="high", max_tokens=16000),
            "deep": Profile(effort=deep_effort, max_tokens=32000),
        },
        thinking_off_max_effort=thinking_off_max_effort,
    )


def _native_thinking(fast: int = 4096, balanced: int = 8192, deep: int = 16000) -> InferenceDefaults:
    """Inference policy for models whose thinking is intrinsic / not yet
    gateway-controllable (runner GGUFs, probe-pending Bedrock opens like GLM-5).
    No thinking/effort injected; only max_tokens is set per profile."""
    return InferenceDefaults(
        thinking="native",
        default_profile="balanced",
        profiles={
            "fast": Profile(max_tokens=fast),
            "balanced": Profile(max_tokens=balanced),
            "deep": Profile(max_tokens=deep),
        },
    )


def _gemini_thinking(
    levels: tuple[str, ...], fast: str, balanced: str, deep: str, *, sampling: bool = True,
) -> InferenceDefaults:
    """Inference policy for Gemini on Vertex AI: the profile sets the Gemini
    `thinking_level` (decided 2026-12-10). Thinking tokens are billed as output
    and count in max_tokens. `levels` = the values the model accepts, lowest
    first. `sampling` False: Google ignores temperature and top_p on the model."""
    return InferenceDefaults(
        thinking="native",
        allow_temperature=sampling,
        allow_sampling=sampling,
        default_profile="balanced",
        profiles={
            "fast": Profile(effort=fast, max_tokens=4096),
            "balanced": Profile(effort=balanced, max_tokens=8192),
            "deep": Profile(effort=deep, max_tokens=16000),
        },
        thinking_levels=levels,
    )


class CatalogEntry(BaseModel):
    public_id: str
    upstream_id: str
    # The lab that made the model (not the host: that is `backend` / served_by).
    # Terms of use differ by lab and by model, so usage and terms are grouped
    # by (provider, public_id). Required: a new entry must name its lab.
    provider: str
    tier: str
    enabled: bool
    backend: Backend = "runner"
    # openai_compat / bedrock_mantle only: where to forward and which env var holds the bearer key.
    base_url: str | None = None
    api_key_env: str | None = None
    # Per-model inference policy (thinking/effort/temperature/profiles). None =
    # legacy passthrough (no gateway-side param injection).
    inference: InferenceDefaults | None = None
    # Client tools (BROWSER_STREAM_CONTRACT "Tools"): True only after
    # scripts/probe_client_tools.py showed that this model, on its backend,
    # ends a stream with finish_reason=tool_calls and valid JSON arguments.
    # The oasis-ai interface sends its `ui_*` tools only to a model with
    # `supports_client_tools`, so an unchecked model gets plain chat.
    client_tools: bool = False
    # Input-token count through a sister model (token_count.py): AWS has no
    # CountTokens for this model, and the sister has the same tokenizer. Only
    # for a model whose billed input tokens were shown equal to the sister's
    # count; re-check when a new model is added. None = count this model itself.
    count_with: str | None = None
    # Local tokenizer rule (local_tokens.RULES) for a model with no server count
    # route (no CountTokens; dev probe 2026-12-09). None = labeled estimate.
    local_tokenizer: str | None = None
    # Tokens added to a server count that is below the billed input count
    # (vertex.count_tokens): fixed + per_message x messages. Gemini 4 only:
    # Vertex countTokens leaves out the chat framing that Google bills.
    count_fixed: int = 0
    count_per_message: int = 0
    # bedrock (Converse) only: the AWS Region of the call when the model is not
    # hosted in the gateway Region (settings.bedrock_region). None = the
    # gateway Region. Bedrock has no cross-Region inference profile for these
    # models, so the entry names one Region. The retention route of a Converse
    # model is the ACCOUNT mode of the Region of the call: an entry with a
    # Region here is correct only while that Region has the same account mode
    # as the gateway Region (BEDROCK_ACCOUNT_MODE). The gateway role must also
    # permit bedrock:InvokeModel in that Region.
    region: str | None = None
    # GEN-014 section 5 step 1: the lowest retention class that may call this
    # model. None = not classified yet. With RETENTION_CLASS_ENFORCE on
    # (GEN-016, retention.py) a None model answers 403 class_unknown and is
    # not listed (fail closed); /v1/models shows the value either way.
    # Source of each value: the Bedrock `allowed_modes` from the Mantle
    # /v1/models list, us-east-1, 2026-11-12 (GEN-014 section 2): `none` ->
    # zero, `default` -> delinked, `aws_review` -> contribute. Own runner ->
    # zero (GEN-014 section 3: self-hosted, no content logs). Prod probe
    # 2026-12-18: one Converse call under account mode `none`; success ->
    # zero, "data retention mode 'none' is not available" -> delinked.
    min_class: RetentionClass | None = None
    notes: str = ""

    def effort_error(self, value) -> str | None:
        """Check a reasoning_effort that a user set (browser chat and panel
        routes). None = accepted. Else the reason. The accepted values are the
        `effort_levels` of capabilities(), which /v1/models gives to the
        interface; a model with no effort control accepts no value."""
        levels = self.capabilities()["effort_levels"] if self.capabilities()["supports_effort"] else []
        if not levels:
            return f"{self.public_id} has no reasoning_effort control"
        if not isinstance(value, str) or value not in levels:
            return f"reasoning_effort for {self.public_id} must be one of {levels}"
        return None

    def capabilities(self) -> dict:
        """Per-model capability descriptor surfaced on /v1/models (design §7.7).

        Drives a client's config surface, which renders ONLY the controls a
        model actually supports — so a temperature slider never appears for a
        model that 400s on it, effort is hidden where it has no effect, etc.
        Derived entirely from the `inference` policy so one catalog edit
        propagates to the UI. `inference=None` -> a permissive legacy descriptor.
        """
        inf = self.inference
        if inf is None:
            return {
                "supports_thinking": False,
                "thinking_forced": False,
                "supports_effort": False,
                "effort_levels": [],
                "supports_thinking_off": False,
                "thinking_off_max_effort": None,
                "supports_temperature": True,
                "supports_sampling": True,
                "max_output_tokens_ceiling": None,
                "profiles": [],
                "default_profile": None,
                "supports_client_tools": self.client_tools,
                "provider": self.provider,
                "default_max_tokens": self.default_max_tokens(),
                "min_class": self.min_class,
            }
        thinking_on = inf.thinking in ("adaptive", "always_on")
        # Effort choices, in profile order (fast->balanced->deep), deduped.
        effort_levels: list[str] = []
        for prof in inf.profiles.values():
            if prof.effort and prof.effort not in effort_levels:
                effort_levels.append(prof.effort)
        # Gemini on Vertex: the effort is the thinking level, and the choices
        # are every level the model accepts (not only the three profile values).
        if inf.thinking_levels:
            effort_levels = list(inf.thinking_levels)
        ceilings = [prof.max_tokens for prof in inf.profiles.values()]
        return {
            # Gateway-controllable extended thinking (adaptive). Native thinking
            # (intrinsic to the engine) is not exposed as a user control.
            "supports_thinking": inf.thinking == "adaptive",
            "thinking_forced": inf.thinking == "always_on",
            "supports_effort": (thinking_on or bool(inf.thinking_levels)) and bool(effort_levels),
            "effort_levels": effort_levels,
            # A caller may send thinking={"type":"disabled"} (with effort at or
            # below thinking_off_max_effort). Only adaptive models qualify.
            "supports_thinking_off": inf.thinking == "adaptive" and inf.thinking_off_max_effort is not None,
            "thinking_off_max_effort": inf.thinking_off_max_effort if inf.thinking == "adaptive" else None,
            # Temperature only if the model allows it AND thinking isn't forced/adaptive
            # (the gateway strips it in those cases, so the control would be a no-op).
            "supports_temperature": inf.allow_temperature and not thinking_on,
            "supports_sampling": inf.allow_sampling and not thinking_on,
            "max_output_tokens_ceiling": max(ceilings) if ceilings else None,
            "profiles": list(inf.profiles.keys()),
            "default_profile": inf.default_profile,
            "supports_client_tools": self.client_tools,
            "provider": self.provider,
            "default_max_tokens": self.default_max_tokens(),
            "min_class": self.min_class,
        }

    def default_max_tokens(self) -> int:
        """The output-token limit the gateway sends when the caller sends none:
        the default profile's max_tokens, else the largest profile max_tokens
        (the catalog maximum output), else the Bedrock flat default (4096).
        The model panel prices exactly this value (oasis-auth panel_token) and
        the gateway sends it, so the output cost cannot pass the estimate."""
        inf = self.inference
        if inf and inf.profiles:
            prof = inf.profiles.get(inf.default_profile)
            if prof:
                return prof.max_tokens
            return max(p.max_tokens for p in inf.profiles.values())
        return FLAT_DEFAULT_MAX_TOKENS


CATALOG: list[CatalogEntry] = [
    # ---- Self-hosted tiers (runner backend) --------------------------------
    CatalogEntry(
        public_id="gemma-4-12b-it",
        provider="google",
        local_tokenizer="gemma-4",
        upstream_id="huggingface.co/unsloth/gemma-4-12b-it-gguf:Q4_K_M",
        tier="S",
        enabled=False,
        notes="Baseline tier-S. Local copy removed 2026-07-13 (disk); re-pull or re-enable "
        "on the cloud runner (HF bf16/FP8 checkpoint).",
    ),
    CatalogEntry(
        public_id="gemma-4-12b-coder",
        provider="google",
        local_tokenizer="gemma-4",
        upstream_id="huggingface.co/yuxinlu1/gemma-4-12b-coder-fable5-composer2.5-v1-gguf:Q4_K_M",
        tier="S",
        enabled=True,
        # Own runner: no provider, no content logs (GEN-014 section 3).
        min_class="zero",
        # client_tools stays False: not probed yet (the runner was not reachable from the probe host, 2026-11-07).
        # Local llama.cpp: thinking is intrinsic (not gateway-controllable); the
        # profiles advertise max_tokens for the UI (small — 36GB-Mac / OOM cap).
        inference=_native_thinking(2048, 4096, 8192),
        notes="Community distill (Composer 2.5 + Fable 5 traces). GEN-002 pass 2026-07-12: "
        "cleared for personal/internal use; customer tier still blocked. "
        "Pinned HF rev 1380be1796e559fca96b4107599285cab3ddbb92.",
    ),
    CatalogEntry(
        public_id="gemma-4-12b-agentic",
        provider="google",
        local_tokenizer="gemma-4",
        upstream_id="huggingface.co/yuxinlu1/gemma-4-12b-agentic-fable5-composer2.5-v2-3.5x-tau2-gguf:Q4_K_M",
        tier="S",
        enabled=True,
        # Own runner: no provider, no content logs (GEN-014 section 3).
        min_class="zero",
        # client_tools stays False: not probed yet (the runner was not reachable from the probe host, 2026-11-07).
        inference=_native_thinking(2048, 4096, 8192),
        notes="Community distill, tau2-telecom ~55% vs ~15% base (author-run). GEN-002 pass "
        "2026-07-12 incl. exfil-via-tool-injection probe: cleared for personal/internal use; "
        "customer tier still blocked. Pinned HF rev 190a31365a6b80a692349be34ccdac730cad4fe4.",
    ),
    CatalogEntry(
        public_id="gemma-4-31b-it",
        provider="google",
        upstream_id="google/gemma-4-31B-it",
        tier="M",
        enabled=False,
        notes="Awaits first cloud runner (1x H100 FP8).",
    ),
    CatalogEntry(
        public_id="deepseek-v4-flash",
        provider="deepseek",
        upstream_id="deepseek-ai/DeepSeek-V4-Flash",
        tier="L",
        enabled=False,
        notes="284B/13B-active MoE, MIT. Awaits 4-8x H100-SXM runner. "
        "(Bedrock deepseek-v3.2 stand-in removed 2026-07-24 in the roster trim.)",
    ),
    CatalogEntry(
        public_id="glm-5.2",
        provider="zhipu",
        upstream_id="zai-org/GLM-5.2",
        tier="XL",
        enabled=False,
        notes="744B/40B-active MoE, native FP8. Awaits 8x B300 reserve-on-wake runner. "
        "Served now via `glm-5` on Bedrock (see below).",
    ),
    CatalogEntry(
        public_id="deepseek-v4-pro",
        provider="deepseek",
        upstream_id="deepseek-ai/DeepSeek-V4-Pro",
        tier="XXL",
        enabled=False,
        notes="1.6T/49B-active MoE, MIT. Reserve-on-wake only.",
    ),
    # ---- Bedrock passthrough (bedrock backend, GEN-003) --------------------
    # Frontier models on the single oasis-dev AWS key (us-east-1 inference
    # profiles; IDs verified live 2026-07-24 via `aws bedrock
    # list-inference-profiles`). Roster trimmed 2026-07-24 (design doc §0.1):
    # removed Sonnet 4.6, Haiku 4.5, gpt-oss-120b, deepseek-v3.2, llama-4-maverick;
    # Fable 5 not added (data-retention refusal + cost). Per-model inference
    # policy (thinking/effort/temperature) lives in the `inference` blocks.
    CatalogEntry(
        public_id="claude-opus-4-8",
        provider="anthropic",
        upstream_id="us.anthropic.claude-opus-4-8",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # Mantle /v1/models lists this model as allowing `none` (GEN-014 section 2).
        min_class="zero",
        inference=_adaptive_claude("xhigh"),
        notes="Anthropic Claude Opus 4.8 via Bedrock. Adaptive thinking; effort "
        "fast=low / balanced=high / deep=xhigh; temperature removed (400s, verified 2026-07-24).",
    ),
    CatalogEntry(
        public_id="claude-opus-5",
        provider="anthropic",
        upstream_id="us.anthropic.claude-opus-5",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # Mantle /v1/models lists this model as allowing `none` (GEN-014 section 2).
        min_class="zero",
        inference=_adaptive_claude("xhigh"),
        notes="Anthropic Claude Opus 5 via Bedrock (added 2026-08-24, ADM-048). Until "
        "now Opus 5 was reachable ONLY by one client with a direct amazon-bedrock "
        "provider on its own IAM key; the other clients had no route to it at "
        "all and `claude-opus-5` 404'd here. Serving it through the gateway puts every "
        "client on one metered path and off per-client AWS credentials. Inference policy "
        "mirrors Opus 4.8 (adaptive thinking, temperature removed). Upstream verified "
        "live against Converse before this entry was added: HTTP 200, real token usage.",
    ),
    CatalogEntry(
        public_id="claude-opus-5-5",
        provider="anthropic",
        upstream_id="us.anthropic.claude-opus-5-5",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # Mantle /v1/models lists this model as allowing `none` (GEN-014 section 2).
        min_class="zero",
        inference=_adaptive_claude("xhigh"),
        notes="Anthropic Claude Opus 5.5 via Bedrock (added 2026-09-28). Inference policy "
        "mirrors Opus 5 (adaptive thinking, effort ladder, temperature removed). First "
        "Converse call through this gateway's own bedrock.complete returned HTTP 200 with "
        "real usage; the next calls were AccessDenied until the account's AWS Marketplace "
        "subscription existed, because dev-bedrock-invoker (inline policy "
        "bedrock-invoke-only) may not create one. An admin principal subscribes once per "
        "account; the invoker keeps no marketplace rights.",
    ),
    CatalogEntry(
        public_id="gpt-6-astra",
        provider="openai",
        local_tokenizer="o200k",
        upstream_id="us.openai.gpt-6-astra",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # GEN-014 section 2: every GPT-6 / 6.1 model has lowest mode `default`.
        # Converse cannot select a Mantle project, so with
        # BEDROCK_ACCOUNT_MODE=none this model has no route (503
        # class_route_unconfigured). Do not move it to Mantle: Mantle answered
        # 404 for it (note below).
        min_class="delinked",
        notes="OpenAI GPT-6 Astra via Bedrock CONVERSE (added 2026-09-28). NOT on the "
        "bedrock-mantle Responses endpoint that serves GPT-5.6: mantle returns 404 'The model "
        "openai.gpt-6-astra does not exist'. Converse returned HTTP 200. Inference block left "
        "unset until its reasoning controls are probed on Converse; nothing is injected that "
        "the model might reject. Retention: AWS lists GPT-6 Astra among the models whose "
        "classifier-flagged traffic is kept up to 30 days for abuse detection (not shared "
        "with OpenAI). Same Marketplace-subscription requirement as Opus 5.5.",
    ),
    CatalogEntry(
        public_id="gpt-6.1-sol",
        provider="openai",
        local_tokenizer="o200k",
        upstream_id="us.openai.gpt-6.1-sol",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-12-03
        backend="bedrock",
        # GEN-014 section 2: every GPT-6 / 6.1 model has lowest mode `default`.
        # Converse cannot select a Mantle project, so with
        # BEDROCK_ACCOUNT_MODE=none this model has no route (503
        # class_route_unconfigured). Do not move it to Mantle: Mantle answered
        # 404 for it (note below).
        min_class="delinked",
        notes="OpenAI GPT-6.1 Sol via Bedrock CONVERSE (added 2026-12-03). Bedrock lists "
        "base model openai.gpt-6.1-sol and the us. / global. inference profiles in "
        "us-east-1. Same path and policy as GPT-6 Astra: Converse, no inference block "
        "until its reasoning controls are probed, Marketplace subscription per account.",
    ),
    CatalogEntry(
        public_id="claude-sonnet-5",
        provider="anthropic",
        upstream_id="us.anthropic.claude-sonnet-5",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # Mantle /v1/models lists this model as allowing `none` (GEN-014 section 2).
        min_class="zero",
        inference=_adaptive_claude("high"),
        notes="Anthropic Claude Sonnet 5 via Bedrock (added 2026-07-24). Adaptive thinking; "
        "deep effort capped at high; ~30% heavier tokenizer, hence the roomier max_tokens. "
        "Temperature removed (400s).",
    ),
    CatalogEntry(
        public_id="claude-sonnet-5-5",
        provider="anthropic",
        upstream_id="us.anthropic.claude-sonnet-5-5",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        # bedrock-runtime CountTokens: "doesn't support counting tokens"; bedrock-mantle
        # has no such model (dev us-east-1, 2026-12-09). The Opus 5.5 count equals the
        # billed Converse inputTokens of Sonnet 5.5, Haiku 5.5 and Opus 5.5 (23/23/23,
        # 89/89/89; oasis-generation#21 comment 7564887579). Re-check for a new 5.x model.
        count_with="claude-opus-5-5",
        backend="bedrock",
        # Prod probe 2026-12-18: a Converse call under account mode `none`
        # returned end_turn. The model allows `none` -> zero.
        min_class="zero",
        inference=_adaptive_claude("high"),
        notes="Anthropic Claude Sonnet 5.5 via Bedrock (added 2026-10-07). Inference policy "
        "mirrors Sonnet 5. Inference profile listed in us-east-1 and a raw Converse call "
        "returned HTTP 200 (2026-10-07); the gateway-path call then returned AccessDenied for "
        "aws-marketplace:ViewSubscriptions/Subscribe. Same one-time Marketplace subscription "
        "by an admin principal as Opus 5.5; the invoker keeps no marketplace rights.",
    ),
    CatalogEntry(
        public_id="claude-sonnet-5-6",
        provider="anthropic",
        upstream_id="us.anthropic.claude-sonnet-5-6",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-12-22
        # Billed Converse inputTokens equal those of Sonnet 5.5 (17/17 and 42/42,
        # dev us-east-1, 2026-12-22), and Sonnet 5.5 equals the Opus 5.5 count.
        count_with="claude-opus-5-5",
        backend="bedrock",
        # Prod probe 2026-12-22: a Converse call under account mode `none`
        # returned end_turn. The model allows `none` -> zero.
        min_class="zero",
        inference=_adaptive_claude("high"),
        notes="Anthropic Claude Sonnet 5.6 via Bedrock (added 2026-12-22; Marketplace "
        "agreements accepted in dev and prod the same day). Inference policy mirrors Sonnet "
        "5.5. Price (us. profile, Bedrock offer): 2.20 / 11.00 per 1M tokens in / out, cache "
        "write 2.75, cache read 0.11, the same as Sonnet 5.5. Claude Opus 5.6 is not added: "
        "Bedrock refuses it under mode `none` (prod) and mode `default` (dev).",
    ),
    CatalogEntry(
        public_id="claude-haiku-5-5",
        provider="anthropic",
        upstream_id="us.anthropic.claude-haiku-5-5",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        # bedrock-runtime CountTokens: "doesn't support counting tokens"; bedrock-mantle
        # has no such model (dev us-east-1, 2026-12-09). The Opus 5.5 count equals the
        # billed Converse inputTokens of Sonnet 5.5, Haiku 5.5 and Opus 5.5 (23/23/23,
        # 89/89/89; oasis-generation#21 comment 7564887579). Re-check for a new 5.x model.
        count_with="claude-opus-5-5",
        backend="bedrock",
        # Prod probe 2026-12-18: a Converse call under account mode `none`
        # returned end_turn. The model allows `none` -> zero.
        min_class="zero",
        # Thinking off is accepted at effort low/medium/high (xhigh/max 400).
        # Used by short classification calls (model-select decider: effort
        # high, thinking off). Not yet probed live on Bedrock.
        inference=_adaptive_claude("high", thinking_off_max_effort="high"),
        notes="Anthropic Claude Haiku 5.5 via Bedrock (added 2026-10-07). Unlike Haiku 4.5, it "
        "accepted the adaptive-thinking block on the gateway path (HTTP 200, 2026-10-07); the "
        "next call was AccessDenied pending the same Marketplace subscription as Sonnet 5.5. "
        "A caller may turn thinking off (thinking={'type':'disabled'}) at effort high or lower.",
    ),
    CatalogEntry(
        public_id="claude-fable-5-2",
        provider="anthropic",
        upstream_id="us.anthropic.claude-fable-5-2",
        tier="bedrock",
        enabled=True,
        # client_tools stays False: not probed (no Converse call succeeds under
        # account mode `none`, see below).
        backend="bedrock",
        # Prod probe 2026-12-18: Converse under account mode `none` answered
        # "data retention mode 'none' is not available for this model". The
        # model needs mode `default` -> delinked. Converse cannot select a
        # Mantle project, so with BEDROCK_ACCOUNT_MODE=none this model has no
        # route (503 class_route_unconfigured), like gpt-6-astra.
        min_class="delinked",
        # Thinking is always on: adaptive or omitted; thinking={"type":"disabled"}
        # is a 400, so thinking_off_max_effort stays None. Sampling removed.
        # Effort low..max; the profiles mirror Opus 5.5.
        inference=_adaptive_claude("xhigh"),
        notes="Anthropic Claude Fable 5.2 via Bedrock Converse (added 2026-12-18; prod "
        "Marketplace agreement accepted). Needs account retention mode `default`: Anthropic "
        "keeps content up to 30 days for this model. Input text + image. Price (us. profile, "
        "Bedrock offer): 8.80 / 44.00 per 1M tokens in / out. No count_with: the tokenizer "
        "match with Opus 5.5 is not checked.",
    ),
    # ---- Cheaper tier (ADM-052, added 2026-08-28) -------------------------
    # Every entry below was probed live against this account BEFORE being
    # enabled — see the analysis/ tooling. Two candidates were REJECTED and are
    # deliberately absent rather than added-and-broken:
    #   claude-fable-5 -> "data retention mode 'default' is not available for
    #                      this model" (matches the pre-existing note that Fable
    #                      was skipped for a data-retention refusal).
    #   xai.grok-4.6   -> 404 on Converse; the inference profile is listed as
    #                      ACTIVE but the model path is not enabled here.
    # ---- Direct-provider proxying: RETIRED (ADM-055, 2026-09-09) -----------
    # ADM-053 moved the per-client OpenAI/Google/Anthropic keys onto this gateway.
    # ADM-055 removes the proxying altogether. The catalog now serves models
    # from exactly two places: Amazon Bedrock, and models we host ourselves.
    #
    # WHY. The ADM-054 data-retention audit (2026-09-09) established what each
    # path actually promises:
    #   Bedrock  - AWS does not train on our content and does not share it with
    #              the model providers; the Model Deployment Account gives the
    #              providers no path to our prompts. Default is zero retention
    #              and zero operator access.
    #   OpenAI   - no training on API data by default, 30-day abuse retention.
    #   Google   - the key in use was on the UNPAID tier, where Google uses the
    #              content to develop its products and human reviewers may read
    #              it. Proven behaviourally: 9 of 24 rapid calls succeeded and
    #              14 were rejected naming free-tier quota metrics.
    #
    # Two providers with three different retention stories is not a posture we
    # can describe to a customer in one sentence. Bedrock already serves the
    # same Claude and GPT-5.6 families, so the proxy path bought variety at the
    # cost of a coherent privacy claim. Removed rather than re-papered.
    #
    # Capability actually lost: gemini-3.6-flash and gemini-3.1-flash-lite (no
    # Bedrock equivalent for the 1M-token Gemini context). gpt-5.4-mini and
    # gpt-5.5 are covered by gpt-5.6-luna/terra/sol on bedrock_mantle.
    #
    # NOTE this does NOT touch tools.media.video, which reaches Google from the
    # bot side (models.providers.google), not through this catalog. Two bots
    # still hold GEMINI_API_KEY for that one capability.
    # The two Claude models the bots reached through the ANTHROPIC key are
    # served here from Bedrock instead — same models, one billing relationship,
    # and they land in the same CUR the digest already breaks down by model.
    CatalogEntry(
        public_id="claude-sonnet-4-6",
        provider="anthropic",
        upstream_id="us.anthropic.claude-sonnet-4-6",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # Prod probe 2026-12-18: a Converse call under account mode `none`
        # returned end_turn. The model allows `none` -> zero.
        min_class="zero",
        inference=_adaptive_claude("high"),
        notes="Anthropic Claude Sonnet 4.6 via Bedrock, replacing the direct "
        "Anthropic path (ADM-053).",
    ),
    CatalogEntry(
        public_id="claude-opus-4-7",
        provider="anthropic",
        upstream_id="us.anthropic.claude-opus-4-7",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # Mantle /v1/models lists this model as allowing `none` (GEN-014 section 2).
        min_class="zero",
        inference=_adaptive_claude("xhigh"),
        notes="Anthropic Claude Opus 4.7 via Bedrock, replacing the direct "
        "Anthropic path (ADM-053).",
    ),
    CatalogEntry(
        public_id="claude-haiku-4-5",
        provider="anthropic",
        upstream_id="us.anthropic.claude-haiku-4-5-20251001-v1:0",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # Mantle /v1/models lists this model as allowing `none` (GEN-014 section 2).
        min_class="zero",
        # NO adaptive-thinking block. Haiku 4.5 rejects it outright:
        # "adaptive thinking is not supported on this model" (ValidationException,
        # observed live 2026-08-28). A raw Converse probe SUCCEEDS on this model
        # because it injects nothing — the failure only appears through the
        # gateway, which is the reason new entries must be verified on the
        # gateway path and not just against the AWS API.
        notes="Anthropic Claude Haiku 4.5 via Bedrock. The cheap Claude — for "
        "classification, routing, short replies and anything that does not need "
        "Sonnet. Inference defaults left unset: this model takes no adaptive "
        "thinking. Probed live 2026-08-28 through the gateway (HTTP 200).",
    ),
    CatalogEntry(
        public_id="nova-2-lite",
        provider="amazon",
        local_tokenizer="nova",
        upstream_id="us.amazon.nova-2-lite-v1:0",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # Prod probe 2026-12-18: a Converse call under account mode `none`
        # returned end_turn. The model allows `none` -> zero.
        min_class="zero",
        notes="Amazon Nova 2 Lite via Bedrock. Among the cheapest text models on "
        "the account. No thinking/effort controls — inference defaults are left "
        "unset on purpose so nothing is injected that the model does not accept. "
        "Probed live 2026-08-28 (Converse, HTTP 200).",
    ),
    CatalogEntry(
        public_id="nova-micro",
        provider="amazon",
        local_tokenizer="nova",
        upstream_id="us.amazon.nova-micro-v1:0",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # min_class stays None (class_unknown when enforced): this model is not
        # on the Mantle list (GEN-014 section 2), so its lowest mode is not
        # known. Set it after a prod probe under account mode `none`.
        notes="Amazon Nova Micro via Bedrock. Cheapest option here; text only, "
        "small context. Intended for high-volume mechanical work where Sonnet is "
        "pure waste. Probed live 2026-08-28 (Converse, HTTP 200).",
    ),
    CatalogEntry(
        public_id="glm-5",
        provider="zhipu",
        local_tokenizer="glm-5",
        upstream_id="zai.glm-5",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock",
        # Prod probe 2026-12-18: a Converse call under account mode `none`
        # returned end_turn. The model allows `none` -> zero.
        min_class="zero",
        inference=_native_thinking(),
        notes="Z.AI GLM-5 via Bedrock. Kept 2026-07-24 as the interim stand-in for the "
        "self-hosted glm-5.2 tier. Thinking left native (no adaptive/effort injection) "
        "pending a capability probe of its Bedrock reasoning support.",
    ),
    # ---- Open-weight models on Bedrock Converse (added 2026-12-18) ---------
    # Prod probe 2026-12-18: one Converse call each under account mode `none`
    # succeeded -> min_class zero. Prod Marketplace agreements accepted.
    # Inference blocks are left unset on purpose (like nova-2-lite): nothing is
    # injected that a model might reject, and the output limit is the flat
    # 4096 default. client_tools stays False (probe_client_tools.py not run).
    # No local tokenizer: the panel count is the labeled estimate.
    # Not added: zai.glm-5.4 (Converse: "not available for this account").
    # The catalog has no per-model minimum for max_tokens: grok-4.7 and
    # kimi-k3.1 answer 400 to a caller max_tokens below 16 (the gateway
    # default is 4096, so only an explicit small value fails).
    CatalogEntry(
        public_id="grok-4.7",
        provider="xai",
        upstream_id="us.xai.grok-4.7",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="xAI Grok 4.7 via Bedrock Converse (us. inference profile). Input text + "
        "image. Rejects maxTokens below 16. Probed 2026-12-18 (prod, mode none).",
    ),
    CatalogEntry(
        public_id="kimi-k3.1",
        provider="moonshotai",
        upstream_id="us.moonshotai.kimi-k3.1",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="Moonshot AI Kimi K3.1 via Bedrock Converse (us. inference profile). The AWS "
        "pricing page names it 'Kimi K3.1 Pro - Highspeed'. Input text + image. Rejects "
        "maxTokens below 16. Returns reasoning text with no control on our side. Price "
        "4.40 / 22.00 per 1M tokens in / out (US profile, AWS pricing page 2026-12-28). "
        "Probed 2026-12-18 (prod, mode none).",
    ),
    CatalogEntry(
        public_id="deepseek-v3.2",
        provider="deepseek",
        upstream_id="deepseek.v3.2",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="DeepSeek V3.2 via Bedrock Converse. Input text. Probed 2026-12-18 (prod, mode none).",
    ),
    CatalogEntry(
        public_id="minimax-m2.5",
        provider="minimax",
        upstream_id="minimax.minimax-m2.5",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="MiniMax M2.5 via Bedrock Converse. Input text. Spends output tokens on "
        "reasoning (a 5-token limit stopped at max_tokens). Probed 2026-12-18 (prod, mode none).",
    ),
    CatalogEntry(
        public_id="mistral-large-3",
        provider="mistral",
        upstream_id="mistral.mistral-large-3-675b-instruct",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="Mistral Large 3 (675B) via Bedrock Converse. Input text + image. Probed "
        "2026-12-18 (prod, mode none).",
    ),
    CatalogEntry(
        public_id="devstral-2",
        provider="mistral",
        upstream_id="mistral.devstral-2-123b",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="Mistral Devstral 2 (123B) via Bedrock Converse. Input text. Probed 2026-12-18 "
        "(prod, mode none).",
    ),
    CatalogEntry(
        public_id="qwen3-next-80b",
        provider="qwen",
        upstream_id="qwen.qwen3-next-80b-a3b",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="Qwen3 Next 80B A3B via Bedrock Converse. Input text. Probed 2026-12-18 (prod, mode none).",
    ),
    CatalogEntry(
        public_id="qwen3-coder-next",
        provider="qwen",
        upstream_id="qwen.qwen3-coder-next",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="Qwen3 Coder Next via Bedrock Converse. Input text. Probed 2026-12-18 (prod, mode none).",
    ),
    CatalogEntry(
        public_id="qwen3-vl-235b",
        provider="qwen",
        upstream_id="qwen.qwen3-vl-235b-a22b",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="Qwen3 VL 235B A22B via Bedrock Converse. Input text + image. Probed 2026-12-18 "
        "(prod, mode none).",
    ),
    # ---- Qwen3 models added 2026-12-28 ----------------------------------------
    # Dev probe 2026-12-28: one Converse call each, end_turn. Class: the Mantle
    # model list of the prod account (us-east-1 and us-east-2, 2026-12-28)
    # gives `none` in allowed_modes for all four -> zero. Prices: AWS Price
    # List API, standard tier, 2026-12-28.
    # Two of them are not hosted in us-east-1 on bedrock-runtime (Converse
    # answers "The provided model identifier is invalid") and Bedrock has no
    # inference profile for a Qwen model, so the entry names its Region. The
    # prod account mode is `none` in us-east-1, us-east-2 and us-west-2
    # (GetAccountDataRetention, 2026-12-28), so the class holds in us-east-2.
    CatalogEntry(
        public_id="qwen3-32b",
        provider="qwen",
        upstream_id="qwen.qwen3-32b-v1:0",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="Qwen3 32B (dense) via Bedrock Converse. Input text. Context 32K, output 8K. "
        "0.15 / 0.60 per 1M tokens in / out. Probed 2026-12-28 (dev).",
    ),
    CatalogEntry(
        public_id="qwen3-coder-30b",
        provider="qwen",
        upstream_id="qwen.qwen3-coder-30b-a3b-v1:0",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="Qwen3 Coder 30B A3B Instruct via Bedrock Converse. Input text. Context 256K, "
        "output 16K. 0.15 / 0.60 per 1M tokens in / out. AWS lifecycle: Legacy from "
        "2026-09-30, end of life 2027-03-30 (remove the entry before that date). "
        "Probed 2026-12-28 (dev).",
    ),
    CatalogEntry(
        public_id="qwen3-235b",
        provider="qwen",
        upstream_id="qwen.qwen3-235b-a22b-2507-v1:0",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        region="us-east-2",
        min_class="zero",
        notes="Qwen3 235B A22B 2507 via Bedrock Converse in us-east-2 (not hosted in "
        "us-east-1). Input text. Context 256K, output 8K. 0.22 / 0.88 per 1M tokens in / "
        "out. Not the vision model qwen3-vl-235b. Probed 2026-12-28 (dev, us-east-2 and "
        "us-west-2).",
    ),
    CatalogEntry(
        public_id="qwen3-coder-480b",
        provider="qwen",
        upstream_id="qwen.qwen3-coder-480b-a35b-v1:0",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        region="us-east-2",
        min_class="zero",
        notes="Qwen3 Coder 480B A35B Instruct via Bedrock Converse in us-east-2 (not hosted "
        "in us-east-1). Input text. Context 256K, output 16K. 0.45 / 1.80 per 1M tokens in "
        "/ out. AWS lifecycle: Legacy from 2026-09-30, end of life 2027-03-30 (remove the "
        "entry before that date). Probed 2026-12-28 (dev, us-east-2 and us-west-2).",
    ),
    CatalogEntry(
        public_id="nemotron-super-3",
        provider="nvidia",
        upstream_id="nvidia.nemotron-super-3-120b",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="NVIDIA Nemotron 3 Super 120B A12B via Bedrock Converse. Input text. Probed "
        "2026-12-18 (prod, mode none).",
    ),
    CatalogEntry(
        # Bedrock-hosted Gemma 3; not the own-runner or Vertex Gemma 4 entries.
        public_id="gemma-3-27b",
        provider="google",
        upstream_id="google.gemma-3-27b-it",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="Google Gemma 3 27B IT hosted on Bedrock Converse (AWS is the host, not Google). "
        "Input text + image. Probed 2026-12-18 (prod, mode none).",
    ),
    CatalogEntry(
        public_id="gpt-oss-120b",
        provider="openai",
        upstream_id="openai.gpt-oss-120b-1:0",
        tier="bedrock",
        enabled=True,
        backend="bedrock",
        min_class="zero",
        notes="OpenAI gpt-oss-120b (open weights) via Bedrock Converse. Input text. Spends "
        "output tokens on reasoning (a 5-token limit stopped at max_tokens). Removed in the "
        "2026-07-24 roster trim; added again 2026-12-18. Probed 2026-12-18 (prod, mode none).",
    ),
    # ---- Bedrock-mantle / OpenAI Responses (bedrock_mantle backend) --------
    # GPT-5.6-sol is served ONLY on the bedrock-mantle endpoint via the OpenAI
    # Responses API (NOT Converse/Chat-Completions) — design doc §2.4. DISABLED
    # until the responses/mantle backend module lands (separate GEN slice);
    # resolve() skips it so it 404s rather than mis-routing to Converse.
    CatalogEntry(
        public_id="gpt-5.6-sol",
        provider="openai",
        local_tokenizer="o200k",
        upstream_id="openai.gpt-5.6-sol",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock_mantle",
        # GEN-014 section 2: every GPT-5.6 model has lowest mode `default`. The
        # call sends OpenAI-Project = MANTLE_PROJECTS_JSON["delinked"][region].
        min_class="delinked",
        base_url="https://bedrock-mantle.us-east-1.api.aws/openai/v1",
        inference=InferenceDefaults(
            # Reasoning is intrinsic; effort dials it. Ladder verified live
            # 2026-07-24: none/low/medium/high/xhigh (NOT "minimal").
            thinking="always_on",
            allow_temperature=False,
            default_profile="balanced",
            profiles={
                "fast": Profile(effort="low", max_tokens=4096),
                "balanced": Profile(effort="medium", max_tokens=16000),
                "deep": Profile(effort="high", max_tokens=32000),
            },
        ),
        notes="OpenAI GPT-5.6-sol via the bedrock-mantle Responses API (backend: mantle.py, "
        "SigV4 auth verified live 2026-07-24). 272K ctx; text + images + tool-calling (all "
        "verified live); profile -> reasoning.effort (low/medium/high) + max_output_tokens + "
        "text.verbosity; no temperature. store=False. Streaming is a fake-stream (true token "
        "streaming is a follow-up).",
    ),
    CatalogEntry(
        public_id="gpt-5.6-luna",
        provider="openai",
        local_tokenizer="o200k",
        upstream_id="openai.gpt-5.6-luna",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock_mantle",
        # GEN-014 section 2: every GPT-5.6 model has lowest mode `default`. The
        # call sends OpenAI-Project = MANTLE_PROJECTS_JSON["delinked"][region].
        min_class="delinked",
        base_url="https://bedrock-mantle.us-east-1.api.aws/openai/v1",
        inference=InferenceDefaults(
            thinking="always_on",
            allow_temperature=False,
            default_profile="balanced",
            profiles={
                "fast": Profile(effort="low", max_tokens=4096),
                "balanced": Profile(effort="medium", max_tokens=16000),
                "deep": Profile(effort="high", max_tokens=32000),
            },
        ),
        notes="OpenAI GPT-5.6-luna via bedrock-mantle. Sibling of -sol; same "
        "Responses API path and inference contract. Probed live 2026-08-28 "
        "(HTTP 200). NOTE: the first call to luna/terra took over 60s and timed "
        "out before succeeding on a longer deadline — treat a slow first "
        "response as a cold start, not a fault. Relative COST vs sol is NOT "
        "established: the pricing is not exposed on the model API, so it will "
        "only become visible once these are used and the per-model CUR "
        "breakdown picks them up.",
    ),
    CatalogEntry(
        public_id="gpt-5.6-terra",
        provider="openai",
        local_tokenizer="o200k",
        upstream_id="openai.gpt-5.6-terra",
        tier="bedrock",
        enabled=True,
        client_tools=True,  # probe_client_tools.py PASS 2026-11-07
        backend="bedrock_mantle",
        # GEN-014 section 2: every GPT-5.6 model has lowest mode `default`. The
        # call sends OpenAI-Project = MANTLE_PROJECTS_JSON["delinked"][region].
        min_class="delinked",
        base_url="https://bedrock-mantle.us-east-1.api.aws/openai/v1",
        inference=InferenceDefaults(
            thinking="always_on",
            allow_temperature=False,
            default_profile="balanced",
            profiles={
                "fast": Profile(effort="low", max_tokens=4096),
                "balanced": Profile(effort="medium", max_tokens=16000),
                "deep": Profile(effort="high", max_tokens=32000),
            },
        ),
        notes="OpenAI GPT-5.6-terra via bedrock-mantle. Sibling of -sol; same "
        "Responses API path and inference contract. Probed live 2026-08-28 "
        "(HTTP 200), same cold-start behaviour as luna. Relative cost vs sol "
        "not established — see the luna note.",
    ),
    # GPT-6.x on bedrock-mantle (added 2026-12-18). Prod probe 2026-12-18:
    # Converse answers "The provided request is not valid" for these models,
    # the same answer as for gpt-5.6-sol, so they go to the mantle Responses
    # API like gpt-5.6-*. Lowest mode `default` -> delinked: the call sends
    # OpenAI-Project = MANTLE_PROJECTS_JSON["delinked"][region]; with no
    # project configured the model has no route (503 class_route_unconfigured).
    # The inference block mirrors gpt-5.6-sol; the GPT-6.x effort ladder is
    # not probed. client_tools stays False (probe_client_tools.py not run).
    # Input text + image. Long-context rates exist on the offers; the threshold
    # is not known, so org_spend counts the standard rate.
    CatalogEntry(
        public_id="gpt-6.3-astra",
        provider="openai",
        local_tokenizer="o200k",
        upstream_id="openai.gpt-6.3-astra",
        tier="bedrock",
        enabled=True,
        backend="bedrock_mantle",
        min_class="delinked",
        base_url="https://bedrock-mantle.us-east-1.api.aws/openai/v1",
        inference=InferenceDefaults(
            thinking="always_on",
            allow_temperature=False,
            default_profile="balanced",
            profiles={
                "fast": Profile(effort="low", max_tokens=4096),
                "balanced": Profile(effort="medium", max_tokens=16000),
                "deep": Profile(effort="high", max_tokens=32000),
            },
        ),
        notes="OpenAI GPT-6.3 Astra via bedrock-mantle (added 2026-12-18; prod Marketplace "
        "agreement accepted). Bedrock offer price 8.80 / 44.00 per 1M tokens in / out.",
    ),
    CatalogEntry(
        public_id="gpt-6.2-sol",
        provider="openai",
        local_tokenizer="o200k",
        upstream_id="openai.gpt-6.2-sol",
        tier="bedrock",
        enabled=True,
        backend="bedrock_mantle",
        min_class="delinked",
        base_url="https://bedrock-mantle.us-east-1.api.aws/openai/v1",
        inference=InferenceDefaults(
            thinking="always_on",
            allow_temperature=False,
            default_profile="balanced",
            profiles={
                "fast": Profile(effort="low", max_tokens=4096),
                "balanced": Profile(effort="medium", max_tokens=16000),
                "deep": Profile(effort="high", max_tokens=32000),
            },
        ),
        notes="OpenAI GPT-6.2 Sol via bedrock-mantle (added 2026-12-18). Bedrock offer price "
        "2.20 / 11.00 per 1M tokens in / out.",
    ),
    CatalogEntry(
        public_id="gpt-6.1-terra",
        provider="openai",
        local_tokenizer="o200k",
        upstream_id="openai.gpt-6.1-terra",
        tier="bedrock",
        enabled=True,
        backend="bedrock_mantle",
        min_class="delinked",
        base_url="https://bedrock-mantle.us-east-1.api.aws/openai/v1",
        inference=InferenceDefaults(
            thinking="always_on",
            allow_temperature=False,
            default_profile="balanced",
            profiles={
                "fast": Profile(effort="low", max_tokens=4096),
                "balanced": Profile(effort="medium", max_tokens=16000),
                "deep": Profile(effort="high", max_tokens=32000),
            },
        ),
        notes="OpenAI GPT-6.1 Terra via bedrock-mantle (added 2026-12-18). Bedrock offer price "
        "1.10 / 5.50 per 1M tokens in / out.",
    ),
    CatalogEntry(
        public_id="gpt-6-luna",
        provider="openai",
        local_tokenizer="o200k",
        upstream_id="openai.gpt-6-luna",
        tier="bedrock",
        enabled=True,
        backend="bedrock_mantle",
        min_class="delinked",
        base_url="https://bedrock-mantle.us-east-1.api.aws/openai/v1",
        inference=InferenceDefaults(
            thinking="always_on",
            allow_temperature=False,
            default_profile="balanced",
            profiles={
                "fast": Profile(effort="low", max_tokens=4096),
                "balanced": Profile(effort="medium", max_tokens=16000),
                "deep": Profile(effort="high", max_tokens=32000),
            },
        ),
        notes="OpenAI GPT-6 Luna via bedrock-mantle (added 2026-12-18). Bedrock offer price "
        "0.11 / 0.55 per 1M tokens in / out.",
    ),
    # ---- Google Vertex AI / Gemini (vertex backend, GEN-014 section 7.3) -----
    # Roster (decided 2026-12-10): gemini-3.8-flash, gemini-3.5-flash-lite,
    # gemini-4-hydrogen, gemini-4-neon, gemini-4-carbon. Not gemini-4-argon
    # (deprecated). Added 2026-12-28: gemini-helium (the id has no "4").
    # Live on dev through Workload Identity Federation since 2026-12-10.
    #
    # Class: ONE rule for all Google models (decided 2026-12-10: each model goes
    # in the lowest class its terms permit). Contract today: online terms, no
    # Cloud Master Agreement. Google abuse-monitoring page, read 2026-12-10:
    #   - standard models: Google logs a FLAGGED prompt for up to 90 days;
    #   - Google Frontier Models (Gemini 4 Neon, Gemini 4 Carbon): Google logs
    #     EVERY prompt and response for up to 30 days, automated processing;
    #   - for both groups, authorized Google staff can assess a flagged prompt
    #     (Google Cloud Terms of Service section 4.3). The Frontier terms add
    #     no human review of their own.
    # No content goes to a third party and none is used for training. GEN-014
    # section 7.3 puts standard Gemini in RC Delinked with that staff review of
    # flagged prompts. The Frontier Models have the same review term, so the
    # same rule gives them RC Delinked. The difference (all content kept 30
    # days, not only flagged content) is inside "the host keeps content for
    # abuse checks". With a Cloud Master Agreement: standard -> RC Zero,
    # Frontier -> RC Delinked (the 30-day log stays, no human review).
    # DECIDED (2026-12-10): all Gemini models are RC Delinked. The strict
    # reading of the Bedrock boundary (staff review = RC Contribute, as for
    # Fable) was the other option; it would move all five models together.
    #
    # Thinking level by profile (decided 2026-12-10): fast / balanced / deep set
    # the Gemini `thinking_level`; an explicit reasoning_effort wins (the user
    # sets it in the interface or through the API). The values
    # each model accepts were probed live on 2026-12-10 (a value outside the
    # list gets HTTP 400 from Google). Output tokens of a 2-word answer, thinking
    # included: see the notes of each entry.
    #
    # Each request carries labels.safety_identifier when VERTEX_SAFETY_ID_KEY is
    # set (vertex.safety_identifier: a keyed hash of the user id, never the id).
    #
    # Served only when a Vertex project is configured (vertex.configured): with
    # no VERTEX_PROJECT_CACHE_ON these entries are not listed and answer 404.
    # client_tools stays False: probe_client_tools.py has not run on this
    # backend, and the interface must send back the thought signature first.
    # No Google Search grounding, no Google Maps grounding (vertex._check_tools).
    CatalogEntry(
        public_id="gemini-3.8-flash",
        provider="google",
        upstream_id="gemini-3.8-flash",
        tier="vertex",
        enabled=True,
        backend="vertex",
        min_class="delinked",
        # Accepts LOW / MEDIUM / HIGH (Google default MEDIUM). LOW gave no
        # thinking tokens on a short prompt; MEDIUM about 90; HIGH about 120.
        inference=_gemini_thinking(("low", "medium", "high"), "low", "medium", "high"),
        notes="Google Gemini 3.8 Flash on Vertex AI. Context 1,048,576, output 65,536. "
        "Thinking level by profile: fast=LOW, balanced=MEDIUM (the Google default), "
        "deep=HIGH. Thinking tokens count in max_tokens and are billed as output. Vertex "
        "countTokens equals the billed promptTokenCount (2026-12-10).",
    ),
    CatalogEntry(
        public_id="gemini-3.5-flash-lite",
        provider="google",
        upstream_id="gemini-3.5-flash-lite",
        tier="vertex",
        enabled=True,
        backend="vertex",
        min_class="delinked",
        # Accepts MINIMAL / LOW / MEDIUM / HIGH (Google default MINIMAL). LOW
        # already adds about 100 thinking tokens to a 2-token answer, so
        # balanced keeps the Google default. Google ignores temperature/top_p on
        # this model and answers an error for frequency/presence penalties
        # (never sent).
        inference=_gemini_thinking(("minimal", "low", "medium", "high"), "minimal", "minimal", "high",
                                   sampling=False),
        notes="Google Gemini 3.5 Flash-Lite on Vertex AI. Context 1,048,576, output 65,536. "
        "Thinking level by profile: fast=MINIMAL, balanced=MINIMAL (the Google default), "
        "deep=HIGH. A request whose last turn is an assistant turn gets an error from "
        "Google. Vertex countTokens equals the billed promptTokenCount (2026-12-10).",
    ),
    CatalogEntry(
        public_id="gemini-4-hydrogen",
        provider="google",
        upstream_id="gemini-4-hydrogen",
        tier="vertex",
        enabled=True,
        backend="vertex",
        min_class="delinked",
        # Billed promptTokenCount = countTokens + 29 + 5 per content (2026-12-10:
        # 1, 3 and 5 turns, with and without a system instruction, 2 parts in
        # one turn). Exact on ASCII text (prose, code, JSON, numbers). On text
        # with accents, emoji or Japanese, countTokens is 1 to 5% ABOVE the
        # billed count (9 text types, 2026-12-10), never below it.
        count_fixed=29,
        count_per_message=5,
        # Accepts LOW / MEDIUM / HIGH / XHIGH (Google default HIGH); MINIMAL = 400.
        # XHIGH only on an explicit reasoning_effort xhigh or max.
        inference=_gemini_thinking(("low", "medium", "high", "xhigh"), "low", "medium", "high",
                                   sampling=False),
        notes="Google Gemini 4 Hydrogen on Vertex AI. Enabled 2026-12-10. Not a Google "
        "Frontier Model (abuse-monitoring page, 2026-12-10) -> RC Delinked like Gemini 3.x. "
        "Context 1,048,576 (input and output together), 65,536 output for one segment. "
        "Thinking level by profile: fast=LOW, balanced=MEDIUM, deep=HIGH (the Google "
        "default); sampling parameters are ignored by Google.",
    ),
    CatalogEntry(
        # The Google id has no "4": a request for gemini-4-helium answers 404.
        public_id="gemini-helium",
        provider="google",
        upstream_id="gemini-helium",
        tier="vertex",
        enabled=True,
        backend="vertex",
        # The Google developer guide (read 2026-12-28) names Helium a Google
        # Frontier Model. RC Delinked by the one rule above, as for Neon.
        min_class="delinked",
        # Billed promptTokenCount = countTokens + 29 + 5 per content, the same as
        # the 3 Gemini 4 models (probe 2026-12-28: 7 of 7 shapes exact: 1 / 3 / 5
        # turns, with and without a system instruction, long text, code).
        count_fixed=29,
        count_per_message=5,
        # Accepts MINIMAL / LOW / MEDIUM / HIGH / XHIGH (Google default HIGH;
        # probe 2026-12-28: HTTP 200 for each level, MINIMAL gave 0 thinking
        # tokens). MINIMAL and XHIGH only on an explicit reasoning_effort.
        inference=_gemini_thinking(("minimal", "low", "medium", "high", "xhigh"), "low", "medium", "high",
                                   sampling=False),
        notes="Google Gemini Helium on Vertex AI (general availability 2026-12-18). Added "
        "2026-12-28; probed live the same day (5 thinking levels, count overhead, one tool "
        "call round trip with the thought signature). A Google Frontier Model -> RC Delinked by the "
        "same rule as Neon. Context 1,048,576 (input, thinking and output together), 65,536 "
        "output for one request. Locations global and us. Thinking level by profile: "
        "fast=LOW, balanced=MEDIUM, deep=HIGH (the Google default); sampling parameters are "
        "ignored by Google. Same price as Hydrogen.",
    ),
    CatalogEntry(
        public_id="gemini-4-neon",
        provider="google",
        upstream_id="gemini-4-neon",
        tier="vertex",
        enabled=True,
        backend="vertex",
        # A Google Frontier Model: Google logs every prompt and response for
        # up to 30 days. RC Delinked by the one rule above (same staff-review
        # term as the standard Gemini models).
        min_class="delinked",
        # Same overhead as Hydrogen (2026-12-10).
        count_fixed=29,
        count_per_message=5,
        inference=_gemini_thinking(("low", "medium", "high", "xhigh"), "low", "medium", "high",
                                   sampling=False),
        notes="Google Gemini 4 Neon on Vertex AI. Enabled 2026-12-10. A Google Frontier "
        "Model: Google logs every prompt and response for up to 30 days (automated abuse "
        "checks) and, on the online terms, staff can assess a flagged prompt, as for "
        "the standard Gemini models. RC Delinked by the same rule as those models. "
        "Thinking level by profile: fast=LOW, balanced=MEDIUM, deep=HIGH (the Google default).",
    ),
    CatalogEntry(
        public_id="gemini-4-carbon",
        provider="google",
        upstream_id="gemini-4-carbon",
        tier="vertex",
        enabled=True,
        backend="vertex",
        # A Google Frontier Model, same terms and same class rule as Neon.
        min_class="delinked",
        # Billed promptTokenCount = countTokens + 29 + 5 per content, the same as
        # Hydrogen and Neon (2026-12-13: 13 of 13 shapes exact on the 2 projects:
        # short, medium, long, code, system instruction, 3 / 5 / 7 turns).
        # The value was 26 on 2026-12-10; from 2026-12-11 Google billed 3 more
        # (dev: count 37, billed 40). A count BELOW the billed value is the
        # unsafe direction for the panel cap: calibrate again if Google changes
        # the model (tests/test_vertex.py holds the value).
        count_fixed=29,
        count_per_message=5,
        # Accepts LOW / MEDIUM / HIGH (Google default MEDIUM). No XHIGH, no MINIMAL.
        inference=_gemini_thinking(("low", "medium", "high"), "low", "medium", "high",
                                   sampling=False),
        notes="Google Gemini 4 Carbon on Vertex AI. Enabled 2026-12-10. A Google Frontier "
        "Model (same logging terms as Neon), RC Delinked by the same rule. Thinking level "
        "by profile: fast=LOW, balanced=MEDIUM (the Google default), deep=HIGH. Requests "
        "for the deprecated gemini-4-argon go to this model at Google from 2026-12-15; "
        "the gateway has no argon entry.",
    ),
    CatalogEntry(
        # The name says "vertex": this is Gemma hosted by Google, not the
        # own-runner gemma-4-12b-* / gemma-4-31b-it entries above.
        public_id="gemma-4-26b-vertex",
        provider="google",
        upstream_id="gemma-4-26b-a4b-it-maas",
        tier="vertex",
        # DISABLED on purpose. Google lists this endpoint as "experimental"
        # (Gemini platform "Deployments and endpoints" page, 2026-12-10). The
        # Pre-GA Offerings Terms then apply (Service Specific Terms, General
        # Service Terms section 5, last modified 2026-12-07): no data
        # processing terms, "Customer should not use Pre-GA Offerings to process
        # personal data", no SLA, and Google can stop the offering with no
        # notice. Chat prompts hold personal data. The operator decides; to enable, set
        # enabled=True (everything else is in place and was tested live).
        enabled=False,
        backend="vertex",
        min_class="delinked",
        # Vertex countTokens answers 404 for this model. Billed promptTokenCount
        # = Gemma 4 tokenizer tokens of the text + 5 per message + 8 (7 of 7
        # shapes exact, 2026-12-10). Method "hf_tokenizer".
        local_tokenizer="gemma-4-vertex",
        inference=_native_thinking(),
        notes="Google Gemma 4 26B A4B IT, hosted by Google on Vertex AI (model as a service, "
        "location global only). NOT the own-runner Gemma. DISABLED: the endpoint is "
        "experimental (Pre-GA terms: no data processing terms, no personal data). Weights "
        "licence Apache 2.0. Context 262,144. No thinking tokens; a thinking level is "
        "accepted and ignored. Input count: local Gemma 4 tokenizer + 5 per message + 8.",
    ),
    # ---- Direct OpenAI-compatible providers (openai_compat backend) --------
    # Template, disabled: enable + set the api_key_env var to route real GPT
    # (or any OpenAI-compatible provider) instead of / alongside Bedrock.
    CatalogEntry(
        public_id="gpt-5",
        provider="openai",
        upstream_id="gpt-5",
        tier="openai",
        enabled=False,
        backend="openai_compat",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        notes="Direct OpenAI GPT-5. Disabled by default (keeps every client on the single "
        "dev Bedrock key); enable + provide OPENAI_API_KEY to the gateway to use.",
    ),
    # Staged for the provider-key consolidation (2026-07-18): the clients'
    # OpenAI / Google / Anthropic keys move OFF the clients and onto the gateway, so
    # client egress can collapse to the gateway (the GEN-003 interlock) and a
    # per-client egress exception for provider hosts becomes unnecessary. Left
    # DISABLED on purpose — flipping `enabled=True` + putting the key in
    # docker/.env is then the whole migration, no code change.
    #
    # Google resolves through its OpenAI-compatibility surface, so the existing
    # openai_compat path handles it unmodified (same {base_url}/chat/completions +
    # bearer shape). Verify the endpoint against current Google docs before enabling.
    # Anthropic: deliberately NOT added as an openai_compat entry. Its native API
    # is the Messages API, not OpenAI chat-completions, so this backend's
    # {base_url}/chat/completions + Bearer shape does not apply as-is. Claude is
    # ALREADY behind this gateway via the `bedrock` entries above (opus-4-8 /
    # sonnet-5), which is the recommended route for the consolidation. If a direct
    # (non-Bedrock-billed) Anthropic route is ever
    # wanted, it needs either Anthropic's OpenAI-compat surface (verify it against
    # current Anthropic docs first) or a small `anthropic` backend module mirroring
    # bedrock.py — do not assume this backend will just work.
]


# ── Deployment allowlist ──
# MODEL_ALLOWLIST: a comma list of public IDs. Empty or not set: every enabled
# model is served (dev). Set: only the named models are listed and resolved; any
# other model answers 404, like a disabled model. The list can only remove
# models: it never serves a model that is not `enabled`.
# Prod beta: the Claude models only (the account has no retention agreement for
# the other providers, so their calls fail there).
# A model with `count_with` needs its sister on the list too, or the panel token
# count for it answers 503 (token_count.py fails closed).
MODEL_ALLOWLIST_ENV = "MODEL_ALLOWLIST"


def model_allowlist(env: dict | None = None) -> frozenset[str] | None:
    """The public IDs of MODEL_ALLOWLIST, or None when no list is set."""
    raw = (os.environ if env is None else env).get(MODEL_ALLOWLIST_ENV, "")
    ids = frozenset(p.strip() for p in raw.split(",") if p.strip())
    return ids or None


def allowlist_problems(env: dict | None = None) -> list[str]:
    """Faults of MODEL_ALLOWLIST: an ID that is not an enabled model, or a listed
    model whose `count_with` sister is not listed. Empty when there is none."""
    allow = model_allowlist(env)
    if allow is None:
        return []
    by_id = {m.public_id: m for m in CATALOG if m.enabled}
    out = [f"{i}: not an enabled model" for i in sorted(allow - by_id.keys())]
    for i in sorted(allow & by_id.keys()):
        sister = by_id[i].count_with
        if sister and sister not in allow:
            out.append(f"{i}: count_with {sister} is not on the list")
    return out


def _allowed(m: CatalogEntry) -> bool:
    allow = model_allowlist()
    return m.enabled and (allow is None or m.public_id in allow)


def enabled_models() -> list[CatalogEntry]:
    return [m for m in CATALOG if _allowed(m)]


def resolve(public_id: str) -> CatalogEntry | None:
    for m in CATALOG:
        if m.public_id == public_id and _allowed(m):
            return m
    return None
