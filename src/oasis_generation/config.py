"""Runtime configuration for the oasis-generation gateway.

Everything comes from the environment so the same image runs locally
(against Docker Model Runner) and in the EU cloud (against a vLLM runner).
"""

import os
from functools import lru_cache
from typing import Literal

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings


def _env(name: str, default):
    """A setting read from the unprefixed name in the ORG-171 interface doc
    (section 5.4) or, as a fallback, from OASIS_GENERATION_<name>."""
    return Field(default, validation_alias=AliasChoices(name, f"OASIS_GENERATION_{name}"))


class Settings(BaseSettings):
    # Upstream OpenAI-compatible engine. Local default is Docker Model
    # Runner's in-VM hostname; in the cloud this points at the vLLM runner.
    upstream_base_url: str = "http://model-runner.docker.internal/engines/llama.cpp/v1"

    # Comma-separated bearer tokens. Empty string = auth disabled (local dev
    # only — never deploy without tokens).
    service_tokens: str = ""

    # Fail closed (GEN-008): any internet-facing deployment sets this. With it
    # set and no service tokens, the gateway refuses to start and answers 503
    # to every authenticated route, instead of serving everyone.
    require_auth: bool = False

    # Request timeout toward the upstream engine, in seconds. Generation on
    # a cold or busy runner can be slow; keep this generous.
    upstream_timeout_s: float = 300.0

    # AWS region for the Bedrock backend (GEN-003). Bedrock credentials come
    # from the AWS SDK default chain (env keys / profile / role) — the gateway
    # holds them, the bots never do.
    bedrock_region: str = "us-east-1"

    # GEN-008. All optional; with none set the gateway behaves exactly as before.
    # Route table (routes.yaml, hot reloaded). Empty = legacy catalog routing.
    routes_file: str = ""
    # BYOK providers loaded (as "pending") at startup; activated only by a passing
    # conformance run (POST /v1/byok/{name}/conformance).
    byok_file: str = ""
    # Extra outbound ports for BYOK endpoints, comma list. Default: 443 only.
    # Operator-set; a tenant cannot add a port (review S3).
    byok_extra_ports: str = ""
    # Extra X label sets (yaml list of LabelSet); gate.v1 is built in.
    labelsets_file: str = ""
    # Extra X question sets (yaml list of QuestionSet under `question_sets`);
    # reviewer.toolcall.v1 is built in.
    question_sets_file: str = ""
    # The decider sidecar behind /v1/x/decide, /v1/x/decide-set and /v1/gate.
    decider_url: str = "http://oasis-decider:8790/v1/decide"
    x_timeout_s: float = 10.0

    # ── Per-client route switch (GEN-008, remote.py) ──
    # The other gateway a client can be switched to (a cloud VM). Must be
    # https; empty = no remote, every client stays local. Includes /v1.
    remote_base_url: str = ""
    # Secrets come from FILES (mounted read-only), never env vars, so neither
    # `docker compose config` nor `docker inspect` can print them.
    remote_token_file: str = "/secrets/generation/remote-token"
    admin_token_file: str = "/secrets/generation/admin-token"
    # Route state + audit log. Host-side, so a recreate keeps the switches.
    route_state_file: str = "/state/routing.json"
    # Clients allowed to switch THEMSELVES with their own token. Comma list
    # of client names, "*" = every token client, "" = none.
    self_switch_clients: str = ""

    # ── ORG-171 capability tokens (browser and paid users) ──
    # service    = today's service tokens only (default; existing deployments
    #              do not change).
    # capability = capability tokens only (contract v1): /v1/chat/stream and
    #              /v1/models. Every service-token route answers 401.
    # both       = a token that is a configured service token takes the service
    #              path; any other bearer is checked as a capability token.
    auth_mode: Literal["service", "capability", "both"] = "service"
    # The oasis-auth JWKS (https; http only for a loopback host) and the exact
    # `iss` the tokens must carry, e.g. https://auth.dev.cloud.oasis-x.io.
    capability_jwks_url: str = _env("CAPABILITY_JWKS_URL", "")
    capability_issuer: str = _env("CAPABILITY_ISSUER", "")
    # Extra exact origins (comma list) allowed to call /v1/chat/stream besides
    # the request's own host, e.g. http://localhost:5173 for a local UI.
    stream_allowed_origins: str = ""
    # Largest /v1/chat/stream body (and /v1/chat/completions body in capability
    # mode) the gateway reads; larger bodies get 413 request_too_large.
    max_chat_body_bytes: int = _env("MAX_CHAT_BODY_BYTES", 1_048_576)

    # ── ORG-171 usage events (interface doc 5.3) ──
    # Empty MQTT_HOST = no broker: usage events go to the spool, and the 503
    # metering_unavailable rule stops metered requests after 10 minutes.
    mqtt_host: str = _env("MQTT_HOST", "")
    mqtt_port: int = _env("MQTT_PORT", 1883)
    mqtt_username: str = _env("MQTT_USERNAME", "mq-service-gen")
    mqtt_service_secret: SecretStr = _env("MQTT_SERVICE_SECRET", SecretStr(""))
    # A random suffix is always added, so two gateway tasks never share an id.
    mqtt_client_id: str = _env("MQTT_CLIENT_ID", "oasis-gen-gateway")
    # Must be writable by uid 10001. /tmp works in any container (ephemeral:
    # a spool there is lost when the task stops); point it at a volume to keep it.
    usage_spool_dir: str = _env("USAGE_SPOOL_DIR", "/tmp/oasis-generation/usage-spool")
    usage_spool_max: int = _env("USAGE_SPOOL_MAX", 1000)

    # ── ORG-171 backstop A: warm-up of the revocation / spend-cap state ──
    # Metered capability routes answer 503 state_unavailable until auth's first
    # state snapshot has been applied. After STATE_WARMUP_S seconds the gateway
    # serves anyway ONLY when STATE_WARMUP_FAIL_OPEN is true (dev). Prod: false.
    state_warmup_fail_open: bool = _env("STATE_WARMUP_FAIL_OPEN", False)
    state_warmup_s: int = _env("STATE_WARMUP_S", 120)
    # No snapshot for this long after being ready: /health shows the age and the
    # gateway logs an error. It keeps serving (tokens expire within 15 minutes).
    state_stale_s: int = _env("STATE_STALE_S", 300)

    # ── Organization spend pools (OX_AI_PROD_BETA_PLAN phase 3 step 6; org_spend.py) ──
    # Provider cost in USD, one counter per named pool and per gateway task.
    # A pool at its cap answers 429 org_spend_cap_reached + Retry-After.
    # "free" pool (capability tokens with tier free): USD 100 a month from the start
    # (decided 2026-12-08, oasis-generation PR #20). Daily cap optional, 0 = off.
    org_spend_cap_monthly_usd: float = _env("ORG_SPEND_CAP_MONTHLY_USD", 100.0)
    org_spend_cap_daily_usd: float = _env("ORG_SPEND_CAP_DAILY_USD", 0.0)
    # "paid" pool (capability tokens with any other tier): a second limit above the
    # per-user caps (decided 2026-12-09). USD 2,500 a month for the beta; 0 = off.
    org_spend_cap_paid_monthly_usd: float = _env("ORG_SPEND_CAP_PAID_MONTHLY_USD", 2500.0)
    # Other pools: "name:monthly[:daily],..." (service, ...). Not named = no cap.
    # An entry here wins over the two settings above (for example "paid:0" = off).
    org_spend_pool_caps: str = _env("ORG_SPEND_POOL_CAPS", "")
    # Optional: keep the totals over a task restart (a path on a volume).
    org_spend_state_file: str = _env("ORG_SPEND_STATE_FILE", "")

    # ── Vertex AI / Gemini (GEN-014 section 7.3; vertex.py) ──
    # Vertex caching is a project setting, so there are two projects. Empty =
    # that path is not configured: the Gemini models are then not listed and
    # answer 404. VERTEX_PROVIDER_CACHE selects the project for every call (the
    # per-user toggle is a later change). "off" never falls back to the cache-on
    # project.
    vertex_project_cache_on: str = _env("VERTEX_PROJECT_CACHE_ON", "")
    vertex_project_cache_off: str = _env("VERTEX_PROJECT_CACHE_OFF", "")
    vertex_provider_cache: Literal["on", "off"] = _env("VERTEX_PROVIDER_CACHE", "on")
    vertex_location: str = _env("VERTEX_LOCATION", "global")
    # Seconds between HTTP/2 PING frames on an open Vertex call; "0" = off
    # (HTTP/1.1, no ping). For a network path that closes a connection with no
    # data byte for 60 s (measured on one consumer VPN service, 2026-12-29).
    vertex_http2_ping_seconds: str = _env("VERTEX_HTTP2_PING_SECONDS", "0")
    # Workload Identity Federation (no key file). Both set = the gateway's AWS
    # role impersonates this service account. Both empty = Application Default
    # Credentials (local development).
    #   audience: //iam.googleapis.com/projects/<number>/locations/global/
    #             workloadIdentityPools/<pool>/providers/<provider>
    vertex_wif_audience: str = _env("VERTEX_WIF_AUDIENCE", "")
    vertex_service_account: str = _env("VERTEX_SERVICE_ACCOUNT", "")
    # Key of the keyed hash that makes labels.safety_identifier (vertex.py). A
    # secret of 32 characters or more, from Secrets Manager. Empty = no label is
    # sent. A new key changes every pseudonym, so do not rotate it without need.
    vertex_safety_id_key: SecretStr = _env("VERTEX_SAFETY_ID_KEY", SecretStr(""))

    # ── Retention classes (GEN-016; retention.py, design GEN-014 section 5) ──
    # Classes, ordered: zero < delinked < contribute.
    # Off (default): nothing is refused and /v1/models is not filtered (dev and
    # the internal clients). Prod: true. On: a model whose min_class is above the caller's
    # class answers 403 class_not_allowed; an unclassified model 403
    # class_unknown; a model with no route 503 class_route_unconfigured.
    retention_class_enforce: bool = _env("RETENTION_CLASS_ENFORCE", False)
    # The Bedrock account data-retention mode (bedrock-runtime). Converse cannot
    # select a Mantle project, so this decides which Converse models have a
    # route: "none" (default, fail closed) = min_class zero only; "default" =
    # zero and delinked.
    bedrock_account_mode: Literal["none", "default"] = _env("BEDROCK_ACCOUNT_MODE", "none")
    # Mantle project id by class and region, e.g.
    # {"delinked":{"us-east-1":"proj_x"},"contribute":{"us-east-1":"proj_y"}}.
    # mantle.py sends `OpenAI-Project` from the MODEL's min_class. A model above
    # zero whose project is missing for the region has no route.
    mantle_projects_json: str = _env("MANTLE_PROJECTS_JSON", "{}")
    # Highest class of each service-token caller, by the caller NAME of
    # OASIS_GENERATION_SERVICE_TOKENS ("name:token"): "name:class,name:class".
    # A caller not named here (and an "unattributed" token) is "zero". The names
    # carry no secret, so this setting can sit in plain task config.
    service_token_classes: str = _env("SERVICE_TOKEN_CLASSES", "")

    model_config = {"env_prefix": "OASIS_GENERATION_", "populate_by_name": True}

    @property
    def runner_configured(self) -> bool:
        """True when the self-hosted runner address is set on purpose (env
        OASIS_GENERATION_UPSTREAM_BASE_URL, or an argument). The Mac compose
        file sets it. The cloud gateways do not set it until an on-demand
        runner (Modal, Scaleway) works there, so the runner models (backend
        "runner") are not listed there and answer 404."""
        return "upstream_base_url" in self.model_fields_set

    @property
    def capability_enabled(self) -> bool:
        return self.auth_mode in ("capability", "both")

    @property
    def remote_configured(self) -> bool:
        return self.remote_base_url.startswith("https://") and bool(
            self.remote_token_file and os.path.exists(self.remote_token_file)
        )

    def may_self_switch(self, client: str) -> bool:
        allowed = {c.strip() for c in self.self_switch_clients.split(",") if c.strip()}
        if "*" in allowed:
            return client in set(self.token_clients.values())
        return client in allowed

    @property
    def tokens(self) -> set[str]:
        return set(self.token_clients)

    @property
    def token_clients(self) -> dict[str, str]:
        """Bearer token -> caller name.

        Accepts two entry shapes in OASIS_GENERATION_SERVICE_TOKENS, comma
        separated, so an existing deployment keeps working unchanged:

          name:token   -> attributed to `name`
          token        -> attributed to "unattributed"

        WHY THIS EXISTS (ADM-050): until 2026-08-26 every internal client
        presented the SAME token, so nothing anywhere could say which client
        caused which cost — not this gateway, and not Bedrock either, since
        the gateway holds one AWS credential for all of them. A month in which
        87.5% of spend came from a single model could not be pinned to a client
        without reading container logs by hand.

        A token containing no colon is still accepted. Rejecting the old
        single-token form would take every internal client offline on deploy, which
        is a far worse outcome than degraded attribution.
        """
        out: dict[str, str] = {}
        for raw in self.service_tokens.split(","):
            item = raw.strip()
            if not item:
                continue
            if ":" in item:
                name, _, tok = item.partition(":")
                name, tok = name.strip(), tok.strip()
                if tok:
                    out[tok] = name or "unattributed"
            else:
                out[item] = "unattributed"
        return out


@lru_cache
def get_settings() -> Settings:
    return Settings()
