# oasis-generation

Personal generative-inference sidecar for the Oasis-X platform: an
OpenAI-compatible gateway in front of per-customer model runners in an EU
cloud, with on-demand wakeup (instances stop when idle, GPU billing stops
with them) and LoRA fine-tuning via Modal.

Sister services: [oasis-voice](https://github.com/oasis-main/oasis-voice)
(TTS/STT, flat monthly) and oasis-semantics (embeddings, flat monthly).
oasis-generation bills by active-machine-time. Full plan, tier economics,
and provider comparison: `oasis-x/.swarm/GENERATIVE_PLAN.md`.

## Model tiers

| Tier | Anchor models | Footprint |
|------|---------------|-----------|
| S | Gemma-4-12B-it (multimodal, 256K ctx) + community coder/agentic fine-tunes (pending GEN-002 vetting) | 1× 48 GB (L40S) |
| M | Gemma-4-31B-it | 1× H100 (FP8) |
| L | DeepSeek-V4-Flash (284B/13B active, MIT) | 4–8× H100-SXM |
| XL | GLM-5.2 (744B/40B active, native FP8) | 8× B300 |
| XXL | DeepSeek-V4-Pro (1.6T/49B active, MIT) | 8× B300, reserve-on-wake |

Cloud: Scaleway primary (per-minute billing, power-off = storage-only,
Terraform-first-class stop/start), Nebius fallback (H200 tier). Weights live
on persistent block volumes, never in images and never on scratch NVMe
(erased on full stop).

## Proxied frontier models (Bedrock — GEN-003)

The gateway also fronts Amazon Bedrock via the Converse API, so the whole fleet
reaches frontier models through one AWS key (oasis-dev, `us-east-1`) — the bots
never hold a provider key, and egress collapses to gateway + Telegram. This also
means the aspirational self-hosted tiers above (`glm-5.2`, `deepseek-v4-*`) are
usable **now** via proxying, with the owned-runner path as the future scale-up.

Roster trimmed 2026-07-24 (see `oasis-x/.swarm/GENERATIVE_BEDROCK_INFERENCE_DESIGN.md`):

| Public id | Bedrock model / inference profile | Inference |
|-----------|-----------------------------------|-----------|
| `claude-opus-4-8` | `us.anthropic.claude-opus-4-8` | adaptive thinking; effort low/high/xhigh; no temperature |
| `claude-sonnet-5` | `us.anthropic.claude-sonnet-5` | adaptive thinking; effort low/high/high; no temperature |
| `glm-5` | `zai.glm-5` | native thinking (effort probe-pending) |

Each model carries an `inference` policy (thinking/effort/temperature + `fast`/
`balanced`/`deep` profiles) the gateway enforces, so the fleet inherits consistent,
valid settings — callers select a profile (`"profile": "deep"`) or override effort
(`reasoning_effort`) / `max_tokens`, and invalid combos (e.g. temperature on the
removed-set) are stripped.

`gpt-5.6-sol` (OpenAI GPT-5.6-sol) is served through the **`bedrock_mantle`** backend
(`mantle.py`) — the OpenAI **Responses API** on the bedrock-mantle endpoint
(`https://bedrock-mantle.{region}.api.aws/openai/v1/responses`), SigV4-signed with the
same AWS credential chain (no separate key). The gateway translates chat-completions
&lt;-&gt; Responses; `store=False` (prompts not persisted); profile → `reasoning.effort`
(low/medium/high) + `text.verbosity` + `max_output_tokens`. v0 is text-first (tool-calls
and true token streaming are follow-ups).

Auth is the AWS SDK default chain — set `AWS_ACCESS_KEY_ID`/`AWS_SECRET_ACCESS_KEY`
(+ `AWS_REGION`) on the gateway (see `docker/.env.example`). Direct
OpenAI-compatible providers (real GPT, direct DeepSeek/Zhipu, …) are supported
too via `openai_compat` catalog entries; the `gpt-5` entry is a disabled
template.

## Gemini on Vertex AI (GEN-014 section 7.3)

The **`vertex`** backend (`vertex.py`) serves Gemini through the `google-genai` SDK
(`vertexai=True`, location `global`). Prices, limits and the Gemini 4 choice:
`.swarm/GEMINI_VERTEX_PRICE_COMPARISON.md`.

| Public id | State | Retention class (`min_class`) | Thinking level: fast / balanced / deep |
|---|---|---|---|
| `gemini-3.8-flash` | enabled | delinked | LOW / MEDIUM / HIGH |
| `gemini-3.5-flash-lite` | enabled | delinked | MINIMAL / MINIMAL / HIGH |
| `gemini-4-hydrogen` | enabled | delinked | LOW / MEDIUM / HIGH |
| `gemini-4-neon` | enabled | delinked (a Google Frontier Model) | LOW / MEDIUM / HIGH |
| `gemini-4-carbon` | enabled | delinked (a Google Frontier Model) | LOW / MEDIUM / HIGH |
| `gemma-4-26b-vertex` | disabled (experimental endpoint, Pre-GA terms) | delinked | none |

Retention class: one rule for all Google models, on the online terms (no Cloud Master
Agreement). Google keeps content for abuse checks (standard models: a flagged prompt,
up to 90 days; Frontier Models: every prompt and response, up to 30 days), and Google
staff can assess a flagged prompt for both groups. GEN-014 section 7.3 puts that in RC
Delinked, and Mike decided on 2026-12-10 that all Gemini models are RC Delinked
(the other option, RC Contribute for all, is in
`.swarm/GEMINI_VERTEX_PRICE_COMPARISON.md` section 9).

Thinking level (`reasoning_effort`). The user sets it; with no field, the profile of the
model sets it (thinking tokens are billed as output). `thinking_budget` is never sent.

| Route | Field | A value the model does not accept |
|---|---|---|
| `POST /v1/chat/stream` | `"reasoning_effort": "low"` | HTTP 400 `unsupported_reasoning_effort`; the message lists the accepted values |
| `POST /v1/chat/panel` | one string for all models, or `{"<model id>": "<level>"}` for some models | the same, before the panel token is used |
| `POST /v1/chat/completions` | `reasoning_effort`, else `output_config.effort`, else `profile` | moved to the nearest accepted level (`max` on Carbon becomes HIGH) |

The accepted values of each model are `capabilities.effort_levels` on `GET /v1/models`
(shown when `capabilities.supports_effort` is true). The browser routes accept exactly
that list for every backend. For Gemini the list is every level Google accepts. For
Claude on Bedrock and GPT on Bedrock Mantle the list is the three profile values of the
catalog; the mapping to the provider is the same as on `/v1/chat/completions`.
`gemma-4-26b-vertex` is Gemma 4 26B hosted by Google (`gemma-4-26b-a4b-it-maas`), not
the own-runner Gemma.

Settings (environment):

| Variable | Meaning |
|---|---|
| `VERTEX_PROJECT_CACHE_ON` | GCP project with provider caching on. Empty = the Gemini models are not listed and answer 404. |
| `VERTEX_PROJECT_CACHE_OFF` | GCP project with `disableCache: true`. |
| `VERTEX_PROVIDER_CACHE` | `on` (default) or `off`: selects the project for every call. `off` never falls back to the cache-on project. |
| `VERTEX_LOCATION` | Default `global`. |
| `VERTEX_SAFETY_ID_KEY` | Secret, 32 characters or more. With it, each request carries `labels.safety_identifier` = the first 32 hex characters of HMAC-SHA256(key, user id). Google gets a stable pseudonym, never the user id. Empty or shorter = no label is sent. |
| `VERTEX_WIF_AUDIENCE`, `VERTEX_SERVICE_ACCOUNT` | Workload Identity Federation: the gateway's AWS role impersonates this service account. Both empty = Application Default Credentials (local development: `gcloud auth application-default login`). |

There is no key file. On ECS the AWS credentials for the federation come from boto3
(the task role), because google-auth's built-in AWS source reads only EC2 metadata
or `AWS_ACCESS_KEY_ID`.

The backend sends function-declaration tools only. Google Search grounding, Google
Maps grounding and every other Google-side tool are never sent. A tool call carries
Gemini's thought signature as `extra_content.google.thought_signature`; send it back
with the tool result (without it, the gateway sends Google's placeholder).

The safety identifier is for Google's abuse monitoring: a policy action then hits
one end user and not the full project. For a capability token the user id is the
token `sub`. For a service token it is the client name, plus the `safety_identifier`
or `user` field of the request when the client sends one (hashed, never copied).

Model panel count: Vertex `countTokens`, method `vertex_count_tokens`
(`vertex_count_tokens_calibrated` for Gemini 4: plus the catalog overhead; the count
is equal to the billed count on ASCII text and up to 5% above it on other text).
`gemma-4-26b-vertex` has no Vertex count route: method `hf_tokenizer`.

## Retention classes (GEN-016)

Classes, ordered: `zero` < `delinked` < `contribute` (design: oasis-x
`.swarm/GEN-014_RETENTION_CLASS_ROUTING_DESIGN.md`). Each catalog entry has `min_class`,
the lowest class that its provider terms allow on our path. Code: `retention.py`.

| Variable | Default | Meaning |
|---|---|---|
| `RETENTION_CLASS_ENFORCE` | `false` | `false`: nothing is refused and `/v1/models` is not filtered. `true` (prod): every model call is checked (below). |
| `BEDROCK_ACCOUNT_MODE` | `none` | The Bedrock account data-retention mode. Converse cannot select a Mantle project, so `none` gives a Converse route only to `min_class` `zero`; `default` also to `delinked`. |
| `MANTLE_PROJECTS_JSON` | `{}` | Mantle project id by class and region, e.g. `{"delinked":{"us-east-1":"proj_x"},"contribute":{"us-east-1":"proj_y"}}`. A Mantle call sends `OpenAI-Project` from the model's `min_class` (never the caller's class). `zero` sends no project. |
| `SERVICE_TOKEN_CLASSES` | empty | Class of each service-token caller, by the caller name of `OASIS_GENERATION_SERVICE_TOKENS` (`name:token`): `name:class,name:class`. A caller not named (and an unattributed token) is `zero`. |

Effective class: a capability token's optional claim `rc` (absent or unknown = `zero`);
a service token's `SERVICE_TOKEN_CLASSES` entry. With enforcement on, on
`/v1/chat/completions`, `/v1/chat/stream`, `/v1/chat/panel` and `/v1/chat/panel/count`
(every panel model before any call):

- `min_class` not set: 403 `class_unknown`.
- `min_class` above the effective class: 403 `class_not_allowed` (with `required_class`).
- no route for the model's class: 503 `class_route_unconfigured`.

The gateway never falls back to another model. `GET /v1/models` lists only the allowed
models; `?include_locked=true` adds the others with `locked: true`, `locked_reason`
(`class`, `class_unknown`, `route_unconfigured`) and `min_class`. The `OASIS_USAGE` log
line and the service usage ledger carry `rc`, the effective class (no prompt or answer text).

## Local development

The gateway proxies to Docker Model Runner, so the full API shape runs on a
laptop with no GPU cloud involved:

```sh
docker model pull hf.co/unsloth/gemma-4-12b-it-gguf:Q4_K_M
docker compose -f docker/docker-compose.yml up gateway
curl -s localhost:8800/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "gemma-4-12b-it",
  "messages": [{"role": "user", "content": "hello"}]
}'
```

Measured on an M4 Max (Metal, Q4_K_M): 39 tok/s generation, 135 tok/s
prompt. Note Gemma-4's thinking mode returns reasoning in a separate
`reasoning_content` field and consumes `max_tokens` budget.

## Capability tokens and the browser stream (ORG-171)

The gateway can also serve browser users of the `/interface` UI, who present a
short-lived capability token from oasis-auth instead of a service token. The
token format is `docs/capability-token/CONTRACT.md` v1; the wire format of the
stream is `docs/capability-token/BROWSER_STREAM_CONTRACT.md`.

`OASIS_GENERATION_AUTH_MODE` selects who may call:

| Mode | Service tokens (the fleet) | Capability tokens |
|---|---|---|
| `service` (default) | all routes, as before | refused; `/v1/chat/stream` answers 404 |
| `capability` | refused (401) on every route | `POST /v1/chat/stream` (scope `gen:chat`), `GET /v1/models` (scope `gen:models`) |
| `both` | all routes, as before | the same two routes; a bearer that is not a configured service token is checked as a capability token |

In `capability` and `both` mode the gateway refuses to start without
`CAPABILITY_JWKS_URL` and `CAPABILITY_ISSUER`, and an empty service-token list
never means "auth disabled".

Each capability call on `/v1/chat/stream` publishes one usage event to the MQ
topic `oasis/system/gen/usage/output` (QoS 1), also for a stopped or failed call.
A failed publish goes to a JSON-lines spool in `USAGE_SPOOL_DIR` and is resent
every 5 s. When the spool holds more than `USAGE_SPOOL_MAX` events, when its
oldest event is 10 minutes old, or when the spool cannot be written, new metered
requests get 503 `metering_unavailable`. In the usage event, `tokens_in` excludes
the cache read and cache write tokens, which have their own fields. When the
upstream sent no usage block (a stopped or failed call), the event carries an
estimate (4 characters per token) and `"usage_estimated": true`.

The gateway subscribes to `oasis/system/auth/revocation/output` (revoked `jti`,
per-`sub` not-before) and `oasis/system/auth/billing/output` (`blocked` subs get
429 `spend_cap_reached`). If the broker is down, the gateway keeps the last state.

Tool calls in the stream: `tool_call` frames with `partial: true` carry argument
fragments to append; the last frame for each call has `partial: false` and the
complete `arguments`. Every tool in the request is a client tool, so a turn that
calls one ends with `done.finish_reason = "tool_calls"`.

| Variable | Default | Meaning |
|---|---|---|
| `OASIS_GENERATION_AUTH_MODE` | `service` | `service`, `capability` or `both` |
| `CAPABILITY_JWKS_URL` | empty | oasis-auth JWKS (https; http only for a loopback host) |
| `CAPABILITY_ISSUER` | empty | exact `iss`, e.g. `https://auth.dev.cloud.oasis-x.io` |
| `OASIS_GENERATION_STREAM_ALLOWED_ORIGINS` | empty | extra exact origins for the same-origin rule (comma list) |
| `MAX_CHAT_BODY_BYTES` | `1048576` | larger request bodies get 413 `request_too_large` |
| `MQTT_HOST` | empty | broker host; empty = no broker (events are spooled only) |
| `MQTT_PORT` | `1883` | broker port |
| `MQTT_USERNAME` | `mq-service-gen` | service login name |
| `MQTT_SERVICE_SECRET` | empty | service login password (a secret: inject it, never commit it) |
| `MQTT_CLIENT_ID` | `oasis-gen-gateway` | client id prefix; a random 6-hex suffix is always added |
| `USAGE_SPOOL_DIR` | `/tmp/oasis-generation/usage-spool` | spool directory, writable by uid 10001 |
| `USAGE_SPOOL_MAX` | `1000` | spool size limit for the 503 rule |

Each unprefixed variable is also read as `OASIS_GENERATION_<NAME>`.

## Tests

```sh
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
PYTHONPATH=tests .venv/bin/pytest tests
```

Some test modules import helpers from `tests/test_browser_stream.py`, so `tests` must be
on `PYTHONPATH`. `tests/test_decider_contract.py` binds a local port.

## Layout

- `src/oasis_generation/` — FastAPI gateway (auth, catalog, proxy)
- `docker/Dockerfile.gateway` — slim CPU image for the always-on gateway
- `docker/Dockerfile.runner` — vLLM GPU runner; weights mounted, not baked
- `.swarm/` — division-level queue (`GEN-XXX`) and state
