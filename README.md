# oasis-generation

oasis-generation is a large language model (LLM) gateway. The gateway is a FastAPI
service with an OpenAI-compatible HTTP interface. The Python package is in
`src/oasis_generation/`.

The gateway receives a chat request, finds the model in a model catalog, and sends
the request to one backend:

- `bedrock`: Amazon Bedrock through the Converse API (`bedrock.py`).
- `bedrock_mantle`: the Amazon Bedrock mantle endpoint through the OpenAI Responses API (`mantle.py`).
- `vertex`: Google Gemini on Vertex AI through the `google-genai` SDK (`vertex.py`).
- `runner`: a self-hosted OpenAI-compatible engine, for example vLLM or Docker Model Runner.
- `openai_compat`: another OpenAI-compatible provider, with a base URL and a key from the environment.

The gateway holds the provider credentials. A client calls only the gateway.

## Features

- Model catalog (`catalog.py`). Each entry has a public id, an upstream id, a backend,
  a lowest retention class (`min_class`) and an optional inference policy. The policy
  sets thinking, effort, temperature and three profiles: `fast`, `balanced`, `deep`.
- Deployment allowlist. `MODEL_ALLOWLIST` limits the served models to a list of public ids.
- Two kinds of caller authentication:
  - Service tokens (`name:token` pairs) for internal clients.
  - Capability tokens for browser users. A capability token is a short-lived signed
    token (Ed25519, checked against a JSON Web Key Set (JWKS)). The contract is
    `docs/capability-token/CONTRACT.md`.
- Browser stream (`browser_stream.py`). This is a Server-Sent Events (SSE) chat stream for
  capability-token callers. The wire format is `docs/capability-token/BROWSER_STREAM_CONTRACT.md`.
- Model panel (`panel.py`, `token_count.py`, `local_tokens.py`). One prompt goes to 2 or
  more models in parallel, in one SSE stream. A separate route counts the input tokens first.
- Retention classes (`retention.py`). The classes are `zero` < `delinked` < `contribute`.
  When enforcement is on, a caller can call only a model whose `min_class` is at or below
  the class of the caller.
- Usage metering (`metering.py`). Each capability-token call publishes one usage event
  to an MQTT broker. A failed publish goes to a disk spool and the gateway sends it again later.
- Revocation and spend-cap state (`capability.py`). The gateway subscribes to revocation
  and billing topics on the broker.
- Organization spend pools (`org_spend.py`). The pools are `free`, `paid` and `service`.
  A pool at its cap answers HTTP 429 `org_spend_cap_reached` with `Retry-After`.
- Usage ledger. Each service-token call adds one JSON line to a local file. The line holds
  the client, model, backend, status and token counts. The line holds no prompt or answer text.
- Route table (`routes.py`). An optional YAML file maps (tenant, model) to an ordered list
  of targets. The file reloads when it changes. Example: `docs/routes.example.yaml`.
- Per-client route switch (`remote.py`). The operator can forward all calls of one client
  to another oasis-generation gateway.
- Bring your own key (BYOK) (`byok.py`). A tenant can register a model provider. The provider
  stays `pending` until a four-check conformance run passes.
- Server-side request forgery (SSRF) guard (`ssrf.py`). Every outbound BYOK call uses https only.
  The guard checks every resolved address and pins the connection to the checked address.
  The guard refuses redirects.
- Decider adapter (`xservice.py`). The X routes send a closed question to a decider sidecar
  and return calibrated label probabilities. The gate route can only make a verdict stricter.
- Bedrock prompt cache. The gateway adds cache points to Claude requests on Bedrock only when
  a prefix recurs.

Each model response has the header `X-Oasis-Served-By` (`local` or `remote`).

## HTTP endpoints

All endpoints are in `src/oasis_generation/main.py`.

| Method | Path | Caller | Purpose |
|---|---|---|---|
| GET | `/health` | none | Always 200. In capability mode, also shows the state, spool and spend-pool fields. |
| GET | `/v1/models` | service token, or capability token with scope `gen:models` | Lists the served models with `capabilities` and `min_class`. `?include_locked=true` adds the models that the caller cannot call. |
| POST | `/v1/chat/completions` | service token | OpenAI chat completions, streamed or not. |
| POST | `/v1/chat/stream` | capability token with scope `gen:chat` | Browser SSE stream. Metered. |
| POST | `/v1/chat/panel/count` | capability token with scope `gen:chat` | Input-token count of each model of a panel. |
| POST | `/v1/chat/panel` | capability token with a `panel` claim | Model panel: one prompt, 2 or more models, one SSE stream. Metered. |
| GET | `/v1/routing/self` | service token | Shows the route (`local` or `remote`) of the calling client. |
| PUT | `/v1/routing/self` | service token | Sets the route of the calling client, if the client is in `OASIS_GENERATION_SELF_SWITCH_CLIENTS`. |
| GET | `/admin/routing` | admin token | Shows the route of every known client. |
| PUT | `/admin/routing/{client_name}` | admin token | Sets the route of one client. |
| POST | `/v1/x/decide` | service token | Decider call with a registered label set. A failure gives `abstain`, never a 5xx status. |
| POST | `/v1/x/decide-set` | service token | Decider call with a registered question set. One backend call answers every question. |
| POST | `/v1/gate` | service token | Verdict on a proposed action: `allow`, `escalate` or `deny`. A failure gives `escalate`. |
| POST | `/v1/byok/{name}/conformance` | admin token | Runs the BYOK conformance checks. A pass makes the provider routable. |

The browser routes (`/v1/chat/stream`, `/v1/chat/panel/count`, `/v1/chat/panel`) answer
404 when `OASIS_GENERATION_AUTH_MODE` is `service`.

The admin token is read from a file (`OASIS_GENERATION_ADMIN_TOKEN_FILE`). With no file, the
admin routes answer 503.

## Model catalog

`src/oasis_generation/catalog.py` is the source of the model list. `GET /v1/models` shows
the models that a given gateway serves. The served list also depends on these conditions:

- A `runner` model is served only when `OASIS_GENERATION_UPSTREAM_BASE_URL` is set explicitly.
- A `vertex` model is served only when the Vertex project for the cache setting is set.
- `MODEL_ALLOWLIST` removes every model that is not on the list. The list never adds a disabled model.

Enabled entries:

| Backend | Public ids | `min_class` |
|---|---|---|
| `bedrock` | `claude-opus-4-7`, `claude-opus-4-8`, `claude-opus-5`, `claude-opus-5-5`, `claude-sonnet-4-6`, `claude-sonnet-5`, `claude-sonnet-5-5`, `claude-sonnet-5-6`, `claude-haiku-4-5`, `claude-haiku-5-5` | `zero` |
| `bedrock` | `claude-fable-5-2`, `gpt-6-astra`, `gpt-6.1-sol` | `delinked` |
| `bedrock` | `nova-2-lite`, `glm-5`, `grok-4.7`, `kimi-k3.1`, `deepseek-v3.2`, `minimax-m2.5`, `mistral-large-3`, `devstral-2`, `qwen3-next-80b`, `qwen3-coder-next`, `qwen3-vl-235b`, `qwen3-32b`, `qwen3-coder-30b`, `qwen3-235b`, `qwen3-coder-480b`, `nemotron-super-3`, `gemma-3-27b`, `gpt-oss-120b` | `zero` |
| `bedrock` | `nova-micro` | not set |
| `bedrock_mantle` | `gpt-5.6-sol`, `gpt-5.6-luna`, `gpt-5.6-terra`, `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.2-sol`, `gpt-6.3-astra` | `delinked` |
| `vertex` | `gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-4-hydrogen`, `gemini-helium`, `gemini-4-neon`, `gemini-4-carbon` | `delinked` |
| `runner` | `gemma-4-12b-coder`, `gemma-4-12b-agentic` | `zero` |

Disabled entries: `gemma-4-12b-it`, `gemma-4-31b-it`, `deepseek-v4-flash`, `glm-5.2`,
`deepseek-v4-pro` (`runner`), `gemma-4-26b-vertex` (`vertex`), and `gpt-5`
(`openai_compat` template, key variable `OPENAI_API_KEY`).

Reasoning effort:

- `capabilities.effort_levels` on `GET /v1/models` gives the accepted values of each model.
- On `/v1/chat/stream` and `/v1/chat/panel`, a value that the model does not accept gets
  HTTP 400 `unsupported_reasoning_effort`.
- On `/v1/chat/completions`, the order is `reasoning_effort`, then `output_config.effort`,
  then `profile`. The Vertex backend moves the value to the nearest accepted Gemini thinking level.

## Install

The package needs Python 3.11 or later (`requires-python = ">=3.11"`). The gateway image uses Python 3.12.

1. Create a virtual environment:
   ```sh
   python3 -m venv .venv
   ```
2. Install the package with the test dependencies:
   ```sh
   .venv/bin/pip install -e '.[dev]'
   ```
3. Optional: download the panel tokenizer files. The files go to
   `src/oasis_generation/tokenizer_data/` (ignored by git). The script needs network access.
   ```sh
   .venv/bin/python scripts/fetch_tokenizers.py
   ```

The extras in `pyproject.toml` are `dev` (pytest, httpx) and `runner-vllm` (vLLM). The
gateway does not need `runner-vllm`.

## Configuration

The gateway reads all configuration from the environment (`config.py`, pydantic-settings).
A `Settings` field with no alias uses the prefix `OASIS_GENERATION_`. A field with an
alias accepts the plain name and also `OASIS_GENERATION_<NAME>`.

Do not put a secret in a versioned file. The template for local secrets is
`docker/.env.example`. The admin token and the remote token are files, not variables.

### Core and service auth

| Variable | Default | Meaning |
|---|---|---|
| `OASIS_GENERATION_UPSTREAM_BASE_URL` | `http://model-runner.docker.internal/engines/llama.cpp/v1` | Address of the `runner` engine. Set it explicitly to serve `runner` models. |
| `OASIS_GENERATION_UPSTREAM_TIMEOUT_S` | `300` | Upstream request timeout in seconds. |
| `OASIS_GENERATION_SERVICE_TOKENS` | empty | Secret. Comma list of `name:token` (or a bare `token`, which maps to `unattributed`). Empty with auth not required = no auth (local development only). |
| `OASIS_GENERATION_REQUIRE_AUTH` | `false` | `true`: the gateway refuses to start with no service tokens. |
| `OASIS_GENERATION_AUTH_MODE` | `service` | `service`, `capability` or `both`. |
| `OASIS_GENERATION_BEDROCK_REGION` | `us-east-1` | AWS region for the `bedrock` and `bedrock_mantle` backends. |
| `OASIS_GENERATION_USAGE_LOG` | `/usage/requests.jsonl` | Path of the usage ledger (JSON lines). |
| `MODEL_ALLOWLIST` | empty | Comma list of public ids. Empty = every enabled model. |
| `OASIS_GENERATION_PROMPT_CACHE` | `1` | `0` turns off the Bedrock prompt cache points. |
| `OASIS_GENERATION_PROMPT_CACHE_RECUR_S` | `21600` | Time in seconds that the gateway remembers a prompt prefix hash for the cache decision. |

AWS credentials come from the AWS SDK default chain (environment keys, profile or role).

### Capability tokens, metering and state

| Variable | Default | Meaning |
|---|---|---|
| `CAPABILITY_JWKS_URL` | empty | JWKS address of the token issuer. https only (http only for a loopback host). Required in `capability` and `both` mode. |
| `CAPABILITY_ISSUER` | empty | Exact `iss` value of the tokens. Required in `capability` and `both` mode. |
| `OASIS_GENERATION_STREAM_ALLOWED_ORIGINS` | empty | Comma list of extra exact origins for the same-origin rule. |
| `MAX_CHAT_BODY_BYTES` | `1048576` | Larger browser request bodies get 413 `request_too_large`. |
| `MQTT_HOST` | empty | Broker host. Empty = no broker; usage events go to the spool only. |
| `MQTT_PORT` | `1883` | Broker port. |
| `MQTT_USERNAME` | `mq-service-gen` | Broker login name. |
| `MQTT_SERVICE_SECRET` | empty | Secret. Broker login password. |
| `MQTT_CLIENT_ID` | `oasis-gen-gateway` | Client id prefix. The gateway adds a random suffix. |
| `USAGE_SPOOL_DIR` | `/tmp/oasis-generation/usage-spool` | Spool directory. Must be writable by uid 10001. |
| `USAGE_SPOOL_MAX` | `1000` | Spool size limit. Above it, metered requests get 503 `metering_unavailable`. |
| `STATE_WARMUP_FAIL_OPEN` | `false` | `true`: after the warm-up time, serve without a first state snapshot. Use only in development. |
| `STATE_WARMUP_S` | `120` | Warm-up time in seconds. |
| `STATE_STALE_S` | `300` | Snapshot age in seconds after which `/health` and the log report stale state. |

New metered requests also get 503 `metering_unavailable` when the oldest spool event is
10 minutes old, or when the spool cannot be written.

### Spend pools

| Variable | Default | Meaning |
|---|---|---|
| `ORG_SPEND_CAP_MONTHLY_USD` | `100` | Monthly cap of the `free` pool, in USD of provider cost. `0` = no cap. |
| `ORG_SPEND_CAP_DAILY_USD` | `0` | Daily cap of the `free` pool. `0` = no cap. |
| `ORG_SPEND_CAP_PAID_MONTHLY_USD` | `2500` | Monthly cap of the `paid` pool. `0` = no cap. |
| `ORG_SPEND_POOL_CAPS` | empty | Other caps: `name:monthly[:daily],...`. An entry for `free` or `paid` replaces the values above. |
| `ORG_SPEND_STATE_FILE` | empty | Optional JSON file that keeps the totals over a restart. |

Each gateway process counts its own pools. With N processes, the real limit is up to N times the cap.

### Retention classes

| Variable | Default | Meaning |
|---|---|---|
| `RETENTION_CLASS_ENFORCE` | `false` | `true`: refuse calls above the caller class and filter `/v1/models`. |
| `BEDROCK_ACCOUNT_MODE` | `none` | Bedrock account data-retention mode. `none`: Converse route only for `min_class` `zero`. `default`: also `delinked`. |
| `MANTLE_PROJECTS_JSON` | `{}` | Mantle project id by class and region, as JSON. The gateway sends `OpenAI-Project` from the class of the model. |
| `SERVICE_TOKEN_CLASSES` | empty | Class of each service-token caller: `name:class,...`. A caller not named is `zero`. |

The class of a capability-token caller is the optional claim `rc` (absent or unknown = `zero`).
With enforcement on, the gateway answers:

- 403 `class_unknown` when the model has no `min_class`.
- 403 `class_not_allowed` when the `min_class` is above the caller class.
- 503 `class_route_unconfigured` when no route keeps the model class.

The gateway never falls back to another model.

### Vertex AI

| Variable | Default | Meaning |
|---|---|---|
| `VERTEX_PROJECT_CACHE_ON` | empty | Google Cloud project with provider caching on. |
| `VERTEX_PROJECT_CACHE_OFF` | empty | Google Cloud project with caching off. |
| `VERTEX_PROVIDER_CACHE` | `on` | Selects the project for every call. `off` never falls back to the cache-on project. |
| `VERTEX_LOCATION` | `global` | Vertex location. |
| `VERTEX_HTTP2_PING_SECONDS` | `0` (off) | Seconds between HTTP/2 PING frames on an open Vertex call. Set it (for example `20`) when the network path closes a connection that is silent for 60 s. The local compose file sets `20`. |
| `VERTEX_WIF_AUDIENCE` | empty | Workload Identity Federation (WIF) audience. |
| `VERTEX_SERVICE_ACCOUNT` | empty | Service account that WIF impersonates. With both WIF values empty, the gateway uses Application Default Credentials. |
| `VERTEX_SAFETY_ID_KEY` | empty | Secret, 32 characters or more. Key of the keyed hash for `labels.safety_identifier`. Empty = no label. |
| `AWS_REGION`, `AWS_DEFAULT_REGION` | `OASIS_GENERATION_BEDROCK_REGION` | AWS region for the WIF token exchange. |

The Vertex backend sends function-declaration tools only. The backend never sends Google
Search grounding, Google Maps grounding or other Google-side tools.

### Route table, BYOK, remote switch and decider

| Variable | Default | Meaning |
|---|---|---|
| `OASIS_GENERATION_ROUTES_FILE` | empty | Route table YAML. Empty = catalog routing. |
| `OASIS_GENERATION_BYOK_FILE` | empty | BYOK registry YAML (`providers:`). Entries load as `pending`. |
| `OASIS_GENERATION_BYOK_EXTRA_PORTS` | empty | Comma list of outbound ports for BYOK, in addition to 443. |
| `OASIS_GENERATION_REMOTE_BASE_URL` | empty | https address (with `/v1`) of the other gateway. Empty = no remote. |
| `OASIS_GENERATION_REMOTE_TOKEN_FILE` | `/secrets/generation/remote-token` | File with the token for the other gateway. |
| `OASIS_GENERATION_ADMIN_TOKEN_FILE` | `/secrets/generation/admin-token` | File with the admin token. |
| `OASIS_GENERATION_ROUTE_STATE_FILE` | `/state/routing.json` | Route switch state. |
| `OASIS_GENERATION_SELF_SWITCH_CLIENTS` | empty | Clients that may switch their own route. `*` = every token client. |
| `OASIS_GENERATION_DECIDER_URL` | `http://oasis-decider:8790/v1/decide` | Decider sidecar address. |
| `OASIS_GENERATION_X_TIMEOUT_S` | `10` | Decider timeout in seconds. |
| `OASIS_GENERATION_LABELSETS_FILE` | empty | Extra label sets (YAML). `gate.v1` is built in. |
| `OASIS_GENERATION_QUESTION_SETS_FILE` | empty | Extra question sets (YAML). `reviewer.toolcall.v1` is built in. |

Key variables named by data:

- An `openai_compat` catalog entry names its key variable in `api_key_env`.
- A route-table pool or remote names its key variable in `api_key_env`.
- A BYOK entry names its key variable in `key_ref`.

### Tokenizer files

| Variable | Default | Meaning |
|---|---|---|
| `TOKENIZER_DIR` | `src/oasis_generation/tokenizer_data` (image: `/app/tokenizers`) | Hugging Face tokenizer files. |
| `TIKTOKEN_CACHE_DIR` | `<TOKENIZER_DIR>/tiktoken` | tiktoken `o200k_base` file. |

## Run

### Local process

```sh
OASIS_GENERATION_UPSTREAM_BASE_URL=<engine address with /v1> \
  .venv/bin/uvicorn oasis_generation.main:app --port 8800
```

With no `OASIS_GENERATION_SERVICE_TOKENS` and `OASIS_GENERATION_REQUIRE_AUTH=false`, the
gateway accepts calls with no token. Use this only on a development machine.

### Docker Compose

`docker/docker-compose.yml` builds the gateway and publishes port 8800.

1. Copy `docker/.env.example` to `docker/.env` and fill in the secrets.
2. Make sure that the external Docker network of the `oasis_sandboxed` key in
   `docker/docker-compose.yml` exists. Without the network, `docker compose up` fails.
3. Pull a runner model into Docker Model Runner, for example:
   ```sh
   docker model pull hf.co/yuxinlu1/gemma-4-12b-coder-fable5-composer2.5-v1-gguf:Q4_K_M
   ```
4. Start the gateway:
   ```sh
   docker compose -f docker/docker-compose.yml up gateway
   ```
5. Send a request:
   ```sh
   curl -s localhost:8800/v1/chat/completions -H 'Content-Type: application/json' \
     -d '{"model": "gemma-4-12b-coder", "messages": [{"role": "user", "content": "hello"}]}'
   ```

The compose file mounts `../usage` at `/usage` and `../state` at `/state`. The compose
file mounts the secrets directory from `OASIS_GENERATION_SECRETS_DIR` read-only at
`/secrets/generation`. The compose file also sets defaults for some variables; read the
file before you use the gateway.

`--profile gpu` adds the `runner` service (vLLM, port 8000). The profile does not change
the gateway upstream address. Set `OASIS_GENERATION_UPSTREAM_BASE_URL` to the runner yourself.

## Test

```sh
PYTHONPATH=tests .venv/bin/pytest tests
```

- Some test modules import helpers from other test modules (for example
  `tests/test_browser_stream.py`). Thus `tests` must be on `PYTHONPATH`.
- `tests/test_decider_contract.py` starts an HTTP server on a loopback port. A sandbox
  that blocks local port binding makes these tests fail.
- `tests/test_decider_contract.py` also checks a live decider server file when one is
  found. Set `OASIS_DECIDER_SERVER` and `OASIS_REVIEWER_DECIDER_TS` to name the files.
  With no file, the live half is skipped.
- `tests/test_local_tokens.py` skips its file tests until you run `scripts/fetch_tokenizers.py`.

## Container images and deployment

- `docker/Dockerfile.gateway`: the gateway image. CPU only.
  - Base image `python:3.12-slim`, pinned by digest.
  - Dependencies come from `docker/requirements-gateway.lock` with hashes.
  - The build runs `scripts/fetch_tokenizers.py`, so the image holds the tokenizer files.
  - The process runs as uid 10001 and serves uvicorn on port 8800.
  - After a change to `pyproject.toml`, regenerate the lock file:
    ```sh
    uv pip compile pyproject.toml --python-version 3.12 \
      --python-platform x86_64-manylinux_2_28 --generate-hashes --no-header \
      -o docker/requirements-gateway.lock
    ```
- `docker/Dockerfile.runner`: the GPU runner image.
  - Base image `vllm/vllm-openai:v0.35.0`, pinned by digest.
  - The image runs `vllm serve` on port 8000 with prefix caching and prompt-token details on.
  - `MODEL_PATH` (default `/models/current`) and `SERVED_NAME` (default `gemma-4-12b-it`)
    select the model. `VLLM_EXTRA_ARGS` adds engine arguments.
  - The image holds no weights. Mount the weights at `/models`.
- `.github/workflows/gateway-image.yml`: builds the gateway image for `linux/amd64`.
  - The workflow runs on a push to `dev` that changes `src/**`, the gateway Dockerfile,
    the lock file or the workflow. A manual run is also possible.
  - The workflow pushes `ghcr.io/<owner>/oasis-generation-gateway` with the tags
    `sha-<commit>` and `dev`, and attaches a build provenance attestation.
  - The job summary gives the image digest. Deploy the image by digest.
- `terraform/modules/generation-instance/`: a Scaleway GPU server, a persistent block
  volume for the weights, and a public IP. `var.state` (`started` or `stopped`) starts
  and stops the server. The module is a skeleton; validate it against the provider before use.
- `terraform/environments/dev/`: one use of the module.

## Repository layout

- `src/oasis_generation/`: the gateway package.
  - `main.py`: FastAPI app, routes and service-token auth.
  - `config.py`: settings from the environment.
  - `catalog.py`: model catalog and `MODEL_ALLOWLIST`.
  - `bedrock.py`, `mantle.py`, `vertex.py`: provider backends.
  - `browser_stream.py`, `capability.py`, `metering.py`: capability tokens, browser stream, usage events.
  - `panel.py`, `token_count.py`, `local_tokens.py`: model panel and input-token counts.
  - `retention.py`: retention classes.
  - `org_spend.py`: spend pools.
  - `routes.py`, `remote.py`, `byok.py`, `ssrf.py`, `wiring.py`: route table, route switch, BYOK, SSRF guard, lazy set-up.
  - `xservice.py`: decider adapter for the X routes.
- `tests/`: pytest suite. `tests/contract/` holds the decider contract fixtures.
- `scripts/`: `fetch_tokenizers.py`, `probe_client_tools.py` (makes real, billed calls),
  `record_decider_contract.py`, `capability_token_ref.py`.
- `docs/`: capability-token contracts, the route table example, design notes and model vetting notes.
- `docker/`: Dockerfiles, compose file, lock file and `.env.example`.
- `terraform/`: GPU runner infrastructure.
- `.github/workflows/`: image build.

The directories `.swarm/` and `.vscode/` are not part of the repository.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

The Python packages that the project installs, and the tokenizer files that
`scripts/fetch_tokenizers.py` downloads, are not part of this repository.
Each one keeps its own license.
