# Browser stream contract v0 (draft, for the /interface UI; ORG-171)

Hello World builds the UI against a mock of this. Change it by PR, not by chat.

Endpoint: `POST https://ai.<env>.cloud.oasis-x.io/v1/chat/stream` (oasis-ai host in front of the gateway).
Auth: `Authorization: Bearer <capability token>` (contract v1).
Same origin: the UI is served at `ai.<env>.cloud.oasis-x.io/interface` and calls the API on the same host, so the browser needs no CORS. The server sends no `Access-Control-Allow-*` headers and refuses a request whose `Origin` is present and is not that host (403 `cross_origin`).
Token storage: the UI keeps the token in memory only. Never `localStorage`, `sessionStorage` or a cookie readable by script. A page reload fetches a fresh token from oasis-auth.
Request JSON: `{"model": "<public id>", "messages": [{"role","content"}], "tools": [..optional..], "client_request_id": "<uuid>"}`.

Optional field `"reasoning_effort": "<level>"` (added 2026-12-10): the thinking level that the user set. The accepted values of a model are `capabilities.effort_levels` on `GET /v1/models` (when `capabilities.supports_effort` is true). Absent or `null`: the profile default of the model. A value that the model does not accept: 400 `unsupported_reasoning_effort` (the message lists the accepted values), before the upstream call; nothing is billed.
Response: `200 text/event-stream`. Each frame is `event: <type>` + `data: <json>` + blank line. Every data object has `seq` (int from 0) and `request_id`.

| event | data (besides seq, request_id) | notes |
|---|---|---|
| `start` | `model`, `served_by` (`own`/`bedrock`/`vertex`/`byok`) | first frame |
| `text` | `delta` (string) | append to the current text block |
| `thinking` | `delta` (string), `redacted` (bool) | UI shows collapsed; `redacted=true` has empty delta |
| `tool_call` | `id`, `name`, `arguments` (JSON string, may arrive in several frames with `partial=true`) | |
| `tool_result` | `id`, `ok` (bool), `output` (string, capped) | server-side tool loop only |
| `usage` | `tokens_in`, `tokens_out`, `cache_read_tokens`, `cache_write_tokens`, `cost_estimate` | last frame before `done`; informational, not the bill. `tokens_in` is the whole prompt (cache included); the two cache fields give the cached share (added 2026-12-04; older gateways omit them) |
| `error` | `code`, `message`, `retryable` (bool) | terminal. `code` in: `rate_limited`, `upstream_error`, `spend_cap_reached`, `token_expired`, `internal` |
| `done` | `finish_reason` (`stop` `length` `tool_calls`) | terminal. Failures use the `error` event, never `done`. |

Exactly one of `done` or `error` ends a stream. A stream cut without either is a failure.

The server may send SSE comment lines (`: ping`) as keepalive; clients ignore them.

Retries and billing. Every upstream call is billed, including a retry after a cut stream; a retry is a new call and costs money. `client_request_id` has one job: while a request with the same id (same `sub`) is still running, a second one is refused with 409 `request_in_flight`. Once the first has ended, the same id may be sent again and is billed as a new call.

Stop. When the browser closes the stream (abort, tab close), the gateway cancels the upstream call and bills the tokens used up to that point. The final `usage` frame may be missing; the bill comes from the gateway ledger, not from the stream.

Tools. A tool named in the request `tools` array is run by the browser (client tool): the stream ends with `done.finish_reason=tool_calls`, and the UI sends the result as a `role:"tool"` message in the next request. A tool the server owns (server tool, from the model's tool registry) is run by the server inside the same stream and reported with `tool_result`. A browser tool never produces `tool_result`; a server tool never ends the stream with `tool_calls`.

Errors before the stream opens are plain JSON `{"error": {"code","message"}}` with HTTP status:

| status | code | UI |
|---|---|---|
| 401 | `token_expired` / `invalid_token` | refresh token via oasis-auth, retry once |
| 402 | `payment_required` | free tier or no card: show "add a card". Body also has `tier` and `billing_state`. No inference was done. |
| 403 | `account_suspended`, `missing_scope` or `cross_origin` | show the message |
| 403 | `class_not_allowed` / `class_unknown` | GEN-016: the model needs a higher retention class (`required_class`, user `class`), or has no class yet. Show the message; no fallback model. Only with `RETENTION_CLASS_ENFORCE` on. |
| 503 | `class_route_unconfigured` | GEN-016: the gateway has no provider route for the model's class. Show the message. |
| 429 | `spend_cap_reached` / `rate_limited` | show cap and reset date from `Retry-After` |
| 409 | `request_in_flight` | the same `client_request_id` is still running; wait or abort the first |
| 413 | `request_too_large` | the request body is larger than the gateway cap (default 1 MiB); shorten the conversation |
| 503 | `metering_unavailable` | the gateway refuses unmetered inference; retry later |

`GET /v1/models` (scope `gen:models`) works on the free tier and returns the public model list.
Each model has `min_class` (top level and in `capabilities`). With `RETENTION_CLASS_ENFORCE` on, the list has only the models that the token's `rc` class may call; `?include_locked=true` adds the others with `locked: true` and `locked_reason` (`class`, `class_unknown`, `route_unconfigured`), for a locked entry in the model picker (CONTRACT.md section 5.1).
Each model has `capabilities.supports_client_tools` (bool). Send a `tools` array only to a model where it is `true`: the flag is set per catalog entry after `scripts/probe_client_tools.py` showed that the model, on its backend, ends a stream with `tool_calls` and answers after a `role:"tool"` result. For any other model, send no `tools`.
Open item (needs one decision with Hello World): the UI proposes the Vercel AI SDK UI message stream. Choose one: (a) this contract, as is; or (b) the AI SDK protocol, with a thin adapter in oasis-ai that maps these events to it. Until chosen, Hello World builds against this file. The choice is made by changing this file by PR.

Mock: serve the table above from a static file; the mock must emit one stream per event type and one pre-stream response per status.

## Model panel: `POST /v1/chat/panel` (O-X AI, added 2026-12-04)

Design: oasis-cloud `.swarm/OX_AI_MODEL_PANEL_DESIGN.md`. Code: `src/oasis_generation/panel.py`.

One prompt goes to 2 or more models in parallel. Paid tiers only. Limit 4 models; 10 on tier `max`.

Order of calls (input count, Mike 2026-12-09):

1. Gateway `POST /v1/chat/panel/count` with the normal capability token. Body `{"models": [..], "messages": [..]}`.
   Answer `{"input_tokens": {"<id>": n}, "method": {"<id>": "<method>"}}` (Cache-Control no-store). Methods:
   - `bedrock_count_tokens`: Claude on Bedrock (provider `anthropic`, backend `bedrock`). bedrock-runtime
     CountTokens with the Converse input of the real call (messages and system blocks), model = the foundation
     model id (the inference profile id without its geography prefix). Exact.
   - `bedrock_mantle_count_tokens`: the same Claude models when bedrock-runtime answers ValidationException
     "not supported" (AWS: some Claude models offered only through cross-Region inference).
     `POST https://bedrock-mantle.<region>.api.aws/anthropic/v1/messages/count_tokens`. Exact. Text blocks only.
   - `<method>_via_<sister>` (for example `bedrock_mantle_count_tokens_via_opus_5_5`): a Claude model that AWS
     cannot count on either route, counted through its catalog `count_with` sister (same order: runtime, then
     mantle). Sonnet 5.5 and Haiku 5.5 -> Opus 5.5: the Opus 5.5 count equals the billed Converse `inputTokens`
     of all three (checked 2026-12-09). Re-check the tokenizer match for each new model with a sister.
   - Models with no server count route (dev probe 2026-12-09: CountTokens "doesn't support counting tokens",
     mantle `/openai/v1/responses/input_tokens` HTTP 405) are counted in the gateway (`local_tokens.py`). The
     count is the text tokens of the messages plus a chat overhead chosen from the billed `inputTokens`:
     - `tiktoken_o200k`: OpenAI gpt-6-*, gpt-6.1-*, gpt-6.2-*, gpt-6.3-*, gpt-5.6-*. o200k_base + 6 per message + 2.
     - `hf_tokenizer`: glm-5 (zai-org/GLM-5), gemma-4-12b-* (google/gemma-4-12b-it).
       Tokens + 4 per message + 4.
     - `tokenizer_approx`: nova-micro, nova-2-lite (no public tokenizer). ceil(o200k x 1.2) + 8 per message + 64.
     A system message counts as a message. The tokenizer files are in the image (pinned revision + SHA-256);
     the gateway never fetches one at request time.
   - `estimate`: the last fall back: a model with no local tokenizer (the open-weight Bedrock models added
     2026-12-18: grok-4.7, kimi-k3.1, deepseek-v3.2, minimax-m2.5, mistral-large-3, devstral-2, qwen3-*,
     nemotron-super-3, gemma-3-27b, gpt-oss-120b), a tokenizer file missing from the image,
     or a message part that is not text. JSON characters of `messages` / 4, rounded up, x 1.25 + 1,000. A
     labeled upper bound in practice, not a count. These models never had a server count, so a local fault
     gives the estimate, not a 503.
   A count that fails (access denied, throttling, network, a block the route cannot take) answers 503
   `token_count_unavailable` with `Retry-After: 5`. There is no silent fall back to the estimate (fail closed).
   Errors also: 400 `bad_request`, 400 `panel_size`, 402 `panel_requires_paid_plan`, 404 `unknown_model`.
2. oasis-auth `POST /capability/panel_token` (Firebase ID token), body
   `{"models": [..], "input_tokens": {"<id>": n}, "max_tokens": {"<id>": n}}`. Auth prices exactly these input
   counts plus exactly `max_tokens` output, checks the spend cap against the whole panel, and signs a 180 s
   capability token with the claim `panel: {"models", "input_tokens", "max_tokens", "estimate_credits"}`.
3. Gateway `POST /v1/chat/panel` (below) with the panel token. Before the first upstream call, the gateway counts
   the prompt again (a count from step 1 is kept 300 s on the gateway task, key = model + SHA-256 of the
   messages) and refuses a model whose count is larger than `input_tokens[<id>]` (403 `panel_grant_mismatch`).
   A failed count answers 503 `token_count_unavailable` and does NOT use the panel token. The gateway uses each
   panel token one time.

IAM for the gateway task role: `bedrock:CountTokens` (foundation-model resources) and
`bedrock-mantle:CountTokens` (`arn:aws:bedrock-mantle:<region>:<account>:project/default`). CountTokens has no
charge.

Output limit (hard stop): for each model the gateway sends exactly `max_tokens[<id>]` upstream as the output limit.
The value must be an integer from 1 to the model's `capabilities.default_max_tokens` (`GET /v1/models`: the default
profile's max_tokens, else the largest profile max_tokens, else 4096). Auth priced exactly this value at the model's
own output rate, so the output cost cannot pass the estimate.

Provider: each catalog entry names the lab that made the model (`provider`, for example `anthropic`, `openai`).
`GET /v1/models` shows it at the top level and in `capabilities`. `served_by` is the host.

Request JSON: `{"models": ["<id>", ..], "messages": [..], "client_request_id": "<uuid>"}`. No `tools`.

Optional field `reasoning_effort` (added 2026-12-10): one string (the same level for every model; every model must accept it) or an object `{"<model id>": "<level>"}` for some of the models (a key that is not a panel model: 400 `bad_request`). A value that a model does not accept: 400 `unsupported_reasoning_effort`, before the panel token is marked used. The count route ignores the field.

Response: one `text/event-stream`. Frames:

| event | data | notes |
|---|---|---|
| `panel_start` | `panel_id`, `responses: [{panel_index, model, provider, served_by, request_id, max_tokens}]` | first frame; no `seq` |
| any event of the table above | the normal data plus `panel_id`, `panel_index` | each model has its own `request_id` and `seq` from 0, and ends with its own `done` or `error` |
| `panel_done` | `panel_id`, `ok`, `failed` | last frame; no `seq` |

A model that fails does not stop the others. Closing the stream stops every model; each is billed for the tokens
used. Usage: one usage event for each upstream call, with `panel_id`, `panel_index`, `panel_size`.

Retry: when a model's call fails before it sends any content and the failed call billed zero tokens, the gateway
calls the model one more time. The frames of the failed call are not sent. The frames of the second call carry
`attempt: 2` and `retried_after: "<error code>"`, a new `request_id`, and `seq` from 0. A second failure is sent as
that model's `error` frame (with `attempt: 2`). A model that already sent content is not called again.

Errors before the stream (besides the `/v1/chat/stream` errors):

| status | code | meaning |
|---|---|---|
| 400 | `panel_size` | fewer than 2, more than the tier limit, or a model two times (`min_models`, `max_models` in the body) |
| 402 | `panel_requires_paid_plan` | not a paid tier |
| 403 | `panel_grant_required` | the token has no `panel` claim |
| 403 | `panel_grant_mismatch` | other models than the claim, no `input_tokens` for each model, a prompt whose input count is larger than `input_tokens[<id>]`, or a missing or out-of-range `max_tokens` for a model |
| 409 | `panel_grant_used` | the panel token was already used |
| 503 | `token_count_unavailable` | the input count failed (fail closed); the panel token is not used, `Retry-After: 5` |
