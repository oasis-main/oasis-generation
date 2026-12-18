# Gemini on Vertex AI: models, prices and the Gemini 4 recommendation

Date of all reads and probes: 2026-12-10. Related design: GEN-014 sections 7.2 and 7.3.

A value that has no source is marked CHECK.

## 1. Sources

| Topic | Source | Date read |
|---|---|---|
| Prices | `https://cloud.google.com/vertex-ai/generative-ai/pricing`. Google redirects this address to `https://cloud.google.com/model-garden/pricing`, page title "Gemini platform pricing". | 2026-12-10 |
| Frontier Models | `https://docs.cloud.google.com/gemini/platform/models/safety/abuse-monitoring` (page footer: "Last updated 2026-12-10 UTC") | 2026-12-10 |
| Limits, Gemini 4 Hydrogen | `https://docs.cloud.google.com/gemini/platform/models/gemini/4-hydrogen` | 2026-12-10 |
| Limits, Gemini 4 Neon | `https://docs.cloud.google.com/gemini/platform/models/gemini/4-neon` | 2026-12-10 |
| Limits, Gemini 3.8 Flash | `https://docs.cloud.google.com/gemini/platform/models/gemini/3-8-flash` | 2026-12-10 |
| Limits, Gemini 3.5 Flash-Lite | `https://docs.cloud.google.com/gemini/platform/models/gemini/3-5-flash-lite` | 2026-12-10 |
| Argon deprecation, Carbon and Argon limits | `https://ai.google.dev/gemini-api/docs/models/gemini-4-argon` and `https://ai.google.dev/gemini-api/docs/models` (Gemini API pages, not Vertex pages) | 2026-12-10 |
| Callable models | Calls with the `google-genai` SDK 3.9.0, `vertexai=True`, location `global`, project `oasis-x-gateway-billing-496315`, credentials of hello@oasis-x.io | 2026-12-10 |
| Prices of the current catalog | `src/oasis_generation/org_spend.py` `PROVIDER_COST_PER_1M` (a copy of oasis-cloud `price_table.py`, version `2026-12-04.1`) | 2026-12-10 |

## 2. Models that the project can call now

The SDK model list of the project shows 37 Gemini names. Most are image, audio, live or embedding models. The text models that are relevant for chat:

| Vertex model ID | Call result (location `global`) |
|---|---|
| `gemini-3.8-flash` | HTTP 200 on the cache-on project and on the cache-off project |
| `gemini-3.5-flash-lite` | HTTP 200 on the cache-on project and on the cache-off project |
| `gemini-4-hydrogen` | HTTP 200 on the cache-on project and on the cache-off project |
| `gemini-4-neon` | HTTP 200 on the cache-on project. Not called on the cache-off project. |
| `gemini-4-carbon` | HTTP 200 on the cache-on project |
| `gemini-4-argon` | HTTP 200 on the cache-on project. One of 4 calls returned 504 DEADLINE_EXCEEDED after 60 seconds. |
| `gemini-3.7-flash` | HTTP 200 |
| `gemini-3.5-flash` | HTTP 200 |
| `gemini-3.1-flash-lite` | HTTP 200 |
| `gemini-3.6-flash` | HTTP 404, although the list shows the model (same result as on 2026-12-09) |
| `gemma-4-26b-a4b-it-maas` | HTTP 200 at location `global`. Location `us-central1` answers "only available via global endpoint". |
| `gemma-4-12b-it`, `gemma-4-31b-it`, `gemma-4-26b-it` | HTTP 404. These are not publisher models. The names `gemma4`, `gemma3` in the list are Model Garden entries for a self-deployed endpoint. |

## 3. Prices and limits

Prices are USD for 1 million tokens, standard pay-as-you-go, **global endpoint**. The non-global price is 10% higher. The output price includes thinking tokens ("response and reasoning").

| Model | Input | Output | Cached input (cache read) | Cache write | Context window | Maximum output | Google Frontier Model |
|---|---|---|---|---|---|---|---|
| `gemini-3.5-flash-lite` (decided) | 0.30 | 2.50 | 0.03 | none | 1,048,576 | 65,536 | No |
| `gemini-3.8-flash` (decided), list price from 2027-01-01 | 1.50 | 7.50 | 0.15 | none | 1,048,576 | 65,536 | No |
| `gemini-3.8-flash`, through 2026-12-31 (Google gives 50% back as a credit) | 0.75 | 3.75 | 0.075 | none | 1,048,576 | 65,536 | No |
| `gemini-4-hydrogen` | 1.50 | 7.50 | 0.075 | 1.875 from 2027-01-12 | 1,048,576 (input and output together) | 65,536 for one segment | No |
| `gemini-4-neon` | 3.00 | 15.00 | 0.15 | 3.75 from 2027-01-12 | 1,048,576 (input and output together) | 65,536 for one segment | **Yes** |
| `gemini-4-carbon` | 4.00 | 20.00 | 0.20 | N/A on the page | 1,048,576 (Gemini API page) | 65,536 streaming, 32,768 non-streaming (search summary of the Google guide; CHECK on the Vertex page) | **Yes** |
| `gemini-4-argon` | 4.00 | 20.00 | 0.20 | N/A on the page | 1,048,576 (Gemini API page) | 65,536 (Gemini API page) | No (only "Argon Cyber Permissive" is on the list). But see section 5. |
| `gemini-3.7-flash`, list price from 2027-01-01 | 1.50 | 7.50 | 0.15 | none | CHECK | CHECK | No |
| `gemini-3.5-flash` | 1.50 | 9.00 | 0.15 | none | CHECK | CHECK | No |
| `gemini-3.1-flash-lite` | 0.25 | 1.50 | 0.025 | none | CHECK | CHECK | No |
| Gemma 4 26B (`gemma-4-26b-a4b-it-maas`) | 0.15 | 0.60 | 0.015 ("Cache Hit") | none | CHECK | CHECK | Not on the list. CHECK which abuse-monitoring rule applies to a Gemma model as a service. |

Notes from the price page:

- Gemini 3.x has two price columns (input up to 200K tokens, input above 200K tokens). For every Flash and Flash-Lite model in the table, the two columns have the same value.
- Gemini 4 has no long-context price column.
- Gemini 4, footnote: when a completion is longer than 32K tokens, Google bills the tokens that it generated, also when the request then fails on a timeout (from 2026-11-13).
- The Carbon and Argon promotion (2.00 / 10.00) ended on 2026-11-30.
- Grounding with Google Search and with Google Maps: USD 14 for 1,000 queries after 5,000 free queries each month. The gateway never sends these tools.
- Explicit context cache storage (USD for each token-hour): 0.000001 for the Flash and Flash-Lite models. The gateway uses implicit caching only, which has no storage price.

## 4. Comparison with the current catalog

Provider cost in USD for 1 million tokens (`org_spend.PROVIDER_COST_PER_1M`; Bedrock `us.` profiles = Anthropic list price + 10%).

| Model | Input | Output | Cache read | Host |
|---|---|---|---|---|
| `claude-haiku-5-5` (prompt up to 100,000 tokens) | 0.11 | 0.55 | 0.0055 | Bedrock |
| Gemma 4 26B | 0.15 | 0.60 | 0.015 | Vertex |
| **`gemini-3.5-flash-lite`** | 0.30 | 2.50 | 0.03 | Vertex |
| `claude-haiku-5-5` (prompt above 100,000 tokens) | 0.55 | 2.75 | 0.0275 | Bedrock |
| `claude-haiku-4-5` | 1.10 | 5.50 | 0.11 | Bedrock |
| **`gemini-3.8-flash`** (list price) | 1.50 | 7.50 | 0.15 | Vertex |
| **`gemini-4-hydrogen`** | 1.50 | 7.50 | 0.075 | Vertex |
| `claude-sonnet-5-5` | 2.20 | 11.00 | 0.11 | Bedrock |
| `claude-sonnet-5` | 2.20 | 11.00 | 0.22 | Bedrock |
| `gemini-4-neon` | 3.00 | 15.00 | 0.15 | Vertex |
| `claude-sonnet-4-6` | 3.30 | 16.50 | 0.33 | Bedrock |
| `gemini-4-carbon`, `gemini-4-argon` | 4.00 | 20.00 | 0.20 | Vertex |
| `claude-opus-5-5` | 4.40 | 22.00 | 0.22 | Bedrock |
| `claude-opus-5`, `claude-opus-4-8`, `claude-opus-4-7` | 5.50 | 27.50 | 0.55 | Bedrock |
| `gpt-6-astra`, `gpt-6.1-sol`, `gpt-5.6-sol`, `gpt-5.6-luna`, `gpt-5.6-terra`, `nova-2-lite`, `nova-micro`, `glm-5` | CHECK | CHECK | CHECK | Bedrock. No price for these models is in `org_spend.py` or in the oasis-cloud price table. |
| `gemma-4-12b-coder`, `gemma-4-12b-agentic` | no token price | no token price | none | Own runner (compute cost) |

Results:

- `gemini-3.5-flash-lite` is between Haiku 5.5 and Haiku 4.5. It has a context window of 1,048,576 tokens with one price for all prompt sizes.
- `gemini-3.8-flash` and `gemini-4-hydrogen` have the same list price. That price is 32% below Sonnet 5.5.
- A Gemini thinking model bills its thinking tokens as output. In the probes, `gemini-3.8-flash` used 46 to 151 thinking tokens for an answer of 1 to 16 tokens, and `gemini-4-hydrogen` used 22 to 216. The real cost of a short answer is thus much higher than the output of the answer alone. `gemini-3.5-flash-lite` used no thinking tokens.
- `gemini-4-neon` is 32% below Opus 5.5.

## 5. Google Frontier Models and the retention class

The abuse-monitoring page gives this list, word for word: "Models in scope: Gemini 4 Neon (Google Frontier Model), Gemini 4 Neon for cyber (Google Frontier Cyber Model), Gemini 4 Carbon (Google Frontier Model), Gemini 4 Carbon for cyber (Google Frontier Cyber Model), Gemini 4 Argon Cyber Permissive (Google Frontier Cyber Model)."

| Model | Rule without a Google Cloud Master Agreement |
|---|---|
| `gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-4-hydrogen`, standard `gemini-4-argon`, the other Gemini 3.x models | Standard rule. Google logs a prompt only when a classifier flags the prompt. Retention is up to 90 days. Google staff can review a flagged prompt. This agrees with RC Delinked. |
| `gemini-4-neon`, `gemini-4-carbon` | Frontier rule. Google can log **every prompt and every response**, for up to 30 days. Google staff can review a flagged prompt, because Oasis-X is on the online terms. This is more than RC Delinked permits ("provider keeps content for abuse checks" means flagged content). It is near the Bedrock `aws_review` mode, which GEN-014 puts in RC Contribute. |

Argon: the Gemini API pages say that `gemini-4-argon` is deprecated. From 2026-12-15, Google routes an API request for `gemini-4-argon` to `gemini-4-carbon`, at the Carbon price. Carbon is a Frontier Model. CHECK: the Vertex pages were not checked for the same redirect. The risk is sufficient to leave Argon out.

The Neon page also says: "Gemini 4 Neon is available to verified enterprise customers in select regions." The project can call Neon today.

## 6. Recommendation for the Gemini 4 roster

1. **Add `gemini-4-hydrogen`.** It is the only Gemini 4 model that is not a Frontier Model and is not deprecated. It has the same price as `gemini-3.8-flash`. It fits RC Delinked as decided.
2. **Do not add `gemini-4-neon` or `gemini-4-carbon` as RC Delinked.** Decide first which class a Frontier Model gets. Options: (a) RC Contribute only, (b) wait for a Google Cloud Master Agreement (then no human review; the 30-day logs stay "inside the customer's environment"), (c) do not add them. If Mike selects (a) or (b), Neon is the better value: 3.00 / 15.00 against 4.00 / 20.00 for Carbon.
3. **Do not add `gemini-4-argon`.** It is deprecated, and its requests go to a Frontier Model from 2026-12-15.
4. **Gemma 4 26B on Vertex (`gemma-4-26b-a4b-it-maas`): possible, not in this change.** It is the lowest-price model in the table. Its terms and its abuse-monitoring rule are not checked (CHECK), and the catalog already has Gemma 4 on the own runner (RC Zero). Decide if a Google-hosted Gemma is wanted.

In the catalog of this change:

| Model | `enabled` | `min_class` |
|---|---|---|
| `gemini-3.8-flash` | true | delinked |
| `gemini-3.5-flash-lite` | true | delinked |
| `gemini-4-hydrogen` | false, until Mike chooses | delinked |
| `gemini-4-neon` | false, until Mike chooses the roster and the class | contribute |

## 7. Token count: countTokens against the billed prompt count

Vertex `countTokens` has no charge. Billed = `usageMetadata.promptTokenCount` of a real call with the same input.

| Model group | Result | Samples |
|---|---|---|
| Gemini 3.x (`gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-3.7-flash`, `gemini-3.5-flash`, `gemini-3.1-flash-lite`) | countTokens = billed | 3/3, 9/9, 28/28, 34/34, 15/15, 8/8, 19/19 |
| `gemini-4-hydrogen`, `gemini-4-neon` | billed = countTokens + 29 + 5 for each content (a system instruction counts as one content) | 3/37, 9/48, 28/72, 34/83, 15/69 (5 turns), 8/42 (2 parts in 1 turn), 19/68 |
| `gemini-4-argon`, `gemini-4-carbon` | billed = countTokens + 26 + 5 for each content | 3/34, 9/45, 28/69, 34/80, 15/66, 8/39 |

The gateway uses `count_fixed=29` and `count_per_message=5` for Hydrogen and Neon (method `vertex_count_tokens_calibrated`). Through the new code path, the count was equal to the billed count in 7 of 7 live calls.

Limit of this calibration: text messages only, no tools. With a function declaration, countTokens gave 21 where Google billed 35 (`gemini-3.8-flash`) and 98 (`gemini-4-hydrogen`). The model panel sends no tools, so the panel count stays exact.

## 8. Decisions and measurements of 2026-12-10 (second change)

Mike decided (2026-12-10): enable `gemini-4-hydrogen` (RC Delinked) and `gemini-4-neon` (RC Contribute, a Google Frontier Model). Do not add `gemini-4-argon` or `gemini-4-carbon`. Send `safety_identifier`. Add Gemma 4 26B on Vertex. Set the thinking level by profile.

### 8.1 Thinking level

Source: `https://docs.cloud.google.com/gemini/platform/models/capabilities/thinking` (read 2026-12-10). Gemini 3 and Gemini 4 use `thinking_level`. `thinking_budget` is for Gemini 2.5 only; Gemini 4 answers HTTP 400 for it.

| Model | Accepted levels (documentation + live probe) | Google default | fast / balanced / deep |
|---|---|---|---|
| `gemini-3.8-flash` | LOW, MEDIUM, HIGH | MEDIUM | LOW / MEDIUM / HIGH |
| `gemini-3.5-flash-lite` | MINIMAL, LOW, MEDIUM, HIGH | MINIMAL | MINIMAL / MINIMAL / HIGH |
| `gemini-4-hydrogen` | LOW, MEDIUM, HIGH, XHIGH | HIGH | LOW / MEDIUM / HIGH |
| `gemini-4-neon` | LOW, MEDIUM, HIGH, XHIGH | HIGH | LOW / MEDIUM / HIGH |

Output tokens (answer + thinking) for the prompt "Reply with exactly these two words and nothing else: vertex ok", 3 calls for each profile, through the gateway code:

| Model | fast | balanced | deep |
|---|---|---|---|
| `gemini-3.8-flash` | 2, 2, 2 | 100, 115, 95 | 139, 127, 96 |
| `gemini-3.5-flash-lite` | 2, 2, 2 | 2, 2, 2 | 125, 133, 136 |
| `gemini-4-hydrogen` | 24, 69, 33 | 46, 84, 39 | 29, 35, 37 |
| `gemini-4-neon` | 45, 32, 40 | 97, 39, 52 | 98, 85, 100 |
| `gemma-4-26b-vertex` | 3, 3, 3 | 3, 3, 3 | 3, 3, 3 |

On this short prompt the Gemini 4 thinking amount changes more from call to call than from level to level.

### 8.2 Count against billed input tokens (same text for each model)

| Model | Method | 1 message | system + 3 messages | 5 messages, long text with "café" |
|---|---|---|---|---|
| `gemini-3.8-flash` | `vertex_count_tokens` | 12 = 12 | 14 = 14 | 385 = 385 |
| `gemini-3.5-flash-lite` | `vertex_count_tokens` | 12 = 12 | 14 = 14 | 385 = 385 |
| `gemini-4-hydrogen` | `vertex_count_tokens_calibrated` | 46 = 46 | 63 = 63 | count 439, billed 427 |
| `gemini-4-neon` | `vertex_count_tokens_calibrated` | 46 = 46 | 63 = 63 | count 439, billed 427 |
| `gemma-4-26b-vertex` | `hf_tokenizer` | 25 = 25 | 42 = 42 | 418 = 418 |

Gemini 4, 9 text types in 1 message (count minus billed): prose 0, code 0, JSON 0, numbers 0, whitespace 0, 1 sentence with "café" +1, the same sentence 12 times +12, Japanese +6 (4.8%), accents and emoji +4 (2.1%). The count was never below the billed count. `gemini-3.8-flash` was exact on all 9.

### 8.3 Gemma 4 26B on Vertex (`gemma-4-26b-a4b-it-maas`)

Pages read 2026-12-10:

- `https://docs.cloud.google.com/gemini/platform/models/maas/google` (model, location `global` only).
- `https://docs.cloud.google.com/gemini/platform/models/maas/use-open-models` (data statement, implicit caching in Preview).
- `https://docs.cloud.google.com/gemini/platform/resources/locations` (launch stage: "Gemma 4 26B A4B IT experimental").
- `https://gemma.ai/resources/terms/` and `https://gemma.ai/resources/apache-2/` (Gemma 4 licence = Apache License 2.0; the Gemma Terms of Use are for older Gemma models).
- `https://cloud.google.com/terms/service-terms` (last modified 2026-12-07), General Service Terms section 5 "Pre-GA Offerings Terms".
- `https://docs.cloud.google.com/gemini/platform/models/safety/abuse-monitoring`.

Findings:

- Licence of the weights: Apache 2.0. It does not block resale or API use.
- The endpoint is experimental. Pre-GA terms: "as is", no SLA, Google can change or stop it with no notice, no data processing terms, and "Customer should not use Pre-GA Offerings to process personal data".
- The open-models page says that Google does not share prompts and responses with third parties and processes customer data only as instructed. It does not say that the Pre-GA rule is lifted for this model.
- Abuse monitoring: Gemma is a Google model that is not a Frontier Model, so the standard rule applies (a flagged prompt can be logged for up to 90 days) -> RC Delinked.
- Vertex `countTokens` answers 404. Billed input = Gemma 4 tokenizer tokens + 5 for each message + 8 (10 of 10 shapes exact).
- The model call works on the cache-on project and on the cache-off project. Implicit caching for open models is a Preview feature that is on by default; its state on the cache-off project is not checked (CHECK).

Result: the catalog entry `gemma-4-26b-vertex` exists and is DISABLED because of the Pre-GA personal-data rule. Mike decides.

### 8.4 Safety identifier

Source: the abuse-monitoring page, section "Pass an end-user safety identifier in API calls". The value goes in `labels.safety_identifier`: 1 to 63 characters of `[a-z0-9_-]`, no personal data. The gateway sends the first 32 hex characters of HMAC-SHA256(`VERTEX_SAFETY_ID_KEY`, user id). Google notes that a label key with more than 1,000 different values can be left out of cost reports; abuse attribution is not affected.

## 9. Corrections of 2026-12-10 (third change)

Mike corrected three decisions of section 8. This section replaces the matching text of sections 5 and 8.

### 9.1 Roster

Enabled: `gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon`. Not added: `gemini-4-argon`. Disabled: `gemma-4-26b-vertex` (section 8.3).

`gemini-4-carbon`, live probe 2026-12-10:

- Google accepts LOW, MEDIUM and HIGH. Google answers HTTP 400 for MINIMAL and for XHIGH ("Thinking level is unsupported").
- Output tokens (answer + thinking), 3 calls: fast (LOW) 6, 6, 6; balanced (MEDIUM) 93, 97, 91; deep (HIGH) 175, 161, 165.
- Count: billed = countTokens + 26 + 5 for each content. 1 message 43 = 43; system + 3 messages 60 = 60; 5 messages with "café": count 436, billed 427. Code, JSON, text with accents: equal. ASCII prose (8 sentences) and Japanese: count 5 above billed. The count was never below the billed count.
- The model answers on the cache-on project and on the cache-off project.
- Cost row: 4.00 input / 20.00 output / 0.20 cache read (USD for 1M tokens). The Google page gives no cache write price; the row uses 5.00 (1.25 x input, as the other Gemini 4 rows). Implicit caching has no write charge.

### 9.2 Retention class: one rule for all Google models

Mike (2026-12-10): a Frontier Model goes in the lowest class that the terms permit. Contract: online terms, no Cloud Master Agreement.

Terms read on 2026-12-10:

| Source | What the term says (paraphrase) |
|---|---|
| `https://docs.cloud.google.com/gemini/platform/models/safety/abuse-monitoring`, standard models | Automated classifiers check prompts. Google logs a flagged prompt for up to 90 days. Authorized Google employees can assess a flagged prompt. A customer with a Cloud Master Agreement (or the approved exception) has no prompt logging. |
| The same page, Google Frontier Models (Service Specific Terms section 34) | Google logs every prompt and response for up to 30 days, inside the customer's environment, for automated abuse checks. Section 34 gives Google no right to human review. Human review of a flagged prompt applies only to a customer on the online terms, under the Google Cloud Terms of Service section 4.3 (the clause of the standard models). No training use. |
| `https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html` | Mode `default`: AWS can keep content for safety and abuse prevention; the provider does not get it. Mode `aws_review`: content is kept for automated or human review by AWS; necessary for the Fable 5 family (kept up to 30 days, AWS can review any request). |

Finding: the GEN-014 definitions do not decide the Google case. Section 3 of GEN-014 writes the classes in Bedrock words. On Bedrock, the line between `default` (RC Delinked) and `aws_review` (RC Contribute) is human review by the host. Google staff review of a flagged prompt applies to the standard models and to the Frontier Models in the same way. The only difference of a Frontier Model is the size of the automated log (all content for 30 days, not only flagged prompts for 90 days).

Two readings give a consistent result:

- Reading A (GEN-014 section 7.3 as written): the standard Gemini models are in RC Delinked with staff review of flagged prompts. The same rule puts the Frontier Models in RC Delinked.
- Reading B (the Bedrock line, strict): staff review by the host = RC Contribute, as for Fable. Then all five Gemini models are RC Contribute, not only the Frontier Models.

**Decision (Mike, 2026-12-10): reading A. All Gemini models are RC Delinked.** Follow-up outside this repository: add one sentence to GEN-014 section 3 that RC Delinked permits host staff review of flagged content. The catalog used reading A before the decision, because GEN-014 section 7.3 is a decision that Mike made and reading A gives the lowest class. Reading "standard = Delinked, Frontier = Contribute" has no support in the terms: the human review term is the same clause for the two groups.

| Model | Class now (online terms) | Class with a Cloud Master Agreement |
|---|---|---|
| `gemini-3.8-flash`, `gemini-3.5-flash-lite`, `gemini-4-hydrogen` | RC Delinked | RC Zero (no prompt logging) |
| `gemini-4-neon`, `gemini-4-carbon` | RC Delinked | RC Delinked (the 30-day log stays; no human review) |
| `gemma-4-26b-vertex` (disabled) | RC Delinked | RC Zero by the standard rule; the Pre-GA terms must be checked again |

Difference to tell users of RC Delinked: for Neon and Carbon, Google keeps every prompt and response for up to 30 days. For the other models, Google keeps only flagged prompts.

Not read: the text of Service Specific Terms section 34 itself. The page `https://cloud.google.com/terms/service-terms` did not give that part to the reader tool. The abuse-monitoring page is the source of the section 34 statements.

### 9.3 Thinking level that the user sets

Field: `reasoning_effort` (the field that `/v1/chat/completions` already reads; not specific to Gemini).

- `POST /v1/chat/stream`: a string. `POST /v1/chat/panel`: a string for all models, or an object model id -> level.
- With no field: the profile default of the model (section 8.1).
- Check: the value must be in `capabilities.effort_levels` of the model on `GET /v1/models`. If not: HTTP 400 `unsupported_reasoning_effort`, before the upstream call and before the panel token is used.
- `/v1/chat/completions` (bots, OpenAI clients) keeps the old behaviour: the nearest accepted level, no error.

State of the other backends:

| Backend | Mapping of `reasoning_effort` | Missing |
|---|---|---|
| `bedrock` (Claude) | Present: `output_config.effort` (adaptive thinking). The browser routes now send the field. | The catalog has no list of the levels each Claude model accepts. `effort_levels` shows only the 3 profile values (for example low, high, xhigh), so `medium` and `max` are refused on the browser routes. |
| `bedrock_mantle` (GPT) | Present: Responses `reasoning.effort`. The browser routes now send the field. | The same: only low, medium, high are listed; `none` and `xhigh` are not. |
| runner, `openai_compat` | None. The field is refused (HTTP 400) on the browser routes because `supports_effort` is false. | A mapping for each engine. |

## 10. Carbon count correction (2026-12-13)

Dev probe of 2026-12-11 (`dev-gateway:8`): `gemini-4-carbon` count 37, billed 40, 4 of 4 calls. The count was below the billed value, which is the unsafe direction for the panel cap.

New calibration, 2026-12-13, hello@ user credentials, through the gateway code. Count before the correction minus billed input:

| Prompt shape | Hydrogen | Neon | Carbon (overhead 26) |
|---|---|---|---|
| "Reply with exactly: vertex ok" (the dev prompt), billed 40 | 0 | 0 | -3 |
| short ("Say ok"), billed 36 | 0 | 0 | -3 |
| medium (3 sentences), billed 122 | 0 | 0 | -3 |
| long (60 sentences), billed 1,181 | 0 | 0 | -3 |
| code, billed 620 | 0 | 0 | -3 |
| system + 1 message, billed 50 | 0 | 0 | -3 |
| long system + 1 message, billed 123 | 0 | 0 | -3 |
| 3 turns, billed 49 | 0 | 0 | -3 |
| system + 5 turns, billed 153 | 0 | 0 | -3 |
| 7 turns, billed 75 | 0 | 0 | -3 |
| cache-off project: dev prompt, long, system + 5 turns | 0 | 0 | -3 |

Result: the Carbon overhead is a constant 29 + 5 for each content, the same as Hydrogen and Neon. `count_fixed` for `gemini-4-carbon` is now 29. The value 26 of section 9.1 was correct on 2026-12-10 (43 = 43, 60 = 60) and wrong from 2026-12-11: Google changed the billed overhead of the model in that time. The billed input of the 3 Gemini 4 models is now the same for the same text.

Limit: text messages only, ASCII text. Sections 8.2 and 9.1 show that countTokens can be above the billed value on some text (never below, before this change of Google). No tools.
