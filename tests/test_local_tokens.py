"""Local tokenizer counts for the panel models with no server count route
(local_tokens.py; decided 2026-12-09). Needs the tokenizer files:
`python scripts/fetch_tokenizers.py` (pinned revisions + SHA-256)."""

import hashlib

import pytest

from oasis_generation import catalog, local_tokens, token_count

from test_browser_stream import auth, cap, client  # noqa: F401
from test_panel import OPUS, counter  # noqa: F401

TEXT = "Hello there, count these tokens please. The quick brown fox jumps over the lazy dog."
ONE = [{"role": "user", "content": TEXT}]
FILES_PRESENT = local_tokens.tiktoken_dir().is_dir() and all(
    (local_tokens.tokenizer_dir() / f.filename).is_file() for f in local_tokens.HF_FILES.values())
needs_files = pytest.mark.skipif(not FILES_PRESENT, reason="run scripts/fetch_tokenizers.py first")


@pytest.fixture(autouse=True)
def fresh_loaders():
    local_tokens._reset_for_tests()
    yield
    local_tokens._reset_for_tests()


# ---- one test per method, fixed string, numbers from the dev probe (2026-12-09) -------------

@needs_files
def test_tiktoken_o200k_text_is_18_tokens_plus_6_per_message_plus_2():
    assert local_tokens._load("o200k")(TEXT) == 18  # the probe: o200k is exact on text for OpenAI
    assert local_tokens.count("o200k", ONE) == (18 + 6 + 2, "tiktoken_o200k")
    # 3 messages + system: billed overhead +20; the rule gives 4 x 6 + 2 = 26 (not below).
    msgs = [{"role": "system", "content": "Be brief."}, ONE[0],
            {"role": "assistant", "content": "ok"}, {"role": "user", "content": TEXT}]
    n = local_tokens._load("o200k")
    text = sum(n(m["content"]) for m in msgs)
    assert local_tokens.count("o200k", msgs) == (text + 26, "tiktoken_o200k") and 26 >= 20


@needs_files
def test_hf_tokenizer_glm_5_is_18_plus_4_per_message_plus_4():
    assert local_tokens._load("glm-5")(TEXT) == 18  # probe: HF count 18, provider billed 23
    n, method = local_tokens.count("glm-5", ONE)
    assert (n, method) == (26, "hf_tokenizer") and n >= 23


@needs_files
@pytest.mark.parametrize("name", ["gemma-4"])
def test_hf_tokenizer_gemma_4(name):
    assert local_tokens._load(name)(TEXT) == 18
    assert local_tokens.count(name, ONE) == (18 + 4 + 4, "hf_tokenizer")


@needs_files
def test_tokenizer_approx_nova_is_ceil_o200k_x_1_2_plus_8_per_message_plus_64():
    n, method = local_tokens.count("nova", ONE)
    assert (n, method) == (22 + 8 + 64, "tokenizer_approx")  # ceil(18 x 1.2) = 22
    assert n >= 18 + 51  # nova-2-lite: text + its fixed +51


@needs_files
def test_text_parts_count_like_a_string():
    parts = [{"role": "user", "content": [{"type": "text", "text": TEXT}]}]
    assert local_tokens.count("o200k", parts) == local_tokens.count("o200k", ONE)


# ---- catalog wiring -------------------------------------------------------------------

EXPECTED = {
    "gpt-6-astra": "tiktoken_o200k", "gpt-6.1-sol": "tiktoken_o200k", "gpt-5.6-sol": "tiktoken_o200k",
    "gpt-5.6-luna": "tiktoken_o200k", "gpt-5.6-terra": "tiktoken_o200k",
    "glm-5": "hf_tokenizer", "gemma-4-12b-coder": "hf_tokenizer", "gemma-4-12b-agentic": "hf_tokenizer",
    "nova-micro": "tokenizer_approx", "nova-2-lite": "tokenizer_approx",
    "gpt-6.3-astra": "tiktoken_o200k", "gpt-6.2-sol": "tiktoken_o200k", "gpt-6.1-terra": "tiktoken_o200k",
    "gpt-6-luna": "tiktoken_o200k",
}
# Open-weight Bedrock models added 2026-12-18 with no local tokenizer yet: the panel
# count is the labeled estimate (method "estimate") until a tokenizer rule is checked
# against their billed inputTokens.
ESTIMATE_ONLY = {
    "grok-4.7", "kimi-k3.1", "deepseek-v3.2", "minimax-m2.5", "mistral-large-3", "devstral-2",
    "qwen3-next-80b", "qwen3-coder-next", "qwen3-vl-235b", "nemotron-super-3", "gemma-3-27b",
    "gpt-oss-120b",
    "qwen3-32b", "qwen3-coder-30b", "qwen3-235b", "qwen3-coder-480b",   # added 2026-12-28
}


def test_every_enabled_model_without_a_server_count_has_a_local_tokenizer():
    no_server = {e.public_id for e in catalog.enabled_models() if not token_count.has_real_count(e)}
    assert no_server == set(EXPECTED) | ESTIMATE_ONLY
    for pid in ESTIMATE_ONLY:
        assert catalog.resolve(pid).local_tokenizer is None
        assert token_count.count_one(catalog.resolve(pid), ONE, "us-east-1").method == "estimate"
    for e in catalog.CATALOG:
        if e.local_tokenizer:
            assert e.local_tokenizer in local_tokens.RULES and not token_count.has_real_count(e)


@needs_files
def test_count_one_uses_the_local_method_and_no_aws_call(counter):
    for model, method in EXPECTED.items():
        c = token_count.count_one(catalog.resolve(model), ONE, "us-east-1")
        assert c.method == method, model
        assert c.input_tokens < token_count.estimate_tokens(ONE)  # a count, not the 1,000-slack estimate
    assert counter.runtime_calls == [] and counter.mantle_calls == []


@needs_files
def test_count_route_reports_the_local_methods(cap, counter):
    r = client.post("/v1/chat/panel/count", json={"models": ["gpt-6-astra", "glm-5", "nova-micro", OPUS],
                                                   "messages": ONE}, headers=auth())
    assert r.status_code == 200, r.text
    assert r.json()["method"] == {"gpt-6-astra": "tiktoken_o200k", "glm-5": "hf_tokenizer",
                                  "nova-micro": "tokenizer_approx", OPUS: "bedrock_count_tokens"}
    assert r.json()["input_tokens"]["gpt-6-astra"] == 26 and r.json()["input_tokens"]["nova-micro"] == 94


@needs_files
def test_pinned_files_match_their_sha256():
    for f in local_tokens.HF_FILES.values():
        data = (local_tokens.tokenizer_dir() / f.filename).read_bytes()
        assert len(data) == f.size and hashlib.sha256(data).hexdigest() == f.sha256, f.name


# ---- the estimate stays the last fall back (no 503 for these models) ---------------------

def test_missing_tokenizer_files_give_the_labeled_estimate_and_no_download(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENIZER_DIR", str(tmp_path))
    (tmp_path / "tiktoken").mkdir()  # an empty cache folder: o200k_base is not in it
    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path / "tiktoken"))
    from tiktoken import load as tk_load

    fetched = []
    monkeypatch.setattr(tk_load, "read_file", lambda p: fetched.append(p) or b"")
    for model in EXPECTED:
        c = token_count.count_one(catalog.resolve(model), ONE, "us-east-1")
        assert (c.method, c.input_tokens) == ("estimate", token_count.estimate_tokens(ONE)), model
    assert fetched == []  # never a fetch at request time


def test_missing_cache_folder_gives_the_estimate(tmp_path, monkeypatch):
    monkeypatch.setenv("TOKENIZER_DIR", str(tmp_path))
    monkeypatch.delenv("TIKTOKEN_CACHE_DIR", raising=False)
    c = token_count.count_one(catalog.resolve("gpt-6-astra"), ONE, "us-east-1")
    assert c.method == "estimate"


@needs_files
def test_a_non_text_part_gives_the_estimate():
    msgs = [{"role": "user", "content": [{"type": "text", "text": TEXT},
                                         {"type": "image_url", "image_url": {"url": "data:,"}}]}]
    c = token_count.count_one(catalog.resolve("gpt-6-astra"), msgs, "us-east-1")
    assert (c.method, c.input_tokens) == ("estimate", token_count.estimate_tokens(msgs))


def test_an_unknown_rule_gives_the_estimate(monkeypatch):
    monkeypatch.setattr(catalog.resolve("glm-5"), "local_tokenizer", "no-such-rule")
    assert token_count.count_one(catalog.resolve("glm-5"), ONE, "us-east-1").method == "estimate"
