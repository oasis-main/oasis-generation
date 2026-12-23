"""Local tokenizer counts for the panel models that have no server count route
(decided 2026-12-09). token_count.py uses them; the labeled estimate stays only as
the last fall back.

Probe (dev account, 2026-12-09): bedrock-runtime CountTokens answers "doesn't
support counting tokens" for every non-Anthropic model, and the mantle OpenAI
route /openai/v1/responses/input_tokens answers HTTP 405. So the gateway counts
these models itself. Each rule is the text tokens of the messages (string
content, or the text parts of a part list) plus a fixed chat overhead, chosen
from the provider's billed usage.inputTokens so that the count is not below it:

  method            models                         rule
  tiktoken_o200k    OpenAI gpt-6-*, gpt-6.1-*,     o200k_base + 6 per message + 2
                    gpt-5.6-*                      (billed: 1 msg +6, 3 msgs +16,
                                                   3 msgs + system +20; text exact)
  hf_tokenizer      glm-5 (zai-org/GLM-5)          tokens + 4 per message + 4
                                                   (billed: +5, +8, +9)
  hf_tokenizer      gemma-4-12b-* (google/         tokens + 4 per message + 4
                    gemma-4-12b-it)                (chat template overhead)
  hf_tokenizer      gemma-4-26b-vertex (the same   tokens + 5 per message + 8
                    tokenizer file)                (billed on Vertex AI: exact)
  tokenizer_approx  nova-micro, nova-2-lite        ceil(o200k x 1.2) + 8 per message
                                                   + 64 (no public tokenizer; o200k
                                                   = nova-micro on English, x1.13 on
                                                   code; nova-2-lite has +51 fixed)

"A system message counts as a message." Role names are inside the overhead.

No download at request time. The Docker image holds the files: tiktoken's
o200k_base under TIKTOKEN_CACHE_DIR, and the Hugging Face tokenizer.json files
under TOKENIZER_DIR (scripts/fetch_tokenizers.py: pinned revision + SHA-256).
Each file is loaded once, lazily. A missing or bad file, or a message with a
non-text part (an image), raises LocalCountUnavailable; the caller then gives
the labeled estimate (these models never had a server count, so no 503).
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

METHOD_TIKTOKEN = "tiktoken_o200k"
METHOD_HF = "hf_tokenizer"
METHOD_APPROX = "tokenizer_approx"

DEFAULT_TOKENIZER_DIR = Path(__file__).resolve().parent / "tokenizer_data"


@dataclass(frozen=True)
class HfTokenizerFile:
    """One pinned Hugging Face tokenizer.json (fetched at image build)."""

    name: str
    repo: str
    revision: str
    sha256: str
    size: int

    @property
    def url(self) -> str:
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/tokenizer.json"

    @property
    def filename(self) -> str:
        return f"{self.name}.tokenizer.json"


# Revisions and SHA-256 read from huggingface.co on 2026-12-09 (X-Repo-Commit,
# X-Linked-Etag). The fetch script refuses a file with another hash.
HF_FILES: dict[str, HfTokenizerFile] = {f.name: f for f in (
    HfTokenizerFile("glm-5", "zai-org/GLM-5", "c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2",
                    "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d", 20217442),
    HfTokenizerFile("gemma-4", "google/gemma-4-12b-it", "43c9d014b231474fa7212dbb48a762566c2b255d",
                    "9788bdb6a021b3170357cd3587b5d622b1177561ad3c5bf43d73728fd71aeacb", 32157161),
)}


@dataclass(frozen=True)
class Rule:
    method: str
    tokenizer: str          # "o200k" or a key of HF_FILES
    per_message: int
    fixed: int
    scale: float = 1.0      # tokenizer_approx: the text count x scale, rounded up


# catalog CatalogEntry.local_tokenizer -> rule
RULES: dict[str, Rule] = {
    "o200k": Rule(METHOD_TIKTOKEN, "o200k", per_message=6, fixed=2),
    "glm-5": Rule(METHOD_HF, "glm-5", per_message=4, fixed=4),
    "gemma-4": Rule(METHOD_HF, "gemma-4", per_message=4, fixed=4),
    # Gemma 4 26B hosted by Google on Vertex AI (same tokenizer file). Billed
    # promptTokenCount - text tokens = 13, 23, 33 for 1, 3, 5 messages and 18,
    # 28 for a system message + 1, + 3 (probe 2026-12-10, 7 of 7 exact).
    "gemma-4-vertex": Rule(METHOD_HF, "gemma-4", per_message=5, fixed=8),
    "nova": Rule(METHOD_APPROX, "o200k", per_message=8, fixed=64, scale=1.2),
}


class LocalCountUnavailable(Exception):
    """No local count (missing file, non-text content): use the labeled estimate."""


def tokenizer_dir() -> Path:
    return Path(os.environ.get("TOKENIZER_DIR") or DEFAULT_TOKENIZER_DIR)


def tiktoken_dir() -> Path:
    """TIKTOKEN_CACHE_DIR, else <tokenizer_dir>/tiktoken."""
    return Path(os.environ.get("TIKTOKEN_CACHE_DIR") or tokenizer_dir() / "tiktoken")


_lock = threading.Lock()
_loaded: dict[str, Callable[[str], int]] = {}


def _load(name: str) -> Callable[[str], int]:
    """Text -> token count, loaded once per process. Never downloads."""
    with _lock:
        fn = _loaded.get(name)
        if fn is not None:
            return fn
        try:
            if name == "o200k":
                fn = _load_o200k()
            elif name in HF_FILES:
                fn = _load_hf(HF_FILES[name])
            else:
                raise LocalCountUnavailable(f"no tokenizer {name!r}")
        except LocalCountUnavailable:
            raise
        except Exception as exc:  # noqa: BLE001 - any load fault = no local count
            raise LocalCountUnavailable(f"tokenizer {name}: {type(exc).__name__}: {exc}") from exc
        _loaded[name] = fn
        return fn


def _load_o200k() -> Callable[[str], int]:
    import tiktoken
    from tiktoken import load as tk_load

    cache = tiktoken_dir()
    if not cache.is_dir():
        raise LocalCountUnavailable(f"no o200k_base cache folder: {cache}")
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)  # tiktoken reads the variable on each load
    # tiktoken downloads on a cache miss; refuse instead (no fetch at request time).
    real_read = tk_load.read_file

    def no_fetch(blobpath: str) -> bytes:
        raise LocalCountUnavailable(f"o200k_base is not in TIKTOKEN_CACHE_DIR ({blobpath})")

    tk_load.read_file = no_fetch
    try:
        enc = tiktoken.get_encoding("o200k_base")
    finally:
        tk_load.read_file = real_read
    return lambda text: len(enc.encode(text, disallowed_special=()))


def _load_hf(f: HfTokenizerFile) -> Callable[[str], int]:
    from tokenizers import Tokenizer

    path = tokenizer_dir() / f.filename
    if not path.is_file():
        raise LocalCountUnavailable(f"tokenizer file missing: {path}")
    tok = Tokenizer.from_file(str(path))
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids)


def message_texts(messages: list) -> list[str]:
    """The text of each message. A part that is not text -> LocalCountUnavailable."""
    out = []
    for m in messages:
        c: Any = m.get("content")
        if c is None:
            out.append("")
        elif isinstance(c, str):
            out.append(c)
        elif isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and p.get("type") == "text" and isinstance(p.get("text"), str):
                    parts.append(p["text"])
                else:
                    raise LocalCountUnavailable("a message part that is not text")
            out.append("\n".join(parts))
        else:
            raise LocalCountUnavailable("message content is not text")
    return out


def count(rule_name: str, messages: list) -> tuple[int, str]:
    """(input tokens, method) by the local rule. Raises LocalCountUnavailable."""
    rule = RULES.get(rule_name)
    if rule is None:
        raise LocalCountUnavailable(f"no local tokenizer rule {rule_name!r}")
    texts = message_texts(messages)
    n = _load(rule.tokenizer)
    text_tokens = sum(n(t) for t in texts)
    if rule.scale != 1.0:
        text_tokens = math.ceil(text_tokens * rule.scale)
    return text_tokens + rule.per_message * len(texts) + rule.fixed, rule.method


def _reset_for_tests() -> None:
    with _lock:
        _loaded.clear()
    try:  # tiktoken keeps its own cache of loaded encodings
        from tiktoken import registry

        registry.ENCODINGS.pop("o200k_base", None)
    except Exception:  # noqa: BLE001
        pass
