"""Fetch the panel's local tokenizers (oasis_generation.local_tokens) for the
Docker image or a local test run. The gateway never downloads them at request
time.

  python scripts/fetch_tokenizers.py
  (TOKENIZER_DIR default src/oasis_generation/tokenizer_data, gitignored;
   TIKTOKEN_CACHE_DIR default <TOKENIZER_DIR>/tiktoken)

- Each Hugging Face tokenizer.json comes from a pinned revision and must match
  its SHA-256 (local_tokens.HF_FILES); a file with another hash is refused.
- o200k_base goes into TIKTOKEN_CACHE_DIR through tiktoken itself, which checks
  its own pinned SHA-256.
A file already present with the right hash is not fetched again.
"""

from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from oasis_generation.local_tokens import HF_FILES, tiktoken_dir, tokenizer_dir  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_hf(dest: Path) -> None:
    import httpx

    dest.mkdir(parents=True, exist_ok=True)
    for f in HF_FILES.values():
        out = dest / f.filename
        if out.is_file() and sha256(out) == f.sha256:
            print(f"ok      {out.name} (already present)")
            continue
        tmp = out.with_suffix(".part")
        with httpx.stream("GET", f.url, follow_redirects=True, timeout=120.0) as r:
            r.raise_for_status()
            with tmp.open("wb") as w:
                for chunk in r.iter_bytes():
                    w.write(chunk)
        got = sha256(tmp)
        if got != f.sha256:
            tmp.unlink()
            raise SystemExit(f"SHA-256 mismatch for {f.repo}@{f.revision}: {got} != {f.sha256}")
        tmp.replace(out)
        print(f"fetched {out.name} ({f.repo}@{f.revision[:12]}, {out.stat().st_size} bytes)")


def fetch_o200k() -> None:
    cache = tiktoken_dir()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ["TIKTOKEN_CACHE_DIR"] = str(cache)
    import tiktoken

    tiktoken.get_encoding("o200k_base")  # downloads once and checks tiktoken's pinned hash
    print(f"ok      o200k_base in {cache}")


if __name__ == "__main__":
    fetch_hf(tokenizer_dir())
    fetch_o200k()
