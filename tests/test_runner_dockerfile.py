"""Guards for docker/Dockerfile.runner (GEN-008 pin + prompt-cache options).

The runner image cannot be built in CI (GPU base image, many GB), so these
tests read the Dockerfile text. They catch the two regressions that matter:
an unpinned base image, and a start command that drops the cache options.
"""

import re
from pathlib import Path

DOCKERFILE = Path(__file__).resolve().parent.parent / "docker" / "Dockerfile.runner"


def _text() -> str:
    return DOCKERFILE.read_text()


def test_base_image_pinned_by_tag_and_digest():
    froms = re.findall(r"^FROM\s+(\S+)", _text(), flags=re.MULTILINE)
    assert len(froms) == 1
    image = froms[0]
    assert re.fullmatch(
        r"vllm/vllm-openai:v\d+\.\d+\.\d+@sha256:[0-9a-f]{64}", image
    ), image


def test_start_command_uses_vllm_serve():
    entry = _text().split("ENTRYPOINT", 1)[1]
    assert "exec vllm serve ${MODEL_PATH}" in entry
    # Deprecated in vLLM v0.35, removed in v0.37.
    assert "vllm.entrypoints.openai.api_server" not in entry


def test_prompt_cache_options_always_set():
    entry = _text().split("ENTRYPOINT", 1)[1]
    assert "--enable-prefix-caching" in entry
    assert "--enable-prompt-tokens-details" in entry
    # Fixed options come before the operator's extra args, so the extra args
    # can still override them (argparse: last value wins).
    assert entry.index("--enable-prompt-tokens-details") < entry.index("VLLM_EXTRA_ARGS")
