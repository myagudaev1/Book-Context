"""Loads config.yaml and prompt files. Kept free of heavy imports."""

import hashlib
import re
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
USER_MARKER = "---USER---"
BLOCK_RE = re.compile(r"^---BLOCK ([\w-]+)---$", re.M)


class Models(BaseModel):
    cheap: str
    strong: str


class Config(BaseModel):
    models: Models
    temperature: dict[str, float]
    concurrency: int = 6
    chunk_tokens: int = 8000
    prompt_versions: dict[str, str]  # prompt name -> version, e.g. {"extract": "v1"}


@lru_cache
def load_config() -> Config:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return Config.model_validate(yaml.safe_load(f))


def prompts_hash(versions: dict[str, str] | None = None) -> str:
    """Short stable hash of all prompt versions, for cache keys."""
    versions = load_config().prompt_versions if versions is None else versions
    joined = ";".join(f"{name}={version}" for name, version in sorted(versions.items()))
    return hashlib.sha256(joined.encode()).hexdigest()[:8]


def render_prompt(name: str, **values: str) -> list[dict[str, str]]:
    """Build chat messages from backend/prompts/{name}_{version}.md.

    Each prompt has its own version in config.yaml (`prompt_versions`). The file
    holds the system prompt, optional named blocks (`---BLOCK key---`, read with
    `prompt_blocks` and inserted via placeholders), a line `---USER---`, then
    the user template. Placeholders look like {{key}}. Plain replacement is
    used (not str.format) because book text can contain braces.
    """
    system, _, user = _load_prompt(name)
    for key, value in values.items():
        user = user.replace("{{" + key + "}}", value)
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def prompt_blocks(name: str) -> dict[str, str]:
    """The named `---BLOCK key---` sections of a prompt file."""
    return _load_prompt(name)[1]


def _load_prompt(name: str) -> tuple[str, dict[str, str], str]:
    path = PROMPTS_DIR / f"{name}_{load_config().prompt_versions[name]}.md"
    head, _, user = path.read_text(encoding="utf-8").partition(USER_MARKER)
    parts = BLOCK_RE.split(head)
    blocks = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    return parts[0].strip(), blocks, user.strip()
