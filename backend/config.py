"""Loads config.yaml and prompt files. Kept free of heavy imports."""

import contextvars
import hashlib
import re
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterator, Literal

import yaml
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
USER_MARKER = "---USER---"
BLOCK_RE = re.compile(r"^---BLOCK ([\w-]+)---$", re.M)


class Models(BaseModel):
    cheap: str
    strong: str


Engine = Literal["claude", "gemini_hybrid"]
Segmenter = Literal["haiku", "decision"]
Words = Literal["eager", "lazy"]
Pass1 = Literal["sentence", "window"]


class DPProfile(BaseModel):
    """Pass 2 dynamic programming for one group of profiles (dp_segmenter.py)."""

    cut_price: float = 0.0  # subtracted per cut: higher means fewer contexts
    preferred_words: float = 450  # the length score peaks here
    sigma: float = 0.8  # width of the log-normal length score


class SegmenterConfig(BaseModel):
    """Settings of the decision segmenter (engine gemini_hybrid, segmenter decision)."""

    window_tokens: int = 6000  # text each pass-1 window owns
    context_tokens: int = 300  # read-only text shown before and after a window
    group_tokens: int = 6000  # text per pass-3 call (and per split check)
    peak_radius: int = 3  # pass 1: a cut must be the strongest change this many sentences on each side
    min_cut_gap: int = 4  # pass 1: at least this many sentences between cuts (embedded passages excepted)
    sentence_end_options: int = 10  # sentences offered by the sentence-level passage-end question
    describe_tokens: int = 2000  # text per Haiku describe call
    max_context_words: int = 2500  # pass 2 hard cap; shorter embedded passages become one context in pass 3
    # Pass 2 (dynamic programming), by profile group: "expository", and "fiction" for every other profile.
    dp: dict[str, DPProfile] = {"fiction": DPProfile(), "expository": DPProfile(preferred_words=350)}
    thresholds: dict[str, float] = {
        "candidate": 0.3, "protect": 0.9, "split": 0.5, "voice": 0.5, "embedded_kind": 0.5,
        "returns": 0.3, "passage_start": 0.9,
    }
    prompt_versions: dict[str, str] = {}  # extra prompts, used and hashed only with segmenter decision
    # Pass 1: "sentence" asks one question per sentence (the Phase B behaviour);
    # "window" asks per chunk how many contexts it holds and, per window of
    # `window_sentences` sentences (step `window_step`), where a context and
    # where an embedded passage start. Pass 2 then follows the chunk counts.
    pass1: Pass1 = "sentence"
    window_sentences: int = 20
    window_step: int = 10
    count_weight: float = 1.0  # pass 2 with pass1 window: penalty per cut above or below a chunk's expected count
    window_prompt_versions: dict[str, str] = {}  # used and hashed only with pass1 window

    def dp_for(self, profile: str) -> DPProfile:
        return self.dp["expository" if profile == "expository" else "fiction"]


class DecisionConfig(BaseModel):
    """Settings of the Gemini Decisions API (used only with engine gemini_hybrid)."""

    model: str = "gemini-decision-1"
    usd_per_million_input_tokens: float = 0.10  # output is free: the model generates no tokens
    concurrency: int = 16
    rpm: int = 1000
    max_tokens_per_call: int = 240_000  # the API limit is 262,144; leave margin
    thresholds: dict[str, float] = {}


class Config(BaseModel):
    models: Models
    temperature: dict[str, float]
    concurrency: int = 6
    chunk_tokens: int = 8000
    prompt_versions: dict[str, str]  # prompt name -> version, e.g. {"extract": "v1"}
    engine: Engine = "claude"
    segmenter: Segmenter = "haiku"  # engine gemini_hybrid only: who splits the book into contexts
    segmenter_settings: SegmenterConfig = SegmenterConfig()
    # Parallel Claude calls with engine gemini_hybrid (extraction, "why", label
    # fallback). `concurrency` above stays the value for engine claude.
    hybrid_concurrency: int = 16
    hybrid_chunk_tokens: int | None = None  # chunk size for gemini_hybrid; None = chunk_tokens
    decision: DecisionConfig = DecisionConfig()
    # Extra or overriding prompt versions that apply only with engine gemini_hybrid.
    hybrid_prompt_versions: dict[str, str] = {}
    # When context words (title, summary, reader "why") are written: eager = in the
    # main run (B2 describe step); lazy = on demand when a user opens a context.
    # Lazy applies only with engine gemini_hybrid and segmenter decision.
    words: Words = "eager"
    lazy_prompt_versions: dict[str, str] = {}  # extra prompts and overrides, used and hashed only with words lazy


@lru_cache
def load_config() -> Config:
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return Config.model_validate(yaml.safe_load(f))


_engine_override: contextvars.ContextVar[Engine | None] = contextvars.ContextVar("engine", default=None)
_segmenter_override: contextvars.ContextVar[Segmenter | None] = contextvars.ContextVar("segmenter", default=None)
_words_override: contextvars.ContextVar[Words | None] = contextvars.ContextVar("words", default=None)
_pass1_override: contextvars.ContextVar[Pass1 | None] = contextvars.ContextVar("pass1", default=None)


def active_engine() -> Engine:
    return _engine_override.get() or load_config().engine


def active_segmenter() -> Segmenter:
    """Who splits the book into contexts. Always `haiku` with engine claude
    (the claude engine has its own extraction and never asks)."""
    if active_engine() != "gemini_hybrid":
        return "haiku"
    return _segmenter_override.get() or load_config().segmenter


def active_words() -> Words:
    """When context words are written. Always `eager` unless engine
    gemini_hybrid with segmenter decision (the lazy main run needs the
    segmenter's fixed contexts)."""
    if active_segmenter() != "decision":
        return "eager"
    return _words_override.get() or load_config().words


def active_pass1() -> Pass1:
    """How the decision segmenter's pass 1 asks. Always `sentence` unless
    engine gemini_hybrid with segmenter decision."""
    if active_segmenter() != "decision":
        return "sentence"
    return _pass1_override.get() or load_config().segmenter_settings.pass1


@contextmanager
def use_pass1(pass1: Pass1 | None) -> Iterator[None]:
    token = _pass1_override.set(pass1)
    try:
        yield
    finally:
        _pass1_override.reset(token)


@contextmanager
def use_words(words: Words | None) -> Iterator[None]:
    token = _words_override.set(words)
    try:
        yield
    finally:
        _words_override.reset(token)


@contextmanager
def use_segmenter(segmenter: Segmenter | None) -> Iterator[None]:
    token = _segmenter_override.set(segmenter)
    try:
        yield
    finally:
        _segmenter_override.reset(token)


@contextmanager
def use_engine(engine: Engine | None) -> Iterator[None]:
    """Run a block with another engine than config.yaml says (CLI flag, tests)."""
    token = _engine_override.set(engine)
    try:
        yield
    finally:
        _engine_override.reset(token)


def claude_concurrency() -> int:
    """How many Claude calls may run at once, for the engine in force."""
    cfg = load_config()
    return cfg.hybrid_concurrency if active_engine() == "gemini_hybrid" else cfg.concurrency


def threshold(name: str) -> float:
    return load_config().decision.thresholds[name]


def active_prompt_versions(engine: Engine | None = None) -> dict[str, str]:
    """Prompt versions in force for the engine. `claude` uses `prompt_versions` unchanged."""
    cfg = load_config()
    engine = active_engine() if engine is None else engine
    if engine == "claude":
        return dict(cfg.prompt_versions)
    versions = {**cfg.prompt_versions, **cfg.hybrid_prompt_versions}
    if active_segmenter() == "decision":
        versions.update(cfg.segmenter_settings.prompt_versions)
    if active_words() == "lazy":
        versions.update(cfg.lazy_prompt_versions)
    if active_pass1() == "window":
        versions.update(cfg.segmenter_settings.window_prompt_versions)
    return versions


def prompts_hash(versions: dict[str, str] | None = None, engine: Engine | None = None) -> str:
    """Short stable hash of all prompt versions, for cache keys.

    With engine `claude` the value is the same as before the engine switch
    existed, so older cache files still load. With `gemini_hybrid` the engine
    name and the hybrid prompt versions are part of the hash.
    """
    if versions is None:
        engine = active_engine() if engine is None else engine
        versions = active_prompt_versions(engine)
    joined = ";".join(f"{name}={version}" for name, version in sorted(versions.items()))
    if engine == "gemini_hybrid":
        joined = "engine=gemini_hybrid;" + joined
        if active_segmenter() == "decision":  # segmenter haiku keeps the Phase A hash
            joined = "segmenter=decision;" + joined
            if active_words() == "lazy":  # words eager keeps the Phase B hash
                joined = "words=lazy;" + joined
            if active_pass1() == "window":  # pass1 sentence keeps the hash above
                joined = "pass1=window;" + joined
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


def decision_templates(name: str) -> dict[str, dict[str, Any]]:
    """Question templates of a Decision prompt file, keyed by block name.

    Each `---BLOCK key---` body is YAML: `kind` (yes_no | choice | score),
    `text` (may hold {{placeholders}}), then `options` (id -> description) for
    a choice or `levels` (lowest to highest) for a score, and optionally
    `catch_all` (the option that means "none of these") or `exhaustive: true`.
    """
    return {key: yaml.safe_load(body) for key, body in prompt_blocks(name).items()}


def _load_prompt(name: str) -> tuple[str, dict[str, str], str]:
    path = PROMPTS_DIR / f"{name}_{active_prompt_versions()[name]}.md"
    head, _, user = path.read_text(encoding="utf-8").partition(USER_MARKER)
    parts = BLOCK_RE.split(head)
    blocks = {parts[i]: parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
    return parts[0].strip(), blocks, user.strip()
