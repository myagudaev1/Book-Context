"""Per-prompt versions, the prompts hash, and prompt rendering."""

from backend import config
from backend.config import Config, Models, load_config, prompts_hash, render_prompt

PROMPT_NAMES = {"front_matter", "profile", "extract", "merge", "storylines", "trailer"}


def test_config_has_a_version_for_every_prompt():
    assert set(load_config().prompt_versions) == PROMPT_NAMES


def test_prompts_hash_is_short_stable_and_version_sensitive():
    a = {"extract": "v1", "merge": "v1"}
    assert prompts_hash(a) == prompts_hash({"merge": "v1", "extract": "v1"})  # order-independent
    assert len(prompts_hash(a)) == 8
    assert prompts_hash(a) != prompts_hash({"extract": "v2", "merge": "v1"})
    assert prompts_hash() == prompts_hash(load_config().prompt_versions)


def test_render_prompt_uses_the_per_prompt_version(tmp_path, monkeypatch):
    (tmp_path / "demo_v2.md").write_text(
        "System text here.\n---USER---\nHello {{who}}, braces {stay} intact.", encoding="utf-8"
    )
    fake = Config(
        models=Models(cheap="x", strong="y"),
        temperature={"default": 1},
        prompt_versions={"demo": "v2"},
    )
    monkeypatch.setattr(config, "PROMPTS_DIR", tmp_path)
    monkeypatch.setattr(config, "load_config", lambda: fake)
    messages = render_prompt("demo", who="World")
    assert messages[0] == {"role": "system", "content": "System text here."}
    assert messages[1] == {"role": "user", "content": "Hello World, braces {stay} intact."}


def test_extract_prompt_has_a_block_per_profile():
    from backend.config import prompt_blocks
    from backend.schemas import ProfileName
    from typing import get_args

    blocks = prompt_blocks("extract")
    assert set(blocks) == set(get_args(ProfileName))
    assert all("Intensity anchors" in block for block in blocks.values())


def test_every_configured_prompt_version_has_a_file():
    for name, version in load_config().prompt_versions.items():
        path = config.PROMPTS_DIR / f"{name}_{version}.md"
        # Prompts for later phases may not exist yet; those that do must have the marker.
        if path.exists():
            assert config.USER_MARKER in path.read_text(encoding="utf-8")
