"""The Decisions API adapter, with a fake client. No network."""

import asyncio
import json
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from backend import config, llm
from backend.config import Config, Models
from backend.pipeline.decisions import build_question
from backend.schemas import DecisionQuestion


class FakeAPIError(Exception):
    def __init__(self, status_code, code="invalid_request"):
        super().__init__("fake")
        self.status_code = status_code
        self.body = {"error": {"code": code, "message": "fake message"}}


class FakeClient:
    """Answers every question uniformly; `errors` are raised first, one per call."""

    def __init__(self, errors=()):
        self.errors = list(errors)
        self.requests: list[dict] = []
        self.aio = SimpleNamespace(decisions=SimpleNamespace(create=self.create))

    async def create(self, model, input, questions):
        self.requests.append({"model": model, "input": input, "questions": questions})
        if self.errors:
            raise self.errors.pop(0)
        answers = {}
        for key, q in questions.items():
            if q["type"] == "noul":
                answers[key] = SimpleNamespace(type="noul", noul=0.9, confidence=0.9)
            elif q["type"] == "choice":
                ids = sorted(q["criteria"])
                probs = {i: 1 / len(ids) for i in ids}
                probs[ids[0]] += 0.0  # tie: the API picks the alphabetically first
                answers[key] = SimpleNamespace(type="choice", choice=ids[0], probabilities=probs, confidence=probs[ids[0]])
            else:
                n = len(q["criteria"])
                probs = {str(i): (0.7 if i == 1 else 0.3 / (n - 1)) for i in range(n)}
                score = sum(int(i) * p for i, p in probs.items())
                answers[key] = SimpleNamespace(type="score", score=score, probabilities=probs, confidence=0.7)
        usage = SimpleNamespace(total_input_tokens=1000, total_output_tokens=0)
        return SimpleNamespace(answers=answers, usage=usage)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    client = FakeClient()
    monkeypatch.setattr(llm, "_decision_client", lambda: client)
    monkeypatch.setattr(llm, "LOG_PATH", tmp_path / "calls.jsonl")
    monkeypatch.setattr(llm, "DECISION_BACKOFF_SECONDS", 0.0)
    return client


def yes_no(key: str, text: str = "Is the door open?") -> DecisionQuestion:
    return DecisionQuestion(key=key, kind="yes_no", text=text)


def log_lines(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_one_question_of_each_kind(fake):
    questions = [
        yes_no("open"),
        DecisionQuestion(key="mood", kind="choice", text="Which mood?", options={"joy": "", "fear": "", "other": "none"}, catch_all="other"),
        DecisionQuestion(key="level", kind="score", text="How intense?", levels=["flat", "mild", "strong"]),
    ]
    result = asyncio.run(llm.decide("test", "A short passage.", questions))
    assert result.calls == 1 and len(fake.requests) == 1
    sent = fake.requests[0]["questions"]
    assert sent["open"] == {"type": "noul", "instructions": "Is the door open?"}
    assert sent["mood"]["criteria"] == {"joy": "", "fear": "", "other": "none"}
    assert sent["level"]["criteria"] == ["flat", "mild", "strong"]
    assert result.answers["open"].top == "yes" and result.answers["open"].p_yes == 0.9
    assert result.answers["mood"].top == "fear"
    assert set(result.answers["mood"].probabilities) == {"joy", "fear", "other"}
    level = result.answers["level"]
    assert level.top == "1" and level.top_probability == 0.7 and 0 < level.score < 2
    assert [name for name, _ in result.answers["mood"].ranked()] == ["fear", "joy", "other"]


def test_more_than_1000_questions_are_split_and_merged(fake):
    questions = [yes_no(f"q{i}") for i in range(2300)]
    result = asyncio.run(llm.decide("test", "Shared input.", questions))
    assert [len(r["questions"]) for r in fake.requests] == [1000, 1000, 300]
    assert all(r["input"] == "Shared input." for r in fake.requests)
    assert result.calls == 3 and len(result.answers) == 2300
    assert result.input_tokens == 3000


def test_split_by_token_budget(fake, monkeypatch):
    cfg = config.load_config().model_copy(deep=True)
    cfg.decision.max_tokens_per_call = 400
    monkeypatch.setattr(llm, "load_config", lambda: cfg)
    questions = [yes_no(f"q{i}", "Is the tall stranger at the gate the missing brother?") for i in range(20)]
    asyncio.run(llm.decide("test", "Short input.", questions))
    assert len(fake.requests) > 1
    assert sum(len(r["questions"]) for r in fake.requests) == 20


def test_input_too_large_for_any_call_is_an_error(fake, monkeypatch):
    cfg = config.load_config().model_copy(deep=True)
    cfg.decision.max_tokens_per_call = 50
    monkeypatch.setattr(llm, "load_config", lambda: cfg)
    with pytest.raises(llm.LLMError):
        asyncio.run(llm.decide("test", "word " * 500, [yes_no("q")]))
    assert fake.requests == []


def test_option_and_level_limits():
    ok = {f"o{i}": "" for i in range(255)}
    DecisionQuestion(key="k", kind="choice", text="t", options=ok, exhaustive=True)
    with pytest.raises(ValidationError):
        DecisionQuestion(key="k", kind="choice", text="t", options={**ok, "extra": ""}, exhaustive=True)
    with pytest.raises(ValidationError):
        DecisionQuestion(key="k", kind="choice", text="t", options={"only": ""}, exhaustive=True)
    with pytest.raises(ValidationError):
        DecisionQuestion(key="k", kind="score", text="t", levels=["one"])
    with pytest.raises(ValidationError):
        DecisionQuestion(key="k", kind="score", text="t", levels=[str(i) for i in range(256)])
    with pytest.raises(ValidationError):
        DecisionQuestion(key="bad key!", kind="yes_no", text="t")
    with pytest.raises(ValidationError):
        DecisionQuestion(key="k", kind="choice", text="t", options={" padded": "", "b": ""}, exhaustive=True)


def test_a_choice_needs_a_catch_all_or_an_explicit_exhaustive_flag():
    options = {"joy": "", "fear": ""}
    with pytest.raises(ValidationError):
        DecisionQuestion(key="k", kind="choice", text="t", options=options)
    with pytest.raises(ValidationError):
        DecisionQuestion(key="k", kind="choice", text="t", options=options, catch_all="other")
    DecisionQuestion(key="k", kind="choice", text="t", options={**options, "other": ""}, catch_all="other")
    DecisionQuestion(key="k", kind="choice", text="t", options=options, exhaustive=True)


def test_retries_on_429_and_5xx_then_succeeds(fake):
    fake.errors = [FakeAPIError(429, "resource_exhausted"), FakeAPIError(503, "unavailable")]
    result = asyncio.run(llm.decide("test", "Input.", [yes_no("q")]))
    assert len(fake.requests) == 3 and result.calls == 1
    lines = log_lines(llm.LOG_PATH)
    assert [line["error"] for line in lines] == ["FakeAPIError", "FakeAPIError", None]
    assert [line["attempt"] for line in lines] == [1, 2, 3]


def test_gives_up_after_the_last_retry(fake):
    fake.errors = [FakeAPIError(500)] * llm.DECISION_ATTEMPTS
    with pytest.raises(llm.LLMError) as info:
        asyncio.run(llm.decide("test", "Input.", [yes_no("q")]))
    assert not isinstance(info.value, llm.DecisionBlocked)
    assert len(fake.requests) == llm.DECISION_ATTEMPTS


def test_a_plain_400_is_not_retried(fake):
    fake.errors = [FakeAPIError(400, "invalid_request")]
    with pytest.raises(llm.LLMError) as info:
        asyncio.run(llm.decide("test", "Input.", [yes_no("q")]))
    assert not isinstance(info.value, llm.DecisionBlocked)
    assert len(fake.requests) == 1


def test_safety_block_raises_decision_blocked_without_retry(fake):
    fake.errors = [FakeAPIError(400, "safety")]
    with pytest.raises(llm.DecisionBlocked):
        asyncio.run(llm.decide("test", "Input.", [yes_no("q")]))
    assert len(fake.requests) == 1


def test_cost_logging_and_usage_tracking(fake):
    with llm.track_usage() as usage:
        result = asyncio.run(_two_calls())
    price = config.load_config().decision.usd_per_million_input_tokens
    assert result.cost_usd == pytest.approx(1000 * price / 1_000_000)
    assert usage.calls == 2 and usage.decision_calls == 2
    assert usage.tokens_in == 2000 and usage.tokens_out == 0
    assert usage.cost_usd == pytest.approx(2 * result.cost_usd)
    line = log_lines(llm.LOG_PATH)[0]
    assert line["stage"] == "test" and line["provider"] == "google" and line["role"] == "decision"
    assert line["model"] == config.load_config().decision.model
    assert line["input_tokens"] == 1000 and line["output_tokens"] == 0 and line["questions"] == 2
    assert line["cost_usd"] == pytest.approx(result.cost_usd)
    assert "SECRET PASSAGE" not in llm.LOG_PATH.read_text()


async def _two_calls():
    questions = [yes_no("a"), yes_no("b")]
    await llm.decide("test", "SECRET PASSAGE", questions)
    return await llm.decide("test", "SECRET PASSAGE", questions)


def test_empty_input_no_questions_and_duplicate_keys_are_rejected(fake):
    for shared, questions in [(" ", [yes_no("q")]), ("Input.", []), ("Input.", [yes_no("q"), yes_no("q")])]:
        with pytest.raises(llm.LLMError):
            asyncio.run(llm.decide("test", shared, questions))
    assert fake.requests == []


def test_rpm_limiter_blocks_the_request_over_the_limit(monkeypatch):
    sleeps: list[float] = []

    async def fake_sleep(seconds):
        sleeps.append(seconds)
        raise TimeoutError  # stop instead of waiting a minute

    async def scenario():
        await llm._rpm_wait(2)
        await llm._rpm_wait(2)
        monkeypatch.setattr(llm.asyncio, "sleep", fake_sleep)
        await llm._rpm_wait(2)

    with pytest.raises(TimeoutError):
        asyncio.run(scenario())
    assert len(sleeps) == 1 and 59 < sleeps[0] <= 60


# ---------- engine switch and prompt files ----------

DEMO_V1_VERSIONS = {
    "front_matter": "v1", "profile": "v1", "extract": "v3", "merge": "v1", "storylines": "v1", "trailer": "v2",
}
DEMO_V1_HASH = "34642109"  # in the names of the demo-v1 cache files


def test_engine_claude_keeps_the_demo_v1_prompts_hash():
    cfg = config.load_config()
    assert cfg.prompt_versions == DEMO_V1_VERSIONS
    assert config.prompts_hash(engine="claude") == DEMO_V1_HASH
    assert config.active_prompt_versions("claude") == DEMO_V1_VERSIONS


def test_defaults_on_this_branch_are_the_full_gemini_pipeline():
    cfg = config.load_config()
    assert cfg.engine == "gemini_hybrid" and cfg.segmenter == "decision"
    with config.use_engine(None), config.use_segmenter(None):  # no override: config.yaml decides
        assert config.active_engine() == "gemini_hybrid" and config.active_segmenter() == "decision"
        assert config.prompts_hash() != DEMO_V1_HASH
    with config.use_engine("claude"):  # the demo-v1 results still load with engine claude
        assert config.prompts_hash() == DEMO_V1_HASH
        assert config.active_segmenter() == "haiku"
        assert config.active_prompt_versions() == DEMO_V1_VERSIONS


def test_hybrid_engine_has_its_own_hash_that_follows_decision_prompt_versions(monkeypatch):
    def fake_config(hybrid):
        return Config(
            models=Models(cheap="x", strong="y"),
            temperature={"default": 1},
            prompt_versions=DEMO_V1_VERSIONS,
            engine="gemini_hybrid",
            hybrid_prompt_versions=hybrid,
        )

    monkeypatch.setattr(config, "load_config", lambda: fake_config({"decision_segment": "v1"}))
    monkeypatch.setattr(config, "active_engine", lambda: config.load_config().engine)  # no test pin
    first = config.prompts_hash()
    assert first != DEMO_V1_HASH
    assert config.prompts_hash(engine="claude") == DEMO_V1_HASH
    monkeypatch.setattr(config, "load_config", lambda: fake_config({"decision_segment": "v2"}))
    assert config.prompts_hash() != first
    monkeypatch.setattr(config, "load_config", lambda: fake_config({}))
    assert config.prompts_hash() != DEMO_V1_HASH  # the engine name alone changes the hash


def test_build_question_from_a_prompt_file(tmp_path, monkeypatch):
    (tmp_path / "decision_demo_v1.md").write_text(
        "Question wording for a demo.\n"
        "---BLOCK present---\n"
        "kind: yes_no\n"
        "text: Is {{name}} physically present in the passage?\n"
        "---BLOCK thread---\n"
        "kind: choice\n"
        "text: Which thread does segment {{segment}} belong to?\n"
        "catch_all: other\n"
        "options:\n"
        "  other: none of the listed threads\n"
        "---BLOCK charge---\n"
        "kind: score\n"
        "text: How charged is it?\n"
        "levels:\n"
        "  - flat\n"
        "  - strong\n",
        encoding="utf-8",
    )
    fake_cfg = Config(
        models=Models(cheap="x", strong="y"),
        temperature={"default": 1},
        prompt_versions={},
        engine="gemini_hybrid",
        hybrid_prompt_versions={"decision_demo": "v1"},
    )
    monkeypatch.setattr(config, "PROMPTS_DIR", tmp_path)
    monkeypatch.setattr(config, "load_config", lambda: fake_cfg)
    monkeypatch.setattr(config, "active_engine", lambda: "gemini_hybrid")
    present = build_question("decision_demo", "present", "c1", name="Mara")
    assert present.kind == "yes_no" and present.text == "Is Mara physically present in the passage?"
    thread = build_question("decision_demo", "thread", "s1", options={"T1": "the search"}, segment="S1")
    assert thread.options == {"other": "none of the listed threads", "T1": "the search"}
    assert thread.catch_all == "other"
    assert build_question("decision_demo", "charge", "x").levels == ["flat", "strong"]
