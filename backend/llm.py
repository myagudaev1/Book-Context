"""The only place that talks to an LLM. Everything goes through LiteLLM.

`call()` picks the model by role from config.yaml, asks for JSON, validates the
reply with a pydantic model and retries once with the validation error.
Each provider call is logged to logs/calls.jsonl with metadata only: no
prompts, no replies, no book text, no keys.
"""

import asyncio
import contextvars
import json
import os
import re
import time
import weakref
from collections import deque
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator, Literal, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from backend.config import ROOT, load_config
from backend.pipeline.tokens import count_tokens
from backend.schemas import MAX_DECISION_QUESTIONS, DecisionAnswer, DecisionQuestion, DecisionResult

LOG_PATH = ROOT / "logs" / "calls.jsonl"
MAX_ERROR_CHARS = 2000

Role = Literal["cheap", "strong"]
T = TypeVar("T", bound=BaseModel)


@dataclass
class Usage:
    """Token and cost totals of every provider call made inside `track_usage`."""

    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    decision_calls: int = 0  # the part of `calls` that went to the Decisions API
    fallbacks: dict[str, int] = field(default_factory=dict)  # stage -> Decision calls replaced by Claude
    cost_by_stage: dict[str, float] = field(default_factory=dict)  # log stage -> USD
    calls_by_stage: dict[str, int] = field(default_factory=dict)

    def add(self, stage: str, tokens_in: int, tokens_out: int, cost: float, decision: bool = False) -> None:
        self.calls += 1
        self.decision_calls += decision
        self.tokens_in += tokens_in
        self.tokens_out += tokens_out
        self.cost_usd += cost
        self.cost_by_stage[stage] = self.cost_by_stage.get(stage, 0.0) + cost
        self.calls_by_stage[stage] = self.calls_by_stage.get(stage, 0) + 1


_usage: contextvars.ContextVar[Usage | None] = contextvars.ContextVar("llm_usage", default=None)


@contextmanager
def track_usage() -> Iterator[Usage]:
    """Collect usage of all calls in this context, including asyncio tasks it starts."""
    usage = Usage()
    token = _usage.set(usage)
    try:
        yield usage
    finally:
        _usage.reset(token)


def note_fallback(stage: str, count: int = 1) -> None:
    """Record that a Decision step of `stage` fell back to the Claude path."""
    tracker = _usage.get()
    if tracker is not None:
        tracker.fallbacks[stage] = tracker.fallbacks.get(stage, 0) + count


class LLMError(Exception):
    """The provider call failed (missing key, network, rate limit, bad request)."""


class LLMValidationError(LLMError):
    """The reply did not match the schema, even after one retry."""


class DecisionBlocked(LLMError):
    """The Decisions API refused the input (safety block). Callers fall back to Haiku."""


async def call(stage: str, role: Role, messages: list[dict[str, str]], schema: type[T]) -> T:
    """Run one structured LLM call and return a validated `schema` instance."""
    import litellm  # imported here because it takes seconds to load

    litellm.drop_params = True  # some models reject sampling params (e.g. temperature != 1)
    cfg = load_config()
    model = getattr(cfg.models, role)
    temperature = cfg.temperature.get(stage, cfg.temperature["default"])
    _require_api_key(litellm, model)

    schema_json = schema.model_json_schema()
    msgs = _with_json_instruction(messages, schema_json)
    response_format = _response_format(litellm, model, schema.__name__, schema_json)

    for attempt in (1, 2):
        text = await _complete(litellm, stage, role, model, msgs, temperature, response_format, attempt)
        try:
            result = schema.model_validate_json(_extract_json(text))
        except ValidationError as err:
            if attempt == 2:
                raise LLMValidationError(f"{stage}: reply failed validation twice") from err
            if text.strip():
                msgs = [*msgs, {"role": "assistant", "content": text}]
            msgs = [*msgs, {"role": "user", "content": _retry_message(err)}]
            continue
        return result
    raise AssertionError("unreachable")


async def _complete(
    litellm: Any,
    stage: str,
    role: Role,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    response_format: dict[str, Any] | None,
    attempt: int,
) -> str:
    """One provider call. Logs metadata and returns the reply text."""
    kwargs: dict[str, Any] = {"model": model, "messages": messages, "temperature": temperature, "num_retries": 2}
    if response_format:
        kwargs["response_format"] = response_format
    started = time.perf_counter()
    try:
        try:
            response = await litellm.acompletion(**kwargs)
        except litellm.BadRequestError:
            if not response_format:
                raise
            # The provider rejected the structured-output request (for example an
            # unsupported schema keyword). Fall back to JSON by instruction only.
            kwargs.pop("response_format")
            response = await litellm.acompletion(**kwargs)
    except Exception as err:
        _log(stage, role, model, attempt, time.perf_counter() - started, error=type(err).__name__)
        raise LLMError(f"{stage}: {type(err).__name__}: {str(err)[:300]}") from err

    usage = getattr(response, "usage", None)
    try:
        cost = float(litellm.completion_cost(completion_response=response))
    except Exception:
        cost = None  # model missing from LiteLLM's price map
    tracker = _usage.get()
    if tracker is not None:
        tracker.add(
            stage, getattr(usage, "prompt_tokens", 0) or 0, getattr(usage, "completion_tokens", 0) or 0, cost or 0.0
        )
    _log(
        stage,
        role,
        model,
        attempt,
        time.perf_counter() - started,
        input_tokens=getattr(usage, "prompt_tokens", None),
        output_tokens=getattr(usage, "completion_tokens", None),
        cost_usd=cost,
    )
    return response.choices[0].message.content or ""


def _require_api_key(litellm: Any, model: str) -> None:
    load_dotenv(ROOT / ".env")
    # An empty `KEY=` line in .env counts as missing.
    for name, value in list(os.environ.items()):
        if name.endswith("_API_KEY") and not value.strip():
            del os.environ[name]
    try:
        missing = litellm.validate_environment(model=model).get("missing_keys") or []
    except Exception:
        missing = []
    if missing:
        raise LLMError(f"Missing API key for {model}: set {', '.join(missing)} in .env")


def _response_format(litellm: Any, model: str, name: str, schema_json: dict[str, Any]) -> dict[str, Any] | None:
    """Structured output if the provider supports it, plain JSON mode if not."""
    try:
        if litellm.supports_response_schema(model=model):
            return {"type": "json_schema", "json_schema": {"name": name, "schema": schema_json}}
        if "response_format" in (litellm.get_supported_openai_params(model=model) or []):
            return {"type": "json_object"}
    except Exception:
        pass
    return None


def _with_json_instruction(messages: list[dict[str, str]], schema_json: dict[str, Any]) -> list[dict[str, str]]:
    instruction = (
        "Reply with one JSON object and nothing else: no prose, no code fences. "
        "It must match this JSON schema:\n" + json.dumps(schema_json, ensure_ascii=False)
    )
    if messages and messages[0]["role"] == "system":
        first = {"role": "system", "content": messages[0]["content"] + "\n\n" + instruction}
        return [first, *messages[1:]]
    return [{"role": "system", "content": instruction}, *messages]


def _retry_message(err: ValidationError) -> str:
    return (
        "Your reply failed validation:\n"
        + str(err)[:MAX_ERROR_CHARS]
        + "\nReply again with only the corrected JSON object."
    )


def _extract_json(text: str) -> str:
    """Tolerate code fences or stray prose around the JSON object."""
    text = text.strip()
    fenced = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fenced:
        text = fenced.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start : end + 1]
    return text


def _log(
    stage: str,
    role: str,
    model: str,
    attempt: int,
    seconds: float,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cost_usd: float | None = None,
    error: str | None = None,
    **extra: Any,
) -> None:
    """Append one line of call metadata. Never pass content of any kind here."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "stage": stage,
        "role": role,
        "model": model,
        "attempt": attempt,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_usd": cost_usd,
        "seconds": round(seconds, 3),
        "error": error,  # exception class name only
        **extra,
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


# ---------- Gemini Decisions API ----------
#
# One request = one shared input plus up to 1,000 closed questions. The model
# returns a probability per option and generates no output tokens.

DECISION_PROVIDER = "google"
DECISION_ATTEMPTS = 4  # 1 try + 3 retries on 429 / 5xx / network errors
DECISION_BACKOFF_SECONDS = 1.0  # doubled on every retry
# Safety-type error codes of an HTTP 400 reply. Other 400s are our own mistakes.
DECISION_BLOCK_CODES = {"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"}
# tiktoken undercounts Gemini tokens and every question adds formatting tokens.
TOKEN_ESTIMATE_FACTOR = 1.3
TOKEN_ESTIMATE_PER_QUESTION = 20


async def decide(stage: str, shared_input: str, questions: list[DecisionQuestion]) -> DecisionResult:
    """Answer closed questions about one shared input with the Decisions API.

    Splits into several requests when there are more than 1,000 questions or
    the estimated size is over `decision.max_tokens_per_call`, and merges the
    answers. Raises `DecisionBlocked` on a safety block and `LLMError` on any
    other failure.
    """
    if not shared_input.strip():
        raise LLMError(f"{stage}: the shared input is empty")
    if not questions:
        raise LLMError(f"{stage}: no questions")
    keys = [q.key for q in questions]
    if len(set(keys)) != len(keys):
        raise LLMError(f"{stage}: duplicate question keys")
    cfg = load_config().decision
    batches = _split_questions(stage, shared_input, questions, cfg.max_tokens_per_call)
    parts = await asyncio.gather(*(_decide_once(stage, shared_input, batch) for batch in batches))
    merged = DecisionResult(answers={})
    for part in parts:
        merged.answers.update(part.answers)
        merged.input_tokens += part.input_tokens
        merged.cost_usd += part.cost_usd
        merged.calls += part.calls
    return merged


def estimate_decision_tokens(text: str) -> int:
    return int(count_tokens(text) * TOKEN_ESTIMATE_FACTOR)


def _question_tokens(question: DecisionQuestion) -> int:
    text = " ".join([question.text, *question.options, *question.options.values(), *question.levels])
    return estimate_decision_tokens(text) + TOKEN_ESTIMATE_PER_QUESTION


def _split_questions(
    stage: str, shared_input: str, questions: list[DecisionQuestion], max_tokens: int
) -> list[list[DecisionQuestion]]:
    """Greedy batches under both the question-count and the token limit."""
    budget = max_tokens - estimate_decision_tokens(shared_input)
    batches: list[list[DecisionQuestion]] = [[]]
    used = 0
    for question in questions:
        size = _question_tokens(question)
        if size > budget:
            raise LLMError(f"{stage}: the shared input plus one question is over {max_tokens} tokens")
        if batches[-1] and (len(batches[-1]) >= MAX_DECISION_QUESTIONS or used + size > budget):
            batches.append([])
            used = 0
        batches[-1].append(question)
        used += size
    return batches


def _payload(question: DecisionQuestion) -> dict[str, Any]:
    """The API's wire shape. Its name for a yes/no question is `noul`."""
    if question.kind == "yes_no":
        return {"type": "noul", "instructions": question.text}
    if question.kind == "choice":
        return {"type": "choice", "instructions": question.text, "criteria": dict(question.options)}
    return {"type": "score", "instructions": question.text, "criteria": list(question.levels)}


def _parse_answer(question: DecisionQuestion, raw: Any) -> DecisionAnswer:
    if question.kind == "yes_no":
        p_yes = float(raw.noul)
        return DecisionAnswer(
            kind="yes_no",
            probabilities={"yes": p_yes, "no": 1 - p_yes},
            top="yes" if p_yes >= 0.5 else "no",
            top_probability=max(p_yes, 1 - p_yes),
        )
    probabilities = {str(key): float(value) for key, value in dict(raw.probabilities).items()}
    if question.kind == "choice":
        expected = set(question.options)
        top = str(raw.choice)
    else:
        expected = {str(i) for i in range(len(question.levels))}
        top = max(sorted(probabilities, key=int), key=lambda level: probabilities[level])
    if set(probabilities) != expected:
        raise LLMError(f"decision answer for {question.key} has unexpected options")
    return DecisionAnswer(
        kind=question.kind,
        probabilities=probabilities,
        top=top,
        top_probability=probabilities[top],
        score=float(raw.score) if question.kind == "score" else None,
    )


async def _decide_once(stage: str, shared_input: str, questions: list[DecisionQuestion]) -> DecisionResult:
    """One API request with retries. Logs metadata only."""
    cfg = load_config().decision
    client = _decision_client()
    payload = {q.key: _payload(q) for q in questions}
    async with _decision_semaphore(cfg.concurrency):
        for attempt in range(1, DECISION_ATTEMPTS + 1):
            await _rpm_wait(cfg.rpm)
            started = time.perf_counter()
            try:
                response = await client.aio.decisions.create(model=cfg.model, input=shared_input, questions=payload)
                break
            except Exception as err:
                seconds = time.perf_counter() - started
                _log_decision(stage, cfg.model, attempt, seconds, len(questions), error=type(err).__name__)
                status, code = _error_status(err)
                if status == 400 and code in DECISION_BLOCK_CODES:
                    raise DecisionBlocked(f"{stage}: input blocked by the Decisions API ({code})") from err
                retryable = status is None or status == 429 or status >= 500
                if not retryable or attempt == DECISION_ATTEMPTS:
                    raise LLMError(f"{stage}: {type(err).__name__}: {_safe_error_text(err)}") from err
                await asyncio.sleep(DECISION_BACKOFF_SECONDS * 2 ** (attempt - 1))
    seconds = time.perf_counter() - started
    try:
        answers = {q.key: _parse_answer(q, response.answers[q.key]) for q in questions}
        tokens = int(response.usage.total_input_tokens)
    except LLMError:
        raise
    except Exception as err:
        raise LLMError(f"{stage}: unexpected Decisions API reply ({type(err).__name__})") from err
    cost = tokens * cfg.usd_per_million_input_tokens / 1_000_000
    tracker = _usage.get()
    if tracker is not None:
        tracker.add(stage, tokens, 0, cost, decision=True)
    _log_decision(stage, cfg.model, attempt, seconds, len(questions), input_tokens=tokens, cost_usd=cost)
    return DecisionResult(answers=answers, input_tokens=tokens, cost_usd=cost, calls=1)


def _log_decision(
    stage: str,
    model: str,
    attempt: int,
    seconds: float,
    questions: int,
    input_tokens: int | None = None,
    cost_usd: float | None = None,
    error: str | None = None,
) -> None:
    _log(
        stage,
        "decision",
        model,
        attempt,
        seconds,
        input_tokens=input_tokens,
        output_tokens=None if error else 0,
        cost_usd=cost_usd,
        error=error,
        provider=DECISION_PROVIDER,
        questions=questions,
    )


def _error_status(err: Exception) -> tuple[int | None, str | None]:
    """(HTTP status, API error code) of an SDK error; (None, None) for network errors."""
    status = getattr(err, "status_code", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError):
        status = None
    body = getattr(err, "body", None)
    code = None
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        code = body["error"].get("code")
    return status, str(code) if code is not None else None


def _safe_error_text(err: Exception) -> str:
    """The API's own message, never the request (which holds book text)."""
    body = getattr(err, "body", None)
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return str(body["error"].get("message", ""))[:300]
    return ""


_decision_client_cache: Any = None


def _decision_client() -> Any:
    """The google-genai client. The key comes from .env only and is never logged."""
    global _decision_client_cache
    if _decision_client_cache is None:
        from google import genai

        load_dotenv(ROOT / ".env")
        key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not key:
            raise LLMError("Missing API key for the Decisions API: set GEMINI_API_KEY in .env")
        _decision_client_cache = genai.Client(api_key=key, http_options={"api_version": "v1beta"})
    return _decision_client_cache


# Semaphore and rate window are kept per event loop (tests and the CLI start several).
_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore]" = weakref.WeakKeyDictionary()
_request_times: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, deque[float]]" = weakref.WeakKeyDictionary()
RPM_WINDOW_SECONDS = 60.0


def _decision_semaphore(limit: int) -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    if loop not in _semaphores:
        _semaphores[loop] = asyncio.Semaphore(limit)
    return _semaphores[loop]


async def _rpm_wait(rpm: int) -> None:
    """Sliding window: at most `rpm` requests start in any 60 seconds."""
    loop = asyncio.get_running_loop()
    times = _request_times.setdefault(loop, deque())
    while True:
        now = time.monotonic()
        while times and now - times[0] >= RPM_WINDOW_SECONDS:
            times.popleft()
        if len(times) < rpm:
            times.append(now)
            return
        await asyncio.sleep(RPM_WINDOW_SECONDS - (now - times[0]))
