"""The only place that talks to an LLM. Everything goes through LiteLLM.

`call()` picks the model by role from config.yaml, asks for JSON, validates the
reply with a pydantic model and retries once with the validation error.
Each provider call is logged to logs/calls.jsonl with metadata only: no
prompts, no replies, no book text, no keys.
"""

import contextvars
import json
import os
import re
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Iterator, Literal, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

from backend.config import ROOT, load_config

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


class LLMError(Exception):
    """The provider call failed (missing key, network, rate limit, bad request)."""


class LLMValidationError(LLMError):
    """The reply did not match the schema, even after one retry."""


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
        tracker.calls += 1
        tracker.tokens_in += getattr(usage, "prompt_tokens", 0) or 0
        tracker.tokens_out += getattr(usage, "completion_tokens", 0) or 0
        tracker.cost_usd += cost or 0.0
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
    }
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
