"""Fake `llm.decide` for pipeline tests: answers come from a per-question function."""

from typing import Callable

from backend import llm
from backend.schemas import DecisionAnswer, DecisionQuestion, DecisionResult

Answerer = Callable[[DecisionQuestion, str], object]


def yes(p: float) -> DecisionAnswer:
    return DecisionAnswer(
        kind="yes_no", probabilities={"yes": p, "no": 1 - p},
        top="yes" if p >= 0.5 else "no", top_probability=max(p, 1 - p),
    )


def choice(question: DecisionQuestion, top: str, p: float = 0.9, second: str | None = None, p2: float = 0.0) -> DecisionAnswer:
    """`top` gets `p`, `second` gets `p2`, the rest share what is left."""
    rest = [o for o in question.options if o not in (top, second)]
    probs = {o: (1 - p - p2) / len(rest) for o in rest} if rest else {}
    probs[top] = p
    if second is not None:
        probs[second] = p2
    return DecisionAnswer(kind="choice", probabilities=probs, top=top, top_probability=p)


def score(question: DecisionQuestion, value: float) -> DecisionAnswer:
    level = str(round(value))
    probs = {str(i): 0.0 for i in range(len(question.levels))}
    probs[level] = 1.0
    return DecisionAnswer(kind="score", probabilities=probs, top=level, top_probability=1.0, score=value)


def install(monkeypatch, answer: Answerer, calls: list | None = None) -> list:
    """Replace llm.decide. `answer(question, shared_input)` returns a DecisionAnswer,
    a float (yes probability / score value) or a str (the winning option)."""
    calls = [] if calls is None else calls

    async def fake_decide(stage: str, shared_input: str, questions: list[DecisionQuestion]) -> DecisionResult:
        calls.append({"stage": stage, "input": shared_input, "questions": questions})
        answers = {}
        for q in questions:
            a = answer(q, shared_input)
            if isinstance(a, str):
                a = choice(q, a)
            elif isinstance(a, (int, float)):
                a = yes(a) if q.kind == "yes_no" else score(q, a)
            answers[q.key] = a
        return DecisionResult(answers=answers, input_tokens=100, cost_usd=0.00001, calls=1)

    monkeypatch.setattr(llm, "decide", fake_decide)
    return calls
