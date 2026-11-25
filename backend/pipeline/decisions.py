"""Builds Decision questions from the versioned prompt files.

Question wording lives in backend/prompts/decision_*_v*.md (see
`config.decision_templates`); code only fills placeholders and adds options
that depend on the book (character names, sentence IDs, thread names).
"""

from backend.config import decision_templates
from backend.schemas import DecisionQuestion


def build_question(
    prompt: str,
    block: str,
    key: str,
    options: dict[str, str] | None = None,
    **values: str,
) -> DecisionQuestion:
    """One question from block `block` of prompt file `prompt`.

    `values` fill {{placeholders}} in the text. `options` are added to (or
    replace same-named) options of the template, for choices whose options
    come from the book.
    """
    template = decision_templates(prompt)[block]
    text = str(template["text"]).strip()
    for name, value in values.items():
        text = text.replace("{{" + name + "}}", value)
    merged = {str(k): str(v or "") for k, v in (template.get("options") or {}).items()}
    merged.update(options or {})
    return DecisionQuestion(
        key=key,
        kind=template["kind"],
        text=text,
        options=merged,
        levels=[str(level) for level in template.get("levels") or []],
        catch_all=template.get("catch_all"),
        exhaustive=bool(template.get("exhaustive", False)),
    )
