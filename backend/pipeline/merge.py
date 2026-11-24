"""Character merge (spec section 3.7).

Extraction names people per chunk ("Holmes", "Sherlock Holmes", "Mr. Holmes";
"Narrator" in one chunk, "Watson" in the next). This stage builds one global
character list and rewrites every segment's characters to global IDs.

1. In code, generic "Narrator" entries are renamed to the named narrator of
   their stretch: the segment's own narrator, else the enclosing frame's,
   else the book's dominant named first-person narrator (Watson in Sherlock).
2. One strong-model call gets every distinct local name with its aliases,
   types and segment IDs (no book text) and groups them into characters.
3. Code checks the grouping (every local key used exactly once, Rich Dad and
   Poor Dad never merged), retries once with the problems listed, then
   repairs what is still wrong: duplicates keep their first group, missing
   names become characters of their own.
"""

import json
import re
from collections import Counter

from backend import llm
from backend.config import render_prompt
from backend.schemas import (
    Character,
    MergedCharacter,
    MergeReply,
    Segment,
    SegmentCharacterRef,
)

GENERIC_NAMES = {"narrator", "the narrator", "i", "me", "unnamed narrator"}
GENERIC_NARRATORS = GENERIC_NAMES | {"omniscient", "unknown", "unnamed"}
SEGMENT_IDS_SHOWN = 25  # per local entry; the total count is always given
# Pairs the spec says must stay separate characters even though the names overlap.
NEVER_MERGE = [("rich dad", "poor dad")]
PRESENCE_RANK = {"on_scene": 3, "remote": 2, "mentioned": 1}


def normalize(name: str) -> str:
    return " ".join(re.sub(r"[^\w]+", " ", name.lower()).split())


def is_generic(name: str) -> bool:
    return normalize(name) in GENERIC_NARRATORS


# ---------- step 1: resolve "Narrator" ----------


def effective_narrators(segments: list[Segment]) -> dict[str, str | None]:
    """Segment id -> the named narrator of its stretch, or None if never named."""
    by_id = {s.id: s for s in segments}
    level0 = Counter(
        s.narrator for s in segments
        if s.narrative_level == 0 and not s.synthetic and not is_generic(s.narrator)
    )
    dominant = level0.most_common(1)[0][0] if level0 else None
    result: dict[str, str | None] = {}
    for segment in segments:
        name, walker = None, segment
        while walker is not None:
            if not is_generic(walker.narrator):
                name = walker.narrator
                break
            walker = by_id.get(walker.parent_id) if walker.parent_id else None
        result[segment.id] = name or dominant
    return result


def resolve_narrators(segments: list[Segment]) -> list[Segment]:
    """Rename generic narrator entries to the stretch's named narrator."""
    names = effective_narrators(segments)
    out = []
    for segment in segments:
        named = names[segment.id]
        if named is None:
            out.append(segment)
            continue
        characters = []
        for character in segment.characters:
            if normalize(character.name) in GENERIC_NAMES:
                aliases = list(dict.fromkeys([*character.aliases_seen, character.name]))
                character = character.model_copy(
                    update={"name": named, "aliases_seen": aliases, "type": "narrator"}
                )
            characters.append(character)
        out.append(segment.model_copy(update={"characters": characters}))
    return out


# ---------- step 2: local entries for the prompt ----------


def local_entries(segments: list[Segment]) -> dict[str, dict]:
    """Distinct local names (normalized) -> key, display name, aliases, types, segment ids."""
    entries: dict[str, dict] = {}
    for segment in segments:
        for character in segment.characters:
            norm = normalize(character.name)
            if not norm:
                continue
            entry = entries.setdefault(
                norm,
                {"names": Counter(), "aliases": {}, "types": Counter(), "segments": [], "on_scene": 0},
            )
            entry["names"][character.name] += 1
            entry["types"][character.type] += 1
            for alias in character.aliases_seen:
                if normalize(alias) and normalize(alias) != norm:
                    entry["aliases"].setdefault(normalize(alias), alias)
            if segment.synthetic:
                continue  # a frame's narrator entry is a label, not an appearance
            if segment.id not in entry["segments"]:
                entry["segments"].append(segment.id)
            entry["on_scene"] += character.presence == "on_scene"
    for number, (norm, entry) in enumerate(entries.items(), start=1):
        entry["key"] = f"L{number:03d}"
        entry["name"] = entry["names"].most_common(1)[0][0]
        entry["type"] = entry["types"].most_common(1)[0][0]
    return entries


def _entries_text(entries: dict[str, dict]) -> str:
    rows = []
    for entry in entries.values():
        shown = entry["segments"][:SEGMENT_IDS_SHOWN]
        more = len(entry["segments"]) - len(shown)
        rows.append(
            {
                "key": entry["key"],
                "name": entry["name"],
                "aliases": list(entry["aliases"].values())[:8],
                "type": entry["type"],
                "segments": len(entry["segments"]),
                "on_scene_in": entry["on_scene"],
                "segment_ids": shown + ([f"... {more} more"] if more else []),
            }
        )
    return "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)


def _segments_text(segments: list[Segment]) -> str:
    return "\n".join(f"{s.id}: {s.title}" for s in segments if not s.synthetic)


# ---------- step 3: call, check, repair ----------


async def merge_characters(
    segments: list[Segment], title: str, profile: str
) -> tuple[list[Character], list[Segment], dict[str, str]]:
    """Returns the global characters, the segments with narrators resolved
    (characters still local), and the map normalized local name -> global id.
    Use `apply_merge` to turn the segments' characters into global refs."""
    segments = resolve_narrators(segments)
    entries = local_entries(segments)
    if not entries:
        return [], segments, {}
    messages = render_prompt(
        "merge",
        title=title,
        profile=profile,
        entries=_entries_text(entries),
        segments=_segments_text(segments),
    )
    keys = {entry["key"] for entry in entries.values()}
    reply = await llm.call("merge", "strong", messages, MergeReply)
    problems = merge_problems(reply, entries)
    if problems:
        retry = [
            *messages,
            {"role": "assistant", "content": reply.model_dump_json()},
            {"role": "user", "content": _problem_message(problems)},
        ]
        reply = await llm.call("merge", "strong", retry, MergeReply)
    characters, local_to_global = build_characters(reply.characters, entries, keys)
    return characters, segments, local_to_global


def merge_problems(reply: MergeReply, entries: dict[str, dict]) -> list[str]:
    keys = {entry["key"] for entry in entries.values()}
    name_of = {entry["key"]: entry["name"] for entry in entries.values()}
    seen: Counter = Counter(key for group in reply.characters for key in group.locals)
    problems = []
    unknown = sorted(k for k in seen if k not in keys)
    if unknown:
        problems.append(f"Unknown keys (use only the given L-keys): {', '.join(unknown[:20])}")
    twice = sorted(k for k, n in seen.items() if n > 1 and k in keys)
    if twice:
        problems.append(f"Keys used in more than one character: {', '.join(twice[:20])}")
    missing = sorted(keys - set(seen))
    if missing:
        listed = ", ".join(f"{k} ({name_of[k]})" for k in missing[:40])
        problems.append(f"Keys missing from every character, add each one: {listed}")
    for group in reply.characters:
        names = [normalize(name_of[k]) for k in group.locals if k in name_of]
        for a, b in NEVER_MERGE:
            if any(a in n for n in names) and any(b in n for n in names):
                problems.append(
                    f"'{group.name}' merges {a.title()} and {b.title()}: they are different people"
                )
    return problems


def _problem_message(problems: list[str]) -> str:
    return (
        "Your grouping has these problems:\n- "
        + "\n- ".join(problems)
        + "\nReply again with the complete corrected JSON object."
    )


def build_characters(
    groups: list[MergedCharacter], entries: dict[str, dict], keys: set[str]
) -> tuple[list[Character], dict[str, str]]:
    """Global characters with ids ordered by segment count, plus the local map."""
    by_key = {entry["key"]: norm for norm, entry in entries.items()}
    claimed: set[str] = set()
    drafts: list[tuple[MergedCharacter, list[str]]] = []
    for group in groups:
        own = list(dict.fromkeys(k for k in group.locals if k in keys and k not in claimed))
        own, split_off = _split_never_merge(own, entries, by_key)
        for single in split_off:
            claimed.update(single.locals)
            drafts.append((single, single.locals))
        if not own:
            continue
        claimed.update(own)
        drafts.append((group, own))
    for norm, entry in entries.items():  # repair: anything unclaimed stands alone
        if entry["key"] not in claimed:
            single = MergedCharacter(
                name=entry["name"], aliases=list(entry["aliases"].values()),
                type=entry["type"], locals=[entry["key"]],
            )
            drafts.append((single, [entry["key"]]))

    built = []
    for group, own in drafts:
        segment_ids = {sid for k in own for sid in entries[by_key[k]]["segments"]}
        aliases = [group.name, *group.aliases, *(entries[by_key[k]]["name"] for k in own)]
        aliases += [a for k in own for a in entries[by_key[k]]["aliases"].values()]
        unique = list(dict.fromkeys(a for a in aliases if normalize(a) != normalize(group.name)))
        built.append((group, own, len(segment_ids), unique))
    built.sort(key=lambda item: (-item[2], item[0].name.lower()))

    characters, local_to_global = [], {}
    for number, (group, own, count, aliases) in enumerate(built, start=1):
        cid = f"ch{number:03d}"
        characters.append(
            Character(
                id=cid, name=group.name, aliases=aliases[:12], type=group.type,
                description=group.description, segment_count=count,
            )
        )
        for k in own:
            local_to_global[by_key[k]] = cid
    return characters, local_to_global


def _split_never_merge(
    own: list[str], entries: dict[str, dict], by_key: dict[str, str]
) -> tuple[list[str], list[MergedCharacter]]:
    """Still merged after the retry: keep the first of a forbidden pair in the
    group and split the other one off as its own character."""
    split_off: list[MergedCharacter] = []
    names = {k: normalize(entries[by_key[k]]["name"]) for k in own}
    for a, b in NEVER_MERGE:
        second = [k for k in own if b in names[k]]
        if second and any(a in names[k] for k in own):
            for k in second:
                entry = entries[by_key[k]]
                split_off.append(MergedCharacter(name=entry["name"], type=entry["type"], locals=[k]))
            own = [k for k in own if k not in second]
    return own, split_off


def apply_merge(
    segments: list[Segment], local_to_global: dict[str, str]
) -> list[list[SegmentCharacterRef]]:
    """Per segment, the characters as global refs; two local names of one
    character in a segment become one ref with the strongest presence."""
    result = []
    for segment in segments:
        refs: dict[str, SegmentCharacterRef] = {}
        for character in segment.characters:
            cid = local_to_global.get(normalize(character.name))
            if cid is None:
                continue
            ref = SegmentCharacterRef(
                id=cid, name=character.name, presence=character.presence,
                role=character.role, emotion=character.emotion,
            )
            old = refs.get(cid)
            if old is None:
                refs[cid] = ref
                continue
            refs[cid] = old.model_copy(
                update={
                    "presence": max(old.presence, ref.presence, key=PRESENCE_RANK.get),
                    "role": "main" if "main" in (old.role, ref.role) else "supporting",
                    "emotion": old.emotion or ref.emotion,
                }
            )
        result.append(list(refs.values()))
    return result
