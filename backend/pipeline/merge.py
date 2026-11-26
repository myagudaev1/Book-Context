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

Engine gemini_hybrid replaces steps 2 and 3 (spec section 3.1): code proposes
candidate pairs of names, one Decision call answers "same person?" per pair,
code joins the accepted pairs with union-find (never two names that are both
on scene in one segment, never Rich Dad with Poor Dad), and one Haiku call
describes the 8 most frequent characters. If the Decision call fails, the
Sonnet path above runs instead.
"""

import json
import re
from collections import Counter

from pydantic import BaseModel, Field
from rapidfuzz import fuzz

from backend import llm
from backend.config import active_engine, active_words, render_prompt, threshold
from backend.pipeline.decisions import build_question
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
    if active_engine() == "gemini_hybrid":
        try:
            groups = await decide_groups(entries, segments)
        except llm.LLMError:
            llm.note_fallback("merge")  # blocked or failed: the Sonnet merge below
        else:
            # Descriptions are written separately (`describe_characters`), so the
            # pipeline can run that Haiku call next to the storyline stage.
            characters, local_to_global = build_characters(groups, entries, keys)
            return characters, segments, local_to_global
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


# ---------- engine gemini_hybrid: pairs in code, Decision per pair, union-find ----------

TITLE_WORDS = {
    "mr", "mrs", "ms", "miss", "dr", "sir", "lady", "lord", "the", "a", "an", "of", "and", "old", "young",
    "madame", "monsieur", "mademoiselle", "professor", "prof", "captain", "st", "de", "von", "van", "la", "le",
}  # fmt: skip
FUZZY_SAME = 85  # rapidfuzz ratio on normalized names
TYPE_GROUP = {"group": "group", "animal": "animal"}  # every other type is a person
DESCRIBED = 8  # characters that get a generated description
CO_SCENE_TOLERANCE = 0.1  # share of the rarer name's scenes that two names of one person may share
TOP_PAIRED = 30  # the most frequent names are all compared with each other: 30 * 29 / 2 = 435 pairs
SUMMARIES_PER_ENTRY = 2


def name_words(name: str) -> set[str]:
    """The words of a name that can identify someone (titles and articles dropped)."""
    return {w for w in normalize(name).split() if w not in TITLE_WORDS and len(w) > 1}


def _never_merge(names: list[str]) -> bool:
    return any(any(a in n for n in names) and any(b in n for n in names) for a, b in NEVER_MERGE)


def candidate_pairs(
    entries: dict[str, dict], on_scene: dict[str, set[str]] | None = None
) -> list[tuple[str, str]]:
    """Pairs of local names (normalized) worth asking about, same type group only:

    - by name: a shared name word, one name inside the other name or its
      aliases, or a fuzzy name similarity of at least 85;
    - by frequency: every pair among the TOP_PAIRED names with the most
      segments that are never on scene together (at most 435 pairs). Names
      with nothing in common can still be one person ("the creature" and "the
      dæmon", "Count von Kramm" and "the King"), and two names that share a
      scene cannot be.
    """
    on_scene = on_scene or {}
    top = set(sorted(entries, key=lambda n: -len(entries[n]["segments"]))[:TOP_PAIRED])
    norms = list(entries)
    words = {n: name_words(entries[n]["name"]) for n in norms}
    aliases = {n: set(entries[n]["aliases"]) for n in norms}
    pairs = []
    for i, a in enumerate(norms):
        for b in norms[i + 1 :]:
            if TYPE_GROUP.get(entries[a]["type"], "person") != TYPE_GROUP.get(entries[b]["type"], "person"):
                continue
            if _never_merge([a, b]):
                continue
            contained = (
                f" {a} " in f" {b} " or f" {b} " in f" {a} " or a in aliases[b] or b in aliases[a]
                or any(f" {a} " in f" {x} " for x in aliases[b]) or any(f" {b} " in f" {x} " for x in aliases[a])
            )
            frequent = a in top and b in top and not (on_scene.get(a, set()) & on_scene.get(b, set()))
            if words[a] & words[b] or contained or fuzz.ratio(a, b) >= FUZZY_SAME or frequent:
                pairs.append((a, b))
    return pairs


def _on_scene_segments(segments: list[Segment]) -> dict[str, set[str]]:
    seen: dict[str, set[str]] = {}
    for segment in segments:
        if segment.synthetic:
            continue
        for character in segment.characters:
            if character.presence == "on_scene":
                seen.setdefault(normalize(character.name), set()).add(segment.id)
    return seen


def _merge_input(entries: dict[str, dict], segments: list[Segment]) -> str:
    # Words lazy writes no summaries in the main run: the evidence sentence stands in.
    lazy = active_words() == "lazy"
    summary = {s.id: s.evidence_quote if lazy else s.summary for s in segments}
    lines = ["Names found in the book, one entry per line:"]
    for entry in entries.values():
        aliases = ", ".join(list(entry["aliases"].values())[:8]) or "none"
        firsts = " / ".join(summary[sid] for sid in entry["segments"][:SUMMARIES_PER_ENTRY] if sid in summary)
        lines.append(
            f"{_label(entry)}: name '{entry['name']}'; aliases: {aliases}; type: {entry['type']}; "
            f"appears in {len(entry['segments'])} segments; first appearances: {firsts or 'none'}"
        )
    return "\n".join(lines)


def _label(entry: dict) -> str:
    return "C" + entry["key"][1:]  # L012 -> C012


def join_pairs(
    scored: list[tuple[str, str, float]], entries: dict[str, dict], on_scene: dict[str, set[str]], cutoff: float
) -> list[list[str]]:
    """Union-find over the accepted pairs, most probable first. A join is
    refused for a NEVER_MERGE pair, and when the two clusters are on scene
    together too often: two people who share scenes are not one person.

    "Too often" is more than CO_SCENE_TOLERANCE of the rarer cluster's scenes.
    A single shared scene cannot be a hard veto, because the extractor now and
    then lists one person twice in a segment ("Victor" and "Frankenstein",
    "Creature" and "the creature"), and one such slip would keep a main
    character split in two for the whole book.
    Returns the clusters (lists of normalized names), in entry order."""
    parent = {norm: norm for norm in entries}
    members = {norm: [norm] for norm in entries}
    scenes = {norm: set(on_scene.get(norm, ())) for norm in entries}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, p in sorted(scored, key=lambda item: (-item[2], item[0], item[1])):
        if p <= cutoff:
            break
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        shared = len(scenes[ra] & scenes[rb])
        if shared > CO_SCENE_TOLERANCE * min(len(scenes[ra]), len(scenes[rb])):
            continue
        if _never_merge(members[ra] + members[rb]):
            continue
        parent[rb] = ra
        members[ra] += members.pop(rb)
        scenes[ra] |= scenes.pop(rb)
    return [members[norm] for norm in entries if norm in members]


def _cluster_name(cluster: list[str], entries: dict[str, dict]) -> str:
    """The canonical name of a cluster is the name used in the most segments
    (ties: the shorter name), so "Poor Dad" stays "Poor Dad" and is not renamed
    after a rarer description of the same person. A generic "Narrator" only
    wins when the cluster has no other name."""
    named = [norm for norm in cluster if norm not in GENERIC_NAMES] or cluster
    best = min(named, key=lambda norm: (-len(entries[norm]["segments"]), len(entries[norm]["name"]), norm))
    return entries[best]["name"]


async def decide_groups(entries: dict[str, dict], segments: list[Segment]) -> list[MergedCharacter]:
    """One Decision call (split automatically above 1,000 pairs), then union-find."""
    on_scene = _on_scene_segments(segments)
    pairs = candidate_pairs(entries, on_scene)
    scored: list[tuple[str, str, float]] = []
    if pairs:
        questions = [
            build_question(
                "decision_merge", "same", f"p{n}",
                a=_label(entries[a]), name_a=entries[a]["name"], b=_label(entries[b]), name_b=entries[b]["name"],
            )
            for n, (a, b) in enumerate(pairs)
        ]
        answers = (await llm.decide("merge", _merge_input(entries, segments), questions)).answers
        scored = [(a, b, answers[f"p{n}"].p_yes) for n, (a, b) in enumerate(pairs)]
    clusters = join_pairs(scored, entries, on_scene, threshold("same_character"))
    groups = []
    for cluster in clusters:
        types = Counter()
        for norm in cluster:
            types.update(entries[norm]["types"])  # how often each type was seen for these names
        name = _cluster_name(cluster, entries)
        groups.append(
            MergedCharacter(
                name=name,
                # "narrator" only when most mentions say so: a character who tells
                # one story inside the book (a letter, a told tale) stays a character.
                type="narrator" if types["narrator"] * 2 >= sum(types.values()) else _main_type(types),
                locals=[entries[norm]["key"] for norm in cluster],
            )
        )
    return groups


def _main_type(types: Counter) -> str:
    rest = Counter({t: n for t, n in types.items() if t != "narrator"})
    return rest.most_common(1)[0][0] if rest else "narrator"


class CharacterDescription(BaseModel):
    id: str
    description: str = Field(default="", max_length=400)


class DescriptionReply(BaseModel):
    items: list[CharacterDescription]


async def describe_characters(
    characters: list[Character],
    local_to_global: dict[str, str],
    segments: list[Segment],
    title: str,
    profile: str,
) -> list[Character]:
    """One Haiku call describes the 8 characters with the most segments; the
    others keep their (empty) description. A failed call changes nothing.
    `segments` are the narrator-resolved segments `merge_characters` returned.

    The evidence for a character is the summaries of segments where they are
    on scene, never of segments that only mention them: a summary of a scene
    someone is merely talked about in describes other people's actions. A
    character who is never on scene gets no description."""
    top = [c for c in characters[:DESCRIBED] if not c.description]  # ordered by segment count
    if not top:
        return characters
    entries = local_entries(segments)
    summary = {s.id: s.summary for s in segments}
    on_scene = _on_scene_segments(segments)
    appears: dict[str, list[str]] = {}
    for norm, cid in local_to_global.items():
        if norm in entries:
            appears.setdefault(cid, []).extend(on_scene.get(norm, ()))
    order = {s.id: n for n, s in enumerate(segments)}
    people = []
    for c in top:
        ids = sorted(set(appears.get(c.id, [])), key=lambda sid: order.get(sid, 0))
        if not ids:
            continue  # only ever mentioned: nothing reliable to describe them by
        step = max(1, len(ids) // 4)
        shown = [summary[sid] for sid in ids[::step][:4] if sid in summary]
        people.append(
            json.dumps(
                {"id": c.id, "name": c.name, "aliases": c.aliases[:6], "type": c.type,
                 "passages": c.segment_count, "summaries": shown},
                ensure_ascii=False,
            )
        )
    if not people:
        return characters
    messages = render_prompt("describe_characters", title=title, profile=profile, people="\n".join(people))
    try:
        reply = await llm.call("describe", "cheap", messages, DescriptionReply)
    except llm.LLMError:
        return characters
    described = {item.id: " ".join(item.description.split()) for item in reply.items}
    return [c.model_copy(update={"description": described.get(c.id, "")}) if c in top else c for c in characters]
