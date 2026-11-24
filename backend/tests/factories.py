"""Small builders for Phase 3 tests: segments, characters, storylines."""

from backend.schemas import (
    BookSegment,
    Character,
    EmotionalLevel,
    ReaderFeeling,
    Segment,
    SegmentCharacter,
    SegmentCharacterRef,
    Storyline,
)


def segment(
    sid: str,
    start: float,
    end: float,
    intensity: int = 5,
    *,
    cls=BookSegment,
    characters=None,
    **fields,
):
    """A segment covering book positions start..end (0 to 1)."""
    defaults = dict(
        chunk_id=sid.split("-")[0],
        start="P0001.S1",
        end="P0001.S1",
        narrative_mode="scene",
        kind="scene",
        time_frame="present",
        title=f"Segment {sid}",
        summary=f"Summary of {sid}.",
        emotional_level=EmotionalLevel(intensity=intensity, valence=0, dominant_emotion="suspense"),
        reader_feeling=ReaderFeeling(primary="suspense", why="Because."),
        evidence_quote="a quote",
        confidence=0.9,
    )
    defaults.update(fields)
    return cls(id=sid, position_start=start, position_end=end, characters=characters or [], **defaults)


def local(name: str, presence: str = "on_scene", **kwargs) -> SegmentCharacter:
    return SegmentCharacter(name=name, presence=presence, **kwargs)


def ref(cid: str, presence: str = "on_scene") -> SegmentCharacterRef:
    return SegmentCharacterRef(id=cid, name=cid, presence=presence)


def plain(sid: str, start: float, end: float, **kwargs) -> Segment:
    return segment(sid, start, end, cls=Segment, **kwargs)


def character(cid: str, count: int, type: str = "character") -> Character:
    return Character(id=cid, name=f"Person {cid}", type=type, segment_count=count)


def storyline(sid: str, segment_ids: list[str]) -> Storyline:
    return Storyline(id=sid, name=f"Storyline {sid}", segment_ids=segment_ids)
