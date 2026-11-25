"""Hand labels of context boundaries and the metrics that score a segmenter against them.

`write_sheet` writes reports/labels/<book>_sheet.md: one line per sentence with
an empty marker box, grouped by paragraph. A person marks where contexts start;
`read_sheet` turns the marks into reports/labels/<book>.json. The sheet holds
book text on purpose (it is for the person labelling) and lives in the
git-ignored reports/ folder, like the segment review files. Code never fills in
labels itself.

Boundaries are sentence indexes in reading order: boundary i means "a new
context starts at sentence i". Index 0 is never a boundary.
"""

import json
import re
from dataclasses import dataclass
from pathlib import Path

MARKS = {"S": "starts", "B": "embed_begin", "E": "embed_end"}
LINE_RE = re.compile(r"^\[([A-Za-z ]*)\]\s+(P\d+\.S\d+)\b")
TOLERANCE = 2

SHEET_HEAD = """# Context labels: {title}

Mark the box in front of a sentence with:

- `S`: a new context starts at this sentence (place, time, people present or action changes).
- `B`: an embedded passage (flashback, dream, letter, story told by a character) begins at this sentence.
- `E`: an embedded passage ends with this sentence (the text after it returns to the earlier context).

Several letters may share a box (`SB`). Leave every other box empty. The first
sentence of the book always starts a context; it needs no mark. Do not change
the sentence IDs. Then run `python -m backend.cli label-import <book file>`.

Book file sha256: {sha}
Sentence numbering: {numbering}

"""


def write_sheet(path: Path, title: str, sha: str, numbering: str, sentences: dict[str, dict]) -> None:
    lines = [SHEET_HEAD.format(title=title, sha=sha, numbering=numbering)]
    paragraph = None
    for sid, info in sentences.items():
        pid = sid.split(".")[0]
        if pid != paragraph:
            lines.append(f"\n## {pid}" + (f"  (chapter {info['chapter']})" if info.get("chapter") else ""))
            paragraph = pid
        lines.append(f"[ ] {sid}  {info['text']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def read_sheet(path: Path, known_ids: list[str]) -> dict:
    """Marks of a filled-in sheet. Raises ValueError on unknown IDs or marks."""
    found: dict[str, list[str]] = {name: [] for name in MARKS.values()}
    known = set(known_ids)
    head = path.read_text(encoding="utf-8")
    sha = re.search(r"Book file sha256: (\w+)", head)
    numbering = re.search(r"Sentence numbering: (\S+)", head)
    for number, line in enumerate(head.splitlines(), start=1):
        match = LINE_RE.match(line)
        if not match:
            continue
        marks, sid = match.group(1).replace(" ", "").upper(), match.group(2)
        if sid not in known:
            raise ValueError(f"line {number}: unknown sentence ID {sid}")
        for mark in marks:
            if mark not in MARKS:
                raise ValueError(f"line {number}: unknown mark {mark!r} (use S, B or E)")
            found[MARKS[mark]].append(sid)
    return {
        "sha": sha.group(1) if sha else None,
        "numbering": numbering.group(1) if numbering else None,
        **found,
    }


def gold_boundaries(gold: dict, order: dict[str, int]) -> set[int]:
    """Gold marks as boundaries: every start, every embedded begin, and the
    sentence after every embedded end (where the earlier context resumes)."""
    out = {order[sid] for sid in gold["starts"] + gold["embed_begin"] if sid in order}
    out |= {order[sid] + 1 for sid in gold["embed_end"] if sid in order and order[sid] + 1 < len(order)}
    return {b for b in out if b > 0}


def segment_boundaries(segments: list[dict], order: dict[str, int]) -> set[int]:
    """A result's boundaries: every segment start, and the sentence after a
    nested segment ends (its parent resumes there). Synthetic frames add
    nothing of their own: their edges are their first and last child's."""
    n = len(order)
    out = set()
    for s in segments:
        if s.get("synthetic"):
            continue
        out.add(order[s["start"]])
        if s.get("parent_id") and order[s["end"]] + 1 < n:
            out.add(order[s["end"]] + 1)
    return {b for b in out if b > 0}


@dataclass
class Score:
    precision: float
    recall: float
    f1: float
    pk: float
    windowdiff: float
    predicted: int
    gold: int


def match_within(pred: set[int], gold: set[int], tolerance: int = TOLERANCE) -> int:
    """One-to-one matches between predicted and gold boundaries at most
    `tolerance` sentences apart (greedy, nearest first)."""
    pairs = sorted((abs(p - g), p, g) for p in pred for g in gold if abs(p - g) <= tolerance)
    used_p, used_g, matched = set(), set(), 0
    for _, p, g in pairs:
        if p not in used_p and g not in used_g:
            used_p.add(p)
            used_g.add(g)
            matched += 1
    return matched


def _counts(boundaries: set[int], n: int) -> list[int]:
    """prefix[i] = number of boundaries at indexes <= i."""
    prefix, total = [], 0
    for i in range(n):
        total += i in boundaries
        prefix.append(total)
    return prefix


def pk_windowdiff(pred: set[int], gold: set[int], n: int) -> tuple[float, float]:
    """Pk (Beeferman et al.) and WindowDiff (Pevzner and Hearst), with k half
    the mean gold segment length. Lower is better; 0 is a perfect match."""
    if n < 2:
        return 0.0, 0.0
    k = max(1, round(n / (len(gold) + 1) / 2))
    pg, pp = _counts(gold, n), _counts(pred, n)
    windows = n - k
    if windows <= 0:
        return 0.0, 0.0
    pk_err = wd_err = 0
    for i in range(windows):
        g = pg[i + k] - pg[i]  # boundaries in (i, i + k]
        p = pp[i + k] - pp[i]
        pk_err += (g == 0) != (p == 0)
        wd_err += g != p
    return round(pk_err / windows, 4), round(wd_err / windows, 4)


def score(pred: set[int], gold: set[int], n: int, tolerance: int = TOLERANCE) -> Score:
    matched = match_within(pred, gold, tolerance)
    precision = matched / len(pred) if pred else 1.0
    recall = matched / len(gold) if gold else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    pk, wd = pk_windowdiff(pred, gold, n)
    return Score(round(precision, 4), round(recall, 4), round(f1, 4), pk, wd, len(pred), len(gold))


def identical_share(a: set[int], b: set[int]) -> float:
    """Run-to-run stability: boundaries both runs share, over all boundaries either has."""
    union = a | b
    return round(len(a & b) / len(union), 4) if union else 1.0


def map_by_text(ids: list[str], source: dict[str, dict], target: dict[str, dict]) -> list[str]:
    """Translate sentence IDs between two numberings of the same book by
    sentence text, walking forward so repeated sentences map in order."""
    target_items = list(target.items())
    out, position = [], 0
    for sid in ids:
        text = source[sid]["text"]
        for j in range(position, len(target_items)):
            if target_items[j][1]["text"] == text:
                out.append(target_items[j][0])
                position = j + 1
                break
    return out


def load_gold(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
