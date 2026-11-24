// Derived, read-only view of book.json used by all components.

import type { Book, Character, Segment, Storyline } from "./types";

export interface ChapterMark {
  index: number;
  title: string;
  position: number; // 0 to 1
}

export interface BookModel {
  book: Book;
  byId: Map<string, Segment>;
  characters: Map<string, Character>;
  storylines: Map<string, Storyline>;
  children: Map<string, Segment[]>;
  /** Extracted contexts in reading order (frames excluded): the previous / next order. */
  ordered: Segment[];
  /** Synthetic frame containers, with how many frames they sit inside. */
  frames: { segment: Segment; depth: number }[];
  chapters: ChapterMark[];
  /** How many real (non-frame) contexts contain this one: 0 = top level. */
  nestDepth: (segment: Segment) => number;
  /** The storyline lane a context is drawn in (a nested one sits above its parent). */
  laneOf: (segment: Segment) => string | null;
  chapterOf: (sentenceId: string) => ChapterMark | null;
}

export function sentenceKey(id: string): number {
  const match = /^P(\d+)\.S(\d+)$/.exec(id);
  return match ? Number(match[1]) * 1000 + Number(match[2]) : 0;
}

export function buildModel(book: Book): BookModel {
  const byId = new Map(book.segments.map((s) => [s.id, s]));
  const children = new Map<string, Segment[]>();
  for (const s of book.segments) {
    if (s.parent_id) children.set(s.parent_id, [...(children.get(s.parent_id) ?? []), s]);
  }
  for (const list of children.values()) list.sort((a, b) => a.position_start - b.position_start);

  const ancestors = (s: Segment): Segment[] => {
    const chain: Segment[] = [];
    let parent = s.parent_id ? byId.get(s.parent_id) : undefined;
    while (parent && chain.length < 8) {
      chain.push(parent);
      parent = parent.parent_id ? byId.get(parent.parent_id) : undefined;
    }
    return chain;
  };
  const nestDepth = (s: Segment) => ancestors(s).filter((a) => !a.synthetic).length;
  const laneOf = (s: Segment) => {
    const real = ancestors(s).filter((a) => !a.synthetic);
    return (real.length ? real[real.length - 1] : s).storyline_id;
  };

  const ordered = book.segments
    .filter((s) => !s.synthetic)
    .sort((a, b) => a.position_start - b.position_start || nestDepth(a) - nestDepth(b));
  const frames = book.segments
    .filter((s) => s.synthetic)
    .map((segment) => ({ segment, depth: ancestors(segment).filter((a) => a.synthetic).length }))
    .sort((a, b) => a.segment.position_start - b.segment.position_start);

  // Chapter positions: book.json gives a chapter's first sentence, segments give
  // sentence -> position anchors; interpolate between the two nearest anchors.
  const anchors = ordered
    .flatMap((s) => [
      [sentenceKey(s.start), s.position_start],
      [sentenceKey(s.end), s.position_end],
    ])
    .sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const positionOf = (key: number): number => {
    if (!anchors.length || key <= anchors[0][0]) return 0;
    for (let i = 1; i < anchors.length; i++) {
      const [k1, p1] = anchors[i];
      if (key <= k1) {
        const [k0, p0] = anchors[i - 1];
        return k1 === k0 ? p1 : p0 + ((key - k0) / (k1 - k0)) * (p1 - p0);
      }
    }
    return 1;
  };
  const chapters: ChapterMark[] = book.meta.chapters.map((c, i) => ({
    index: c.index,
    title: c.title?.replace(/_/g, "").trim() || `Chapter ${c.index}`,
    position: i === 0 ? 0 : positionOf(sentenceKey(c.first_sentence_id)),
  }));
  const chapterKeys = book.meta.chapters.map((c) => sentenceKey(c.first_sentence_id));
  const chapterOf = (sentenceId: string) => {
    const key = sentenceKey(sentenceId);
    let found: ChapterMark | null = null;
    chapterKeys.forEach((k, i) => {
      if (k <= key) found = chapters[i];
    });
    return found;
  };

  return {
    book,
    byId,
    characters: new Map(book.characters.map((c) => [c.id, c])),
    storylines: new Map(book.storylines.map((s) => [s.id, s])),
    children,
    ordered,
    frames,
    chapters,
    nestDepth,
    laneOf,
    chapterOf,
  };
}

/** Previous and next context in reading order (for a frame: around its start). */
export function neighbours(model: BookModel, segment: Segment): { prev: Segment | null; next: Segment | null } {
  const list = model.ordered;
  const index = list.indexOf(segment);
  if (index >= 0) return { prev: list[index - 1] ?? null, next: list[index + 1] ?? null };
  const nextIndex = list.findIndex((s) => s.position_start >= segment.position_start);
  if (nextIndex < 0) return { prev: list[list.length - 1] ?? null, next: null };
  return { prev: list[nextIndex - 1] ?? null, next: list[nextIndex] };
}
