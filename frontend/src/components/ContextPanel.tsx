import { useEffect, useRef, useState } from "react";
import { api, errorMessage } from "../api";
import { emotionLabel, emotionTint } from "../emotions";
import { capitalize, count, displayName, listName, frameTitle, intensityWord, moodWord, shortChapter, type ProfileLabels } from "../labels";
import { neighbours, type BookModel } from "../model";
import type { Segment, SegmentCharacter, SegmentWords, TextSentence } from "../types";
import { EmotionChip, EmotionDot, EmptyState, ErrorState, InfoTip, Label, Skeleton } from "./ui";

interface Props {
  model: BookModel;
  bookId: string;
  labels: ProfileLabels;
  segment: Segment | null;
  onSelect: (id: string | null) => void;
}

const TEXT_STEP = 300; // sentences shown before "show more"
const PANEL = "sticky top-4 flex h-[calc(100vh-2rem)] flex-col rounded-xl border border-line bg-card";

export function ContextPanel({ model, bookId, labels, segment, onSelect }: Props) {
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => {
    body.current?.scrollTo({ top: 0 });
  }, [segment?.id]);

  if (!segment) {
    return (
      <aside aria-label="About this book" className={PANEL}>
        <div className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
          <BookOverview model={model} labels={labels} onSelect={onSelect} />
        </div>
      </aside>
    );
  }

  const { prev, next } = neighbours(model, segment);
  const index = model.ordered.indexOf(segment);
  const parent = segment.parent_id ? model.byId.get(segment.parent_id) : undefined;
  const chapter = model.chapterOf(segment.start);
  const thread = segment.storyline_id ? model.storylines.get(segment.storyline_id) : undefined;
  const Noun = capitalize(labels.scene);

  const topLine = segment.synthetic
    ? [frameTitle(segment)]
    : [
        `${Noun} ${index + 1} of ${model.ordered.length}`,
        chapter ? shortChapter(chapter.title, chapter.index) : null,
        thread ? `${capitalize(labels.thread)}: ${thread.name}` : null,
      ].filter((x): x is string => Boolean(x));

  return (
    <aside aria-label={`${Noun} details`} className={PANEL}>
      <div className="border-b border-line px-4 py-2.5">
        <div className="flex items-start gap-2">
          <p className="min-w-0 flex-1 pt-1 text-xs leading-snug text-muted">{topLine.join(" · ")}</p>
          <div className="flex shrink-0 items-center">
            <NavButton label={`Previous ${labels.scene} (left arrow)`} disabled={!prev} onClick={() => prev && onSelect(prev.id)}>
              ←
            </NavButton>
            <NavButton label={`Next ${labels.scene} (right arrow)`} disabled={!next} onClick={() => next && onSelect(next.id)}>
              →
            </NavButton>
            <NavButton label="Close and show the book overview (Esc)" onClick={() => onSelect(null)}>
              ✕
            </NavButton>
          </div>
        </div>
        {parent && (
          <p className="mt-1 truncate text-xs text-muted">
            Inside:{" "}
            <button type="button" onClick={() => onSelect(parent.id)} className="font-medium text-ink underline decoration-line underline-offset-2 hover:decoration-ink">
              {parent.synthetic ? frameTitle(parent) : parent.title}
            </button>
          </p>
        )}
      </div>
      <div ref={body} className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {segment.synthetic ? (
          <FrameView model={model} segment={segment} labels={labels} onSelect={onSelect} />
        ) : (
          <SceneView model={model} bookId={bookId} segment={segment} labels={labels} />
        )}
      </div>
    </aside>
  );
}

function NavButton({ label, disabled, onClick, children }: { label: string; disabled?: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      disabled={disabled}
      onClick={onClick}
      className="flex h-7 w-7 items-center justify-center rounded-md text-sm text-ink2 hover:bg-wash hover:text-ink disabled:opacity-30 disabled:hover:bg-transparent"
    >
      {children}
    </button>
  );
}

function SceneLink({ segment, detail, onSelect }: { segment: Segment; detail?: string; onSelect: (id: string) => void }) {
  return (
    <button
      type="button"
      onClick={() => onSelect(segment.id)}
      className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[13px] text-ink hover:bg-wash"
    >
      <EmotionDot emotion={segment.reader_feeling.primary} />
      <span className="min-w-0 flex-1 truncate">{segment.title}</span>
      {detail && <span className="shrink-0 text-xs text-muted">{detail}</span>}
    </button>
  );
}

function Section({ title, info, children }: { title: string; info?: string; children: React.ReactNode }) {
  return (
    <section className="mt-5 border-t border-line pt-4">
      <div className="flex items-center gap-1.5">
        <Label>{title}</Label>
        {info && <InfoTip text={info} align="right" />}
      </div>
      <div className="mt-2.5">{children}</div>
    </section>
  );
}

// ---------- nothing selected: the book at a glance ----------

function BookOverview({ model, labels, onSelect }: { model: BookModel; labels: ProfileLabels; onSelect: (id: string) => void }) {
  const { book } = model;
  const people = [...book.characters].sort((a, b) => b.segment_count - a.segment_count).slice(0, 5);
  const intense = [...model.ordered]
    .sort((a, b) => b.emotional_level.intensity - a.emotional_level.intensity || a.position_start - b.position_start)
    .slice(0, 3);

  return (
    <>
      <div className="flex items-center gap-1.5">
        <h2 className="font-serif text-[22px] leading-tight text-ink">About this book</h2>
        <InfoTip text={`A quick summary. Click any block on the left to open a ${labels.scene} and see it in detail.`} align="right" />
      </div>
      {book.trailer.logline && <p className="mt-3 font-serif text-[16px] leading-relaxed text-ink2">{book.trailer.logline}</p>}

      <Section title={`Main ${labels.people.toLowerCase()}`}>
        {people.length === 0 ? (
          <p className="text-[13px] text-muted">No {labels.people.toLowerCase()} found.</p>
        ) : (
          <ul className="space-y-1.5">
            {people.map((c) => (
              <li key={c.id} className="flex items-baseline gap-2 text-[13px]" title={c.description}>
                <span className="min-w-0 flex-1 truncate font-medium text-ink">{listName(c.name)}</span>
                <span className="shrink-0 text-xs text-muted">in {count(c.segment_count, labels.scene, labels.scenes)}</span>
              </li>
            ))}
          </ul>
        )}
      </Section>

      <Section title={`Most intense ${labels.scenes}`}>
        <ul className="-mx-2">
          {intense.map((s) => (
            <li key={s.id}>
              <SceneLink segment={s} detail={intensityWord(s.emotional_level.intensity)} onSelect={onSelect} />
            </li>
          ))}
        </ul>
      </Section>

      <p className="mt-6 rounded-lg bg-wash/70 px-3 py-2.5 text-[13px] leading-relaxed text-ink2">
        Click any block on the left to open a {labels.scene}. Use the ← → keys to move through the book.
      </p>
    </>
  );
}

// ---------- a story told by a character ----------

function FrameView({ model, segment, labels, onSelect }: { model: BookModel; segment: Segment; labels: ProfileLabels; onSelect: (id: string) => void }) {
  const inside = model.children.get(segment.id) ?? [];
  return (
    <>
      <h2 className="font-serif text-[22px] leading-tight text-ink">{frameTitle(segment)}</h2>
      <p className="mt-2 text-sm leading-relaxed text-ink2">
        Part of the book is told by {displayName(segment.narrator)} rather than the main narrator. These are the {labels.scenes} in it.
      </p>
      <Section title={`${count(inside.length, labels.scene, labels.scenes)} in this story`}>
        {inside.length === 0 ? (
          <EmptyState title={`No ${labels.scenes} inside`} />
        ) : (
          <ul className="-mx-2">
            {inside.map((child) => (
              <li key={child.id}>
                <SceneLink segment={child} detail={child.synthetic ? undefined : intensityWord(child.emotional_level.intensity)} onSelect={onSelect} />
              </li>
            ))}
          </ul>
        )}
      </Section>
    </>
  );
}

// ---------- one scene ----------

// Words lazy: title, summary and "why" are written on the first open, then kept here for the session.
const wordsCache = new Map<string, SegmentWords>();

function useSegmentWords(bookId: string, segment: Segment): { words: SegmentWords | null; loading: boolean; failed: boolean } {
  const key = `${bookId}:${segment.id}`;
  const [state, setState] = useState<{ key: string; words: SegmentWords | null; failed: boolean }>({ key, words: wordsCache.get(key) ?? null, failed: false });
  useEffect(() => {
    if (!segment.words_pending || wordsCache.has(key)) {
      setState({ key, words: wordsCache.get(key) ?? null, failed: false });
      return;
    }
    let live = true;
    setState({ key, words: null, failed: false });
    api
      .words(bookId, segment.id)
      .then((w) => {
        wordsCache.set(key, w);
        if (live) setState({ key, words: w, failed: false });
      })
      .catch(() => live && setState({ key, words: null, failed: true }));
    return () => {
      live = false;
    };
  }, [bookId, segment.id, segment.words_pending, key]);
  const current = state.key === key ? state : { words: wordsCache.get(key) ?? null, failed: false };
  return { words: current.words, loading: Boolean(segment.words_pending) && !current.words && !current.failed, failed: current.failed };
}

function SceneView({ model, bookId, segment, labels }: { model: BookModel; bookId: string; segment: Segment; labels: ProfileLabels }) {
  const level = segment.emotional_level;
  const { words, loading, failed } = useSegmentWords(bookId, segment);
  const title = words?.title ?? segment.title;
  const summary = words?.summary ?? segment.summary;
  const feeling = words ? { ...segment.reader_feeling, why: words.why } : segment.reader_feeling;
  const present = segment.characters.filter((c) => c.presence === "on_scene");
  const elsewhere = segment.characters.filter((c) => c.presence !== "on_scene");
  const nameOf = (c: SegmentCharacter) => listName(model.characters.get(c.id)?.name ?? c.name);
  const quote = segment.quote_found ? segment.evidence_quote : "";

  return (
    <>
      <h2 className="font-serif text-[22px] leading-tight text-ink">{title}</h2>
      {loading ? (
        <div className="mt-2 space-y-1.5" aria-label="Writing the summary">
          <Skeleton className="h-3.5 w-full" />
          <Skeleton className="h-3.5 w-2/3" />
        </div>
      ) : (
        summary && <p className="mt-2 text-sm leading-relaxed text-ink2">{summary}</p>
      )}
      {failed && <p className="mt-2 text-xs text-muted">The summary could not be written right now.</p>}

      <Section title={labels.people} info={`Who is physically there, and what each of them feels. Coloured dot = their own emotion.`}>
        {present.length === 0 ? (
          <p className="text-[13px] text-ink2">No one is physically present in this {labels.scene}.</p>
        ) : (
          <ul className="flex flex-wrap gap-1.5">
            {present.map((c, i) => (
              <li key={`${c.id}-${i}`}>
                <CharacterChip name={nameOf(c)} character={c} description={model.characters.get(c.id)?.description} />
              </li>
            ))}
          </ul>
        )}
        {elsewhere.length > 0 && (
          <p className="mt-2.5 text-xs leading-relaxed text-muted">
            Also mentioned: {[...new Set(elsewhere.map(nameOf))].join(", ")}
          </p>
        )}
      </Section>

      <Section title="What the reader feels" info="How reading this part is likely to make you feel. This can differ from what the characters feel.">
        <div className="flex flex-wrap items-center gap-2">
          <EmotionChip emotion={feeling.primary} strong />
          {feeling.secondary && (
            <>
              <span className="text-xs text-muted">and</span>
              <EmotionChip emotion={feeling.secondary} />
            </>
          )}
        </div>
        {loading ? <Skeleton className="mt-2.5 h-3.5 w-4/5" /> : <p className="mt-2.5 text-sm leading-relaxed text-ink">{feeling.why}</p>}
      </Section>

      <Section title="Emotional level" info="Emotional intensity: how strongly charged this part is, from calm to very strong. Mood: how dark or bright it feels.">
        <div className="space-y-3.5 text-[13px]">
          <div>
            <div className="flex items-baseline justify-between">
              <span className="text-ink2">Emotional intensity</span>
              <span className="font-medium text-ink">
                {capitalize(intensityWord(level.intensity))} <span className="text-[11px] font-normal tabular-nums text-muted">{level.intensity}/10</span>
              </span>
            </div>
            <div role="img" aria-label={`Emotional intensity ${level.intensity} of 10`} className="mt-1.5 flex gap-[3px]">
              {Array.from({ length: 10 }, (_, i) => (
                <span key={i} className={`h-2.5 flex-1 rounded-[2px] ${i < level.intensity ? "bg-ink" : "bg-line"}`} />
              ))}
            </div>
          </div>
          <div>
            <div className="flex items-baseline justify-between">
              <span className="text-ink2">Mood</span>
              <span className="font-medium text-ink">
                {capitalize(moodWord(level.valence))}{" "}
                <span className="text-[11px] font-normal tabular-nums text-muted">
                  {level.valence > 0 ? "+" : ""}
                  {level.valence}
                </span>
              </span>
            </div>
            <MoodScale value={level.valence} />
          </div>
        </div>
      </Section>

      {quote && (
        <Section title="Evidence from the text">
          <blockquote className="border-l-[3px] pl-3.5 font-serif text-[16px] italic leading-relaxed text-ink" style={{ borderColor: emotionTint(feeling.primary, 0.9) }}>
            “{quote}”
          </blockquote>
        </Section>
      )}

      <Section title="The original text">
        <SceneText key={segment.id} bookId={bookId} segment={segment} quote={quote} noun={labels.scene} />
      </Section>
    </>
  );
}

function MoodScale({ value }: { value: number }) {
  const at = ((value + 5) / 10) * 100;
  return (
    <div role="img" aria-label={`Mood ${moodWord(value)}`} className="mt-1.5">
      <div className="relative h-3">
        <span className="absolute inset-x-0 top-[3px] h-1.5 rounded-full" style={{ background: "linear-gradient(90deg, #3a3833, #c9c5ba 50%, #f2d27a)" }} />
        <span className="absolute top-0 h-3 w-3 -translate-x-1/2 rounded-full border-2 border-card bg-ink shadow" style={{ left: `${at}%` }} />
      </div>
      <div className="mt-0.5 flex justify-between text-[11px] text-muted">
        <span>dark</span>
        <span>bright</span>
      </div>
    </div>
  );
}

function CharacterChip({ name, character, description }: { name: string; character: SegmentCharacter; description?: string }) {
  return (
    <span
      title={description}
      className={`inline-flex items-center gap-1.5 rounded-full border border-ink/15 bg-wash px-2.5 py-1 text-[13px] leading-none text-ink ${
        character.role === "main" ? "font-semibold" : "font-medium"
      }`}
    >
      {name}
      {character.emotion && (
        <span className="flex items-center gap-1 border-l border-ink/15 pl-1.5 text-[11px] font-normal text-ink2">
          <EmotionDot emotion={character.emotion} size={8} />
          {emotionLabel(character.emotion).toLowerCase()}
        </span>
      )}
    </span>
  );
}

// ---------- original text ----------

const normalize = (text: string) => text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();

/** IDs of the sentences that contain the evidence quote (it may span two or more). */
function quoteSentences(sentences: TextSentence[], quote: string): Set<string> {
  const target = normalize(quote);
  if (!target) return new Set();
  let joined = "";
  const spans: { id: string; from: number; to: number }[] = [];
  for (const s of sentences) {
    if (!s.in_range) continue;
    const from = joined.length;
    joined += normalize(s.text) + " ";
    spans.push({ id: s.id, from, to: joined.length });
  }
  // Exact match first, then the first words of the quote (quotes can be lightly trimmed).
  const probes = [target, target.split(" ").slice(0, 6).join(" ")];
  for (const probe of probes) {
    const at = joined.indexOf(probe);
    if (at >= 0) {
      const end = at + probe.length;
      return new Set(spans.filter((s) => s.to > at && s.from < end).map((s) => s.id));
    }
  }
  return new Set();
}

function SceneText({ bookId, segment, quote, noun }: { bookId: string; segment: Segment; quote: string; noun: string }) {
  const [sentences, setSentences] = useState<TextSentence[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [limit, setLimit] = useState(TEXT_STEP);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    setSentences(null);
    setError(null);
    api
      .text(bookId, segment.start, segment.end, controller.signal)
      .then((reply) => setSentences(reply.sentences))
      .catch((err) => {
        if (!controller.signal.aborted) setError(errorMessage(err));
      });
    return () => controller.abort();
  }, [bookId, segment.start, segment.end, attempt]);

  if (error) {
    return (
      <ErrorState
        title="The text could not be loaded"
        message={error}
        action={
          <button type="button" className="text-[13px] font-medium underline underline-offset-2" onClick={() => setAttempt((n) => n + 1)}>
            Try again
          </button>
        }
      />
    );
  }
  if (!sentences) {
    return (
      <div className="space-y-2" aria-label="Loading the text">
        <Skeleton className="h-3.5 w-full" />
        <Skeleton className="h-3.5 w-[92%]" />
        <Skeleton className="h-3.5 w-[97%]" />
        <Skeleton className="h-3.5 w-[60%]" />
      </div>
    );
  }
  if (sentences.length === 0) return <p className="text-[13px] text-muted">No text for this {noun}.</p>;

  const highlighted = quote ? quoteSentences(sentences, quote) : new Set<string>();

  // Show up to `limit` of the scene's own sentences; the rest waits behind "show more".
  const total = sentences.filter((s) => s.in_range).length;
  let seen = 0;
  const shown: TextSentence[] = [];
  for (const s of sentences) {
    if (s.in_range) seen++;
    if (total > limit && seen > limit) break;
    shown.push(s);
  }
  const paragraphs: TextSentence[][] = [];
  for (const s of shown) {
    const last = paragraphs[paragraphs.length - 1];
    if (last && last[0].paragraph === s.paragraph) last.push(s);
    else paragraphs.push([s]);
  }
  const tint = emotionTint(segment.reader_feeling.primary, 0.28);

  return (
    <>
      <p className="mb-2.5 text-[11px] leading-relaxed text-muted">
        {highlighted.size > 0 && (
          <>
            <span aria-hidden className="mr-1 inline-block h-2.5 w-4 rounded-[2px] align-[-1px]" style={{ background: tint }} />
            Highlighted: the line quoted above.{" "}
          </>
        )}
        Grey: the text just before and after this {noun}.
      </p>
      <div className="space-y-2.5 font-serif text-[15px] leading-[1.65]">
        {paragraphs.map((paragraph) => (
          <p key={paragraph[0].paragraph}>
            {paragraph.map((s) =>
              !s.in_range ? (
                <span key={s.id} className="text-muted/80">
                  {s.text}{" "}
                </span>
              ) : highlighted.has(s.id) ? (
                <mark key={s.id} className="rounded-[2px] box-decoration-clone px-px text-ink" style={{ background: tint }}>
                  {s.text}{" "}
                </mark>
              ) : (
                <span key={s.id} className="text-ink">
                  {s.text}{" "}
                </span>
              ),
            )}
          </p>
        ))}
      </div>
      {total > limit && (
        <button
          type="button"
          onClick={() => setLimit((n) => n + TEXT_STEP)}
          className="mt-3 w-full rounded-lg border border-line px-3 py-2 text-[13px] font-medium text-ink hover:bg-wash"
        >
          Show more ({total - limit} more {total - limit === 1 ? "sentence" : "sentences"})
        </button>
      )}
    </>
  );
}
