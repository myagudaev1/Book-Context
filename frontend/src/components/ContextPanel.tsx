import { useEffect, useRef, useState } from "react";
import { api, errorMessage } from "../api";
import { emotionLabel, emotionTint } from "../emotions";
import { displayName, percent, signed, words, type ProfileLabels } from "../labels";
import { neighbours, type BookModel } from "../model";
import type { Presence, Segment, SegmentCharacter, TextSentence } from "../types";
import { EmotionChip, EmotionDot, EmptyState, ErrorState, Label, Skeleton } from "./ui";

interface Props {
  model: BookModel;
  bookId: string;
  labels: ProfileLabels;
  segment: Segment | null;
  onSelect: (id: string | null) => void;
}

const TEXT_STEP = 300; // sentences shown before "show more"

export function ContextPanel({ model, bookId, labels, segment, onSelect }: Props) {
  const body = useRef<HTMLDivElement>(null);
  useEffect(() => {
    body.current?.scrollTo({ top: 0 });
  }, [segment?.id]);

  if (!segment) {
    return (
      <aside aria-label="Context details" className="sticky top-4 flex h-[calc(100vh-2rem)] flex-col items-center justify-center rounded-xl border border-dashed border-ink2/30 px-8 text-center">
        <p className="font-serif text-lg text-ink2">Pick a context</p>
        <p className="mt-1.5 text-[13px] leading-relaxed text-muted">
          Click any block in the lanes or a dot on the arc to see its emotional level, the{" "}
          {labels.people.toLowerCase()} in it, what the reader feels, and the original text.
        </p>
      </aside>
    );
  }

  const { prev, next } = neighbours(model, segment);
  const index = model.ordered.indexOf(segment);

  return (
    <aside aria-label="Context details" className="sticky top-4 flex h-[calc(100vh-2rem)] flex-col rounded-xl border border-line bg-card">
      <div className="flex items-center gap-1 border-b border-line px-3 py-2">
        <NavButton label="Previous context (left arrow)" disabled={!prev} onClick={() => prev && onSelect(prev.id)}>
          ←
        </NavButton>
        <NavButton label="Next context (right arrow)" disabled={!next} onClick={() => next && onSelect(next.id)}>
          →
        </NavButton>
        <span className="ml-1.5 text-xs tabular-nums text-muted">
          {index >= 0 ? `Context ${index + 1} of ${model.ordered.length}` : "Frame story"}
        </span>
        <span className="ml-auto" />
        <NavButton label="Close (Esc)" onClick={() => onSelect(null)}>
          ✕
        </NavButton>
      </div>
      <div ref={body} className="min-h-0 flex-1 overflow-y-auto px-5 py-4">
        {segment.synthetic ? (
          <FrameView model={model} segment={segment} labels={labels} onSelect={onSelect} />
        ) : (
          <SegmentView model={model} bookId={bookId} segment={segment} labels={labels} onSelect={onSelect} />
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

function spanText(model: BookModel, segment: Segment): string {
  const from = percent(segment.position_start);
  const to = percent(segment.position_end);
  const first = model.chapterOf(segment.start);
  const last = model.chapterOf(segment.end);
  const where = from === to ? `${from} into the book` : `${from} to ${to} of the book`;
  if (!first) return where;
  const chapter = (title: string, index: number) => (/^\d+$/.test(title) ? `Chapter ${title}` : title || `Chapter ${index}`);
  return first === last || !last
    ? `${where} · ${chapter(first.title, first.index)}`
    : `${where} · ${chapter(first.title, first.index)} to ${chapter(last.title, last.index)}`;
}

function Facts({ rows }: { rows: [string, React.ReactNode][] }) {
  return (
    <dl className="mt-3 grid grid-cols-[84px_1fr] gap-x-3 gap-y-1.5 text-[13px]">
      {rows.map(([name, value]) => (
        <div key={name} className="contents">
          <dt className="text-muted">{name}</dt>
          <dd className="min-w-0 text-ink">{value}</dd>
        </div>
      ))}
    </dl>
  );
}

function ContextLink({ segment, onSelect }: { segment: Segment; onSelect: (id: string) => void }) {
  return (
    <button
      type="button"
      onClick={() => onSelect(segment.id)}
      className="flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-[13px] text-ink hover:bg-wash"
    >
      {segment.synthetic ? (
        <span aria-hidden className="h-[6px] w-2.5 shrink-0 rounded-t-[2px] border-x border-t border-ink2" />
      ) : (
        <EmotionDot emotion={segment.reader_feeling.primary} />
      )}
      <span className="min-w-0 flex-1 truncate">{segment.title}</span>
      <span className="shrink-0 text-xs tabular-nums text-muted">{percent(segment.position_start)}</span>
    </button>
  );
}

// ---------- synthetic frame ----------

function FrameView({ model, segment, labels, onSelect }: { model: BookModel; segment: Segment; labels: ProfileLabels; onSelect: (id: string) => void }) {
  const inside = model.children.get(segment.id) ?? [];
  const parent = segment.parent_id ? model.byId.get(segment.parent_id) : undefined;
  return (
    <>
      <p className="text-xs font-medium text-muted">Story within the story</p>
      <h2 className="mt-1 font-serif text-[22px] leading-tight text-ink">{segment.title}</h2>
      <p className="mt-2 text-[13px] leading-relaxed text-ink2">
        A stretch of the book told by one of its {labels.people.toLowerCase()}. It groups the contexts below; open one to read it.
      </p>
      <Facts
        rows={[
          ["Told by", displayName(segment.narrator)],
          ["Span", spanText(model, segment)],
          ...(parent ? ([["Inside", <div key="p" className="-mx-2 -my-1.5"><ContextLink segment={parent} onSelect={onSelect} /></div>]] as [string, React.ReactNode][]) : []),
        ]}
      />
      <div className="mt-5">
        <Label>
          {inside.length} {inside.length === 1 ? "context" : "contexts"} inside
        </Label>
        {inside.length === 0 ? (
          <EmptyState title="No contexts inside this frame" />
        ) : (
          <ul className="-mx-2 mt-1.5">
            {inside.map((child) => (
              <li key={child.id}>
                <ContextLink segment={child} onSelect={onSelect} />
              </li>
            ))}
          </ul>
        )}
      </div>
    </>
  );
}

// ---------- a real context ----------

function SegmentView({ model, bookId, segment, labels, onSelect }: { model: BookModel; bookId: string; segment: Segment; labels: ProfileLabels; onSelect: (id: string) => void }) {
  const parent = segment.parent_id ? model.byId.get(segment.parent_id) : undefined;
  const nested = model.children.get(segment.id) ?? [];
  const storyline = segment.storyline_id ? model.storylines.get(segment.storyline_id) : undefined;
  const secondary = segment.secondary_storyline_id ? model.storylines.get(segment.secondary_storyline_id) : undefined;
  const level = segment.emotional_level;
  const feeling = segment.reader_feeling;

  const rows: [string, React.ReactNode][] = [
    ["Kind", <span key="k" className="capitalize">{words(segment.kind)}</span>],
    ["Told as", <span key="m" className="capitalize">{segment.narrative_mode}</span>],
    ["Time", <span key="t" className="capitalize">{segment.time_frame}</span>],
    ["Place", segment.location ?? <span className="text-muted">Not stated</span>],
    [labels.storyline, storyline ? storyline.name + (secondary ? `, also ${secondary.name}` : "") : <span className="text-muted">None</span>],
    ["Where", spanText(model, segment)],
  ];

  return (
    <>
      <h2 className="font-serif text-[22px] leading-tight text-ink">{segment.title}</h2>
      <p className="mt-2 text-sm leading-relaxed text-ink2">{segment.summary}</p>
      <Facts rows={rows} />

      {(parent || nested.length > 0) && (
        <div className="mt-3 rounded-lg bg-wash/70 px-2 py-2">
          {parent && (
            <>
              <p className="px-2 text-xs text-muted">{parent.synthetic ? "Part of the story" : "Nested inside"}</p>
              <ContextLink segment={parent} onSelect={onSelect} />
            </>
          )}
          {nested.length > 0 && (
            <>
              <p className={`px-2 text-xs text-muted ${parent ? "mt-1.5" : ""}`}>Contains</p>
              {nested.map((child) => (
                <ContextLink key={child.id} segment={child} onSelect={onSelect} />
              ))}
            </>
          )}
        </div>
      )}

      <Section title="Emotional level">
        <div className="grid grid-cols-[84px_1fr_44px] items-center gap-x-3 gap-y-2.5 text-[13px]">
          <span className="text-muted">Intensity</span>
          <div role="img" aria-label={`Intensity ${level.intensity} of 10`} className="flex gap-[3px]">
            {Array.from({ length: 10 }, (_, i) => (
              <span key={i} className={`h-2.5 flex-1 rounded-[2px] ${i < level.intensity ? "bg-ink" : "bg-line"}`} />
            ))}
          </div>
          <span className="text-right font-medium tabular-nums text-ink">{level.intensity} / 10</span>

          <span className="text-muted">Valence</span>
          <ValenceScale value={level.valence} />
          <span className="text-right font-medium tabular-nums text-ink">{signed(level.valence)}</span>

          <span className="text-muted">In the text</span>
          <div className="col-span-2">
            <EmotionChip emotion={level.dominant_emotion} />
          </div>
        </div>
      </Section>

      <Section title="What the reader feels">
        <div className="flex flex-wrap items-center gap-2">
          <EmotionChip emotion={feeling.primary} strong />
          {feeling.secondary && (
            <>
              <span className="text-xs text-muted">and</span>
              <EmotionChip emotion={feeling.secondary} />
            </>
          )}
        </div>
        <p className="mt-2 text-sm leading-relaxed text-ink2">{feeling.why}</p>
      </Section>

      <Section title={labels.people}>
        {segment.characters.length === 0 ? (
          <p className="text-[13px] text-muted">No {labels.people.toLowerCase()} in this context.</p>
        ) : (
          <>
            <ul className="flex flex-wrap gap-1.5">
              {[...segment.characters]
                .sort((a, b) => PRESENCE_ORDER.indexOf(a.presence) - PRESENCE_ORDER.indexOf(b.presence))
                .map((c, i) => (
                  <li key={`${c.id}-${i}`}>
                    <CharacterChip character={c} model={model} />
                  </li>
                ))}
            </ul>
            <p className="mt-2.5 flex flex-wrap gap-x-3.5 gap-y-1 text-[11px] text-muted">
              {PRESENCE_ORDER.filter((p) => segment.characters.some((c) => c.presence === p)).map((p) => (
                <span key={p} className="flex items-center gap-1.5">
                  <span aria-hidden className={`h-2.5 w-4 rounded-full ${PRESENCE_STYLE[p].swatch}`} />
                  {PRESENCE_STYLE[p].label}
                </span>
              ))}
            </p>
          </>
        )}
      </Section>

      {segment.quote_found && segment.evidence_quote && (
        <Section title="Evidence from the text">
          <blockquote className="border-l-2 pl-3 font-serif text-[15px] italic leading-relaxed text-ink" style={{ borderColor: emotionTint(feeling.primary, 0.9) }}>
            “{segment.evidence_quote}”
          </blockquote>
        </Section>
      )}

      <Section title="Original text">
        <SegmentText key={segment.id} bookId={bookId} segment={segment} />
      </Section>
    </>
  );
}

function Section({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <section className="mt-5 border-t border-line pt-4">
      <Label>{title}</Label>
      <div className="mt-2.5">{children}</div>
    </section>
  );
}

function ValenceScale({ value }: { value: number }) {
  const at = ((value + 5) / 10) * 100;
  return (
    <div role="img" aria-label={`Valence ${signed(value)} on a scale from minus 5 to plus 5`}>
      <div className="relative h-2.5">
        <span className="absolute inset-x-0 top-1 h-0.5 rounded bg-line" />
        <span className="absolute top-1 h-0.5 bg-ink" style={{ left: `${Math.min(at, 50)}%`, width: `${Math.abs(at - 50)}%` }} />
        <span className="absolute top-0 left-1/2 h-2.5 w-px bg-ink2" />
        <span className="absolute top-0 h-2.5 w-2.5 -translate-x-1/2 rounded-full border-2 border-card bg-ink" style={{ left: `${at}%` }} />
      </div>
      <div className="mt-0.5 flex justify-between text-[10px] text-muted">
        <span>−5 negative</span>
        <span>0</span>
        <span>positive +5</span>
      </div>
    </div>
  );
}

const PRESENCE_ORDER: Presence[] = ["on_scene", "remote", "mentioned"];
const PRESENCE_STYLE: Record<Presence, { label: string; chip: string; swatch: string }> = {
  on_scene: { label: "On scene", chip: "border border-ink bg-ink text-white", swatch: "bg-ink" },
  remote: { label: "Remote (letter, phone, message)", chip: "border border-dashed border-ink2 text-ink", swatch: "border border-dashed border-ink2" },
  mentioned: { label: "Mentioned only", chip: "border border-ink2/50 text-ink", swatch: "border border-ink2/50" },
};

function CharacterChip({ character, model }: { character: SegmentCharacter; model: BookModel }) {
  const global = model.characters.get(character.id);
  const name = displayName(global?.name ?? character.name);
  const style = PRESENCE_STYLE[character.presence];
  const solid = character.presence === "on_scene";
  const called = character.name !== name && character.name.toLowerCase() !== "narrator" ? `Called “${character.name}” here. ` : "";
  return (
    <span
      title={`${style.label}. ${called}${global?.description ?? ""}`.trim()}
      className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-[13px] leading-none ${style.chip} ${
        character.role === "main" ? "font-semibold" : ""
      }`}
    >
      <span className="sr-only">{style.label}: </span>
      {name}
      {character.emotion && (
        <span className={`flex items-center gap-1 border-l pl-1.5 text-[11px] font-normal ${solid ? "border-white/30 text-white/85" : "border-line text-ink2"}`}>
          <span aria-hidden className={`h-2 w-2 rounded-full ${solid ? "ring-1 ring-white/80" : ""}`} style={{ background: emotionTint(character.emotion, 1) }} />
          {emotionLabel(character.emotion).toLowerCase()}
        </span>
      )}
    </span>
  );
}

// ---------- original text ----------

function SegmentText({ bookId, segment }: { bookId: string; segment: Segment }) {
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
  if (sentences.length === 0) return <p className="text-[13px] text-muted">No text for this context.</p>;

  // Show up to `limit` of the context's own sentences; the rest waits behind "show more".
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
  const tint = emotionTint(segment.reader_feeling.primary, 0.2);

  return (
    <>
      <p className="mb-2.5 flex items-center gap-1.5 text-[11px] text-muted">
        <span aria-hidden className="h-2.5 w-4 rounded-[2px]" style={{ background: tint }} />
        Highlighted: this context ({total} {total === 1 ? "sentence" : "sentences"}). Grey: the text around it.
      </p>
      <div className="space-y-2.5 font-serif text-[15px] leading-[1.65]">
        {paragraphs.map((paragraph) => (
          <p key={paragraph[0].paragraph}>
            {paragraph.map((s) =>
              s.in_range ? (
                <mark key={s.id} className="rounded-[2px] box-decoration-clone px-px text-ink" style={{ background: tint }}>
                  {s.text}{" "}
                </mark>
              ) : (
                <span key={s.id} className="text-muted">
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
