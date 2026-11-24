import { useEffect, useState } from "react";
import { EMOTION_COLOR } from "../emotions";
import type { ProfileLabels } from "../labels";
import type { BookModel } from "../model";
import type { Shot } from "../types";
import { buttonClass, Card, CardHeader, CopyButton, EmptyState, ErrorState, Label } from "./ui";

interface Props {
  model: BookModel;
  labels: ProfileLabels;
  /** Real issues ("check:" warnings), already reworded. */
  issues: string[];
  busy: boolean;
  error: string | null;
  onRegenerate: () => void;
  onSelect: (id: string) => void;
}

const seconds = (t: number) => `${Number.isInteger(t) ? t : t.toFixed(1)}s`;
/** Some saved prompts end with a stray "}" left over from the model's JSON; drop it for display and copy. */
const promptOf = (shot: Shot) => shot.video_prompt.trim().replace(/\s*\}+$/, "");
const span = (shot: Shot) => `${seconds(shot.timecode_start).replace("s", "")} to ${seconds(shot.timecode_end)}`;

export function Trailer({ model, labels, issues, busy, error, onRegenerate, onSelect }: Props) {
  const { trailer } = model.book;
  const shots = [...trailer.shots].sort((a, b) => a.timecode_start - b.timecode_start);
  const [active, setActive] = useState<number | null>(null);

  // A regenerated trailer starts on the combined view.
  useEffect(() => setActive(null), [trailer]);

  const script = shots
    .map((s) => s.voiceover.trim())
    .filter(Boolean)
    .join(" ");
  const fullPrompt = shots.map((s, i) => `Shot ${i + 1} (${span(s)}): ${promptOf(s)}`).join("\n\n");
  const shot = active !== null ? shots[active] : undefined;

  return (
    <Card>
      <CardHeader
        title="30-second trailer"
        info={`A script for a short video about the book, written from its ${labels.scenes} without giving away the ending. Click a number on the timeline to see one shot.`}
        action={
          <button type="button" className={`${buttonClass} shrink-0`} disabled={busy} onClick={onRegenerate}>
            {busy && <span className="spinner" />}
            {busy ? "Writing a new trailer… about 40 seconds" : "Regenerate trailer"}
          </button>
        }
      />
      <div className={`px-5 pb-5 transition-opacity ${busy ? "opacity-50" : ""}`} aria-busy={busy}>
        {error && (
          <div className="mb-4">
            <ErrorState title="The trailer could not be regenerated" message={`${error} The previous trailer is still shown.`} />
          </div>
        )}

        {shots.length === 0 ? (
          <EmptyState title="No trailer yet">Use “Regenerate trailer” to write one.</EmptyState>
        ) : (
          <>
            <Timeline
              shots={shots}
              active={active}
              colorOf={(s) => {
                const source = s.source_segment_id ? model.byId.get(s.source_segment_id) : undefined;
                return source ? EMOTION_COLOR[source.reader_feeling.primary] : null;
              }}
              onPick={(i) => setActive(active === i ? null : i)}
            />

            {shot && active !== null ? (
              <ShotCard
                shot={shot}
                index={active}
                total={shots.length}
                model={model}
                labels={labels}
                onStep={setActive}
                onClose={() => setActive(null)}
                onSelect={onSelect}
              />
            ) : (
              <div className="mt-5 grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-6">
                <div>
                  <Label>The idea in one line</Label>
                  <p className="mt-1.5 font-serif text-[18px] leading-snug text-ink">{trailer.logline}</p>
                  <div className="mt-5">
                    <Label>Voiceover script</Label>
                    <p className="mt-1.5 font-serif text-[15px] leading-relaxed text-ink2">{script || "No voiceover."}</p>
                  </div>
                </div>
                <div className="min-w-0">
                  <div className="flex items-center justify-between gap-3">
                    <Label>Video prompt for the whole trailer</Label>
                    <CopyButton text={fullPrompt} />
                  </div>
                  <pre className="mt-1.5 max-h-[260px] overflow-y-auto whitespace-pre-wrap rounded-lg bg-wash/70 px-3 py-2.5 font-sans text-xs leading-relaxed text-ink2">
                    {fullPrompt}
                  </pre>
                </div>
              </div>
            )}

            {issues.length > 0 && (
              <p className="mt-4 text-xs leading-relaxed text-muted">
                <span className="font-medium text-ink2">Note:</span> {issues.join(" ")}
              </p>
            )}
          </>
        )}
      </div>
    </Card>
  );
}

function Timeline({ shots, active, colorOf, onPick }: { shots: Shot[]; active: number | null; colorOf: (s: Shot) => string | null; onPick: (i: number) => void }) {
  return (
    <div>
      <div className="relative h-9" role="group" aria-label="Trailer shots">
        {shots.map((s, i) => {
          const on = active === i;
          const color = colorOf(s);
          return (
            <button
              key={i}
              type="button"
              aria-pressed={on}
              aria-label={`Shot ${i + 1}, ${span(s)}`}
              title={on ? "Back to the whole trailer" : `Shot ${i + 1}: ${span(s)}`}
              onClick={() => onPick(i)}
              className={`absolute inset-y-0 flex items-center justify-center rounded-md text-[13px] font-semibold transition-colors ${
                on ? "z-10 bg-ink text-white ring-2 ring-ink ring-offset-2" : active === null ? "bg-ink/85 text-white hover:bg-ink" : "bg-wash text-ink2 hover:bg-line"
              }`}
              style={{
                left: `calc(${(s.timecode_start / 30) * 100}% + 2px)`,
                width: `calc(${((s.timecode_end - s.timecode_start) / 30) * 100}% - 4px)`,
              }}
            >
              {i + 1}
              {color && <span aria-hidden className="absolute bottom-1 left-1/2 h-[3px] w-4 -translate-x-1/2 rounded-full" style={{ background: color }} />}
            </button>
          );
        })}
      </div>
      <div className="mt-1 flex justify-between text-[11px] tabular-nums text-muted">
        <span>0s</span>
        <span>{active === null ? "Click a number to see that shot" : "Click the number again to see the whole trailer"}</span>
        <span>30s</span>
      </div>
    </div>
  );
}

interface ShotCardProps {
  shot: Shot;
  index: number;
  total: number;
  model: BookModel;
  labels: ProfileLabels;
  onStep: (i: number) => void;
  onClose: () => void;
  onSelect: (id: string) => void;
}

function ShotCard({ shot, index, total, model, labels, onStep, onClose, onSelect }: ShotCardProps) {
  const source = shot.source_segment_id ? model.byId.get(shot.source_segment_id) : undefined;
  return (
    <div className="mt-5 rounded-xl border border-line">
      <div className="flex items-center gap-2 border-b border-line px-4 py-2.5">
        <span className="text-[13px] font-semibold text-ink">
          Shot {index + 1} of {total}
        </span>
        <span className="text-xs tabular-nums text-muted">{span(shot)}</span>
        <div className="ml-auto flex items-center gap-1">
          <button type="button" onClick={onClose} className="mr-2 text-xs font-medium text-ink2 underline decoration-line underline-offset-2 hover:text-ink">
            Back to the whole trailer
          </button>
          <StepButton label="Previous shot" disabled={index === 0} onClick={() => onStep(index - 1)}>
            ←
          </StepButton>
          <StepButton label="Next shot" disabled={index === total - 1} onClick={() => onStep(index + 1)}>
            →
          </StepButton>
        </div>
      </div>
      <div className="grid grid-cols-[minmax(0,1fr)_minmax(0,1fr)] gap-6 px-4 py-4">
        <div className="space-y-3.5">
          <div>
            <Label>Voiceover</Label>
            {shot.voiceover ? (
              <p className="mt-1 font-serif text-[17px] leading-snug text-ink">“{shot.voiceover}”</p>
            ) : (
              <p className="mt-1 text-[13px] italic text-muted">No voiceover in this shot</p>
            )}
          </div>
          <Field name="What we see" value={shot.visual} />
          {shot.music_sfx && <Field name="Music and sound" value={shot.music_sfx} />}
          {shot.on_screen_text && <Field name="On-screen text" value={shot.on_screen_text} />}
        </div>
        <div className="min-w-0 space-y-3.5">
          <div>
            <div className="flex items-center justify-between gap-3">
              <Label>Video prompt</Label>
              <CopyButton text={promptOf(shot)} />
            </div>
            <p className="mt-1.5 rounded-lg bg-wash/70 px-3 py-2.5 text-xs leading-relaxed text-ink2">{promptOf(shot)}</p>
          </div>
          {source ? (
            <button
              type="button"
              onClick={() => onSelect(source.id)}
              className="flex w-full items-center gap-2 rounded-lg border border-line px-3 py-2 text-left text-[13px] text-ink2 hover:border-ink2/50 hover:bg-wash"
            >
              <span aria-hidden className="h-2.5 w-2.5 shrink-0 rounded-[3px]" style={{ background: EMOTION_COLOR[source.reader_feeling.primary] }} />
              <span className="min-w-0 truncate">
                From {labels.scene}: <span className="font-medium text-ink">{source.title}</span>
              </span>
              <span aria-hidden className="ml-auto">
                →
              </span>
            </button>
          ) : (
            <p className="text-xs text-muted">Title card: not taken from a {labels.scene}.</p>
          )}
        </div>
      </div>
    </div>
  );
}

function StepButton({ label, disabled, onClick, children }: { label: string; disabled: boolean; onClick: () => void; children: React.ReactNode }) {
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

function Field({ name, value }: { name: string; value: string }) {
  return (
    <div>
      <Label>{name}</Label>
      <p className="mt-0.5 text-[13px] leading-snug text-ink2">{value}</p>
    </div>
  );
}
