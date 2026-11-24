import { EMOTION_COLOR } from "../emotions";
import type { BookModel } from "../model";
import type { Shot } from "../types";
import { buttonClass, Card, CardHeader, EmptyState, ErrorState, Label } from "./ui";

interface Props {
  model: BookModel;
  selectedId: string | null;
  busy: boolean;
  error: string | null;
  onRegenerate: () => void;
  onSelect: (id: string) => void;
}

const seconds = (t: number) => `${Number.isInteger(t) ? t : t.toFixed(1)}s`;

export function Trailer({ model, selectedId, busy, error, onRegenerate, onSelect }: Props) {
  const { trailer } = model.book;
  const shots = [...trailer.shots].sort((a, b) => a.timecode_start - b.timecode_start);
  const voiceoverWords = shots.reduce((n, s) => n + (s.voiceover.trim() ? s.voiceover.trim().split(/\s+/).length : 0), 0);
  const colorOf = (shot: Shot) => {
    const source = shot.source_segment_id ? model.byId.get(shot.source_segment_id) : undefined;
    return source ? EMOTION_COLOR[source.reader_feeling.primary] : "#c9c5ba";
  };

  return (
    <Card>
      <CardHeader
        title="30-second trailer"
        hint={
          shots.length > 0
            ? `${shots.length} shots · ${voiceoverWords} words of voiceover · written from the contexts above, without spoiling the ending`
            : undefined
        }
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
        {trailer.warnings.length > 0 && (
          <details className="mb-4 rounded-lg border border-line bg-wash/60 px-3 py-2 text-xs text-ink2">
            <summary className="font-medium">Trailer needs review ({trailer.warnings.length})</summary>
            <ul className="mt-1.5 list-disc space-y-1 pl-4 leading-relaxed">
              {trailer.warnings.map((w, i) => (
                <li key={i}>{w}</li>
              ))}
            </ul>
          </details>
        )}

        {shots.length === 0 ? (
          <EmptyState title="No trailer yet">Use “Regenerate trailer” to write one.</EmptyState>
        ) : (
          <>
            <p className="max-w-3xl font-serif text-[19px] leading-snug text-ink">{trailer.logline}</p>

            {/* 0 to 30 s strip: each shot's share of the trailer */}
            <div className="mt-4" aria-hidden>
              <div className="relative h-7">
                {shots.map((shot, i) => (
                  <span
                    key={i}
                    className="absolute inset-y-0 flex items-center justify-center rounded-[4px] text-[11px] font-semibold text-white"
                    style={{
                      left: `calc(${(shot.timecode_start / 30) * 100}% + 1px)`,
                      width: `calc(${((shot.timecode_end - shot.timecode_start) / 30) * 100}% - 2px)`,
                      background: "#1d1c1a",
                    }}
                  >
                    {i + 1}
                  </span>
                ))}
              </div>
              <div className="mt-1 flex justify-between text-[11px] tabular-nums text-muted">
                <span>0s</span>
                <span>10s</span>
                <span>20s</span>
                <span>30s</span>
              </div>
            </div>

            <ol className="mt-4 grid grid-cols-2 gap-3">
              {shots.map((shot, i) => {
                const source = shot.source_segment_id ? model.byId.get(shot.source_segment_id) : undefined;
                const active = source != null && source.id === selectedId;
                return (
                  <li
                    key={i}
                    onClick={(e) => {
                      // the whole card selects its source; the prompt toggle and the footer button handle themselves
                      if (source && !(e.target as Element).closest("details, button")) onSelect(source.id);
                    }}
                    className={`flex flex-col rounded-lg border bg-card ${source ? "cursor-pointer hover:border-ink2/50" : ""} ${
                      active ? "border-ink ring-1 ring-ink" : "border-line"
                    }`}
                  >
                    <div className="flex items-center gap-2 px-3.5 pt-3">
                      <span className="flex h-5 w-5 items-center justify-center rounded-[4px] bg-ink text-[11px] font-semibold text-white">{i + 1}</span>
                      <span className="text-xs font-medium tabular-nums text-ink2">
                        {seconds(shot.timecode_start)} – {seconds(shot.timecode_end)}
                      </span>
                    </div>
                    <div className="flex-1 space-y-2.5 px-3.5 py-3">
                      {shot.voiceover ? (
                        <p className="font-serif text-[15px] leading-snug text-ink">“{shot.voiceover}”</p>
                      ) : (
                        <p className="text-[13px] italic text-muted">No voiceover</p>
                      )}
                      <Field name="Visual" value={shot.visual} />
                      {shot.music_sfx && <Field name="Music and sound" value={shot.music_sfx} />}
                      {shot.on_screen_text && <Field name="On-screen text" value={shot.on_screen_text} />}
                      <details className="text-[13px]">
                        <summary className="text-xs font-medium text-ink2 hover:text-ink">Video prompt</summary>
                        <p className="mt-1 rounded-md bg-wash/70 px-2.5 py-2 text-xs leading-relaxed text-ink2">{shot.video_prompt}</p>
                      </details>
                    </div>
                    {source ? (
                      <button
                        type="button"
                        onClick={() => onSelect(source.id)}
                        className="flex items-center gap-2 rounded-b-lg border-t border-line px-3.5 py-2 text-left text-xs text-ink2 hover:bg-wash hover:text-ink"
                      >
                        <span aria-hidden className="h-2.5 w-2.5 shrink-0 rounded-[3px]" style={{ background: colorOf(shot) }} />
                        <span className="truncate">
                          From: <span className="font-medium text-ink">{source.title}</span>
                        </span>
                        <span aria-hidden className="ml-auto">→</span>
                      </button>
                    ) : (
                      <p className="border-t border-line px-3.5 py-2 text-xs text-muted">Title card (no source context)</p>
                    )}
                  </li>
                );
              })}
            </ol>
          </>
        )}
      </div>
    </Card>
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
