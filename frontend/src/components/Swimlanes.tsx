import type { CSSProperties } from "react";
import { EMOTION_COLOR, emotionLabel, intensityOpacity } from "../emotions";
import { GUTTER, PLOT_PAD_RIGHT, signed, type ProfileLabels } from "../labels";
import type { BookModel } from "../model";
import type { Segment } from "../types";

interface Props {
  model: BookModel;
  labels: ProfileLabels;
  selectedId: string | null;
  hoverId: string | null;
  filter: string | null;
  onFilter: (storylineId: string | null) => void;
  onHover: (id: string | null, element?: Element) => void;
  onSelect: (id: string) => void;
}

const FRAME_ROW = 22;

/** Hero view: one lane per storyline, x = position in the book. */
export function Swimlanes({ model, labels, selectedId, hoverId, filter, onFilter, onHover, onSelect }: Props) {
  const { book, chapters, frames } = model;
  const lanes = book.storylines.map((storyline) => ({
    storyline,
    segments: model.ordered.filter((s) => model.laneOf(s) === storyline.id),
  }));
  const hovered = hoverId ? model.byId.get(hoverId) : undefined;
  const frameRows = frames.length ? Math.max(...frames.map((f) => f.depth)) + 1 : 0;

  // Number a chapter tick only when there is room next to the previous number.
  let lastLabelled = -1;
  const ticks = chapters.map((c) => {
    const show = lastLabelled < 0 || c.position - lastLabelled >= 0.03;
    if (show) lastLabelled = c.position;
    return { ...c, show };
  });

  const hoverProps = (s: Segment) => ({
    onMouseEnter: (e: React.MouseEvent) => onHover(s.id, e.currentTarget),
    onMouseLeave: () => onHover(null),
    onFocus: (e: React.FocusEvent) => onHover(s.id, e.currentTarget),
    onBlur: () => onHover(null),
    onClick: () => onSelect(s.id),
  });

  return (
    <div className="relative pb-1">
      {/* chapter grid lines and the shared hover line, behind and above the lanes */}
      <div aria-hidden className="pointer-events-none absolute inset-y-0" style={{ left: GUTTER, right: PLOT_PAD_RIGHT }}>
        {ticks.map((c) => (
          <span key={c.index} className="absolute bottom-0 top-[18px] w-px bg-line/70" style={{ left: `${c.position * 100}%` }} />
        ))}
        {hovered && (
          <span
            className="absolute inset-y-0 z-20 w-px bg-ink/50"
            style={{ left: `${((hovered.position_start + hovered.position_end) / 2) * 100}%` }}
          />
        )}
      </div>

      {chapters.length > 0 && (
        <Row label={<span className="text-[11px] text-muted">Chapter</span>} height={20}>
          {ticks.map((c) => (
            <span
              key={c.index}
              title={c.title}
              className="absolute top-0 -translate-x-1/2 px-1 text-[11px] tabular-nums leading-[18px] text-muted"
              style={{ left: `${c.position * 100}%` }}
            >
              {c.show ? c.index : " "}
            </span>
          ))}
        </Row>
      )}

      {frameRows > 0 && (
        <Row
          label={<span className="text-[11px] text-muted" title="A story told by a character inside the book">Stories within the story</span>}
          height={frameRows * FRAME_ROW + 4}
        >
          {frames.map(({ segment: f, depth }) => {
            const active = f.id === selectedId;
            const rightAligned = f.position_start > 0.7;
            return (
              <button
                key={f.id}
                type="button"
                aria-label={`Frame: ${f.title}`}
                aria-pressed={active}
                {...hoverProps(f)}
                className="absolute min-w-[10px] rounded-sm"
                style={{
                  left: `${f.position_start * 100}%`,
                  width: `${(f.position_end - f.position_start) * 100}%`,
                  top: depth * FRAME_ROW,
                  height: FRAME_ROW,
                }}
              >
                <span
                  className={`absolute bottom-[8px] whitespace-nowrap text-[11px] leading-none ${
                    active ? "font-semibold text-ink" : "text-ink2"
                  } ${rightAligned ? "right-0" : "left-0"}`}
                >
                  {f.title}
                </span>
                <span
                  className={`absolute inset-x-0 bottom-0 h-[6px] rounded-t-[3px] border-x border-t ${
                    active || f.id === hoverId ? "border-ink border-x-2 border-t-2" : "border-ink2/70"
                  }`}
                />
              </button>
            );
          })}
        </Row>
      )}

      {lanes.map(({ storyline, segments }) => {
        const dimmed = filter !== null && filter !== storyline.id;
        return (
          <Row
            key={storyline.id}
            height={46}
            dimmed={dimmed}
            label={
              <button
                type="button"
                aria-pressed={filter === storyline.id}
                title={`${storyline.description}\n\nClick to focus on this ${labels.storyline.toLowerCase()}.`}
                onClick={() => onFilter(filter === storyline.id ? null : storyline.id)}
                className={`mt-[13px] line-clamp-2 rounded text-left text-xs leading-[14px] hover:text-ink ${
                  filter === storyline.id ? "font-semibold text-ink" : "font-medium text-ink2"
                }`}
              >
                {storyline.name}
              </button>
            }
          >
            <span aria-hidden className="absolute inset-x-0 top-[15px] h-6 rounded-[3px] bg-wash/70" />
            {segments.map((s) => {
              const nest = model.nestDepth(s);
              const color = EMOTION_COLOR[s.reader_feeling.primary];
              const fill: CSSProperties =
                nest > 0
                  ? { backgroundImage: `repeating-linear-gradient(135deg, ${color} 0 2px, transparent 2px 4px)`, backgroundColor: "#ffffff", boxShadow: `inset 0 0 0 1px ${color}` }
                  : { backgroundColor: color, boxShadow: "0 0 0 1px #ffffff" };
              const active = s.id === selectedId;
              const hot = s.id === hoverId;
              return (
                <button
                  key={s.id}
                  type="button"
                  aria-pressed={active}
                  aria-label={`${s.title}. Intensity ${s.emotional_level.intensity} of 10, valence ${signed(
                    s.emotional_level.valence,
                  )}, reader feels ${emotionLabel(s.reader_feeling.primary)}.`}
                  {...hoverProps(s)}
                  className={`absolute min-w-[6px] rounded-[3px] ${active ? "z-10 outline-2 outline-offset-1 outline-ink" : hot ? "z-10 outline-1 outline-offset-1 outline-ink" : ""}`}
                  style={{
                    left: `${s.position_start * 100}%`,
                    width: `${(s.position_end - s.position_start) * 100}%`,
                    top: nest > 0 ? 3 : 15,
                    height: nest > 0 ? 10 : 24,
                  }}
                >
                  <span
                    className="absolute inset-0 rounded-[3px]"
                    style={{ ...fill, opacity: intensityOpacity(s.emotional_level.intensity) }}
                  />
                </button>
              );
            })}
          </Row>
        );
      })}
    </div>
  );
}

function Row({ label, height, dimmed = false, children }: { label: React.ReactNode; height: number; dimmed?: boolean; children: React.ReactNode }) {
  return (
    <div className={`flex transition-opacity ${dimmed ? "opacity-30" : ""}`} style={{ height }}>
      <div className="shrink-0 pr-4 pl-5" style={{ width: GUTTER }}>
        {label}
      </div>
      <div className="relative min-w-0 flex-1" style={{ marginRight: PLOT_PAD_RIGHT }}>
        {children}
      </div>
    </div>
  );
}
