import { memo, useMemo } from "react";
import { Line, LineChart, ReferenceLine, ResponsiveContainer, XAxis, YAxis } from "recharts";
import { EMOTION_COLOR } from "../emotions";
import { GUTTER, PLOT_PAD_RIGHT, percent, signed } from "../labels";
import type { BookModel } from "../model";
import type { Emotion } from "../types";
import { EmptyState } from "./ui";

interface Props {
  model: BookModel;
  selectedId: string | null;
  hoverId: string | null;
  filter: string | null;
  onHover: (id: string | null, element?: Element) => void;
  onSelect: (id: string) => void;
}

interface Datum {
  id: string;
  position: number;
  valence: number;
  intensity: number;
  feeling: Emotion;
}

interface DotProps {
  cx?: number;
  cy?: number;
  payload?: Datum;
}

const MUTED = "#77746c";
const LINE = "#e3e0d8";
const HEIGHT = 190;
const TOP = 12;
const AXIS = 30; // height of the x axis

const dotRadius = (intensity: number) => 2.5 + intensity * 0.45;
// Pixel position of a data point inside the chart box (same maths as the lanes).
const plotX = (position: number) => ({ left: `calc(${GUTTER}px + (100% - ${GUTTER + PLOT_PAD_RIGHT}px) * ${position})` });
const plotY = (valence: number) => TOP + ((5 - valence) / 10) * (HEIGHT - TOP - AXIS);

/** Valence along the book; same x axis and label gutter as the lanes. */
export function ArcChart({ model, selectedId, hoverId, filter, onHover, onSelect }: Props) {
  const data = useMemo<Datum[]>(
    () =>
      model.book.arc.flatMap((point) => {
        const segment = model.byId.get(point.segment_id);
        if (!segment || (filter && model.laneOf(segment) !== filter)) return [];
        return [
          {
            id: point.segment_id,
            position: point.position,
            valence: point.valence,
            intensity: point.intensity,
            feeling: segment.reader_feeling.primary,
          },
        ];
      }),
    [model, filter],
  );
  const hovered = hoverId ? data.find((d) => d.id === hoverId) : undefined;
  const selected = selectedId ? data.find((d) => d.id === selectedId) : undefined;

  const ring = (d: Datum, strong: boolean) => {
    const size = (dotRadius(d.intensity) + 2.5) * 2;
    return (
      <span
        className={`absolute rounded-full border-ink ${strong ? "border-2" : "border"}`}
        style={{ ...plotX(d.position), top: plotY(d.valence), width: size, height: size, transform: "translate(-50%, -50%)" }}
      />
    );
  };

  return (
    <div className="relative" style={{ height: HEIGHT }}>
      <div className="pointer-events-none absolute left-5 top-2" style={{ width: GUTTER - 60 }}>
        <p className="text-xs font-medium text-ink2">Emotional arc</p>
        <p className="mt-0.5 text-[11px] leading-snug text-muted">Valence: how positive or negative each context feels</p>
      </div>
      {data.length === 0 ? (
        <div style={{ marginLeft: GUTTER }}>
          <EmptyState title="Nothing to plot">There are no contexts with scores here.</EmptyState>
        </div>
      ) : (
        <>
          <Plot data={data} onHover={onHover} onSelect={onSelect} />
          {/* The hover line and the rings live outside the chart, so hovering never re-renders it. */}
          <div aria-hidden className="pointer-events-none absolute inset-0">
            {hovered && <span className="absolute w-px bg-ink/50" style={{ ...plotX(hovered.position), top: 0, height: HEIGHT - AXIS }} />}
            {hovered && hovered !== selected && ring(hovered, false)}
            {selected && ring(selected, true)}
          </div>
        </>
      )}
    </div>
  );
}

/** The Recharts part. Memoised so it re-renders only when the data changes:
 * otherwise a hover would remount the dots between mouse-down and mouse-up
 * and swallow the click. */
const Plot = memo(function Plot({ data, onHover, onSelect }: { data: Datum[]; onHover: Props["onHover"]; onSelect: Props["onSelect"] }) {
  const dot = ({ cx, cy, payload }: DotProps) => {
    if (cx == null || cy == null || !payload) return <g key="none" />;
    const r = dotRadius(payload.intensity);
    return (
      <g
        key={payload.id}
        className="cursor-pointer"
        onMouseEnter={(e) => onHover(payload.id, e.currentTarget.querySelector("[data-dot]") ?? e.currentTarget)}
        onMouseLeave={() => onHover(null)}
        onClick={() => onSelect(payload.id)}
      >
        <circle cx={cx} cy={cy} r={Math.max(r + 3, 9)} fill="transparent" />
        <circle data-dot cx={cx} cy={cy} r={r} fill={EMOTION_COLOR[payload.feeling]} stroke="#ffffff" strokeWidth={1.25} />
      </g>
    );
  };
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: TOP, right: PLOT_PAD_RIGHT, bottom: 0, left: 0 }}>
        <XAxis
          dataKey="position"
          type="number"
          height={AXIS}
          domain={[0, 1]}
          ticks={[0, 0.25, 0.5, 0.75, 1]}
          tickFormatter={percent}
          tick={{ fontSize: 11, fill: MUTED }}
          tickLine={{ stroke: LINE }}
          axisLine={{ stroke: LINE }}
        />
        <YAxis
          width={GUTTER}
          domain={[-5, 5]}
          ticks={[-5, 0, 5]}
          tickFormatter={signed}
          tick={{ fontSize: 11, fill: MUTED }}
          tickLine={false}
          axisLine={false}
        />
        <ReferenceLine y={5} stroke={LINE} />
        <ReferenceLine y={-5} stroke={LINE} />
        <ReferenceLine y={0} stroke="#c9c5ba" />
        <Line dataKey="valence" type="linear" stroke="#b3afa4" strokeWidth={1.5} dot={dot} activeDot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
});
