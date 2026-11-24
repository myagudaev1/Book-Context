import { memo, useMemo, useState } from "react";
import { Line, LineChart, ReferenceLine, ResponsiveContainer, XAxis, YAxis } from "recharts";
import { EMOTION_COLOR } from "../emotions";
import { GUTTER, PLOT_PAD_RIGHT, percent, type ProfileLabels } from "../labels";
import type { BookModel } from "../model";
import type { Emotion } from "../types";
import { EmptyState, InfoTip, Toggle } from "./ui";

interface Props {
  model: BookModel;
  labels: ProfileLabels;
  selectedId: string | null;
  hoverId: string | null;
  filter: string | null;
  onHover: (id: string | null, element?: Element) => void;
  onSelect: (id: string) => void;
}

type Measure = "intensity" | "mood";

interface Datum {
  id: string;
  position: number;
  value: number;
  trend: number;
  feeling: Emotion;
}

interface DotProps {
  cx?: number;
  cy?: number;
  payload?: Datum;
}

const MUTED = "#77746c";
const LINE = "#e3e0d8";
const HEIGHT = 170;
const TOP = 10;
const AXIS = 26; // height of the x axis
const DOT = 4;

const SCALE: Record<Measure, { domain: [number, number]; ticks: number[]; tick: (v: number) => string; reference: number | null }> = {
  intensity: {
    domain: [1, 10],
    ticks: [1, 5.5, 10],
    tick: (v) => (v <= 1 ? "calm" : v >= 10 ? "very strong" : "noticeable"),
    reference: null,
  },
  mood: {
    domain: [-5, 5],
    ticks: [-5, 0, 5],
    tick: (v) => (v < 0 ? "dark" : v > 0 ? "bright" : "neutral"),
    reference: 0,
  },
};

/** How many neighbouring scenes the trend line averages over: about 5, fewer for short books. */
function trendWindow(n: number): number {
  if (n >= 30) return 5;
  if (n >= 8) return 3;
  return 1;
}

function movingAverage(values: number[], window: number): number[] {
  const half = Math.floor(window / 2);
  return values.map((_, i) => {
    const part = values.slice(Math.max(0, i - half), i + half + 1);
    return part.reduce((a, b) => a + b, 0) / part.length;
  });
}

// Pixel position of a data point inside the plot box (same maths as the lanes).
const plotX = (position: number) => ({ left: `calc(${GUTTER}px + (100% - ${GUTTER + PLOT_PAD_RIGHT}px) * ${position})` });
const plotY = (value: number, [lo, hi]: [number, number]) => TOP + ((hi - value) / (hi - lo)) * (HEIGHT - TOP - AXIS);

/** Emotional intensity or mood along the book; same x axis and label gutter as the lanes. */
export function ArcChart({ model, labels, selectedId, hoverId, filter, onHover, onSelect }: Props) {
  const [measure, setMeasure] = useState<Measure>("intensity");
  const scale = SCALE[measure];

  const data = useMemo<Datum[]>(() => {
    const points = model.book.arc
      .flatMap((point) => {
        const segment = model.byId.get(point.segment_id);
        if (!segment || (filter && model.laneOf(segment) !== filter)) return [];
        return [{ id: point.segment_id, position: point.position, value: measure === "intensity" ? point.intensity : point.valence, feeling: segment.reader_feeling.primary }];
      })
      .sort((a, b) => a.position - b.position);
    const trend = movingAverage(
      points.map((p) => p.value),
      trendWindow(points.length),
    );
    return points.map((p, i) => ({ ...p, trend: trend[i] }));
  }, [model, filter, measure]);

  const hovered = hoverId ? data.find((d) => d.id === hoverId) : undefined;
  const selected = selectedId ? data.find((d) => d.id === selectedId) : undefined;

  const ring = (d: Datum, strong: boolean) => (
    <span
      className={`absolute rounded-full border-ink ${strong ? "border-2" : "border"}`}
      style={{ ...plotX(d.position), top: plotY(d.value, scale.domain), width: 15, height: 15, transform: "translate(-50%, -50%)", background: EMOTION_COLOR[d.feeling] }}
    />
  );

  return (
    <div>
      <div className="flex items-center justify-between gap-4 px-5 pt-3 pb-1">
        <h3 className="flex items-center gap-1.5 text-[13px] font-semibold text-ink">
          How the feeling changes
          <InfoTip
            text={`Each faded dot is a ${labels.scene}; the dark line shows the overall trend. Emotional intensity: how strongly charged a ${labels.scene} is. Mood: how dark or bright it feels.`}
          />
        </h3>
        <Toggle
          label="What the chart shows"
          value={measure}
          onChange={setMeasure}
          options={[
            { value: "intensity", label: "Emotional intensity" },
            { value: "mood", label: "Mood" },
          ]}
        />
      </div>
      <div className="relative" style={{ height: HEIGHT }}>
        {data.length === 0 ? (
          <div style={{ marginLeft: GUTTER }}>
            <EmptyState title="Nothing to show">There are no {labels.scenes} to plot here.</EmptyState>
          </div>
        ) : (
          <>
            <Plot data={data} measure={measure} onHover={onHover} onSelect={onSelect} />
            {/* The hover line and the rings live outside the chart, so hovering never re-renders it. */}
            <div aria-hidden className="pointer-events-none absolute inset-0">
              {hovered && <span className="absolute w-px bg-ink/50" style={{ ...plotX(hovered.position), top: 0, height: HEIGHT - AXIS }} />}
              {hovered && hovered !== selected && ring(hovered, false)}
              {selected && ring(selected, true)}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

/** The Recharts part. Memoised so it re-renders only when the data changes:
 * otherwise a hover would remount the dots between mouse-down and mouse-up
 * and swallow the click. */
const Plot = memo(function Plot({ data, measure, onHover, onSelect }: { data: Datum[]; measure: Measure; onHover: Props["onHover"]; onSelect: Props["onSelect"] }) {
  const scale = SCALE[measure];
  const dot = ({ cx, cy, payload }: DotProps) => {
    if (cx == null || cy == null || !payload) return <g key="none" />;
    return (
      <g
        key={payload.id}
        className="cursor-pointer"
        onMouseEnter={(e) => onHover(payload.id, e.currentTarget.querySelector("[data-dot]") ?? e.currentTarget)}
        onMouseLeave={() => onHover(null)}
        onClick={() => onSelect(payload.id)}
      >
        <circle cx={cx} cy={cy} r={9} fill="transparent" />
        <circle data-dot cx={cx} cy={cy} r={DOT} fill={EMOTION_COLOR[payload.feeling]} fillOpacity={0.45} />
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
          tickFormatter={(v: number) => (v === 0 ? "start" : v === 1 ? "end" : percent(v))}
          tick={{ fontSize: 11, fill: MUTED }}
          tickLine={{ stroke: LINE }}
          axisLine={{ stroke: LINE }}
        />
        <YAxis
          width={GUTTER}
          domain={scale.domain}
          ticks={scale.ticks}
          tickFormatter={scale.tick}
          tick={{ fontSize: 11, fill: MUTED }}
          tickLine={false}
          axisLine={false}
        />
        <ReferenceLine y={scale.domain[0]} stroke={LINE} />
        <ReferenceLine y={scale.domain[1]} stroke={LINE} />
        {scale.reference !== null && <ReferenceLine y={scale.reference} stroke="#c9c5ba" strokeDasharray="3 3" />}
        <Line dataKey="trend" type="monotone" stroke="#55534d" strokeWidth={2} dot={false} activeDot={false} isAnimationActive={false} />
        <Line dataKey="value" type="linear" stroke="none" dot={dot} activeDot={false} isAnimationActive={false} />
      </LineChart>
    </ResponsiveContainer>
  );
});
