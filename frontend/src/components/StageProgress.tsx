import { STAGES } from "../labels";
import type { JobStatus } from "../types";

/** Stage-by-stage progress of a running analysis. */
export function StageProgress({ job }: { job: JobStatus | null }) {
  const current = job ? STAGES.findIndex((s) => s.stage === job.stage) : -1;
  const progress = job?.progress ?? 0;
  const detail = job && /\d+\s*\/\s*\d+/.exec(job.message)?.[0];

  return (
    <div className="mx-auto max-w-3xl rounded-xl border border-line bg-card px-8 py-8">
      <div className="flex items-baseline justify-between">
        <h2 className="font-serif text-xl text-ink">Analysing the book</h2>
        <span className="text-sm tabular-nums text-ink2">{Math.round(progress * 100)}%</span>
      </div>
      <p className="mt-1 text-sm text-muted">A full novel takes a few minutes. You can leave this page open.</p>

      <div
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(progress * 100)}
        aria-label="Analysis progress"
        className="mt-5 h-1.5 overflow-hidden rounded-full bg-wash"
      >
        <div className="h-full rounded-full bg-ink transition-[width] duration-700" style={{ width: `${progress * 100}%` }} />
      </div>

      <ol className="mt-6 grid grid-cols-6 gap-2">
        {STAGES.map((s, i) => {
          const state = i < current ? "done" : i === current ? "now" : "todo";
          return (
            <li key={s.stage} aria-current={state === "now" ? "step" : undefined} className="text-center">
              <span
                className={`mx-auto flex h-7 w-7 items-center justify-center rounded-full border text-xs font-semibold ${
                  state === "done"
                    ? "border-ink bg-ink text-white"
                    : state === "now"
                      ? "border-ink text-ink"
                      : "border-line text-muted"
                }`}
              >
                {state === "done" ? "✓" : state === "now" ? <span className="spinner !h-3 !w-3" /> : i + 1}
              </span>
              <span className={`mt-2 block text-xs leading-snug ${state === "todo" ? "text-muted" : "font-medium text-ink"}`}>
                {s.label}
              </span>
              {state === "now" && detail && <span className="block text-xs tabular-nums text-muted">part {detail.replace(/\s/g, "")}</span>}
            </li>
          );
        })}
      </ol>
      <p className="sr-only" aria-live="polite">
        {job?.message}
      </p>
    </div>
  );
}
