import { useCallback, useEffect, useMemo, useState } from "react";
import { API_URL } from "./api";
import { ArcChart } from "./components/ArcChart";
import { ContextPanel } from "./components/ContextPanel";
import { Legend } from "./components/Legend";
import { ProfileBadge, WarningsIndicator } from "./components/ProfileBadge";
import { SegmentTooltip, type Hover } from "./components/SegmentTooltip";
import { StageProgress } from "./components/StageProgress";
import { Swimlanes } from "./components/Swimlanes";
import { Trailer } from "./components/Trailer";
import { BookSelect, BookShelf, DropZone } from "./components/Upload";
import { buttonClass, Card, CardHeader, EmptyState, ErrorState, Skeleton } from "./components/ui";
import { useBook } from "./hooks/useBook";
import { PROFILES } from "./labels";
import { buildModel, neighbours } from "./model";

export default function App() {
  const state = useBook();
  const { book, bookId, phase } = state;
  const model = useMemo(() => (book ? buildModel(book) : null), [book]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [hover, setHover] = useState<Hover | null>(null);
  const [filter, setFilter] = useState<string | null>(null);

  // A new book (or a re-run) starts with nothing selected.
  useEffect(() => {
    setSelectedId(null);
    setHover(null);
    setFilter(null);
  }, [book?.meta.title, bookId, phase]);

  const onHover = useCallback((id: string | null, element?: Element) => {
    setHover(id && element ? { id, rect: element.getBoundingClientRect() } : null);
  }, []);

  const selected = (selectedId && model?.byId.get(selectedId)) || null;

  // Left / right arrows step through the contexts while the panel is open; Esc closes it.
  useEffect(() => {
    if (!model || !selected) return;
    const onKey = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement;
      if (e.metaKey || e.ctrlKey || e.altKey || target.closest("input, select, textarea, dialog[open]")) return;
      const { prev, next } = neighbours(model, selected);
      if (e.key === "ArrowLeft" && prev) setSelectedId(prev.id);
      else if (e.key === "ArrowRight" && next) setSelectedId(next.id);
      else if (e.key === "Escape") setSelectedId(null);
      else return;
      e.preventDefault();
      setHover(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [model, selected]);

  const labels = PROFILES[book?.profile.profile ?? "narrative_fiction"];
  const hoveredSegment = hover && model ? model.byId.get(hover.id) : undefined;

  return (
    <div className="mx-auto min-h-screen max-w-[1680px] px-6 pb-10">
      <header className="flex min-h-[72px] items-center gap-4 py-3">
        <button type="button" onClick={state.close} className="shrink-0 rounded text-left" title="Back to the start screen">
          <span className="block text-[11px] font-semibold uppercase tracking-[0.12em] text-muted">Book Context</span>
        </button>
        {book && (
          <>
            <span aria-hidden className="h-8 w-px bg-line" />
            <div className="min-w-0">
              <h1 className="truncate font-serif text-[22px] leading-tight text-ink" title={book.meta.title}>{book.meta.title}</h1>
              <div className="mt-1 flex items-center gap-2">
                <p className="truncate text-xs text-muted">
                  {[
                    book.meta.author,
                    `${book.meta.word_count.toLocaleString("en-US")} words`,
                    `${model?.ordered.length ?? 0} contexts`,
                    `${book.storylines.length} ${labels.storylines.toLowerCase()}`,
                  ]
                    .filter(Boolean)
                    .join(" · ")}
                </p>
                <div className="flex shrink-0 items-center gap-2">
                  <ProfileBadge profile={book.profile} onOverride={state.overrideProfile} />
                  <WarningsIndicator warnings={book.warnings} />
                </div>
              </div>
            </div>
          </>
        )}
        <div className="ml-auto flex shrink-0 items-center gap-2">
          {phase !== "idle" && (
            <>
              <BookSelect books={state.books} currentId={bookId} onOpen={state.open} />
              <DropZone compact onFile={state.upload} busy={state.uploading} />
            </>
          )}
        </div>
      </header>

      {state.uploadError && (
        <div className="mb-4">
          <ErrorState
            title="That did not work"
            message={state.uploadError}
            action={
              <button type="button" className="text-[13px] font-medium underline underline-offset-2" onClick={state.clearUploadError}>
                Dismiss
              </button>
            }
          />
        </div>
      )}

      {phase === "idle" && (
        <main className="mx-auto max-w-3xl pt-10">
          <h1 className="font-serif text-4xl leading-tight text-ink">See how a book feels, context by context.</h1>
          <p className="mt-3 max-w-2xl text-[15px] leading-relaxed text-ink2">
            Upload a book to split it into its contexts, see the emotional level, the people and the reader's feeling in
            each one, and get a script for a 30-second trailer.
          </p>
          <div className="mt-8">
            <DropZone onFile={state.upload} busy={state.uploading} />
          </div>
          <h2 className="mt-10 mb-3 text-[11px] font-semibold uppercase tracking-[0.08em] text-muted">Already analysed</h2>
          <BookShelf books={state.books} error={state.booksError} onOpen={state.open} onRetry={state.refreshBooks} />
        </main>
      )}

      {phase === "running" && (
        <main className="pt-10">
          <StageProgress job={state.job} />
        </main>
      )}

      {phase === "loading" && (
        <main className="grid grid-cols-[minmax(0,1fr)_400px] gap-5" aria-label="Loading the book">
          <div className="space-y-5">
            <Skeleton className="h-[420px] !rounded-xl" />
            <Skeleton className="h-[260px] !rounded-xl" />
          </div>
          <Skeleton className="h-[calc(100vh-6rem)] !rounded-xl" />
        </main>
      )}

      {phase === "error" && (
        <main className="mx-auto max-w-2xl pt-10">
          <ErrorState
            title="This book could not be analysed"
            message={state.error ?? "Unknown error."}
            action={
              <div className="flex gap-2">
                {bookId && (
                  <button type="button" className={buttonClass} onClick={() => state.open(bookId)}>
                    Try again
                  </button>
                )}
                <button type="button" className={buttonClass} onClick={state.close}>
                  Choose another book
                </button>
              </div>
            }
          />
          <p className="mt-3 text-xs text-muted">Server: {API_URL}</p>
        </main>
      )}

      {phase === "ready" && model && book && bookId && (
        <main className="grid grid-cols-[minmax(0,1fr)_400px] items-start gap-5">
          <div className="min-w-0 space-y-5">
            <Card>
              <CardHeader
                title={`${labels.storylines} across the book`}
                hint={
                  <>
                    Each block is one context, placed where it happens in the book (left = start, right = end). Click a
                    block to open it; click a {labels.storyline.toLowerCase()} name to focus on it.
                    {book.stats.failed_chunks.length > 0 &&
                      ` ${book.stats.failed_chunks.length} part(s) of the book could not be analysed and show as gaps.`}
                  </>
                }
                action={
                  <label className="flex shrink-0 items-center gap-2 text-xs text-muted">
                    Show
                    <select
                      value={filter ?? ""}
                      onChange={(e) => setFilter(e.target.value || null)}
                      className="max-w-[230px] truncate rounded-lg border border-line bg-card px-2 py-1.5 text-xs font-medium text-ink hover:border-ink2/50"
                    >
                      <option value="">All {labels.storylines.toLowerCase()}</option>
                      {book.storylines.map((s) => (
                        <option key={s.id} value={s.id}>
                          {s.name}
                        </option>
                      ))}
                    </select>
                  </label>
                }
              />
              {model.ordered.length === 0 ? (
                <EmptyState title="No contexts were found in this book">
                  Try another book type from the badge in the header, or upload the book again.
                </EmptyState>
              ) : (
                <>
                  <Swimlanes
                    model={model}
                    labels={labels}
                    selectedId={selectedId}
                    hoverId={hover?.id ?? null}
                    filter={filter}
                    onFilter={setFilter}
                    onHover={onHover}
                    onSelect={setSelectedId}
                  />
                  <div className="mt-2 border-t border-line pt-1">
                    <ArcChart
                      model={model}
                      selectedId={selectedId}
                      hoverId={hover?.id ?? null}
                      filter={filter}
                      onHover={onHover}
                      onSelect={setSelectedId}
                    />
                  </div>
                  <Legend hasNested={book.stats.nested_segments > 0} hasFrames={model.frames.length > 0} />
                </>
              )}
            </Card>

            <Trailer
              model={model}
              selectedId={selectedId}
              busy={state.trailerBusy}
              error={state.trailerError}
              onRegenerate={state.regenerateTrailer}
              onSelect={setSelectedId}
            />
          </div>

          <ContextPanel model={model} bookId={bookId} labels={labels} segment={selected} onSelect={setSelectedId} />
        </main>
      )}

      {hover && hoveredSegment && <SegmentTooltip segment={hoveredSegment} rect={hover.rect} />}
    </div>
  );
}
