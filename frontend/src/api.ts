import type { Book, BookListItem, JobStatus, ProfileName, SegmentWords, TextSentence, Trailer } from "./types";

export const API_URL: string = (import.meta.env.VITE_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(
    public code: string,
    message: string,
    public status = 0,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(API_URL + path, init);
  } catch {
    throw new ApiError("network", `Cannot reach the analysis server at ${API_URL}. Is the backend running?`);
  }
  if (!res.ok) {
    let code = "http_error";
    let message = `The server answered with an error (${res.status}).`;
    try {
      const body = await res.json();
      if (body?.error?.message) {
        code = body.error.code ?? code;
        message = body.error.message;
      }
    } catch {
      // not JSON: keep the generic message
    }
    throw new ApiError(code, message, res.status);
  }
  return res.json() as Promise<T>;
}

export const api = {
  listBooks: () => request<BookListItem[]>("/books"),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<{ book_id: string; cached: boolean; stage: string }>("/books", { method: "POST", body: form });
  },
  status: (id: string) => request<JobStatus>(`/books/${id}/status`),
  book: (id: string) => request<Book>(`/books/${id}`),
  text: (id: string, from: string, to: string, signal?: AbortSignal) =>
    request<{ sentences: TextSentence[] }>(
      `/books/${id}/text?from=${encodeURIComponent(from)}&to=${encodeURIComponent(to)}`,
      { signal },
    ),
  setProfile: (id: string, profile: ProfileName) =>
    request<{ book_id: string; stage: string }>(`/books/${id}/profile`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ profile }),
    }),
  words: (id: string, segmentId: string) =>
    request<SegmentWords>(`/books/${id}/segments/${encodeURIComponent(segmentId)}/words`),
  regenerateTrailer: (id: string) =>
    request<{ trailer: Trailer; warnings: string[] }>(`/books/${id}/trailer`, { method: "POST" }),
};

export function errorMessage(err: unknown): string {
  return err instanceof Error ? err.message : "Something went wrong.";
}
