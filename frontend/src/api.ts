export type PageRef = { pdf: number; label: string };

export type BookCitation = {
  book_id: string;
  title: string;
  subtitle?: string;
  authors: string[];
  edition: string;
  year?: number;
  publisher?: string;
  isbn?: string;
};

export type ChapterInfo = {
  id: string;
  number: string;
  title: string;
  part: string;
  epigraph: string;
  start?: PageRef;
  end?: PageRef;
  kind: string;
};

export type BookInfo = BookCitation & {
  short_title: string;
  pdf_pages: number;
  stats: Record<string, number | null>;
  chapters: ChapterInfo[];
};

export type TocNode = {
  id: string;
  number: string;
  title: string;
  level: number;
  kind: string;
  part: string;
  start?: PageRef;
  end?: PageRef;
  epigraph: string;
  n_chunks: number;
  children: TocNode[];
};

export type SourceMeta = {
  label?: string;
  chunk_id: string;
  book: BookCitation;
  part: string;
  chapter: { number: string; title: string };
  section: { id: string; number: string; title: string; path: string[]; kind: string };
  pages: PageRef[];
  kind: string;
  ordinal: number;
  siblings: number;
  key_terms: string[];
  equation_ids: string[];
  figure_ids: string[];
  header: string;
  text: string;
  is_hit?: boolean;
  // search hits
  score?: number;
  rerank?: number | null;
  bm25_rank?: number | null;
  dense_rank?: number | null;
  pinned?: boolean;
};

export type Equation = {
  eq_id: string;
  book_id: string;
  number: string;
  latex: string;
  latex_source: string;
  text_layer: string;
  variables: string[];
  verified: boolean;
  verification_score: number;
  section_id: string;
  section_title: string;
  section_number: string;
  page: PageRef;
  bbox: number[];
  image_url: string;
};

export type Figure = {
  fig_id: string;
  book_id: string;
  kind: "figure" | "algorithm" | "table";
  number: string;
  caption: string;
  text: string;
  section_id: string;
  section_title: string;
  section_number: string;
  page: PageRef;
  bbox: number[];
  image_url: string;
};

export type Filters = {
  books: string[];
  chapters: string[];
  sections: string[];
  kinds: string[];
  include_notes: boolean;
  include_exercises: boolean;
};

export const emptyFilters = (): Filters => ({
  books: [],
  chapters: [],
  sections: [],
  kinds: [],
  include_notes: true,
  include_exercises: true,
});

export type AskDone = {
  type: "done";
  answer_markdown: string;
  not_in_book: boolean;
  message?: string;
  used_sources: string[];
  dropped_citations?: string[];
  equations: Record<string, Equation>;
  figures: Record<string, Figure>;
  cached?: boolean;
  model?: string | null;
  retrieval_only?: boolean;
  quota_exhausted?: boolean;
  log_id?: number | null; // id of this answer in the server's log, used for 👍/👎
  rating?: number; // the reader's own rating, remembered with the saved answer
};

export type AskEvent =
  | { type: "sources"; sources: SourceMeta[]; retrieval: Record<string, unknown>; mode?: string }
  | { type: "delta"; text: string }
  | { type: "reset" }
  | AskDone
  | { type: "error"; message: string };

export type QuizQuestion = {
  type: "mcq" | "true_false" | "short" | "numeric";
  question: string;
  options?: string[];
  answer: string;
  explanation: string;
  difficulty?: string;
  sources: string[];
};

export type QuizResult = {
  questions: QuizQuestion[];
  sources: SourceMeta[];
  equations?: Record<string, Equation>;
  model?: string;
  not_in_book?: boolean;
  message?: string;
  cached?: boolean;
};

export type SectionBrief = { id: string; number: string; title: string; level: number; kind: string; start?: PageRef; end?: PageRef };

export type ReadPage = {
  unit: SectionBrief & { epigraph: string; part: string };
  chapter: SectionBrief | null;
  target: string;
  blocks: { section: SectionBrief; chunks: SourceMeta[] }[];
  outline: SectionBrief[];
  sections: SectionBrief[];
  prev: SectionBrief | null;
  next: SectionBrief | null;
  equations: Record<string, Equation>;
  figures: Record<string, Figure>;
};

export type GlossaryEntry = {
  term: string;
  occurrences: { page: PageRef; section_id: string; sentence: string; section: string }[];
};

const KEY_STORAGE = "bookrag.gemini_key";

export function getUserKey(): string {
  try {
    return localStorage.getItem(KEY_STORAGE) || "";
  } catch {
    return "";
  }
}

export function setUserKey(key: string) {
  try {
    if (key) localStorage.setItem(KEY_STORAGE, key);
    else localStorage.removeItem(KEY_STORAGE);
  } catch {
    /* storage unavailable */
  }
}

function headers(): HeadersInit {
  const h: Record<string, string> = { "Content-Type": "application/json" };
  const key = getUserKey();
  if (key) h["X-Gemini-Key"] = key;
  return h;
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail || detail;
    } catch {
      /* not json */
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

export type AuthConfig = { google_client_id: string; require_login: boolean; invite_only: boolean };
export type Me = {
  user: { email: string; name: string; picture: string };
  is_admin?: boolean;
  prefs: { theme?: string };
  has_key: boolean;
  key_hint: string | null;
};
export type HistoryItem = { id: number; created: number; kind: string; question: string; scope: string };

const send = (method: string, url: string, body?: unknown) =>
  fetch(url, { method, headers: headers(), body: body === undefined ? undefined : JSON.stringify(body) });

export type AdminOverview = {
  backend: string; users: number; blocked: number; active_7d: number; new_7d: number;
  questions_24h: number; questions_7d: number; shared_key_24h: number; own_key_24h: number;
  anonymous_24h: number; failed_24h: number; by_day: { day: number; n: number }[]; models_24h: { model: string; n: number }[];
};
export type AdminUser = {
  id: string; email: string; name: string; created: number; last_login: number; blocked: boolean;
  own_key: boolean; questions: number; questions_7d: number; last_question: number | null; last_seen: number | null;
};

export type AnswerOutcome = "answered" | "partial" | "not_in_book" | "no_key" | "quota" | "error";
export type LoggedAnswer = {
  id: number; created: number; signed_in: boolean; email: string | null; name: string | null; kind: string; question: string; scope: string; outcome: AnswerOutcome;
  model: string | null; cached: boolean; regenerated: boolean; top_score: number | null; latency_ms: number | null;
  rating: number | null; feedback: string | null;
};
export type LoggedSource = { label: string; chunk_id: string; section: string; title: string; chapter: string; pages: string[]; cited: boolean };
export type LoggedAnswerFull = LoggedAnswer & {
  answer: string; rated_at: number | null;
  details: { strategy?: string; subqueries?: string[]; sources?: LoggedSource[]; message?: string; error?: string; prompt_version?: string };
};
export type AnswersPage = { total: number; counts: Record<string, number>; items: LoggedAnswer[] };

/** 👍 (1) / 👎 (-1) / undo (0) on an answer, with an optional note. */
export const rateAnswer = (id: number, rating: number, note = "") => send("POST", "/api/feedback", { id, rating, note }).then((r) => json(r));

export const admin = {
  answers: (filter = "all", q = "", offset = 0, limit = 50) =>
    fetch(`/api/admin/answers?filter=${filter}&q=${encodeURIComponent(q)}&offset=${offset}&limit=${limit}`).then((r) => json<AnswersPage>(r)),
  answer: (id: number) => fetch(`/api/admin/answers/${id}`).then((r) => json<LoggedAnswerFull>(r)),
  overview: () => fetch("/api/admin/overview").then((r) => json<AdminOverview>(r)),
  users: (q = "") => fetch(`/api/admin/users?q=${encodeURIComponent(q)}`).then((r) => json<AdminUser[]>(r)),
  block: (id: string, blocked: boolean) => send("POST", `/api/admin/users/${encodeURIComponent(id)}/block`, { blocked }).then((r) => json(r)),
  remove: (id: string) => send("DELETE", `/api/admin/users/${encodeURIComponent(id)}`).then((r) => json(r)),
};

export const auth = {
  config: () => fetch("/api/auth/config").then((r) => json<AuthConfig>(r)),
  me: async (): Promise<Me | null> => {
    const r = await fetch("/api/me");
    if (!r.ok) return null;
    const data = (await r.json()) as Me | { user: null };
    return data.user ? (data as Me) : null;
  },
  signIn: (credential: string) => send("POST", "/api/auth/google", { credential }).then((r) => json<Me>(r)),
  signOut: () => send("POST", "/api/auth/logout").then((r) => json(r)),
  saveSettings: (s: { theme?: string; gemini_key?: string }) => send("PUT", "/api/me/settings", s).then((r) => json<Me>(r)),
  history: () => fetch("/api/me/history").then((r) => json<HistoryItem[]>(r)),
  clearHistory: () => send("DELETE", "/api/me/history").then((r) => json(r)),
  deleteAccount: () => send("DELETE", "/api/me").then((r) => json(r)),
};

export const api = {
  health: () => fetch("/api/health").then((r) => json<{ status: string; books: string[]; llm_configured: boolean; allow_user_keys: boolean }>(r)),
  books: () => fetch("/api/books").then((r) => json<BookInfo[]>(r)),
  toc: (book: string) => fetch(`/api/books/${book}/toc`).then((r) => json<TocNode[]>(r)),
  section: (book: string, sectionId: string) =>
    fetch(`/api/books/${book}/sections/${encodeURIComponent(sectionId)}`).then((r) =>
      json<{ section: TocNode & { path: string[]; section_id: string }; children: { section_id: string; number: string; title: string }[]; chunks: SourceMeta[]; equations: Record<string, Equation>; figures: Record<string, Figure> }>(r),
    ),
  read: (book: string, sectionId: string) =>
    fetch(`/api/books/${book}/read/${encodeURIComponent(sectionId)}`).then((r) => json<ReadPage>(r)),
  chunk: (id: string) =>
    fetch(`/api/chunks/${encodeURIComponent(id)}`).then((r) =>
      json<SourceMeta & { equations: Record<string, Equation>; figures: Record<string, Figure>; prev_id?: string; next_id?: string }>(r),
    ),
  equations: (book: string, params: { chapter?: string; numbered?: boolean; q?: string }) => {
    const qs = new URLSearchParams();
    if (params.chapter) qs.set("chapter", params.chapter);
    if (params.numbered) qs.set("numbered", "true");
    if (params.q) qs.set("q", params.q);
    return fetch(`/api/books/${book}/equations?${qs}`).then((r) => json<Equation[]>(r));
  },
  figures: (book: string, chapter = "", kind = "") =>
    fetch(`/api/books/${book}/figures?chapter=${chapter}&kind=${kind}`).then((r) => json<Figure[]>(r)),
  glossary: (book: string, q = "") => fetch(`/api/books/${book}/glossary?q=${encodeURIComponent(q)}`).then((r) => json<GlossaryEntry[]>(r)),
  search: (query: string, filters: Filters, k = 12) =>
    fetch("/api/search", { method: "POST", headers: headers(), body: JSON.stringify({ query, filters, k }) }).then((r) =>
      json<{ hits: SourceMeta[]; timing_ms: Record<string, number> }>(r),
    ),
  quiz: (body: { topic: string; filters: Filters; n: number; types: string[]; difficulty: string }) =>
    fetch("/api/quiz", { method: "POST", headers: headers(), body: JSON.stringify(body) }).then((r) => json<QuizResult>(r)),
  exercises: (filters: Filters) =>
    fetch("/api/exercises", { method: "POST", headers: headers(), body: JSON.stringify(filters) }).then((r) => json<SourceMeta[]>(r)),
  pageUrl: (book: string, pdfPage: number, bbox?: number[]) =>
    `/api/books/${book}/page/${pdfPage}.png${bbox ? `?hl=${bbox.map((v) => v.toFixed(1)).join(",")}` : ""}`,
};

/** POST /api/ask and parse its server-sent events. */
export async function askStream(
  body: { question: string; mode: string; filters: Filters; scope_label: string; fresh?: boolean },
  onEvent: (ev: AskEvent) => void,
  signal?: AbortSignal,
): Promise<void> {
  const res = await fetch("/api/ask", { method: "POST", headers: headers(), body: JSON.stringify(body), signal });
  if (!res.ok || !res.body) {
    await json(res);
    return;
  }
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buf = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const frame = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      const line = frame.split("\n").find((l) => l.startsWith("data: "));
      if (line) onEvent(JSON.parse(line.slice(6)) as AskEvent);
    }
  }
}

export function pagesLabel(pages: PageRef[]): string {
  const labels = [...new Set(pages.map((p) => p.label))];
  if (!labels.length) return "";
  return labels.length === 1 ? `p. ${labels[0]}` : `pp. ${labels[0]}–${labels[labels.length - 1]}`;
}

export function bookCite(b: BookCitation): string {
  const authors = b.authors.length > 2 ? `${b.authors[0]} et al.` : b.authors.join(" & ");
  return `${authors}${authors ? ", " : ""}${b.title}${b.edition ? `, ${b.edition} ed.` : ""}${b.year ? ` (${b.year})` : ""}`;
}
