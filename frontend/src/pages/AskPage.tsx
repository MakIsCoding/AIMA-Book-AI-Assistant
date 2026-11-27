import { useEffect, useLayoutEffect, useRef, useState } from "react";
import { askStream, emptyFilters, pagesLabel, rateAnswer, type AskDone, type SourceMeta } from "../api";
import { ChapterBadge, useBook } from "../book";
import { Markdown } from "../components/Markdown";
import { SourceDrawer } from "../components/SourceDrawer";
import { go, href } from "../router";

const STARTERS = [
  "What is an intelligent agent?",
  "Explain the Bellman equation and every symbol in it",
  "Compare breadth-first search and A* search",
  "What is Bayes' rule and why is it useful?",
];

/** [S7, S10] / [S1-S3] -> [S7][S10] / [S1][S2][S3], so grouped citations become badges too. */
function splitCites(text: string): string {
  return text.replace(/\[\s*S\d+(?:\s*(?:,|;|-|–|and)\s*S?\d+)+\s*\]/gi, (m) => {
    const out: number[] = [];
    for (const part of m.slice(1, -1).split(/\s*(?:,|;|and)\s*/i)) {
      const r = part.match(/(\d+)\s*[-–]\s*S?(\d+)/i);
      if (r && +r[1] < +r[2] && +r[2] - +r[1] <= 20) for (let i = +r[1]; i <= +r[2]; i++) out.push(i);
      else for (const n of part.match(/\d+/g) ?? []) out.push(+n);
    }
    return [...new Set(out)].map((n) => `[S${n}]`).join("");
  });
}

const TEX: Record<string, string> = {
  alpha: "α", beta: "β", gamma: "γ", delta: "δ", epsilon: "ε", theta: "θ", lambda: "λ", pi: "π", sigma: "σ",
  leftarrow: "←", gets: "←", rightarrow: "→", infty: "∞", le: "≤", leq: "≤", ge: "≥", geq: "≥", neq: "≠",
  times: "×", cdot: "·", text: "", mathrm: "", operatorname: "",
};
/** Math isn't rendered inside `code`; turn `MAX-VALUE(s, $\alpha$, $\beta$)` into `MAX-VALUE(s, α, β)`. */
function codeSpanMath(text: string): string {
  return text.replace(/(?<!`)`([^`\n]+)`(?!`)/g, (span, body: string) =>
    body.includes("$")
      ? "`" + body.replace(/\$([^$]+)\$/g, (_m, m: string) => m.replace(/\\([A-Za-z]+)/g, (_k, k: string) => TEX[k] ?? k).replace(/[{}\\]/g, "")) + "`"
      : span,
  );
}

/** Questions are plain text, so show simple LaTeX the student typed as symbols: "$\\alpha$" -> "α". */
function plainMath(text: string): string {
  const sym = (m: string) => m.replace(/\\([A-Za-z]+)/g, (_k, k: string) => TEX[k] ?? k).replace(/[{}]/g, "");
  return text.replace(/\$([^$]{1,40})\$/g, (_m, m: string) => sym(m)).replace(/\\(alpha|beta|gamma|delta|epsilon|theta|lambda|pi|sigma)\b/g, (_m, k: string) => TEX[k]);
}

/** What to show while the answer streams: no placeholders, and nothing at all for an abstention. */
function streamingText(text: string): string {
  if (/^\s*\**\s*NOT[_ ]IN[_ ]BOOK/i.test(text)) return "";
  return text.replace(/\{\{[EF]\d+\}\}|\[[EF]\d+\]/g, "").replace(/\**NOT[_ ]IN[_ ]BOOK\**:?\**\s*/gi, "*Not covered in the passages found:* ");
}

/* ------------------------------------------------------------------ answer memory */
// Finished answers are kept in this browser, so a refresh or "back" shows them instantly instead of asking again.
const ANSWER_STORE = "bookrag.answers.v1";
const ANSWER_LIMIT = 20;
type SavedAnswer = { key: string; sources: SourceMeta[]; mode: string; done: AskDone };

function loadAnswer(key: string): SavedAnswer | null {
  try {
    const all: SavedAnswer[] = JSON.parse(localStorage.getItem(ANSWER_STORE) || "[]");
    return all.find((a) => a.key === key) ?? null;
  } catch {
    return null;
  }
}

function saveAnswer(entry: SavedAnswer) {
  try {
    const all: SavedAnswer[] = JSON.parse(localStorage.getItem(ANSWER_STORE) || "[]");
    const next = [entry, ...all.filter((a) => a.key !== entry.key)].slice(0, ANSWER_LIMIT);
    localStorage.setItem(ANSWER_STORE, JSON.stringify(next));
  } catch {
    /* storage full or unavailable: answers are simply not remembered */
  }
}

/* ------------------------------------------------------------------ ask box */
export function AskBox({ initial = "", chapter = "", big, compact, autoFocus, placeholder, onCancel }: {
  initial?: string;
  chapter?: string;
  big?: boolean;
  compact?: boolean;
  autoFocus?: boolean;
  placeholder?: string;
  onCancel?: () => void;
}) {
  const { book } = useBook();
  const [q, setQ] = useState(initial);
  const [ch, setCh] = useState(chapter);
  const ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => setQ(initial), [initial]);
  useEffect(() => setCh(chapter), [chapter]);
  useEffect(() => {
    if (autoFocus && ref.current) {
      ref.current.focus();
      ref.current.setSelectionRange(ref.current.value.length, ref.current.value.length);
    }
  }, [autoFocus]);
  // grow with the text (one line to ~8 lines), then scroll inside the box; the page never has to scroll
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    const max = parseFloat(getComputedStyle(el).lineHeight) * 8 + 24;
    el.style.height = `${Math.min(el.scrollHeight, max)}px`;
    el.style.overflowY = el.scrollHeight > max ? "auto" : "hidden";
  }, [q]);
  const submit = () => q.trim() && go("ask", { q: q.trim(), ch });
  return (
    <form
      className={`askbox ${big ? "big" : ""} ${compact ? "compact" : ""}`}
      onSubmit={(e) => {
        e.preventDefault();
        submit();
      }}
    >
      <textarea
        ref={ref}
        value={q}
        onChange={(e) => setQ(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey) {
            e.preventDefault();
            submit();
          } else if (e.key === "Escape" && onCancel) onCancel();
        }}
        rows={1}
        placeholder={placeholder ?? "Ask a question about the book…"}
        aria-label="Your question"
      />
      <div className="askbox-row">
        <label className="scope-pill" title="Where to search">
          <span className="sr-only">Search in</span>
          <svg viewBox="0 0 24 24" width="15" height="15" aria-hidden="true">
            <path fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round" d="M4 5.5A2.5 2.5 0 0 1 6.5 3H20v15H6.5A2.5 2.5 0 0 0 4 20.5zM4 20.5A2.5 2.5 0 0 0 6.5 23H20" />
          </svg>
          <select value={ch} onChange={(e) => setCh(e.target.value)}>
            <option value="">Whole book</option>
            {book.chapters.map((c) => (
              <option key={c.id} value={c.number}>
                Ch {c.number} · {c.title}
              </option>
            ))}
          </select>
        </label>
        {big && <span className="askbox-hint">Enter to ask · Shift + Enter for a new line</span>}
        <span className="askbox-actions">
          {onCancel && (
            <button className="btn ghost" type="button" onClick={onCancel}>
              Cancel
            </button>
          )}
          <button className="send-btn" type="submit" disabled={!q.trim()} aria-label="Ask" title="Ask (Enter)">
            <svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true">
              <path fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" d="M12 19V5M5.5 11.5 12 5l6.5 6.5" />
            </svg>
          </button>
        </span>
      </div>
    </form>
  );
}

/* ------------------------------------------------------------------ home */
export function HomePage() {
  const { book } = useBook();
  const first = book.chapters[0];
  return (
    <div className="home">
      <p className="eyebrow center">{book.authors.join(" & ")}</p>
      <h1 className="home-title">{book.title}</h1>
      <p className="home-sub">Ask anything. Every answer comes only from this book, with the chapter and page it came from.</p>
      <AskBox big />
      <div className="starters">
        {STARTERS.map((s) => (
          <a key={s} className="starter" href={href("ask", { q: s })}>
            {s}
          </a>
        ))}
      </div>
      <div className="home-paths">
        <a className="path" href={href(`read/${first?.id ?? ""}`)}>
          <strong>Start reading</strong>
          <span>Chapter 1 · {first?.title}</span>
        </a>
        <a className="path" href={href("read")}>
          <strong>Browse the chapters</strong>
          <span>
            {book.chapters.filter((c) => c.kind === "core").length} chapters
            {book.chapters.some((c) => c.kind === "appendix") && ` + ${book.chapters.filter((c) => c.kind === "appendix").length} appendices`}
          </span>
        </a>
        <a className="path" href={href("practice")}>
          <strong>Test yourself</strong>
          <span>Quizzes and the book's exercises</span>
        </a>
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ answer */
export function AnswerPage({ question, chapter, mode = "explain", section }: { question: string; chapter: string; mode?: string; section?: string }) {
  const { book, color, chapter: chapterInfo } = useBook();
  const [sources, setSources] = useState<SourceMeta[]>([]);
  const [text, setText] = useState("");
  const [retrying, setRetrying] = useState(false);
  const [done, setDone] = useState<AskDone | null>(null);
  const [detected, setDetected] = useState(mode);
  const [error, setError] = useState("");
  const [open, setOpen] = useState<SourceMeta | null>(null);
  const [editing, setEditing] = useState(false);
  const qkey = JSON.stringify([book.book_id, question.trim(), chapter, mode, section ?? ""]);
  // "Regenerate" asks again for this exact question, skipping the browser's and the server's saved answer
  const [regen, setRegen] = useState({ key: "", n: 0 });
  const fresh = regen.key === qkey && regen.n > 0;
  const resetPending = useRef(false);

  useEffect(() => {
    setEditing(false);
    setText("");
    setError("");
    setRetrying(false);
    const key = qkey;
    const saved = fresh ? null : loadAnswer(key);
    if (saved) {
      // already answered in this browser: show it, don't ask again
      setSources(saved.sources);
      setDetected(saved.mode);
      setDone(saved.done);
      return;
    }
    setSources([]);
    setDone(null);
    const ctl = new AbortController();
    let got: SourceMeta[] = [];
    let gotMode = mode;
    const filters = emptyFilters();
    filters.books = [book.book_id];
    if (section) filters.sections = [section];
    else if (chapter) filters.chapters = [chapter];
    askStream(
      { question, mode, filters, scope_label: section ? question : "", fresh },
      (ev) => {
        if (ev.type === "sources") {
          got = ev.sources;
          setSources(ev.sources);
          if (ev.mode) {
            gotMode = ev.mode;
            setDetected(ev.mode);
          }
        } else if (ev.type === "reset") {
          // a model got busy mid-answer; keep showing the text until the next model starts
          resetPending.current = true;
          setRetrying(true);
        } else if (ev.type === "delta") {
          if (resetPending.current) {
            resetPending.current = false;
            setRetrying(false);
            setText(ev.text);
          } else setText((t) => t + ev.text);
        } else if (ev.type === "done") {
          setRetrying(false);
          setDone(ev);
          // remember real answers (and clean "not in the book" replies), not quota/no-key fallbacks
          if ((ev.answer_markdown || ev.not_in_book) && !ev.retrieval_only) saveAnswer({ key, sources: got, mode: gotMode, done: ev });
        } else if (ev.type === "error") setError(ev.message);
      },
      ctl.signal,
    ).catch((e) => {
      if ((e as Error).name !== "AbortError") setError((e as Error).message);
    });
    return () => ctl.abort();
  }, [qkey, question, chapter, mode, section, book.book_id, fresh, regen.n]);

  const byLabel = new Map(sources.map((s) => [s.label!, s]));
  const body = codeSpanMath(splitCites(done?.answer_markdown || (!done ? streamingText(text) : "")));
  // citations are numbered 1, 2, 3... in the order they first appear in the answer
  const order = [...new Set([...body.matchAll(/\[S(\d+)\]/g)].map((m) => `S${m[1]}`))].filter((l) => byLabel.has(l));
  const citeNum = new Map(order.map((l, i) => [l, String(i + 1)]));
  const citedSources = order.map((l) => byLabel.get(l)!) as SourceMeta[];
  const shown = done && citedSources.length ? citedSources : sources.filter((s) => s.is_hit !== false).slice(0, 6);
  // one card per section, listing every passage cited from it
  const groups: { key: string; items: SourceMeta[] }[] = [];
  for (const s of shown) {
    const g = groups.find((x) => x.key === s.section.id);
    if (g) g.items.push(s);
    else groups.push({ key: s.section.id, items: [s] });
  }
  const chapters = [...new Set(shown.map((s) => s.chapter.number).filter(Boolean))];
  const citeColor = (label: string) => {
    const s = byLabel.get(label);
    return s ? color(s.chapter.number) : undefined;
  };
  const thinking = !done && !body && !error;

  return (
    <div className="answer-page">
      <article className="answer">
        <div className="answer-head">
          <div className="answer-kind">
            {mode === "notes" ? "Study notes" : detected === "compare" ? "Comparison" : "Answer"}
            {chapter && !section && <> · in Chapter {chapter}: {chapterInfo(chapter)?.title}</>}
          </div>
          {!editing && (mode === "explain" || mode === "compare") && (
            <button type="button" className="link edit-q" onClick={() => setEditing(true)}>
              Edit question
            </button>
          )}
        </div>
        {editing ? (
          <AskBox initial={question} chapter={chapter} autoFocus onCancel={() => setEditing(false)} />
        ) : (
          <h1 className={`answer-q ${question.length > 260 ? "long" : question.length > 110 ? "medium" : ""}`}>{plainMath(question)}</h1>
        )}

        {chapters.length > 0 && (
          <div className="from-line">
            <span className="muted">From</span>
            {chapters.map((n) => (
              <a key={n} className="chip-ch" href={href(`read/${chapterInfo(n)?.id ?? ""}`)} style={{ ["--c" as string]: color(n) }}>
                Chapter {n} · {chapterInfo(n)?.title}
              </a>
            ))}
          </div>
        )}

        {thinking && (
          <div className="thinking">
            <span className="dot" />
            {sources.length ? `Reading ${sources.length} passages from the book…` : "Searching the book…"}
          </div>
        )}
        {retrying && <div className="notice">The AI model was busy, so another one is finishing the answer…</div>}
        {error && <div className="notice error">{error}</div>}
        {done?.not_in_book && (
          <div className="notice">
            <strong>This isn't covered in the book.</strong> {done.message} {sources.length > 0 && "The closest passages are below."}
          </div>
        )}
        {done?.retrieval_only && <div className="notice">{done.message}</div>}

        {body && (
          <div className={`answer-body ${retrying ? "stale" : ""}`}>
            <Markdown
              text={body}
              equations={done?.equations}
              figures={done?.figures}
              onCite={(l) => byLabel.get(l) && setOpen(byLabel.get(l)!)}
              citeColor={citeColor}
              citeNumber={(l) => citeNum.get(l)}
            />
          </div>
        )}
        {done && !done.retrieval_only && (done.answer_markdown || done.not_in_book) && (
          <div className="answer-tools">
            {done.answer_markdown && (
              <button type="button" className="link" onClick={() => navigator.clipboard?.writeText(done.answer_markdown)}>
                Copy answer
              </button>
            )}
            <button type="button" className="link" onClick={() => setRegen((r) => ({ key: qkey, n: r.key === qkey ? r.n + 1 : 1 }))} title="Write a new answer to the same question">
              Regenerate answer
            </button>
            {done.answer_markdown && (
              <a className="link" href={href("practice", { ch: chapters[0] })}>
                Quiz me on this
              </a>
            )}
            {done.log_id != null && (
              <Feedback
                key={done.log_id}
                logId={done.log_id}
                rating={done.rating ?? 0}
                onRated={(rating) => {
                  const next = { ...done, rating };
                  setDone(next);
                  saveAnswer({ key: qkey, sources, mode: detected, done: next });
                }}
              />
            )}
          </div>
        )}
      </article>

      {shown.length > 0 && (
        <section className="sources">
          <h2>{citedSources.length ? "Where this comes from" : "Most relevant passages"}</h2>
          <ol className="source-list">
            {groups.map(({ key, items }) => {
              const s = items[0];
              const pages = items.flatMap((x) => x.pages).sort((a, b) => a.pdf - b.pdf);
              return (
                <li key={key}>
                  <button type="button" className="source-card" style={{ ["--c" as string]: color(s.chapter.number) }} onClick={() => setOpen(s)}>
                    <span className="src-nums">
                      {items.map((x) => (
                        <span key={x.chunk_id} className="src-num">{citeNum.get(x.label!) ?? "•"}</span>
                      ))}
                    </span>
                    <span className="src-main">
                      <span className="src-title">
                        {s.section.number} {s.section.title}
                      </span>
                      <span className="src-where">
                        <ChapterBadge num={s.chapter.number} /> {s.chapter.title} · {pagesLabel(pages)}
                        {items.length > 1 && ` · ${items.length} passages`}
                        {s.kind === "exercise" && <span className="tag amber">exercise</span>}
                        {s.kind === "figure" && <span className="tag violet">figure</span>}
                      </span>
                      <span className="src-snippet">{snippet(s.text)}</span>
                    </span>
                  </button>
                </li>
              );
            })}
          </ol>
        </section>
      )}
      {(done || error) && !editing && (
        <div className="ask-dock">
          <AskBox compact chapter={chapter} placeholder="Ask another question about the book…" />
        </div>
      )}
      {open && <SourceDrawer source={open} onClose={() => setOpen(null)} />}
    </div>
  );
}

/* ------------------------------------------------------------------ feedback */
const Thumb = ({ down }: { down?: boolean }) => (
  <svg viewBox="0 0 24 24" width="16" height="16" aria-hidden="true" style={down ? { transform: "rotate(180deg)" } : undefined}>
    <path fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round"
      d="M7 11v9H4.5A1.5 1.5 0 0 1 3 18.5v-6A1.5 1.5 0 0 1 4.5 11zm0 0 4-8a2.5 2.5 0 0 1 2.5 2.5V9h5.2a2 2 0 0 1 2 2.3l-1.2 7A2 2 0 0 1 17.5 20H7" />
  </svg>
);

/** "Helpful?" 👍/👎. A 👎 asks (optionally) what was wrong; the answer and this note are reviewed to improve the app. */
function Feedback({ logId, rating, onRated }: { logId: number; rating: number; onRated: (r: number) => void }) {
  const [asking, setAsking] = useState(false);
  const [note, setNote] = useState("");
  const [thanks, setThanks] = useState(false);
  const [error, setError] = useState("");
  const send = async (r: number, text = "") => {
    setError("");
    try {
      await rateAnswer(logId, r, text);
      onRated(r);
      setAsking(r === -1 && !text);
      setThanks(r !== 0 && (r === 1 || !!text));
    } catch (e) {
      setError((e as Error).message);
    }
  };
  return (
    <span className="feedback">
      {thanks && !asking ? (
        <span className="muted small">Thanks, this helps improve the answers.</span>
      ) : (
        <span className="muted small">Helpful?</span>
      )}
      <button type="button" className={`thumb ${rating === 1 ? "on" : ""}`} aria-pressed={rating === 1} aria-label="Helpful"
        title="Helpful" onClick={() => send(rating === 1 ? 0 : 1)}>
        <Thumb />
      </button>
      <button type="button" className={`thumb ${rating === -1 ? "on bad" : ""}`} aria-pressed={rating === -1} aria-label="Not helpful"
        title="Not helpful" onClick={() => (rating === -1 ? send(0) : send(-1))}>
        <Thumb down />
      </button>
      {asking && (
        <form
          className="feedback-note"
          onSubmit={(e) => {
            e.preventDefault();
            if (note.trim()) void send(-1, note.trim());
            else {
              setAsking(false);
              setThanks(true);
            }
          }}
        >
          <input autoFocus value={note} maxLength={1000} onChange={(e) => setNote(e.target.value)}
            placeholder="What was wrong or missing? (optional)" aria-label="What was wrong or missing?" />
          <button type="submit" className="btn">Send</button>
          <button type="button" className="link" onClick={() => { setAsking(false); setThanks(true); }}>Skip</button>
        </form>
      )}
      {error && <span className="notice error small">{error}</span>}
    </span>
  );
}

function snippet(text: string): string {
  return text
    .replace(/\$\$[\s\S]*?\$\$/g, " [equation] ")
    .replace(/```[\s\S]*?```/g, " ")
    .replace(/\[(Figure|Table) [^\]]+\]/g, "")
    .replace(/\^\{([^}]*)\}|\^(\S)/g, (_m, a, b) => (a ?? b))
    .replace(/_\{([^}]*)\}/g, "$1")
    .replace(/∗/g, "*")
    .replace(/\s+/g, " ")
    .trim()
    .slice(0, 180);
}
