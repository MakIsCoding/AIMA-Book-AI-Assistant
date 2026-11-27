import { useCallback, useEffect, useRef, useState } from "react";
import { useAuth } from "../account";
import { admin, type AdminOverview, type AdminUser, type AnswersPage, type LoggedAnswerFull } from "../api";
import { Markdown } from "../components/Markdown";

const fmtDate = (t?: number | null) => (t ? new Date(t * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "—");
const ago = (t?: number | null) => {
  if (!t) return "never";
  const s = Date.now() / 1000 - t;
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
};
const AUTO_REFRESH_MS = 60_000;

/** Debounced effect that skips the very first run (the initial load already fetched that data). */
function useLaterEffect(fn: () => void, deps: unknown[], delay = 250) {
  const first = useRef(true);
  useEffect(() => {
    if (first.current) {
      first.current = false;
      return;
    }
    const t = setTimeout(fn, delay);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps);
}

export function AdminPage() {
  const { me } = useAuth();
  const [ov, setOv] = useState<AdminOverview | null>(null);
  const [users, setUsers] = useState<AdminUser[] | null>(null);
  const [answers, setAnswers] = useState<AnswersPage | null>(null);
  const [q, setQ] = useState(""); // users search
  const [aFilter, setAFilter] = useState("all");
  const [aQ, setAQ] = useState(""); // questions search
  const [loadingAnswers, setLoadingAnswers] = useState(false);
  const [busy, setBusy] = useState(false);
  const [updated, setUpdated] = useState<number | null>(null);
  const [, setClock] = useState(0); // re-renders "updated … ago"
  const [error, setError] = useState("");
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);

  // the latest view settings, so a background refresh keeps the search, filter and how many rows are shown
  const view = useRef({ q, aFilter, aQ, shown: 50 });
  view.current = { ...view.current, q, aFilter, aQ };
  const inFlight = useRef(false);

  /** Everything at once: the page appears complete, and later refreshes swap data in place. */
  const refresh = useCallback(async () => {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    const v = view.current;
    try {
      const [o, u, a] = await Promise.all([
        admin.overview(),
        admin.users(v.q),
        admin.answers(v.aFilter, v.aQ, 0, Math.min(200, Math.max(50, v.shown))),
      ]);
      setOv(o);
      setUsers(u);
      setAnswers(a);
      setUpdated(Date.now());
      setError("");
    } catch (e) {
      setError((e as Error).message);
    } finally {
      inFlight.current = false;
      setBusy(false);
    }
  }, []);

  const isAdmin = !!me?.is_admin;
  useEffect(() => {
    if (!isAdmin) return;
    void refresh();
    // refresh quietly every minute while the tab is visible, and right away when coming back to it
    const auto = setInterval(() => document.visibilityState === "visible" && void refresh(), AUTO_REFRESH_MS);
    const clock = setInterval(() => setClock((n) => n + 1), 15_000);
    const onVisible = () => document.visibilityState === "visible" && void refresh();
    document.addEventListener("visibilitychange", onVisible);
    return () => {
      clearInterval(auto);
      clearInterval(clock);
      document.removeEventListener("visibilitychange", onVisible);
    };
  }, [isAdmin, refresh]);

  // searches and filters fetch only their own section; old rows stay visible (dimmed) until new ones arrive
  useLaterEffect(() => {
    admin.users(q).then(setUsers).catch((e) => setError(e.message));
  }, [q]);
  useLaterEffect(() => {
    setLoadingAnswers(true);
    view.current.shown = 50;
    admin
      .answers(aFilter, aQ)
      .then(setAnswers)
      .catch((e) => setError(e.message))
      .finally(() => setLoadingAnswers(false));
  }, [aFilter, aQ]);

  if (!isAdmin) return <div className="page narrow"><p className="muted">This page is only for the site's admins.</p></div>;

  const act = async (fn: () => Promise<unknown>) => {
    try {
      await fn();
      await refresh();
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const loadMore = async () => {
    if (!answers) return;
    try {
      const p = await admin.answers(aFilter, aQ, answers.items.length);
      const next = { ...p, items: [...answers.items, ...p.items] };
      view.current.shown = next.items.length;
      setAnswers(next);
    } catch (e) {
      setError((e as Error).message);
    }
  };

  const ready = ov && users && answers;
  const max = Math.max(1, ...(ov?.by_day.map((d) => d.n) ?? [1]));

  return (
    <div className="page admin">
      <div className="admin-head">
        <h1 className="page-title">Admin</h1>
        <span className="admin-sync muted small" aria-live="polite">
          {busy ? "Updating…" : updated ? `Updated ${Math.round((Date.now() - updated) / 1000) < 20 ? "just now" : ago(updated / 1000)}` : ""}
        </span>
        <button type="button" className="btn" onClick={() => void refresh()} disabled={busy} title="Get the latest numbers without reloading the page">
          <svg className={busy ? "spin" : ""} viewBox="0 0 24 24" width="16" height="16" aria-hidden="true">
            <path fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" d="M20 11a8 8 0 1 0-2.3 5.7M20 4v7h-7" />
          </svg>
          Refresh
        </button>
      </div>
      {error && <div className="notice error">{error}</div>}
      {!ready ? (
        <AdminSkeleton />
      ) : (
        <>
          <div className="kpis">
            <Kpi label="Users" value={ov.users} sub={`${ov.new_7d} new this week`} />
            <Kpi label="Active (7 days)" value={ov.active_7d} sub={`${ov.blocked} blocked`} />
            <Kpi label="Questions (24 h)" value={ov.questions_24h} sub={`${ov.questions_7d} this week`} />
            <Kpi label="On your key (24 h)" value={ov.shared_key_24h} sub={`${ov.own_key_24h} used their own key`} />
            <Kpi label="Anonymous (24 h)" value={ov.anonymous_24h} sub="not signed in" />
            <Kpi label="Failed (24 h)" value={ov.failed_24h} sub="quota or errors" warn={ov.failed_24h > 0} />
          </div>
          <div className="admin-row">
            <section className="panel">
              <h2>Questions per day (last 14 days)</h2>
              <div className="bars" role="img" aria-label="Questions per day">
                {Array.from({ length: 15 }, (_, i) => {
                  const n = ov.by_day.find((d) => d.day === i)?.n ?? 0;
                  return (
                    <div key={i} className="bar" title={`${n} questions`}>
                      <span style={{ height: `${(n / max) * 100}%` }} />
                    </div>
                  );
                })}
              </div>
              <div className="bars-axis muted small">
                <span>14 days ago</span>
                <span>today</span>
              </div>
            </section>
            <section className="panel">
              <h2>Models used (24 h)</h2>
              {ov.models_24h.length === 0 && <p className="muted small">No questions yet.</p>}
              <ul className="model-list">
                {ov.models_24h.map((m) => (
                  <li key={m.model}>
                    <span>{m.model}</span>
                    <strong>{m.n}</strong>
                  </li>
                ))}
              </ul>
              <p className="muted small">User data is stored in {ov.backend === "postgres" ? "Postgres (Neon)" : "the local SQLite file"}.</p>
            </section>
          </div>

          <AnswersPanel page={answers} filter={aFilter} q={aQ} loading={loadingAnswers} onFilter={setAFilter} onQ={setAQ} onMore={loadMore} />

          <section className="panel">
            <div className="toolbar">
              <h2 className="grow">Users</h2>
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Search by email or name" />
              <a className="btn" href="/api/admin/users.csv">
                Export CSV
              </a>
            </div>
            <div className="table-wrap">
              <table className="users-table">
                <thead>
                  <tr>
                    <th>User</th>
                    <th>Joined</th>
                    <th>Last visit</th>
                    <th>Last question</th>
                    <th className="num">Questions (7 d / all)</th>
                    <th>Key</th>
                    <th>Status</th>
                    <th />
                  </tr>
                </thead>
                <tbody>
                  {users.map((u) => (
                    <tr key={u.id} className={u.blocked ? "is-blocked" : ""}>
                      <td>
                        <div className="u-name">{u.name || "—"}</div>
                        <div className="muted small">{u.email}</div>
                      </td>
                      <td>{fmtDate(u.created)}</td>
                      <td title={u.last_seen ? new Date(u.last_seen * 1000).toLocaleString() : ""}>
                        {ago(u.last_seen)}
                        <div className="muted small">signed in {ago(u.last_login)}</div>
                      </td>
                      <td title={u.last_question ? new Date(u.last_question * 1000).toLocaleString() : ""}>{u.last_question ? ago(u.last_question) : "—"}</td>
                      <td className="num">
                        {u.questions_7d} / {u.questions}
                      </td>
                      <td>{u.own_key ? <span className="tag ok" title="Saved their own Gemini key">own key</span> : <span className="tag" title="Uses your shared key">shared</span>}</td>
                      <td>{u.blocked ? <span className="tag warn">blocked</span> : <span className="tag ok">active</span>}</td>
                      <td>
                        <div className="actions">
                          {u.email === me.user.email ? (
                            <span className="muted small">you</span>
                          ) : confirmDelete === u.id ? (
                            <>
                              <button type="button" className="btn danger" onClick={() => act(() => admin.remove(u.id)).then(() => setConfirmDelete(null))}>
                                Delete
                              </button>
                              <button type="button" className="link" onClick={() => setConfirmDelete(null)}>
                                Cancel
                              </button>
                            </>
                          ) : (
                            <>
                              <button type="button" className="link" onClick={() => act(() => admin.block(u.id, !u.blocked))}>
                                {u.blocked ? "Unblock" : "Block"}
                              </button>
                              <button type="button" className="link danger" onClick={() => setConfirmDelete(u.id)}>
                                Delete
                              </button>
                            </>
                          )}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {users.length === 0 && <p className="muted">No users found.</p>}
            </div>
          </section>
        </>
      )}
    </div>
  );
}

/** Placeholder with the page's real shape, so nothing jumps when the data arrives. */
function AdminSkeleton() {
  return (
    <div className="admin-skeleton" aria-busy="true" aria-label="Loading admin data">
      <div className="kpis">
        {Array.from({ length: 6 }, (_, i) => (
          <div key={i} className="kpi skel-box" />
        ))}
      </div>
      <div className="admin-row">
        <div className="panel skel-box" style={{ height: 210 }} />
        <div className="panel skel-box" style={{ height: 210 }} />
      </div>
      <div className="panel skel-box" style={{ height: 320, marginTop: "1rem" }} />
      <div className="panel skel-box" style={{ height: 220, marginTop: "1rem" }} />
    </div>
  );
}

/* ------------------------------------------------------------------ questions & answers */
const FILTERS: { id: string; label: string; hint: string }[] = [
  { id: "all", label: "All", hint: "Every answered question" },
  { id: "down", label: "Not helpful", hint: "Readers pressed 👎" },
  { id: "not_in_book", label: "Not covered", hint: "Answered as not in the book: a gap or a retrieval miss" },
  { id: "partial", label: "Partly covered", hint: "Some part said to be not covered" },
  { id: "regenerated", label: "Regenerated", hint: "Readers asked for a new answer" },
  { id: "up", label: "Helpful", hint: "Readers pressed 👍" },
  { id: "failed", label: "Failed", hint: "Errors, quota or no key" },
];
const OUTCOME: Record<string, { label: string; cls: string }> = {
  answered: { label: "answered", cls: "ok" },
  partial: { label: "partly covered", cls: "warn" },
  not_in_book: { label: "not covered", cls: "warn" },
  no_key: { label: "no AI key", cls: "" },
  quota: { label: "quota", cls: "bad" },
  error: { label: "error", cls: "bad" },
};

function AnswersPanel({ page, filter, q, loading, onFilter, onQ, onMore }: {
  page: AnswersPage;
  filter: string;
  q: string;
  loading: boolean;
  onFilter: (f: string) => void;
  onQ: (q: string) => void;
  onMore: () => void;
}) {
  const [open, setOpen] = useState<number | null>(null); // stays open across background refreshes
  const items = page.items;

  return (
    <section className="panel">
      <div className="toolbar">
        <h2 className="grow">Questions &amp; answers</h2>
        <input value={q} onChange={(e) => onQ(e.target.value)} placeholder="Search questions or emails" />
        <a className="btn" href={`/api/admin/answers.jsonl?filter=${filter}`} title="Everything shown by this filter, with sources and ratings (one JSON per line)">
          Export data
        </a>
        <a className="btn" href={`/api/admin/testcases.json?filter=${filter}`} title="These questions in the test-set format (eval/aima3_reasoning.json), to review and add">
          Export as test cases
        </a>
      </div>
      <p className="muted small">
        Every question is kept with who asked it, what the search found and the answer, so weak answers can be found and
        fixed.
      </p>
      <div className="chips" role="tablist" aria-label="Filter answers">
        {FILTERS.map((f) => (
          <button key={f.id} type="button" role="tab" aria-selected={filter === f.id} className={`chip ${filter === f.id ? "on" : ""}`}
            title={f.hint} onClick={() => onFilter(f.id)}>
            {f.label} <span className="chip-n">{page.counts[f.id] ?? 0}</span>
          </button>
        ))}
      </div>
      <ul className={`qa-list ${loading ? "is-loading" : ""}`}>
        {items.map((a) => (
          <li key={a.id} className={open === a.id ? "open" : ""}>
            <button type="button" className="qa-row" onClick={() => setOpen(open === a.id ? null : a.id)} aria-expanded={open === a.id}>
              <span className="qa-q">{a.question || "(study notes)"}</span>
              <span className="qa-meta">
                <span className={`tag ${OUTCOME[a.outcome]?.cls ?? ""}`}>{OUTCOME[a.outcome]?.label ?? a.outcome}</span>
                {a.rating === 1 && <span className="tag ok" title="Reader found it helpful">👍</span>}
                {a.rating === -1 && <span className="tag bad" title={a.feedback || "Reader found it unhelpful"}>👎</span>}
                {a.regenerated && <span className="tag">regenerated</span>}
                {a.scope && <span className="tag">in {a.scope}</span>}
                <span className={`qa-who ${a.email ? "" : "muted"}`}>{a.email ?? "not signed in"}</span>
                <span className="muted small">{ago(a.created)} · {a.model ?? "—"}{a.latency_ms ? ` · ${(a.latency_ms / 1000).toFixed(1)} s` : ""}</span>
              </span>
            </button>
            {open === a.id && <AnswerDetail id={a.id} />}
          </li>
        ))}
      </ul>
      {items.length === 0 && <p className="muted">{q || filter !== "all" ? "No questions match." : "Nothing here yet."}</p>}
      {items.length < page.total && (
        <button type="button" className="btn" onClick={onMore}>
          Show more ({page.total - items.length} left)
        </button>
      )}
    </section>
  );
}

function AnswerDetail({ id }: { id: number }) {
  const [a, setA] = useState<LoggedAnswerFull | null>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    admin.answer(id).then(setA).catch((e) => setError(e.message));
  }, [id]);
  if (error) return <div className="notice error">{error}</div>;
  if (!a) return <div className="qa-detail muted small">Loading…</div>;
  const d = a.details;
  return (
    <div className="qa-detail">
      <dl className="qa-facts">
        <div><dt>Asked</dt><dd>{new Date(a.created * 1000).toLocaleString()}</dd></div>
        <div><dt>Asked by</dt><dd>{a.email ? <>{a.name ? `${a.name} · ` : ""}<a href={`mailto:${a.email}`}>{a.email}</a></> : a.signed_in ? "deleted account" : "not signed in"}</dd></div>
        <div><dt>Search</dt><dd>{d.strategy ?? "—"}{a.top_score != null ? `, best match ${(a.top_score * 100).toFixed(0)}%` : ""}</dd></div>
        <div><dt>Prompt</dt><dd>v{d.prompt_version ?? "?"}{a.cached ? " · served from cache" : ""}</dd></div>
      </dl>
      {a.feedback && <div className="notice"><strong>Reader's note:</strong> {a.feedback}</div>}
      {d.subqueries && d.subqueries.length > 1 && (
        <>
          <h3>Split into</h3>
          <ol className="qa-subs">{d.subqueries.map((s, i) => <li key={i}>{s}</li>)}</ol>
        </>
      )}
      <h3>Answer</h3>
      {a.answer ? <div className="qa-answer"><Markdown text={a.answer} /></div> : <p className="muted">{d.message || d.error || "No answer text."}</p>}
      <h3>Passages given to the AI ({d.sources?.length ?? 0})</h3>
      <ul className="qa-sources">
        {d.sources?.map((s) => (
          <li key={s.label} className={s.cited ? "cited" : ""}>
            <span className="qa-label">{s.label}</span>
            <span>{s.section ? `${s.section} ` : ""}{s.title || `Chapter ${s.chapter}`}</span>
            <span className="muted small">p. {s.pages.join(", ")}</span>
            {s.cited && <span className="tag ok">cited</span>}
          </li>
        ))}
      </ul>
    </div>
  );
}

function Kpi({ label, value, sub, warn }: { label: string; value: number; sub: string; warn?: boolean }) {
  return (
    <div className={`kpi ${warn ? "warn" : ""}`}>
      <span className="kpi-label">{label}</span>
      <strong>{value.toLocaleString()}</strong>
      <span className="muted small">{sub}</span>
    </div>
  );
}
