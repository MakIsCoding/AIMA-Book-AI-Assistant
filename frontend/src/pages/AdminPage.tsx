import { useCallback, useEffect, useState } from "react";
import { useAuth } from "../account";
import { admin, type AdminOverview, type AdminUser } from "../api";

const fmtDate = (t?: number | null) => (t ? new Date(t * 1000).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" }) : "—");
const ago = (t?: number | null) => {
  if (!t) return "never";
  const s = Date.now() / 1000 - t;
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} min ago`;
  if (s < 86400) return `${Math.round(s / 3600)} h ago`;
  return `${Math.round(s / 86400)} d ago`;
};

export function AdminPage() {
  const { me } = useAuth();
  const [ov, setOv] = useState<AdminOverview | null>(null);
  const [users, setUsers] = useState<AdminUser[] | null>(null);
  const [q, setQ] = useState("");
  const [error, setError] = useState("");
  const [confirmDelete, setConfirmDelete] = useState<string | null>(null);

  const load = useCallback(() => {
    admin.overview().then(setOv).catch((e) => setError(e.message));
  }, []);
  useEffect(load, [load]);
  useEffect(() => {
    const t = setTimeout(() => admin.users(q).then(setUsers).catch((e) => setError(e.message)), 200);
    return () => clearTimeout(t);
  }, [q]);

  if (!me?.is_admin) return <div className="page narrow"><p className="muted">This page is only for the site's admins.</p></div>;

  const act = async (fn: () => Promise<unknown>) => {
    try {
      await fn();
      setUsers(await admin.users(q));
      load();
    } catch (e) {
      setError((e as Error).message);
    }
  };
  const max = Math.max(1, ...(ov?.by_day.map((d) => d.n) ?? [1]));

  return (
    <div className="page admin">
      <h1 className="page-title">Admin</h1>
      {error && <div className="notice error">{error}</div>}
      {ov && (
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
        </>
      )}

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
                <th>Last sign-in</th>
                <th className="num">Questions (7 d / all)</th>
                <th>Key</th>
                <th>Status</th>
                <th />
              </tr>
            </thead>
            <tbody>
              {users?.map((u) => (
                <tr key={u.id} className={u.blocked ? "is-blocked" : ""}>
                  <td>
                    <div className="u-name">{u.name || "—"}</div>
                    <div className="muted small">{u.email}</div>
                  </td>
                  <td>{fmtDate(u.created)}</td>
                  <td>{ago(u.last_login)}</td>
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
          {users?.length === 0 && <p className="muted">No users yet.</p>}
        </div>
      </section>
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
