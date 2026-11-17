import { useCallback, useEffect, useMemo, useState } from "react";
import { AccountButton, AuthContext, HistoryPage, SignInGate, useAuth } from "./account";
import { api, auth, getUserKey, setUserKey, type AuthConfig, type BookInfo, type Me } from "./api";
import { BookContext, makeBookCtx } from "./book";
import { AnswerPage, HomePage } from "./pages/AskPage";
import { AdminPage } from "./pages/AdminPage";
import { PracticePage } from "./pages/PracticePage";
import { ContentsPage, ReaderPage } from "./pages/ReadPage";
import { href, useRoute } from "./router";
import { SiteFooter } from "./site";

function applyTheme(t: string) {
  if (!t || t === "system") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = t;
  try {
    localStorage.setItem("bookrag.theme", t || "system");
  } catch {
    /* storage unavailable */
  }
}

export default function App() {
  const [config, setConfig] = useState<AuthConfig | null>(null);
  const [me, setMeState] = useState<Me | null>(null);
  const [ready, setReady] = useState(false);
  const setMe = useCallback((m: Me | null) => {
    setMeState(m);
    if (m?.prefs.theme) applyTheme(m.prefs.theme);
  }, []);
  const signOut = useCallback(async () => {
    await auth.signOut();
    setMeState(null);
  }, []);

  useEffect(() => {
    Promise.all([auth.config(), auth.me()])
      .then(([c, m]) => {
        setConfig(c);
        setMe(m);
      })
      .catch(() => setConfig({ google_client_id: "", require_login: false, invite_only: false }))
      .finally(() => setReady(true));
  }, [setMe]);

  const authCtx = useMemo(() => ({ config, me, setMe, signOut }), [config, me, setMe, signOut]);
  if (!ready) return <div className="fatal muted">Opening…</div>;
  return (
    <AuthContext.Provider value={authCtx}>
      {config?.require_login && !me ? <SignInGate title="Study companion" /> : <Shell />}
    </AuthContext.Provider>
  );
}

function Shell() {
  const { me } = useAuth();
  const [books, setBooks] = useState<BookInfo[]>([]);
  const [error, setError] = useState("");
  const [settings, setSettings] = useState(false);
  const [llmReady, setLlmReady] = useState(true);
  const route = useRoute();

  useEffect(() => {
    api.books().then(setBooks).catch((e) => setError(`Can't reach the server: ${e.message}`));
    api.health().then((h) => setLlmReady(h.llm_configured)).catch(() => undefined);
  }, []);

  const book = books[0];
  const ctx = useMemo(() => (book ? makeBookCtx(book) : null), [book]);
  if (error) return <div className="fatal">{error}</div>;
  if (!ctx || !book) return <div className="fatal muted">Opening the book…</div>;

  const [section = "", sub = ""] = route.path;
  const q = route.query;
  let page;
  if (section === "ask" && q.get("q")) {
    page = <AnswerPage question={q.get("q")!} chapter={q.get("ch") ?? ""} mode={q.get("mode") ?? "explain"} section={q.get("sec") ?? undefined} />;
  } else if (section === "read") {
    page = sub && sub !== "formulas" && sub !== "glossary" ? <ReaderPage sectionId={sub} /> : <ContentsPage tab={sub} />;
  } else if (section === "practice") {
    page = <PracticePage key={sub + (q.get("ch") ?? "")} initialChapter={q.get("ch") ?? ""} tab={sub || "quiz"} />;
  } else if (section === "history") {
    page = <HistoryPage />;
  } else if (section === "admin") {
    page = <AdminPage />;
  } else {
    page = <HomePage />;
  }
  const active = section === "read" ? "read" : section === "practice" ? "practice" : section === "history" || section === "admin" ? "" : "ask";
  const hasKey = !!me?.has_key || !!getUserKey();

  return (
    <BookContext.Provider value={ctx}>
      <header className="topbar">
        <a className="brand" href={href("")}>
          <span className="brand-mark">A</span>
          <span className="brand-text">
            <strong>{book.title.split(":")[0]}</strong>
            <small>{book.edition ? `${book.edition} edition · ` : ""}Study companion</small>
          </span>
        </a>
        <nav className="mainnav" aria-label="Main">
          <a className={active === "ask" ? "on" : ""} href={href("")}>
            Ask
          </a>
          <a className={active === "read" ? "on" : ""} href={href("read")}>
            Read
          </a>
          <a className={active === "practice" ? "on" : ""} href={href("practice")}>
            Practice
          </a>
        </nav>
        <AccountButton onSettings={() => setSettings(true)} />
      </header>
      {!llmReady && !hasKey && active !== "read" && (
        <div className="banner">
          AI answers are off because no Gemini key is set. Reading and search still work.{" "}
          <button type="button" className="link" onClick={() => setSettings(true)}>
            Add a free key
          </button>
        </div>
      )}
      <main>{page}</main>
      <SiteFooter />
      {settings && <Settings onClose={() => setSettings(false)} />}
    </BookContext.Provider>
  );
}

function Settings({ onClose }: { onClose: () => void }) {
  const { me, setMe } = useAuth();
  const [key, setKey] = useState(me ? "" : getUserKey());
  const [theme, setTheme] = useState(document.documentElement.dataset.theme || "system");
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");

  const chooseTheme = (t: string) => {
    setTheme(t);
    applyTheme(t);
    if (me) auth.saveSettings({ theme: t }).then(setMe).catch(() => undefined);
  };
  const save = async () => {
    setError("");
    if (!me) {
      setUserKey(key.trim());
      onClose();
      return;
    }
    if (!key.trim()) return onClose();
    setSaving(true);
    try {
      setMe(await auth.saveSettings({ gemini_key: key.trim() }));
      onClose();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setSaving(false);
    }
  };
  const removeKey = async () => {
    if (me) setMe(await auth.saveSettings({ gemini_key: "" }));
    setUserKey("");
    setKey("");
  };

  return (
    <div className="modal-back" role="dialog" aria-modal="true" aria-label="Settings" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <h2>Settings</h2>
        <div className="field">
          <span>Appearance</span>
          <div className="seg">
            {["system", "light", "dark"].map((t) => (
              <button key={t} type="button" className={theme === t ? "on" : ""} onClick={() => chooseTheme(t)}>
                {t === "system" ? "Automatic" : t[0].toUpperCase() + t.slice(1)}
              </button>
            ))}
          </div>
        </div>
        <label className="field">
          <span>Your Gemini API key (optional)</span>
          {me?.has_key && <small className="key-saved">✓ A key ending in {me.key_hint} is saved to your account (encrypted).</small>}
          <input type="password" value={key} onChange={(e) => setKey(e.target.value)} placeholder={me?.has_key ? "Paste a new key to replace it" : "Paste a key from aistudio.google.com"} autoComplete="off" />
          <small className="muted">
            {me
              ? "Stored encrypted with your account and used only for your questions. It is never shown again."
              : "Kept only in this browser. Sign in to keep it with your account instead."}{" "}
            With your own key you are not limited by the shared free quota.
          </small>
        </label>
        {error && <div className="notice error">{error}</div>}
        <div className="modal-actions">
          {(me?.has_key || getUserKey()) && (
            <button type="button" className="btn" onClick={removeKey}>
              Remove key
            </button>
          )}
          <button type="button" className="btn primary" disabled={saving} onClick={save}>
            {saving ? "Saving…" : "Done"}
          </button>
        </div>
      </div>
    </div>
  );
}
