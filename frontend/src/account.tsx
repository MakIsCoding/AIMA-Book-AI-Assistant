import { createContext, useContext, useEffect, useRef, useState } from "react";
import { auth, type AuthConfig, type HistoryItem, type Me } from "./api";
import { href } from "./router";
import { Credit } from "./site";

type AuthCtx = {
  config: AuthConfig | null;
  me: Me | null;
  setMe: (m: Me | null) => void;
  signOut: () => Promise<void>;
};

export const AuthContext = createContext<AuthCtx>({ config: null, me: null, setMe: () => undefined, signOut: async () => undefined });
export const useAuth = () => useContext(AuthContext);

declare global {
  interface Window {
    google?: {
      accounts: {
        id: {
          initialize: (o: { client_id: string; callback: (r: { credential: string }) => void; ux_mode?: string }) => void;
          renderButton: (el: HTMLElement, o: Record<string, unknown>) => void;
        };
      };
    };
  }
}

let gisLoading: Promise<void> | null = null;
function loadGis(): Promise<void> {
  if (window.google?.accounts) return Promise.resolve();
  gisLoading ??= new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = "https://accounts.google.com/gsi/client";
    s.async = true;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error("Could not load Google sign-in"));
    document.head.appendChild(s);
  });
  return gisLoading;
}

/** Google's own "Sign in with Google" button. The ID token is verified by our server. */
export function GoogleButton({ onDone }: { onDone?: () => void }) {
  const { config, setMe } = useAuth();
  const ref = useRef<HTMLDivElement>(null);
  const [error, setError] = useState("");
  useEffect(() => {
    if (!config?.google_client_id) return;
    loadGis()
      .then(() => {
        window.google!.accounts.id.initialize({
          client_id: config.google_client_id,
          callback: async ({ credential }) => {
            try {
              setMe(await auth.signIn(credential));
              onDone?.();
            } catch (e) {
              setError((e as Error).message);
            }
          },
        });
        if (ref.current) window.google!.accounts.id.renderButton(ref.current, { theme: "outline", size: "large", shape: "pill", text: "signin_with" });
      })
      .catch((e) => setError(e.message));
  }, [config?.google_client_id, setMe, onDone]);
  return (
    <div className="gbtn">
      <div ref={ref} />
      {error && <div className="notice error">{error}</div>}
    </div>
  );
}

/** Full-screen sign-in for private deployments (REQUIRE_LOGIN=true). */
export function SignInGate({ title }: { title: string }) {
  const { config } = useAuth();
  return (
    <div className="gate">
      <div className="brand-mark big">A</div>
      <h1>{title}</h1>
      <p className="muted">Sign in to study with this book. Your questions, settings and key stay private to your account.</p>
      {config?.invite_only && <p className="muted small">This site is invite-only. Use the Google account you were invited with.</p>}
      <GoogleButton />
      <div className="gate-foot">
        <Credit /> · <a href="/privacy">Privacy</a> · <a href="/terms">Terms</a>
      </div>
    </div>
  );
}

/** Top-bar control: "Sign in" or the user's avatar with a small menu. */
export function AccountButton({ onSettings }: { onSettings: () => void }) {
  const { config, me, signOut } = useAuth();
  const [open, setOpen] = useState(false);
  const [signin, setSignin] = useState(false);
  if (!config?.google_client_id) {
    return (
      <button type="button" className="icon-btn" onClick={onSettings} aria-label="Settings" title="Settings">
        ⚙
      </button>
    );
  }
  if (!me) {
    return (
      <>
        <button type="button" className="btn" onClick={() => setSignin(true)}>
          Sign in
        </button>
        {signin && (
          <div className="modal-back" onClick={() => setSignin(false)}>
            <div className="modal center" onClick={(e) => e.stopPropagation()}>
              <h2>Sign in</h2>
              <p className="muted">Keep your question history and your own Gemini key with your account.</p>
              <GoogleButton onDone={() => setSignin(false)} />
              <button type="button" className="link" onClick={() => { setSignin(false); onSettings(); }}>
                Continue without signing in
              </button>
            </div>
          </div>
        )}
      </>
    );
  }
  const initial = (me.user.name || me.user.email)[0]?.toUpperCase();
  return (
    <div className="account">
      <button type="button" className="avatar" onClick={() => setOpen(!open)} aria-label="Account menu" aria-expanded={open}>
        {me.user.picture ? <img src={me.user.picture} alt="" referrerPolicy="no-referrer" /> : initial}
      </button>
      {open && (
        <>
          <div className="menu-scrim" onClick={() => setOpen(false)} />
          <div className="menu" role="menu">
            <div className="menu-head">
              <strong>{me.user.name}</strong>
              <span className="muted small">{me.user.email}</span>
            </div>
            <a role="menuitem" href={href("history")} onClick={() => setOpen(false)}>
              Your questions
            </a>
            {me.is_admin && (
              <a role="menuitem" href={href("admin")} onClick={() => setOpen(false)}>
                Admin
              </a>
            )}
            <button role="menuitem" type="button" onClick={() => { setOpen(false); onSettings(); }}>
              Settings
            </button>
            <button role="menuitem" type="button" onClick={() => { setOpen(false); void signOut(); }}>
              Sign out
            </button>
          </div>
        </>
      )}
    </div>
  );
}

export function HistoryPage() {
  const { me, setMe } = useAuth();
  const [items, setItems] = useState<HistoryItem[] | null>(null);
  const [confirm, setConfirm] = useState(false);
  useEffect(() => {
    if (me) auth.history().then(setItems).catch(() => setItems([]));
  }, [me]);
  if (!me) return <div className="page narrow"><p className="muted">Sign in to keep a history of your questions.</p></div>;
  const label: Record<string, string> = { explain: "Question", compare: "Comparison", notes: "Study notes", quiz: "Quiz" };
  return (
    <div className="page narrow">
      <h1 className="page-title">Your questions</h1>
      {items === null && <div className="thinking"><span className="dot" />Loading…</div>}
      {items?.length === 0 && <p className="muted">Nothing yet. Questions you ask while signed in appear here.</p>}
      <ol className="history">
        {items?.map((h) => (
          <li key={h.id}>
            <a href={h.kind === "quiz" ? href("practice", { ch: h.scope.split(",")[0] }) : href("ask", { q: h.question, mode: h.kind === "notes" ? "notes" : undefined })}>
              <span className="eyebrow">{label[h.kind] ?? h.kind}</span>
              <span className="h-q">{h.question}</span>
              <span className="muted small">{new Date(h.created * 1000).toLocaleString()}</span>
            </a>
          </li>
        ))}
      </ol>
      <div className="danger-zone">
        {items && items.length > 0 && (
          <button type="button" className="btn" onClick={() => auth.clearHistory().then(() => setItems([]))}>
            Clear history
          </button>
        )}
        {!confirm ? (
          <button type="button" className="link danger" onClick={() => setConfirm(true)}>
            Delete my account
          </button>
        ) : (
          <span className="confirm">
            This removes your account, saved key and history.{" "}
            <button type="button" className="btn danger" onClick={() => auth.deleteAccount().then(() => { setMe(null); location.hash = "#/"; })}>
              Delete everything
            </button>{" "}
            <button type="button" className="link" onClick={() => setConfirm(false)}>
              Cancel
            </button>
          </span>
        )}
      </div>
    </div>
  );
}
