"""User accounts: Google sign-in, signed session cookies, per-user settings and history.

* Identity comes from a Google ID token verified with Google's public keys (signature, audience,
  expiry, issuer); we never see passwords.
* Sessions are HMAC-signed cookies (HttpOnly, SameSite=Lax, Secure in production).
* A user's own Gemini key is encrypted at rest (Fernet / AES-128-CBC + HMAC) and never returned.
* Access can be limited to invited emails or domains (ALLOWED_EMAILS / ALLOWED_DOMAINS).
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import time
from dataclasses import dataclass

from .config import ROOT, settings

SESSION_COOKIE = "bsd_session"
SESSION_DAYS = 30


def _load_secret() -> bytes:
    """SESSION_SECRET from the environment; locally a random one is created once and kept."""
    if settings.session_secret:
        return settings.session_secret.encode()
    if settings.cookie_secure:  # production without a fixed secret: every redeploy would sign users out
        import logging

        logging.getLogger("bookrag").warning("SESSION_SECRET is not set; using a generated one. Set it in production.")
    path = ROOT / "data" / ".session_secret"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(secrets.token_urlsafe(48), encoding="utf-8")
    return path.read_text(encoding="utf-8").strip().encode()


SECRET = _load_secret()


def _fernet():
    from cryptography.fernet import Fernet

    key = base64.urlsafe_b64encode(hashlib.sha256(b"bookrag-user-keys:" + SECRET).digest())
    return Fernet(key)


# ------------------------------------------------------------------ sessions
def sign_session(user_id: str) -> str:
    exp = int(time.time()) + SESSION_DAYS * 86400
    payload = f"{user_id}|{exp}"
    sig = hmac.new(SECRET, payload.encode(), hashlib.sha256).hexdigest()
    return base64.urlsafe_b64encode(f"{payload}|{sig}".encode()).decode()


def read_session(token: str | None) -> str | None:
    if not token:
        return None
    try:
        user_id, exp, sig = base64.urlsafe_b64decode(token.encode()).decode().rsplit("|", 2)
    except Exception:
        return None
    good = hmac.new(SECRET, f"{user_id}|{exp}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, good) or int(exp) < time.time():
        return None
    return user_id


# ------------------------------------------------------------------ google
class SignInError(Exception):
    pass


def verify_google_credential(credential: str) -> dict:
    if not settings.google_client_id:
        raise SignInError("Google sign-in is not configured on this server.")
    from google.auth.transport import requests as g_requests
    from google.oauth2 import id_token

    try:
        # 60 s tolerance: a server clock that is slightly off must not break sign-in
        info = id_token.verify_oauth2_token(credential, g_requests.Request(), settings.google_client_id,
                                            clock_skew_in_seconds=60)
    except Exception as exc:  # bad signature, wrong audience, expired...
        import logging

        logging.getLogger("bookrag").warning("Google sign-in verification failed: %s: %s", type(exc).__name__, exc)
        raise SignInError("Google sign-in could not be verified.") from exc
    if info.get("iss") not in ("accounts.google.com", "https://accounts.google.com"):
        raise SignInError("Unexpected token issuer.")
    if not info.get("email_verified"):
        raise SignInError("Your Google email address is not verified.")
    email = info["email"].lower()
    if settings.allowed_emails or settings.allowed_domains:
        domain = email.split("@")[-1]
        if email not in settings.allowed_emails and domain not in settings.allowed_domains:
            raise SignInError("This account is not on the invite list for this site.")
    return {"id": "g:" + info["sub"], "email": email, "name": info.get("name", ""), "picture": info.get("picture", "")}


# ------------------------------------------------------------------ storage
@dataclass
class User:
    id: str
    email: str
    name: str
    picture: str
    blocked: bool = False


class BlockedUser(SignInError):
    pass


class AccountStore:
    """Users, settings, history and usage, on Neon Postgres (DATABASE_URL) or local SQLite."""

    def __init__(self, path=None, url: str | None = None):
        from .db import Database

        self.db = Database(settings.database_url if url is None else url, path or settings.accounts_db)

    @property
    def backend(self) -> str:
        return self.db.kind

    # users
    def upsert(self, info: dict) -> User:
        existing = self.get(info["id"], include_blocked=True)
        if existing and existing.blocked:
            raise BlockedUser("This account has been blocked by the site owner.")
        now = time.time()
        self.db.execute(
            "INSERT INTO users(id, email, name, picture, created, last_login, last_seen) VALUES (?,?,?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET email=excluded.email, name=excluded.name, "
            "picture=excluded.picture, last_login=excluded.last_login, last_seen=excluded.last_seen",
            (info["id"], info["email"], info["name"], info["picture"], now, now, now),
        )
        self.db.execute("INSERT INTO settings(user_id) VALUES (?) ON CONFLICT(user_id) DO NOTHING", (info["id"],))
        return User(info["id"], info["email"], info["name"], info["picture"])

    def get(self, user_id: str | None, include_blocked: bool = False) -> User | None:
        if not user_id:
            return None
        row = self.db.one("SELECT id, email, name, picture, blocked FROM users WHERE id=?", (user_id,))
        if not row:
            return None
        user = User(row[0], row[1], row[2] or "", row[3] or "", bool(row[4]))
        return user if include_blocked or not user.blocked else None

    def delete(self, user_id: str) -> None:
        for table, col in (("history", "user_id"), ("qa_log", "user_id"), ("settings", "user_id"), ("users", "id")):
            self.db.execute(f"DELETE FROM {table} WHERE {col}=?", (user_id,))
        self.db.execute("UPDATE usage SET user_id=NULL WHERE user_id=?", (user_id,))

    def touch(self, user_id: str, every: float = 300) -> None:
        """Record that a signed-in user visited. Sessions last weeks, so sign-in time alone says little
        about who is still using the site. Writes at most once per `every` seconds per user."""
        now = time.time()
        self.db.execute("UPDATE users SET last_seen=? WHERE id=? AND (last_seen IS NULL OR last_seen < ?)",
                        (now, user_id, now - every))

    def set_blocked(self, user_id: str, blocked: bool) -> None:
        self.db.execute("UPDATE users SET blocked=? WHERE id=?", (blocked, user_id))

    # settings
    def prefs(self, user_id: str) -> dict:
        row = self.db.one("SELECT prefs, key_hint FROM settings WHERE user_id=?", (user_id,))
        prefs = json.loads(row[0]) if row and row[0] else {}
        return {"prefs": prefs, "has_key": bool(row and row[1]), "key_hint": row[1] if row else None}

    def save_prefs(self, user_id: str, prefs: dict) -> None:
        clean = {k: v for k, v in prefs.items() if k in ("theme",) and isinstance(v, str) and len(v) < 20}
        self.db.execute("UPDATE settings SET prefs=? WHERE user_id=?", (json.dumps(clean), user_id))

    def set_key(self, user_id: str, key: str | None) -> None:
        enc = _fernet().encrypt(key.encode()) if key else None
        hint = f"…{key[-4:]}" if key else None
        self.db.execute("UPDATE settings SET gemini_key_enc=?, key_hint=? WHERE user_id=?", (enc, hint, user_id))

    def get_key(self, user_id: str) -> str | None:
        row = self.db.one("SELECT gemini_key_enc FROM settings WHERE user_id=?", (user_id,))
        if not row or not row[0]:
            return None
        try:
            return _fernet().decrypt(bytes(row[0])).decode()
        except Exception:
            return None

    # history
    def add_history(self, user_id: str, kind: str, question: str, scope: str = "") -> None:
        self.db.execute("INSERT INTO history(user_id, created, kind, question, scope) VALUES (?,?,?,?,?)",
                        (user_id, time.time(), kind, question[:1500], scope[:200]))
        self.db.execute("DELETE FROM history WHERE user_id=? AND id NOT IN "
                        "(SELECT id FROM history WHERE user_id=? ORDER BY created DESC LIMIT 500)", (user_id, user_id))

    def history(self, user_id: str, limit: int = 100) -> list[dict]:
        rows = self.db.all("SELECT id, created, kind, question, scope FROM history WHERE user_id=? "
                           "ORDER BY created DESC LIMIT ?", (user_id, limit))
        return [{"id": r[0], "created": r[1], "kind": r[2], "question": r[3], "scope": r[4]} for r in rows]

    def clear_history(self, user_id: str) -> None:
        self.db.execute("DELETE FROM history WHERE user_id=?", (user_id,))

    # usage (feeds the admin page)
    @staticmethod
    def client_hash(client: str) -> str:
        return hashlib.sha256(SECRET + client.encode()).hexdigest()[:16]  # raw IPs are never stored

    def log_usage(self, user_id: str | None, client: str, kind: str, own_key: bool, model: str | None, ok: bool) -> None:
        self.db.execute("INSERT INTO usage(created, user_id, client, kind, own_key, model, ok) VALUES (?,?,?,?,?,?,?)",
                        (time.time(), user_id, self.client_hash(client), kind, own_key, model, ok))

    # question & answer log: every answered question with what was retrieved, the answer and the reader's
    # rating, kept to find and fix weak answers later. Admins see which account asked (to tell real users from
    # abuse). Deleted with the user's account.
    QA_FROM = "qa_log q LEFT JOIN users u ON u.id = q.user_id"
    QA_COLS = ("q.id, q.created, q.user_id, q.kind, q.question, q.scope, q.outcome, q.answer, q.model, q.cached, "
               "q.regenerated, q.top_score, q.latency_ms, q.details, q.rating, q.feedback, q.rated_at, u.email, u.name")
    QA_FILTERS = {
        "all": ("", ()),
        "not_in_book": ("q.outcome=?", ("not_in_book",)),
        "partial": ("q.outcome=?", ("partial",)),
        "down": ("q.rating=?", (-1,)),
        "up": ("q.rating=?", (1,)),
        "regenerated": ("q.regenerated=?", (True,)),
        "failed": ("q.outcome IN (?,?,?)", ("error", "quota", "no_key")),
    }

    def log_answer(self, e: dict) -> int:
        return self.db.insert(
            "INSERT INTO qa_log(created, user_id, client, kind, question, scope, outcome, answer, model, cached, "
            "regenerated, top_score, latency_ms, details) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (time.time(), e.get("user_id"), self.client_hash(e.get("client", "")), e.get("kind", "explain"),
             (e.get("question") or "")[:2000], (e.get("scope") or "")[:300], e.get("outcome", ""),
             (e.get("answer") or "")[:30000], e.get("model"), bool(e.get("cached")), bool(e.get("regenerated")),
             e.get("top_score"), e.get("latency_ms"), json.dumps(e.get("details") or {}, ensure_ascii=False)))

    def rate_answer(self, log_id: int, user_id: str | None, client: str, rating: int, note: str = "") -> bool:
        """Only the person who asked can rate an answer (by account, or by device when not signed in)."""
        row = self.db.one("SELECT user_id, client FROM qa_log WHERE id=?", (log_id,))
        if not row:
            return False
        asked_by, device = row
        owner_ok = asked_by == user_id if asked_by else device == self.client_hash(client)
        if not owner_ok:
            return False
        self.db.execute("UPDATE qa_log SET rating=?, feedback=?, rated_at=? WHERE id=?",
                        (rating, note[:1000] or None, time.time(), log_id))
        return True

    def _qa_row(self, r: tuple, full: bool = False) -> dict:
        d = {"id": r[0], "created": r[1], "signed_in": bool(r[2]), "email": r[17], "name": r[18], "kind": r[3],
             "question": r[4], "scope": r[5], "outcome": r[6], "model": r[8], "cached": bool(r[9]),
             "regenerated": bool(r[10]), "top_score": r[11], "latency_ms": r[12], "rating": r[14], "feedback": r[15]}
        if full:
            d.update(answer=r[7], details=json.loads(r[13] or "{}"), rated_at=r[16], user_id=r[2])
        return d

    def _qa_where(self, flt: str, q: str = "") -> tuple[str, tuple]:
        where, params = self.QA_FILTERS.get(flt, self.QA_FILTERS["all"])
        conds = [where] if where else []
        if q:  # search the question, or who asked it
            conds.append("(LOWER(q.question) LIKE ? OR LOWER(COALESCE(u.email, '')) LIKE ? OR LOWER(COALESCE(u.name, '')) LIKE ?)")
            like = f"%{q.lower()}%"
            params = (*params, like, like, like)
        return ((" WHERE " + " AND ".join(conds)) if conds else ""), params

    def answers(self, flt: str = "all", q: str = "", limit: int = 50, offset: int = 0) -> dict:
        sql_where, params = self._qa_where(flt, q)
        total = self._count(f"SELECT COUNT(*) FROM {self.QA_FROM}{sql_where}", *params)
        rows = self.db.all(f"SELECT {self.QA_COLS} FROM {self.QA_FROM}{sql_where} ORDER BY q.created DESC LIMIT ? OFFSET ?",
                           (*params, limit, offset))
        counts = {k: self._count(f"SELECT COUNT(*) FROM {self.QA_FROM}" + (f" WHERE {w}" if w else ""), *p)
                  for k, (w, p) in self.QA_FILTERS.items()}
        return {"total": total, "counts": counts, "items": [self._qa_row(r) for r in rows]}

    def answer(self, log_id: int) -> dict | None:
        row = self.db.one(f"SELECT {self.QA_COLS} FROM {self.QA_FROM} WHERE q.id=?", (log_id,))
        return self._qa_row(row, full=True) if row else None

    def export_answers(self, flt: str = "all", batch: int = 500):
        """Every logged answer (newest first), in batches so a large log doesn't load into memory at once."""
        sql_where, params = self._qa_where(flt)
        offset = 0
        while True:
            rows = self.db.all(f"SELECT {self.QA_COLS} FROM {self.QA_FROM}{sql_where} ORDER BY q.created DESC LIMIT ? OFFSET ?",
                               (*params, batch, offset))
            if not rows:
                return
            for r in rows:
                yield self._qa_row(r, full=True)
            offset += batch

    # admin
    def _count(self, sql: str, *params) -> int:
        row = self.db.one(sql, params)
        return int(row[0] or 0) if row else 0

    def overview(self) -> dict:
        now = time.time()
        day, week, start = now - 86400, now - 7 * 86400, now - 14 * 86400
        by_day = self.db.all("SELECT CAST((created - ?) / 86400 AS INTEGER) AS d, COUNT(*) FROM usage "
                             "WHERE created >= ? GROUP BY d ORDER BY d", (start, start))
        models = self.db.all("SELECT model, COUNT(*) FROM usage WHERE created >= ? GROUP BY model "
                             "ORDER BY COUNT(*) DESC", (day,))
        return {
            "backend": self.backend,
            "users": self._count("SELECT COUNT(*) FROM users"),
            "blocked": self._count("SELECT COUNT(*) FROM users WHERE blocked=?", True),
            "active_7d": self._count("SELECT COUNT(*) FROM users WHERE COALESCE(last_seen, last_login) >= ?", week),
            "new_7d": self._count("SELECT COUNT(*) FROM users WHERE created >= ?", week),
            "questions_24h": self._count("SELECT COUNT(*) FROM usage WHERE created >= ?", day),
            "questions_7d": self._count("SELECT COUNT(*) FROM usage WHERE created >= ?", week),
            "shared_key_24h": self._count("SELECT COUNT(*) FROM usage WHERE created >= ? AND own_key=?", day, False),
            "own_key_24h": self._count("SELECT COUNT(*) FROM usage WHERE created >= ? AND own_key=?", day, True),
            "anonymous_24h": self._count("SELECT COUNT(*) FROM usage WHERE created >= ? AND user_id IS NULL", day),
            "failed_24h": self._count("SELECT COUNT(*) FROM usage WHERE created >= ? AND ok=?", day, False),
            "by_day": [{"day": int(r[0]), "n": int(r[1])} for r in by_day],
            "models_24h": [{"model": r[0] or "none", "n": int(r[1])} for r in models],
        }

    def users(self, q: str = "", limit: int = 500) -> list[dict]:
        like = f"%{q.lower()}%"
        rows = self.db.all(
            "SELECT u.id, u.email, u.name, u.created, u.last_login, u.blocked, s.key_hint, "
            "COALESCE(u.last_seen, u.last_login), "
            "(SELECT COUNT(*) FROM usage x WHERE x.user_id = u.id), "
            "(SELECT COUNT(*) FROM usage x WHERE x.user_id = u.id AND x.created >= ?), "
            "(SELECT MAX(x.created) FROM usage x WHERE x.user_id = u.id) "
            "FROM users u LEFT JOIN settings s ON s.user_id = u.id "
            "WHERE LOWER(u.email) LIKE ? OR LOWER(COALESCE(u.name, '')) LIKE ? "
            "ORDER BY COALESCE(u.last_seen, u.last_login) DESC LIMIT ?",
            (time.time() - 7 * 86400, like, like, limit))
        return [{"id": r[0], "email": r[1], "name": r[2], "created": r[3], "last_login": r[4], "blocked": bool(r[5]),
                 "own_key": bool(r[6]), "last_seen": r[7], "questions": int(r[8]), "questions_7d": int(r[9]),
                 "last_question": r[10]}
                for r in rows]
