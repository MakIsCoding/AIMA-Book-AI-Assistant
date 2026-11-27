"""Account security: sessions can't be forged, keys are encrypted at rest, invite lists hold."""
import base64
import sqlite3

import pytest

from bookrag import accounts
from bookrag.accounts import AccountStore, SignInError, read_session, sign_session, verify_google_credential
from bookrag.config import settings


def test_session_roundtrip_and_tamper():
    tok = sign_session("g:123")
    assert read_session(tok) == "g:123"
    raw = base64.urlsafe_b64decode(tok).decode()
    forged = base64.urlsafe_b64encode(raw.replace("g:123", "g:999").encode()).decode()
    assert read_session(forged) is None  # signature no longer matches
    assert read_session("garbage") is None and read_session(None) is None


def test_key_is_encrypted_and_history_is_per_user(tmp_path):
    store = AccountStore(tmp_path / "a.sqlite3", url="")  # never touch a real DATABASE_URL in tests
    a = store.upsert({"id": "g:a", "email": "a@x.com", "name": "A", "picture": ""})
    b = store.upsert({"id": "g:b", "email": "b@x.com", "name": "B", "picture": ""})
    store.set_key(a.id, "AIzaSECRETKEY1234")
    assert store.get_key(a.id) == "AIzaSECRETKEY1234"
    assert store.get_key(b.id) is None
    blob = sqlite3.connect(str(tmp_path / "a.sqlite3")).execute("SELECT gemini_key_enc FROM settings WHERE user_id='g:a'").fetchone()[0]
    assert b"AIzaSECRETKEY1234" not in blob  # never stored in plain text
    assert store.prefs(a.id)["key_hint"] == "…1234"
    store.add_history(a.id, "explain", "What is A*?")
    assert [h["question"] for h in store.history(a.id)] == ["What is A*?"]
    assert store.history(b.id) == []
    store.delete(a.id)
    assert store.get(a.id) is None and store.history(a.id) == []


def test_invite_list(monkeypatch):
    from google.oauth2 import id_token

    def fake_verify(token, req, aud, **kw):
        return {"iss": "accounts.google.com", "sub": "1", "email": token, "email_verified": True}

    monkeypatch.setattr(id_token, "verify_oauth2_token", fake_verify)
    monkeypatch.setattr(settings, "google_client_id", "client")
    monkeypatch.setattr(settings, "allowed_emails", ["me@gmail.com"])
    monkeypatch.setattr(settings, "allowed_domains", ["school.edu"])
    assert verify_google_credential("me@gmail.com")["email"] == "me@gmail.com"
    assert verify_google_credential("student@school.edu")["id"] == "g:1"
    with pytest.raises(SignInError):
        verify_google_credential("stranger@gmail.com")


def test_unverified_email_rejected(monkeypatch):
    from google.oauth2 import id_token

    monkeypatch.setattr(id_token, "verify_oauth2_token",
                        lambda t, r, a, **kw: {"iss": "accounts.google.com", "sub": "1", "email": "x@y.com", "email_verified": False})
    monkeypatch.setattr(settings, "google_client_id", "client")
    with pytest.raises(SignInError):
        verify_google_credential("token-token-token-token")


def test_login_gate_and_cross_site_block(monkeypatch):
    from fastapi.testclient import TestClient

    from bookrag.api import app

    client = TestClient(app)  # no lifespan: models are not loaded, the guard runs first
    monkeypatch.setattr(settings, "require_login", True)
    assert client.get("/api/books").status_code == 401
    assert client.get("/api/books/aima3/asset/assets/fig/x.png").status_code == 401
    assert client.get("/api/auth/config").json()["require_login"] is True
    r = client.post("/api/auth/logout", headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert client.post("/api/auth/logout").status_code == 200  # same-origin (no Origin header)


def test_block_usage_and_admin_stats(tmp_path):
    from bookrag.accounts import BlockedUser

    store = AccountStore(tmp_path / "b.sqlite3", url="")
    u = store.upsert({"id": "g:u", "email": "u@x.com", "name": "U", "picture": ""})
    store.log_usage(u.id, "1.2.3.4", "explain", False, "gemini-x", True)
    store.log_usage(None, "5.6.7.8", "explain", True, "gemini-x", True)
    ov = store.overview()
    assert ov["users"] == 1 and ov["questions_24h"] == 2 and ov["shared_key_24h"] == 1 and ov["anonymous_24h"] == 1
    row = store.users()[0]
    assert row["email"] == "u@x.com" and row["questions"] == 1
    raw = store.db.all("SELECT client FROM usage")
    assert all("1.2.3.4" not in r[0] for r in raw)  # IPs are hashed, never stored
    store.set_blocked(u.id, True)
    assert store.get(u.id) is None  # blocked users lose their session immediately
    with pytest.raises(BlockedUser):
        store.upsert({"id": "g:u", "email": "u@x.com", "name": "U", "picture": ""})
    store.set_blocked(u.id, False)
    assert store.get(u.id) is not None


def test_answer_log_rating_filters_and_erasure(tmp_path):
    store = AccountStore(tmp_path / "a.sqlite3", url="")
    a = store.upsert({"id": "g:a", "email": "a@x.com", "name": "A", "picture": ""})
    store.upsert({"id": "g:b", "email": "b@x.com", "name": "B", "picture": ""})
    base = {"client": "1.2.3.4", "kind": "explain", "answer": "x", "details": {"hits": [{"chunk_id": "c1"}]}}
    mine = store.log_answer({**base, "user_id": a.id, "question": "What is A*?", "outcome": "answered"})
    anon = store.log_answer({**base, "user_id": None, "question": "Diffusion models?", "outcome": "not_in_book"})
    # only the asker can rate: by account, or by device when not signed in
    assert store.rate_answer(mine, "g:b", "9.9.9.9", -1) is False
    assert store.rate_answer(mine, a.id, "anything", -1, "missed part 2") is True
    assert store.rate_answer(anon, None, "5.5.5.5", 1) is False
    assert store.rate_answer(anon, None, "1.2.3.4", 1) is True
    page = store.answers("down")
    assert page["total"] == 1 and page["items"][0]["question"] == "What is A*?"
    assert page["counts"]["not_in_book"] == 1 and page["counts"]["up"] == 1 and page["counts"]["all"] == 2
    full = store.answer(mine)
    assert full["feedback"] == "missed part 2" and full["details"]["hits"][0]["chunk_id"] == "c1"
    assert full["email"] == "a@x.com"  # admins see which account asked
    assert store.answers("all", "a@x.com")["total"] == 1  # and can search by it
    assert store.answer(anon)["email"] is None  # not signed in: no account
    assert len(list(store.export_answers())) == 2
    store.delete(a.id)  # deleting the account erases that person's logged answers
    assert store.answer(mine) is None and store.answer(anon) is not None


def test_visits_are_tracked_without_a_write_per_request(tmp_path):
    store = AccountStore(tmp_path / "a.sqlite3", url="")
    a = store.upsert({"id": "g:a", "email": "a@x.com", "name": "A", "picture": ""})
    store.db.execute("UPDATE users SET last_seen=?, last_login=? WHERE id=?", (1000.0, 1000.0, a.id))  # signed in long ago
    store.touch(a.id)  # comes back later, still signed in
    seen = store.users()[0]["last_seen"]
    assert seen > 1000.0 and store.users()[0]["last_login"] == 1000.0
    store.touch(a.id)  # a second visit within 5 minutes doesn't write again
    assert store.users()[0]["last_seen"] == seen
    assert store.overview()["active_7d"] == 1  # counts as active although the sign-in was long ago


def test_old_sqlite_databases_gain_the_last_seen_column(tmp_path):
    path = tmp_path / "old.sqlite3"
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE users (id TEXT PRIMARY KEY, email TEXT NOT NULL, name TEXT, picture TEXT, created REAL, last_login REAL)")
    con.execute("INSERT INTO users VALUES ('g:o', 'o@x.com', 'O', '', 1, 1)")
    con.commit()
    con.close()
    store = AccountStore(path, url="")
    store.touch("g:o")
    assert store.users()[0]["last_seen"] > 1
