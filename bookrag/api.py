"""HTTP API + static frontend.  Run: python -m bookrag.api  (or uvicorn bookrag.api:app)"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .accounts import SESSION_COOKIE, SESSION_DAYS, AccountStore, SignInError, read_session, sign_session, verify_google_credential
from .config import ROOT, settings
from .llm.gemini import LLMNotConfigured, QuotaExhausted, key_configured, model_status
from .retrieval.retriever import Filters, Retriever
from .retrieval.store import Library
from .service import StudyService

FRONTEND_DIST = ROOT / "frontend" / "dist"
log = logging.getLogger("bookrag")
logging.basicConfig(level=logging.INFO)
for noisy in ("httpx", "httpx2", "huggingface_hub", "sentence_transformers", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)


class FiltersIn(BaseModel):
    books: list[str] = Field(default_factory=list)
    chapters: list[str] = Field(default_factory=list)
    sections: list[str] = Field(default_factory=list)
    kinds: list[str] = Field(default_factory=list)
    include_notes: bool = True
    include_exercises: bool = True

    def to_filters(self) -> Filters:
        return Filters(**self.model_dump())


class SearchIn(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    filters: FiltersIn = Field(default_factory=FiltersIn)
    k: int = Field(default=10, ge=1, le=30)


class AskIn(BaseModel):
    question: str = Field(default="", max_length=1500)
    mode: str = Field(default="explain", pattern="^(explain|compare|notes)$")
    filters: FiltersIn = Field(default_factory=FiltersIn)
    scope_label: str = Field(default="", max_length=200)
    fresh: bool = False  # "Regenerate": skip the answer cache and write a new answer


class QuizIn(BaseModel):
    topic: str = Field(default="", max_length=500)
    filters: FiltersIn = Field(default_factory=FiltersIn)
    n: int = Field(default=8, ge=1, le=20)
    types: list[str] = Field(default_factory=lambda: ["mcq", "true_false", "short"])
    difficulty: str = Field(default="mixed", pattern="^(easy|medium|hard|mixed)$")


class RateLimiter:
    """Per-client sliding windows protecting the shared free-tier quota."""

    def __init__(self, per_minute: int, per_day: int):
        self.per_minute, self.per_day = per_minute, per_day
        self.hits: dict[str, deque] = defaultdict(deque)
        self.lock = threading.Lock()

    def check(self, client: str) -> None:
        now = time.time()
        with self.lock:
            q = self.hits[client]
            while q and now - q[0] > 86400:
                q.popleft()
            recent = sum(1 for t in q if now - t < 60)
            if recent >= self.per_minute:
                raise HTTPException(429, "Too many questions in a minute. Please wait a moment.")
            if len(q) >= self.per_day:
                raise HTTPException(429, "Daily question limit reached for this device. Add your own Gemini key in Settings to continue.")
            q.append(now)


@asynccontextmanager
async def lifespan(app: FastAPI):
    lib = Library()
    ret = Retriever(lib)
    app.state.lib = lib
    app.state.svc = StudyService(lib, ret)
    app.state.limiter = RateLimiter(settings.rate_limit_per_minute, settings.rate_limit_per_day)
    app.state.accounts = AccountStore()
    yield


app = FastAPI(title="Book Study RAG", lifespan=lifespan)
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins, allow_methods=["GET", "POST", "PUT", "DELETE"],
                   allow_headers=["Content-Type", "X-Gemini-Key"], allow_credentials=True)

OPEN_PATHS = ("/api/health", "/api/auth/")


@app.middleware("http")
async def guard(request: Request, call_next):
    """Same-origin check for state-changing requests (cookie sessions + CSRF), and the login gate."""
    path = request.url.path
    if request.method in ("POST", "PUT", "DELETE"):
        origin = request.headers.get("origin")
        # Compare hosts only: behind a TLS proxy (Hugging Face, Cloudflare) the app sees http
        # while the browser's Origin says https.
        host = request.headers.get("x-forwarded-host") or request.headers.get("host", "")
        allowed_hosts = {host, *(o.split("://", 1)[-1] for o in settings.cors_origins)}
        if origin and origin.split("://", 1)[-1] not in allowed_hosts:
            return JSONResponse({"detail": "Cross-site request blocked."}, status_code=403)
    if settings.require_login and path.startswith("/api/") and not path.startswith(OPEN_PATHS):
        if not read_session(request.cookies.get(SESSION_COOKIE)):
            return JSONResponse({"detail": "Please sign in."}, status_code=401)
    return await call_next(request)


def svc(request: Request) -> StudyService:
    return request.app.state.svc


def client_id(request: Request) -> str:
    fwd = request.headers.get("cf-connecting-ip") or request.headers.get("x-forwarded-for", "")
    return fwd.split(",")[0].strip() or (request.client.host if request.client else "unknown")


def current_user(request: Request):
    return request.app.state.accounts.get(read_session(request.cookies.get(SESSION_COOKIE)))


def user_key(request: Request) -> str | None:
    """The visitor's own Gemini key: saved (encrypted) in their account, else sent by the browser."""
    if not settings.allow_user_keys:
        return None
    user = current_user(request)
    if user:
        saved = request.app.state.accounts.get_key(user.id)
        if saved:
            return saved
    key = request.headers.get("x-gemini-key", "").strip()
    return key or None


def limit(request: Request) -> None:
    """Shared-quota protection: per signed-in user, else per IP. Own-key users are not limited."""
    if user_key(request):
        return
    user = current_user(request)
    request.app.state.limiter.check(user.id if user else client_id(request))


def book_or_404(request: Request, book_id: str):
    book = request.app.state.lib.books.get(book_id)
    if not book:
        raise HTTPException(404, "Unknown book")
    return book


# ---------------------------------------------------------------- library
@app.get("/api/health")
def health(request: Request):
    lib = request.app.state.lib
    return {"status": "ok", "books": list(lib.books), "llm_configured": key_configured(settings.gemini_api_key),
            "allow_user_keys": settings.allow_user_keys}


# ---------------------------------------------------------------- accounts
class GoogleIn(BaseModel):
    credential: str = Field(min_length=20, max_length=5000)


class SettingsIn(BaseModel):
    theme: str | None = Field(default=None, max_length=10)
    gemini_key: str | None = Field(default=None, max_length=200)  # "" removes the saved key


def is_admin(user) -> bool:
    return bool(user) and user.email.lower() in settings.admin_emails


def me_payload(request: Request, user) -> dict:
    s = request.app.state.accounts.prefs(user.id)
    return {"user": {"email": user.email, "name": user.name, "picture": user.picture}, "is_admin": is_admin(user), **s}


def log_usage(request: Request, user, kind: str, own_key: bool, model, ok: bool) -> None:
    try:
        request.app.state.accounts.log_usage(user.id if user else None, client_id(request), kind, own_key, model, ok)
    except Exception:  # usage stats must never break answering
        log.exception("usage logging failed")


PARTIAL_RE = re.compile(r"doesn't appear to be covered|does not appear to be covered|Not covered in the passages found", re.I)


def answer_outcome(done: dict | None, error: str = "") -> str:
    if error or not done:
        return "error"
    if done.get("quota_exhausted"):
        return "quota"
    if done.get("retrieval_only"):
        return "no_key"
    if done.get("not_in_book"):
        return "not_in_book"
    return "partial" if PARTIAL_RE.search(done.get("answer_markdown") or "") else "answered"


def log_answer(request: Request, user, body, own_key: bool, sources_ev: dict, done: dict | None, t0: float,
               error: str = "") -> int | None:
    """Keep the question, what was retrieved and the answer, so weak answers can be found and replayed later.
    Never breaks answering: any failure here is logged and ignored."""
    try:
        from .service import PROMPT_VERSION

        retrieval = sources_ev.get("retrieval") or {}
        hits = retrieval.get("hits") or []
        used = set((done or {}).get("used_sources") or [])
        reranks = [h["rerank"] for h in hits if h.get("rerank") is not None]
        details = {
            "mode_requested": body.mode, "mode": sources_ev.get("mode", body.mode),
            "filters": {"chapters": body.filters.chapters, "sections": body.filters.sections},
            "strategy": retrieval.get("strategy"), "subqueries": retrieval.get("subqueries"),
            "hits": [{k: h.get(k) for k in ("chunk_id", "score", "rerank", "pinned", "subquery")} for h in hits],
            "sources": [{"label": x.get("label"), "chunk_id": x.get("chunk_id"),
                         "section": (x.get("section") or {}).get("number", ""), "title": (x.get("section") or {}).get("title", ""),
                         "chapter": (x.get("chapter") or {}).get("number", ""),
                         "pages": [p.get("label") for p in x.get("pages") or []], "cited": x.get("label") in used}
                        for x in sources_ev.get("sources") or []],
            "used_sources": sorted(used), "dropped_citations": (done or {}).get("dropped_citations", []),
            "equations": list(((done or {}).get("equations") or {}).keys()),
            "figures": list(((done or {}).get("figures") or {}).keys()),
            "message": (done or {}).get("message", ""), "error": error, "own_key": own_key,
            "prompt_version": PROMPT_VERSION, "index": svc(request).fingerprint,
        }
        scope = ",".join(body.filters.chapters + body.filters.sections)
        return request.app.state.accounts.log_answer({
            "user_id": user.id if user else None, "client": client_id(request), "kind": body.mode,
            "question": body.question.strip(), "scope": scope, "outcome": answer_outcome(done, error),
            "answer": (done or {}).get("answer_markdown") or "", "model": (done or {}).get("model"),
            "cached": (done or {}).get("cached"), "regenerated": body.fresh, "top_score": max(reranks) if reranks else None,
            "latency_ms": int((time.perf_counter() - t0) * 1000), "details": details,
        })
    except Exception:
        log.exception("answer logging failed")
        return None


class FeedbackIn(BaseModel):
    id: int
    rating: int = Field(ge=-1, le=1)  # 1 helpful, -1 not helpful, 0 undo
    note: str = Field(default="", max_length=1000)


@app.post("/api/feedback")
def feedback(request: Request, body: FeedbackIn):
    user = current_user(request)
    ok = request.app.state.accounts.rate_answer(body.id, user.id if user else None, client_id(request),
                                                body.rating, body.note.strip())
    if not ok:
        raise HTTPException(404, "That answer can't be rated.")
    return {"ok": True}


# ---------------------------------------------------------------- admin
def require_admin(request: Request):
    user = current_user(request)
    if not is_admin(user):
        raise HTTPException(403, "Admins only")
    return user


class BlockIn(BaseModel):
    blocked: bool


@app.get("/api/admin/overview")
def admin_overview(request: Request):
    require_admin(request)
    return request.app.state.accounts.overview()


@app.get("/api/admin/users")
def admin_users(request: Request, q: str = ""):
    require_admin(request)
    return request.app.state.accounts.users(q[:100])


@app.post("/api/admin/users/{user_id}/block")
def admin_block(request: Request, user_id: str, body: BlockIn):
    admin = require_admin(request)
    if user_id == admin.id:
        raise HTTPException(400, "You can't block yourself.")
    request.app.state.accounts.set_blocked(user_id, body.blocked)
    return {"ok": True}


@app.delete("/api/admin/users/{user_id}")
def admin_delete(request: Request, user_id: str):
    admin = require_admin(request)
    if user_id == admin.id:
        raise HTTPException(400, "Delete your own account from the account menu instead.")
    request.app.state.accounts.delete(user_id)
    return {"ok": True}


@app.get("/api/admin/answers")
def admin_answers(request: Request, filter: str = "all", q: str = "", limit: int = 50, offset: int = 0):
    require_admin(request)
    return request.app.state.accounts.answers(filter, q[:200], max(1, min(limit, 200)), max(0, offset))


@app.get("/api/admin/answers/{log_id}")
def admin_answer(request: Request, log_id: int):
    require_admin(request)
    a = request.app.state.accounts.answer(log_id)
    if not a:
        raise HTTPException(404, "Not found")
    return a


@app.get("/api/admin/answers.jsonl")
def admin_answers_export(request: Request, filter: str = "all"):
    """Everything logged, one JSON object per line: for analysis, re-evaluation and later fine-tuning."""
    require_admin(request)
    rows = request.app.state.accounts.export_answers(filter)
    return StreamingResponse((json.dumps(r, ensure_ascii=False) + "\n" for r in rows), media_type="application/x-ndjson",
                             headers={"Content-Disposition": f'attachment; filename="answers-{filter}.jsonl"'})


@app.get("/api/admin/testcases.json")
def admin_testcases(request: Request, filter: str = "down"):
    """Logged questions in the format of eval/aima3_reasoning.json, to review and add to the test set."""
    require_admin(request)
    out = []
    for r in request.app.state.accounts.export_answers(filter):
        if r["outcome"] in ("error", "quota", "no_key"):
            continue
        cited = sorted({s["section"] for s in r["details"].get("sources", []) if s.get("cited") and s.get("section")})
        out.append({
            "id": f"live-{r['id']}", "type": "live", "review": True,
            "expect": "abstain" if r["outcome"] == "not_in_book" else "partial" if r["outcome"] == "partial" else "answer",
            "q": r["question"],
            "parts": [{"about": "TODO: what a correct answer must cover", "gold": cited}] if cited else [],
            "must": [], "note": r.get("feedback") or "", "rating": r.get("rating"), "outcome": r["outcome"],
        })
    return Response(json.dumps(out, indent=1, ensure_ascii=False), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="testcases-{filter}.json"'})


@app.get("/api/admin/users.csv")
def admin_users_csv(request: Request):
    require_admin(request)
    import csv
    import io

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["email", "name", "joined_utc", "last_visit_utc", "last_question_utc", "last_sign_in_utc", "questions",
                "questions_7d", "own_key", "blocked"])

    def fmt(t):
        return time.strftime("%Y-%m-%d %H:%M", time.gmtime(t)) if t else ""

    for u in request.app.state.accounts.users(limit=100000):
        w.writerow([u["email"], u["name"], fmt(u["created"]), fmt(u["last_seen"]), fmt(u["last_question"]),
                    fmt(u["last_login"]), u["questions"], u["questions_7d"], u["own_key"], u["blocked"]])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="users.csv"'})


@app.get("/api/auth/config")
def auth_config():
    return {"google_client_id": settings.google_client_id, "require_login": settings.require_login,
            "invite_only": bool(settings.allowed_emails or settings.allowed_domains)}


@app.post("/api/auth/google")
def sign_in(request: Request, body: GoogleIn):
    try:
        info = verify_google_credential(body.credential)
    except SignInError as exc:
        raise HTTPException(403, str(exc))
    user = request.app.state.accounts.upsert(info)
    resp = JSONResponse(me_payload(request, user))
    resp.set_cookie(SESSION_COOKIE, sign_session(user.id), max_age=SESSION_DAYS * 86400, httponly=True,
                    # over HTTPS allow the cookie inside the Hugging Face Space frame (CSRF is covered by the Origin check)
                    samesite="none" if settings.cookie_secure else "lax", secure=settings.cookie_secure, path="/")
    return resp


@app.post("/api/auth/logout")
def sign_out():
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp


@app.get("/api/me")
def me(request: Request):
    user = current_user(request)
    if not user:
        return {"user": None}
    try:
        request.app.state.accounts.touch(user.id)  # the app calls this on every visit
    except Exception:
        log.exception("visit tracking failed")
    return me_payload(request, user)


@app.put("/api/me/settings")
def save_settings(request: Request, body: SettingsIn):
    user = current_user(request)
    if not user:
        raise HTTPException(401, "Not signed in")
    acc = request.app.state.accounts
    if body.theme is not None:
        acc.save_prefs(user.id, {"theme": body.theme})
    if body.gemini_key is not None:
        acc.set_key(user.id, body.gemini_key.strip() or None)
    return me_payload(request, user)


@app.get("/api/me/history")
def history(request: Request):
    user = current_user(request)
    if not user:
        raise HTTPException(401, "Not signed in")
    return request.app.state.accounts.history(user.id)


@app.delete("/api/me/history")
def clear_history(request: Request):
    user = current_user(request)
    if not user:
        raise HTTPException(401, "Not signed in")
    request.app.state.accounts.clear_history(user.id)
    return {"ok": True}


@app.delete("/api/me")
def delete_account(request: Request):
    """Delete the account and everything stored for it (settings, key, history)."""
    user = current_user(request)
    if not user:
        raise HTTPException(401, "Not signed in")
    request.app.state.accounts.delete(user.id)
    resp = JSONResponse({"ok": True})
    resp.delete_cookie(SESSION_COOKIE, path="/")
    return resp


@app.get("/api/status")
def status():
    return {"models": model_status() if settings.gemini_api_key else []}


@app.get("/api/books")
def books(request: Request):
    out = []
    for b in request.app.state.lib.books.values():
        report = json.loads((b.dir / "report.json").read_text(encoding="utf-8")) if (b.dir / "report.json").exists() else {}
        out.append({**b.citation(), "short_title": b.short_title, "pdf_pages": b.meta.get("pdf_page_count"),
                    "stats": {k: report.get(k) for k in ("chapters", "sections", "equations", "figures", "algorithms",
                                                         "exercises", "key_terms", "chunks")},
                    "chapters": [{"number": s["number"], "title": s["title"], "part": s.get("part", ""),
                                  "epigraph": s.get("epigraph", ""), "start": s.get("start"), "end": s.get("end"),
                                  "kind": s["kind"], "id": s["section_id"]}
                                 for s in b.sections.values() if s["level"] == 1 and s["kind"] in ("core", "appendix")]})
    return out


@app.get("/api/books/{book_id}/toc")
def toc(request: Request, book_id: str):
    return book_or_404(request, book_id).toc()


@app.get("/api/books/{book_id}/sections/{section_id:path}")
def section(request: Request, book_id: str, section_id: str):
    book = book_or_404(request, book_id)
    sid = section_id if section_id.startswith(book_id + ":") else f"{book_id}:{section_id}"
    sec = book.sections.get(sid)
    if not sec:
        raise HTTPException(404, "Unknown section")
    s = svc(request)
    chunks = [s.chunk_meta(c) for c in book.chunks_by_section.get(sid, []) if c["kind"] != "section_card"]
    eq_ids = list(dict.fromkeys(e for c in chunks for e in c["equation_ids"]))
    fig_ids = list(dict.fromkeys(f for c in chunks for f in c["figure_ids"]))
    children = [book.sections[c] for c in sec.get("children", [])]
    return {"section": sec, "children": children, "chunks": chunks,
            "equations": {e: s.equation_payload(e) for e in eq_ids},
            "figures": {f: s.figure_payload(f) for f in fig_ids}}


@app.get("/api/books/{book_id}/read/{section_id:path}")
def read(request: Request, book_id: str, section_id: str):
    """A reading page: one chapter introduction or one top-level section with all its subsections,
    plus breadcrumb, outline and previous/next pages."""
    book = book_or_404(request, book_id)
    sid = section_id if section_id.startswith(book_id + ":") else f"{book_id}:{section_id}"
    if sid not in book.sections:
        raise HTTPException(404, "Unknown section")
    unit_id = book.unit_for(sid)
    unit = book.sections[unit_id]
    s = svc(request)

    def brief(x: dict | None) -> dict | None:
        return None if not x else {"id": x["section_id"], "number": x["number"], "title": x["title"],
                                   "level": x["level"], "kind": x["kind"], "start": x.get("start"), "end": x.get("end")}

    # chapter page: introduction only (its sections are separate pages); section page: everything under it
    member_ids = [unit_id] if unit["level"] == 1 else [unit_id] + book.descendants(unit_id)
    blocks, eq_ids, fig_ids = [], [], []
    for mid in member_ids:
        sec = book.sections[mid]
        chunks = [s.chunk_meta(c) for c in book.chunks_by_section.get(mid, []) if c["kind"] != "section_card"]
        for c in chunks:
            eq_ids += c["equation_ids"]
            fig_ids += c["figure_ids"]
        blocks.append({"section": brief(sec), "chunks": chunks})
    units = book.reading_units()
    i = units.index(unit_id) if unit_id in units else -1
    chapter = book.sections.get(f"{book_id}:{unit['chapter_number']}") if unit.get("chapter_number") else None
    return {
        "unit": {**brief(unit), "epigraph": unit.get("epigraph", ""), "part": unit.get("part", "")},
        "chapter": brief(chapter),
        "target": sid,
        "blocks": blocks,
        "outline": [brief(book.sections[m]) for m in member_ids[1:]],
        "sections": [brief(book.sections[c]) for c in unit.get("children", [])] if unit["level"] == 1 else [],
        "prev": brief(book.sections[units[i - 1]]) if i > 0 else None,
        "next": brief(book.sections[units[i + 1]]) if 0 <= i < len(units) - 1 else None,
        "equations": {e: s.equation_payload(e) for e in dict.fromkeys(eq_ids)},
        "figures": {f: s.figure_payload(f) for f in dict.fromkeys(fig_ids)},
    }


@app.get("/api/books/{book_id}/equations")
def equations(request: Request, book_id: str, chapter: str = "", numbered: bool = False, q: str = ""):
    book = book_or_404(request, book_id)
    s = svc(request)
    ql = q.lower().strip()
    out = []
    for e in book.equations.values():
        sec = book.sections.get(e["section_id"], {})
        if chapter and sec.get("chapter_number") != chapter:
            continue
        if numbered and not e["number"]:
            continue
        if ql and ql not in (e["text_layer"] + " " + e["latex"] + " " + e["number"] + " " + sec.get("title", "")).lower():
            continue
        out.append(s.equation_payload(e["eq_id"]))
    return out


@app.get("/api/books/{book_id}/figures")
def figures(request: Request, book_id: str, chapter: str = "", kind: str = ""):
    book = book_or_404(request, book_id)
    s = svc(request)
    return [s.figure_payload(f["fig_id"]) for f in book.figures.values()
            if (not chapter or f["number"].split(".")[0] == chapter) and (not kind or f["kind"] == kind)]


@app.get("/api/books/{book_id}/glossary")
def glossary(request: Request, book_id: str, q: str = ""):
    book = book_or_404(request, book_id)
    ql = q.lower().strip()
    merged: dict[str, dict] = {}
    for t in book.terms:
        key = t["term"].lower()
        if ql and ql not in key:
            continue
        sec = book.sections.get(t["section_id"], {})
        entry = merged.setdefault(key, {"term": t["term"], "occurrences": []})
        entry["occurrences"].append({"page": t["page"], "section_id": t["section_id"], "sentence": t["sentence"],
                                     "section": f"{sec.get('number', '')} {sec.get('title', '')}".strip()})
    return sorted(merged.values(), key=lambda e: e["term"].lower())


@app.get("/api/books/{book_id}/asset/{path:path}")
def asset(request: Request, book_id: str, path: str):
    book = book_or_404(request, book_id)
    base = (book.dir / "assets").resolve()
    target = (book.dir / path).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        raise HTTPException(404, "Not found")
    return FileResponse(target, headers={"Cache-Control": "public, max-age=604800, immutable"})


@app.get("/api/books/{book_id}/page/{pdf_page}.png")
def page_image(request: Request, book_id: str, pdf_page: int, hl: str = ""):
    """Render a book page on demand (cached). hl='x0,y0,x1,y1' draws a highlight box."""
    if not settings.serve_pdf_pages:
        raise HTTPException(404, "Page images are disabled")
    book = book_or_404(request, book_id)
    import pymupdf

    pdf = ROOT / book.meta["source_file"]
    if not pdf.exists():
        pdf = book.dir / book.meta["source_file"]
    if not pdf.exists():
        raise HTTPException(404, "Source PDF not available on this server")
    cache = book.dir / "cache" / "pages" / f"{pdf_page}_{re.sub(r'[^0-9.,]', '', hl)}.png"
    if not cache.exists():
        doc = pymupdf.open(pdf)
        if not 0 <= pdf_page < doc.page_count:
            raise HTTPException(404, "No such page")
        page = doc[pdf_page]
        if hl:
            try:
                x0, y0, x1, y1 = (float(v) for v in hl.split(","))
                annot = page.add_highlight_annot(pymupdf.Rect(x0, y0, x1, y1))
                annot.set_colors(stroke=(1, 0.85, 0.2))
                annot.update()
            except Exception:
                pass
        cache.parent.mkdir(parents=True, exist_ok=True)
        page.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6), alpha=False).save(str(cache))
    return FileResponse(cache, headers={"Cache-Control": "public, max-age=86400"})


@app.get("/api/chunks/{chunk_id:path}")
def chunk(request: Request, chunk_id: str):
    c = request.app.state.lib.chunk(chunk_id)
    if not c:
        raise HTTPException(404, "Unknown chunk")
    s = svc(request)
    meta = s.chunk_meta(c)
    meta["equations"] = {e: s.equation_payload(e) for e in c["equation_ids"]}
    meta["figures"] = {f: s.figure_payload(f) for f in c["figure_ids"]}
    meta["prev_id"], meta["next_id"] = c.get("prev_id"), c.get("next_id")
    return meta


# ---------------------------------------------------------------- search & answers
@app.post("/api/search")
def search(request: Request, body: SearchIn):
    s = svc(request)
    res = s.ret.search(body.query, body.filters.to_filters(), k=body.k)
    return {"query": body.query, "refs": res.get("refs"), "timing_ms": res.get("timing_ms"),
            "hits": [{**h.to_dict(), **s.chunk_meta(h.chunk)} for h in res["hits"]]}


@app.post("/api/ask")
def ask(request: Request, body: AskIn):
    if not body.question.strip() and not (body.mode == "notes" and (body.filters.sections or body.filters.chapters)):
        raise HTTPException(422, "Ask a question, or pick a chapter/section for notes.")
    limit(request)
    key = user_key(request)
    user = current_user(request)
    if user and body.question.strip():
        request.app.state.accounts.add_history(user.id, body.mode, body.question.strip(),
                                               ",".join(body.filters.chapters + body.filters.sections))
    s = svc(request)
    t0 = time.perf_counter()

    def events():
        final = None
        sources_ev: dict = {}
        try:
            for ev in s.ask_stream(body.question, body.mode, body.filters.to_filters(), api_key=key,
                                   scope_label=body.scope_label, fresh=body.fresh):
                if ev.get("type") == "sources":
                    sources_ev = ev
                elif ev.get("type") == "done":
                    final = ev
                    ev = {**ev, "log_id": log_answer(request, user, body, bool(key), sources_ev, ev, t0)}
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            ok = bool(final) and not final.get("quota_exhausted")
            log_usage(request, user, body.mode, bool(key), final.get("model") if final else None, ok)
        except Exception as exc:  # surface a clean message to the UI, full detail to the log
            log.exception("ask failed")
            log_usage(request, user, body.mode, bool(key), None, False)
            log_answer(request, user, body, bool(key), sources_ev, None, t0, error=type(exc).__name__)
            msg = "Your Gemini key was rejected." if key and "API key" in str(exc) else "Something went wrong while answering."
            yield f"data: {json.dumps({'type': 'error', 'message': msg})}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/quiz")
def quiz(request: Request, body: QuizIn):
    limit(request)
    key = user_key(request)
    user = current_user(request)
    if user:
        request.app.state.accounts.add_history(user.id, "quiz", body.topic or "Quiz", ",".join(body.filters.chapters))
    try:
        result = svc(request).quiz(body.topic, body.filters.to_filters(), body.n, body.types, body.difficulty, api_key=key)
        log_usage(request, user, "quiz", bool(key), result.get("model"), bool(result.get("questions")))
        return result
    except LLMNotConfigured:
        raise HTTPException(503, "No AI key configured. Add a Gemini key in Settings, or use the book's own exercises.")
    except QuotaExhausted:
        raise HTTPException(429, "The free AI quota is used up for now. Add your own Gemini key in Settings, or use the book's own exercises.")


@app.post("/api/exercises")
def exercises(request: Request, body: FiltersIn):
    return svc(request).book_exercises(body.to_filters(), limit=60)


# ---------------------------------------------------------------- legal pages (public, needed for Google sign-in)
@app.get("/privacy", include_in_schema=False)
def privacy_page():
    from fastapi.responses import HTMLResponse

    from .legal import privacy_html

    return HTMLResponse(privacy_html())


@app.get("/terms", include_in_schema=False)
def terms_page():
    from fastapi.responses import HTMLResponse

    from .legal import terms_html

    return HTMLResponse(terms_html())


# ---------------------------------------------------------------- frontend
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="frontend-assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(404)
        target = (FRONTEND_DIST / full_path).resolve()
        if full_path and target.is_file() and str(target).startswith(str(FRONTEND_DIST.resolve())):
            return FileResponse(target)
        return FileResponse(FRONTEND_DIST / "index.html")
else:
    @app.get("/", include_in_schema=False)
    def root():
        return JSONResponse({"message": "API running. Build the frontend (cd frontend && npm run build) to serve the UI."})


def main() -> None:
    import os

    import uvicorn

    uvicorn.run("bookrag.api:app", host=os.getenv("HOST", "127.0.0.1"), port=int(os.getenv("PORT", "8000")))


if __name__ == "__main__":
    main()
