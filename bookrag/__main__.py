"""One command to get everything running:  python -m bookrag

Steps (each is skipped when already done):
  1. create .env from .env.example if missing
  2. ingest + index every book profile in books/*.toml whose data is missing or stale
  3. build the React frontend if it is missing or older than its sources
  4. start the server and open the browser
Options: --no-browser, --rebuild (force re-ingest), --port N
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import tomllib
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def say(msg: str) -> None:
    print(f"\033[36m[bookrag]\033[0m {msg}", flush=True)


def ensure_env() -> None:
    env, example = ROOT / ".env", ROOT / ".env.example"
    if not env.exists() and example.exists():
        shutil.copy(example, env)
        say("Created .env from .env.example. Add your GEMINI_API_KEY there for AI answers "
            "(search, reading, formulas and the glossary work without it).")


def book_is_current(profile: Path) -> bool:
    from .config import settings

    cfg = tomllib.loads(profile.read_text(encoding="utf-8"))
    out = settings.data_dir / cfg["book_id"]
    meta, index = out / "book.json", out / "index" / "meta.json"
    if not (meta.exists() and index.exists()):
        return False
    pdf = Path(cfg["pdf"]) if Path(cfg["pdf"]).is_absolute() else ROOT / cfg["pdf"]
    if not pdf.exists():
        return True  # deployed without the PDF: trust the shipped data
    built = json.loads(meta.read_text(encoding="utf-8"))
    if built.get("source_file") != pdf.name or pdf.stat().st_mtime > meta.stat().st_mtime:
        h = hashlib.sha256()
        with open(pdf, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        return h.hexdigest() == built.get("source_sha256")
    return True


def index_is_current(book_dir: Path) -> bool:
    """The vector index must have exactly one row per chunk."""
    meta = book_dir / "index" / "meta.json"
    chunks = book_dir / "chunks.jsonl"
    if not (meta.exists() and chunks.exists() and (book_dir / "index" / "dense.npy").exists()):
        return False
    with open(chunks, encoding="utf-8") as f:
        n = sum(1 for _ in f)
    return json.loads(meta.read_text(encoding="utf-8")).get("count") == n


def ensure_books(force: bool) -> None:
    from .config import settings

    profiles = sorted((ROOT / "books").glob("*.toml"))
    if not profiles:
        say("No book profiles in books/. Copy books/aima3.toml to add one.")
    for prof in profiles:
        if not force and book_is_current(prof):
            book_dir = settings.data_dir / tomllib.loads(prof.read_text(encoding="utf-8"))["book_id"]
            if not index_is_current(book_dir):
                say(f"Index for '{prof.stem}' is out of date; rebuilding it...")
                from .index.build import build_index

                build_index(book_dir)
            say(f"Book '{prof.stem}' is built.")
            continue
        cfg = tomllib.loads(prof.read_text(encoding="utf-8"))
        pdf = Path(cfg["pdf"]) if Path(cfg["pdf"]).is_absolute() else ROOT / cfg["pdf"]
        if not pdf.exists():
            say(f"Skipping '{prof.stem}': PDF not found at {pdf}")
            continue
        say(f"Building '{prof.stem}' (first time can take a while; formula OCR is cached afterwards)...")
        from .index.build import build_index
        from .ingest.__main__ import ingest

        build_index(ingest(prof))
    if not any((settings.data_dir).glob("*/index/meta.json")):
        sys.exit("No built books available. Check the messages above.")


def ensure_frontend() -> None:
    web = ROOT / "frontend"
    dist = web / "dist" / "index.html"
    if not web.exists():
        return
    newest_src = max((p.stat().st_mtime for p in (web / "src").rglob("*") if p.is_file()), default=0)
    newest_src = max(newest_src, (web / "index.html").stat().st_mtime, (web / "package.json").stat().st_mtime)
    if dist.exists() and dist.stat().st_mtime >= newest_src:
        say("Frontend is built.")
        return
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        say("Node.js not found, so the UI can't be built. Install Node 20+ from nodejs.org, then run this again.")
        return
    if not (web / "node_modules").exists():
        say("Installing frontend packages...")
        subprocess.run([npm, "ci" if (web / "package-lock.json").exists() else "install", "--no-audit", "--no-fund"],
                       cwd=web, check=True)
    say("Building the frontend...")
    subprocess.run([npm, "run", "build"], cwd=web, check=True)


def open_when_ready(url: str) -> None:
    for _ in range(300):
        try:
            urllib.request.urlopen(url + "/api/health", timeout=2)
            say(f"Ready: {url}")
            webbrowser.open(url)
            return
        except Exception:
            time.sleep(1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Set up (if needed) and start the Book Study Desk.")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--rebuild", action="store_true", help="re-ingest and re-index every book")
    ap.add_argument("--port", type=int, default=int(os.getenv("PORT", "8000")))
    ap.add_argument("--host", default=os.getenv("HOST", "127.0.0.1"))
    args = ap.parse_args()

    os.chdir(ROOT)
    ensure_env()
    ensure_books(args.rebuild)
    ensure_frontend()
    # Google sign-in only accepts the origins registered for the client: use "localhost", not 127.0.0.1
    url = f"http://{'localhost' if args.host in ('0.0.0.0', '', '127.0.0.1') else args.host}:{args.port}"
    say(f"Starting server at {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Thread(target=open_when_ready, args=(url,), daemon=True).start()
    import uvicorn

    uvicorn.run("bookrag.api:app", host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
