"""Deploy to a Hugging Face Space in one command.

    .venv\\Scripts\\python deploy\\hf_deploy.py --space MakIsCoding/aima-study

What it does (each step is safe to repeat):
  1. builds the React frontend
  2. uploads data/books to a PRIVATE dataset (<space>-data), so the book text is not public
  3. uploads the app code to the Space
  4. copies settings from your local .env into the Space's secrets/variables (values are never printed)

Log in once first:  .venv\\Scripts\\hf auth login   (paste a WRITE token from huggingface.co/settings/tokens)
"""
from __future__ import annotations

import argparse
import secrets
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import bookrag  # noqa: E402,F401  (keeps caches/temp on the project drive)

SECRET_KEYS = ["GEMINI_API_KEY", "DATABASE_URL"]  # private values
VARIABLE_KEYS = ["GOOGLE_CLIENT_ID", "ADMIN_EMAILS", "GEMINI_MODELS", "RATE_LIMIT_PER_MINUTE", "RATE_LIMIT_PER_DAY",
                 "ALLOWED_EMAILS", "ALLOWED_DOMAINS", "RERANK_MODEL", "EMBED_MODEL"]


def step(msg: str) -> None:
    print(f"\033[36m[deploy]\033[0m {msg}", flush=True)


def build_frontend() -> None:
    npm = shutil.which("npm") or shutil.which("npm.cmd")
    if not npm:
        sys.exit("Node.js/npm not found: install Node 20+ to build the frontend.")
    step("Building the frontend...")
    subprocess.run([npm, "run", "build"], cwd=ROOT / "frontend", check=True)


def stage_space(stage: Path) -> None:
    """Assemble exactly the files the Space needs (no book data, no secrets)."""
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    shutil.copytree(ROOT / "bookrag", stage / "bookrag", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(ROOT / "books", stage / "books")
    shutil.copytree(ROOT / "frontend" / "dist", stage / "frontend" / "dist")
    for f in (ROOT / "deploy" / "hf_space").iterdir():
        if f.is_file() and f.suffix != ".pyc":  # skip __pycache__ and other folders
            shutil.copy(f, stage / f.name)


def main() -> None:
    ap = argparse.ArgumentParser(description="Deploy the app to a Hugging Face Space.")
    ap.add_argument("--space", required=True, help="owner/space-name, e.g. MakIsCoding/aima-study")
    ap.add_argument("--dataset", help="private dataset for book data (default: <space>-data)")
    ap.add_argument("--public-site", action="store_true", help="let visitors use the site without signing in")
    ap.add_argument("--skip-data", action="store_true", help="don't re-upload book data")
    args = ap.parse_args()

    from dotenv import dotenv_values
    from huggingface_hub import HfApi, get_token

    token = get_token()
    if not token:
        sys.exit("Not logged in to Hugging Face. Run:  .venv\\Scripts\\hf auth login")
    api = HfApi(token=token)
    me = api.whoami()["name"]
    step(f"Logged in to Hugging Face as {me}")
    dataset = args.dataset or f"{args.space}-data"

    build_frontend()

    if not args.skip_data:
        step(f"Uploading book data to PRIVATE dataset {dataset} ...")
        api.create_repo(dataset, repo_type="dataset", private=True, exist_ok=True)
        info = api.repo_info(dataset, repo_type="dataset")
        if not info.private:
            sys.exit(f"Refusing to upload: dataset {dataset} is public. Make it private on huggingface.co first.")
        api.upload_folder(repo_id=dataset, repo_type="dataset", folder_path=str(ROOT / "data" / "books"),
                          ignore_patterns=["*/cache/*", "*/ocr_cache.json", "*/report.md"],
                          commit_message="Update book data")

    step(f"Uploading the app to Space {args.space} ...")
    stage = ROOT / ".tmp" / "hf_space_build"
    stage_space(stage)
    api.upload_folder(repo_id=args.space, repo_type="space", folder_path=str(stage),
                      delete_patterns=["bookrag/**", "frontend/**", "books/**"], commit_message="Deploy app")

    step("Setting Space secrets and variables from .env (values not shown)...")
    env = dotenv_values(ROOT / ".env")
    for key in SECRET_KEYS:
        if env.get(key):
            api.add_space_secret(args.space, key, env[key])
            print(f"   secret   {key}")
    for key in VARIABLE_KEYS:
        if env.get(key):
            api.add_space_variable(args.space, key, env[key])
            print(f"   variable {key}")
    # production session secret: generated once, kept locally (gitignored) so redeploys don't sign users out
    secret_file = ROOT / "data" / ".prod_session_secret"
    if not secret_file.exists():
        secret_file.write_text(secrets.token_urlsafe(48), encoding="utf-8")
    api.add_space_secret(args.space, "SESSION_SECRET", secret_file.read_text(encoding="utf-8").strip())
    api.add_space_secret(args.space, "HF_TOKEN", token)  # lets the Space read the private book dataset
    api.add_space_variable(args.space, "BOOK_DATA_REPO", dataset)
    api.add_space_variable(args.space, "REQUIRE_LOGIN", "false" if args.public_site else "true")
    api.add_space_variable(args.space, "GRADIO_SSR_MODE", "false")  # serve this app, not Gradio's SSR pages
    print("   secret   SESSION_SECRET, HF_TOKEN | variable BOOK_DATA_REPO, REQUIRE_LOGIN")

    owner, name = args.space.split("/")
    url = f"https://{owner.lower()}-{name.lower().replace('_', '-')}.hf.space"
    step(f"Done. The Space is building now (first start takes several minutes).")
    print(f"   Build logs: https://huggingface.co/spaces/{args.space}  (Logs tab)")
    print(f"   Site:       {url}")
    print(f"   Add this to Google sign-in > Authorized JavaScript origins: {url}")


if __name__ == "__main__":
    main()
