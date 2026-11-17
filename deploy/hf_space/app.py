"""Hugging Face Space entry point (Gradio SDK on free ZeroGPU hardware).

The Space serves the normal FastAPI + React app. ZeroGPU Spaces must register at least one
@spaces.GPU function and report it at startup, so we do that first, before anything slow
(book download, imports, model loading). Retrieval runs on the CPU and Gemini answers, so the
GPU itself is never used.
"""
import os

os.environ.setdefault("DEVICE", "cpu")
# Gradio's server-side-rendering front end would sit on the public port and serve Gradio pages
# instead of this app; turn it off so traffic reaches our FastAPI server directly.
os.environ["GRADIO_SSR_MODE"] = "false"
os.environ.setdefault("SERVE_PDF_PAGES", "false")  # the book PDF is not shipped
os.environ.setdefault("COOKIE_SECURE", "true")  # served over https://*.hf.space

import spaces  # noqa: E402  (must be imported before torch on ZeroGPU)


@spaces.GPU(duration=5)
def gpu_check() -> str:
    """Registered for ZeroGPU; not used by the app."""
    return "ok"


def zerogpu_report() -> None:
    """Tell ZeroGPU the GPU function exists, before the slow part of startup.
    The `spaces` package on Hugging Face may be older than the one on PyPI, so support both APIs."""
    try:
        from importlib import metadata

        import spaces.zero as zero
        from spaces.config import Config

        print(f"[space] spaces {metadata.version('spaces')}, zero_gpu={getattr(Config, 'zero_gpu', None)}", flush=True)
        if not getattr(Config, "zero_gpu", False):
            print("[space] ZeroGPU mode not enabled (running outside a ZeroGPU Space)", flush=True)
            return
        startup = getattr(zero, "zerogpu_startup", None) or getattr(zero, "startup", None)
        if startup is None:
            from spaces.zero import lifecycle  # newer layout

            startup = lifecycle.zerogpu_startup
        startup()
        print(f"[space] ZeroGPU startup reported via {startup.__module__}.{startup.__name__}", flush=True)
    except Exception as exc:  # keep the app running; the log shows why
        print(f"[space] ZeroGPU startup report failed: {type(exc).__name__}: {exc}", flush=True)


zerogpu_report()

from huggingface_hub import snapshot_download  # noqa: E402

# Book data (text, indexes, figure crops) lives in a private dataset so it is not public here.
repo = os.environ.get("BOOK_DATA_REPO", "")
if repo:
    print(f"[space] downloading book data from {repo}", flush=True)
    snapshot_download(repo_id=repo, repo_type="dataset", local_dir="data/books", token=os.environ.get("HF_TOKEN"))

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402

from bookrag.api import app  # noqa: E402

try:  # newer `spaces`: the startup report was already sent above; don't send it a second time
    from spaces.zero.gradio import setup_middleware

    setup_middleware(app, skip_zerogpu_startup=True)
except Exception as exc:
    print(f"[space] (middleware hook not available: {type(exc).__name__})", flush=True)

with gr.Blocks() as status:
    gr.Markdown("Book study app is running. Open the site root `/` to use it.")

app = gr.mount_gradio_app(app, status, path="/gradio-status")

if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or 7860)
    gradio_env = {k: v for k, v in os.environ.items() if k.startswith(("GRADIO_", "SPACE_HOST", "PORT"))}
    print(f"[space] env {gradio_env}", flush=True)
    print(f"[space] starting web server on port {port}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=port, proxy_headers=True, forwarded_allow_ips="*")
