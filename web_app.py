import os
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import quote

PROJECT_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(PROJECT_ROOT / ".hf"))
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / ".hf" / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(PROJECT_ROOT / ".hf" / "transformers"))
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / ".hf" / "torch"))
os.environ.setdefault("PIP_CACHE_DIR", str(PROJECT_ROOT / ".pip-cache"))

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import uvicorn

from step04_retriever import AIMARetriever
from step05_study_assistant import answer_question

STATIC_DIR = PROJECT_ROOT / "static"
VISUAL_ASSETS_DIR = PROJECT_ROOT / "data" / "processed" / "visual_assets"
load_dotenv(PROJECT_ROOT / ".env")


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.retriever = AIMARetriever()
    yield
    del app.state.retriever


app = FastAPI(title="AIMA Study Desk", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "retriever_loaded": hasattr(app.state, "retriever")}


def image_url(storage_path: str) -> str:
    path = Path(storage_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    try:
        relative_path = path.resolve().relative_to(VISUAL_ASSETS_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=500, detail="A source image path is outside the visual-assets directory.") from exc
    return "/assets/" + quote(relative_path.as_posix(), safe="/")


def prepare_answer_payload(result: dict) -> dict:
    response = result["response"].model_dump()
    sources = {
        source["breadcrumb"]: source
        for source in result["retrieval"].get("parent_contexts", [])
    }
    for citation in response["citations"]:
        source = sources.get(citation["breadcrumb"], {})
        assets = {
            asset.get("storage_path"): asset
            for asset in source.get("image_assets", [])
            if asset.get("storage_path")
        }
        images = []
        for storage_path in citation.get("image_paths", []):
            asset = assets.get(storage_path)
            size = asset.get("size", {}) if asset else {}
            if not asset or size.get("width", 0) < 32 or size.get("height", 0) < 32:
                continue
            page_number = asset["page"]
            asset_label = "Source page" if asset.get("asset_type") == "page_render" else "Embedded figure"
            images.append({
                "url": image_url(storage_path),
                "page": page_number,
                "alt": f"{asset_label} from {citation['breadcrumb']}, book page {page_number}",
            })
        citation["images"] = images
        citation["image_paths"] = [image["url"] for image in images]
    return response


@app.get("/assets/{asset_path:path}", include_in_schema=False)
def serve_asset(asset_path: str):
    requested_path = (VISUAL_ASSETS_DIR / asset_path).resolve()
    try:
        requested_path.relative_to(VISUAL_ASSETS_DIR.resolve())
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Image not found.") from exc
    if not requested_path.is_file():
        raise HTTPException(status_code=404, detail="Image not found.")
    return FileResponse(requested_path)


@app.post("/api/ask")
def ask(request: AskRequest):
    try:
        result = answer_question(app.state.retriever, request.question, final_k=6)
    except RuntimeError as exc:
        message = str(exc)
        if "GEMINI_API_KEY" in message or "placeholder" in message:
            raise HTTPException(status_code=503, detail="Set a valid Gemini API key in the local .env file.") from exc
        raise HTTPException(status_code=503, detail="The answer service is temporarily unavailable. Try again shortly.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=502, detail="The answer did not pass source verification. Try a more specific question.") from exc

    return prepare_answer_payload(result)


if __name__ == "__main__":
    uvicorn.run(
        "web_app:app",
        host=os.getenv("HOST", "127.0.0.1"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )