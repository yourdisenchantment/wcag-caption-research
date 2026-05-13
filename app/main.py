# app/main.py

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.model import ADAPTERS, generate, load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model("train_10k")
    yield


app = FastAPI(title="WCAG Caption", lifespan=lifespan)

STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = STATIC_DIR / "index.html"
    return HTMLResponse(content=html_path.read_text(encoding="utf-8"))


@app.get("/adapters")
async def get_adapters():
    return {"adapters": list(ADAPTERS.keys())}


@app.post("/generate")
async def generate_caption(
    image: UploadFile = File(...),
    prompt: str = Form(default=""),
    adapter_key: str = Form(default="train_10k"),
):
    if adapter_key not in ADAPTERS:
        return JSONResponse(
            status_code=400,
            content={"error": f"Неизвестный адаптер: {adapter_key}"},
        )

    image_bytes = await image.read()

    try:
        result = generate(
            image_bytes=image_bytes,
            prompt=prompt,
            adapter_key=adapter_key,
        )
        return {**result, "adapter": adapter_key}

    except Exception as e:
        return JSONResponse(
            status_code=500,
            content={"error": str(e)},
        )
