# app/model.py

import argparse
import tempfile
import time
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
MODELS_DIR = PROJECT_ROOT / "models"

MODEL_NAME = str(MODELS_DIR / "Qwen2.5-VL-7B-Instruct-4bit")

ADAPTERS = {
    "none": None,
    "sanity_500": str(MODELS_DIR / "sanity_adapter"),
    "train_10k": str(MODELS_DIR / "adapter_10k"),
    "train_32k": str(MODELS_DIR / "adapter_32k"),
}

SYSTEM_PROMPT = "Ты инструмент для генерации WCAG-описаний изображений."
DEFAULT_PROMPT = "Опиши изображение кратко одним предложением для слабовидящих."

_model = None
_processor = None
_current_adapter = None


def load_model(adapter_key: str = "train_10k"):
    global _model, _processor, _current_adapter

    if _model is not None and _current_adapter == adapter_key:
        return

    from mlx_vlm.trainer.utils import apply_lora_layers
    from mlx_vlm.utils import load

    adapter_path = ADAPTERS.get(adapter_key)

    print(f"Загрузка модели (адаптер: {adapter_key})...")

    _model, _processor = load(
        MODEL_NAME,
        processor_config={"trust_remote_code": True},
    )

    if adapter_path is not None:
        _model = apply_lora_layers(_model, adapter_path)

    _current_adapter = adapter_key
    print("Модель готова.")


def generate(
    image_bytes: bytes,
    prompt: str | None = None,
    adapter_key: str = "train_10k",
) -> dict:
    from mlx_vlm import generate as mlx_generate
    from mlx_vlm.prompt_utils import apply_chat_template

    load_model(adapter_key)

    user_text = prompt.strip() if prompt and prompt.strip() else DEFAULT_PROMPT

    with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
        tmp.write(image_bytes)
        tmp_path = tmp.name

    try:
        formatted_prompt = apply_chat_template(
            _processor,
            _model.config,
            user_text,
            num_images=1,
            system_prompt=SYSTEM_PROMPT,
        )

        t0 = time.monotonic()

        result = mlx_generate(
            _model,
            _processor,
            prompt=formatted_prompt,
            image=[tmp_path],
            max_tokens=100,
            temp=0.0,
            verbose=False,
        )

        elapsed = round(time.monotonic() - t0, 2)

        return {
            "description": result.text.strip(),
            "elapsed_s": elapsed,
            "prompt_tokens": result.prompt_tokens,
            "generation_tokens": result.generation_tokens,
            "prompt_tps": round(result.prompt_tps, 1),
            "generation_tps": round(result.generation_tps, 1),
            "peak_memory_gb": round(result.peak_memory / 1e9, 2),
        }

    finally:
        Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    uvicorn.run("app.main:app", host=args.host, port=args.port)
