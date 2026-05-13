# scripts/annotate_images.py

import argparse
import asyncio
import base64
import csv
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from dotenv import load_dotenv
from google import genai
from google.genai import types
from loguru import logger
from openai import AsyncOpenAI
from PIL import Image as PILImage
from tqdm.auto import tqdm

load_dotenv()

logger.remove()
logger.add(
    lambda msg: tqdm.write(msg, end="", file=sys.stdout),
    colorize=True,
    format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
    level="INFO",
)

# ==========================================
# КОНСТАНТЫ И НАСТРОЙКИ
# ==========================================
SYSTEM_PROMPT = """Вы - группа экспертов по доступности веб-контента.
Создайте одно краткое описание изображения на русском языке по стандарту WCAG 2.2.

Требования:
- Одно предложение, до 180 символов (желательно до 100);
- Описывайте только то, что видно на изображении;
- Не называйте имена людей, если они не указаны явно на самом изображении;
- Без вводных слов: не начинайте с "На изображении", "Это", "Фото";
- Без markdown-форматирования;
- Используйте только стандартные символы: вместо "ё" пишите "е", вместо длинного тире "—" пишите дефис "-";
- Не используйте emoji.

Формат ответа - ТОЛЬКО валидный JSON без пояснений:
{"description": "текст описания"}"""

TIMEOUT_REQUEST = 300.0
TIMEOUT_RATE_LIMIT = 65.0
TIMEOUT_BAD_FORMAT = 2.0
TIMEOUT_PROVIDER = 3600.0
MAX_RETRIES = 3
MAX_GLOBAL_RETRIES = 10
MAX_FAILS_IN_A_ROW = 3
WATCHDOG_INTERVAL = 60
WATCHDOG_MAX_IDLE = 300


@dataclass
class ProviderStats:
    name: str
    processed: int = 0
    rate_errors: int = 0
    format_errors: int = 0
    other_errors: int = 0
    timeout_errors: int = 0
    total_time: float = 0.0
    fails_in_row: int = 0
    suspended_until: float = 0.0

    def avg_time(self) -> float:
        return round(self.total_time / self.processed, 2) if self.processed else 0.0

    def is_suspended(self) -> bool:
        return time.monotonic() < self.suspended_until

    def suspend(self):
        self.suspended_until = time.monotonic() + TIMEOUT_PROVIDER
        logger.error(f"[{self.name}] Провайдер заблокирован на {TIMEOUT_PROVIDER}с из-за частых ошибок!")

    def reset_fails(self):
        self.fails_in_row = 0

    def register_fail(self):
        self.fails_in_row += 1
        if self.fails_in_row >= MAX_FAILS_IN_A_ROW:
            self.suspend()
            self.fails_in_row = 0


async def interruptible_sleep(
    delay: float,
    stop_event: asyncio.Event,
):
    try:
        await asyncio.wait_for(
            stop_event.wait(),
            timeout=delay,
        )
    except TimeoutError:
        pass


def user_prompt(original_cap: str) -> str:
    return f"Исходное описание: {original_cap}"


def encode_image(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def parse_description(raw: str) -> str | None:
    raw = raw.strip()
    if raw.startswith("```"):
        parts = raw.split("```")
        raw = parts[1] if len(parts) > 1 else raw
        if raw.lower().startswith("json"):
            raw = raw[4:]
        raw = raw.strip()
    try:
        data = json.loads(raw)
        desc = data.get("description", "").strip()
        if not desc:
            return None
        desc = desc.replace("ё", "е").replace("Ё", "Е")
        desc = desc.replace("—", "-").replace("–", "-")
        return desc
    except json.JSONDecodeError:
        return None


async def query_gemini(
    client: genai.Client,
    model: str,
    image_path: Path,
    original_cap: str,
) -> tuple[str | None, float, str | None]:

    try:
        image = PILImage.open(image_path)
        image.load()
    except Exception as e:
        return None, 0.0, f"Image Load Error: {e}"

    t0 = time.monotonic()
    try:
        response = await asyncio.wait_for(
            client.aio.models.generate_content(
                model=model,
                contents=[SYSTEM_PROMPT, user_prompt(original_cap), image],
                config=types.GenerateContentConfig(
                    thinking_config=types.ThinkingConfig(thinking_level="LOW"),
                    response_mime_type="application/json",
                ),
            ),
            timeout=TIMEOUT_REQUEST,
        )
        elapsed = time.monotonic() - t0
        return parse_description(response.text or ""), elapsed, None
    except TimeoutError:
        return None, time.monotonic() - t0, "timeout"
    except Exception as e:
        return None, time.monotonic() - t0, str(e)


async def query_openai_compatible(
    client: AsyncOpenAI,
    model: str,
    image_b64: str,
    original_cap: str,
) -> tuple[str | None, float, str | None]:
    t0 = time.monotonic()
    try:
        response = await asyncio.wait_for(
            client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                            {"type": "text", "text": user_prompt(original_cap)},
                        ],
                    },
                ],
                temperature=0.2,
                max_tokens=500,
                response_format={"type": "json_object"},
            ),
            timeout=TIMEOUT_REQUEST,
        )
        elapsed = time.monotonic() - t0
        return parse_description(response.choices[0].message.content or ""), elapsed, None
    except TimeoutError:
        return None, time.monotonic() - t0, "timeout"
    except Exception as e:
        return None, time.monotonic() - t0, str(e)


async def run_annotation(
    data_dir: Path,
    input_path: Path,
    output_path: Path,
):
    images_dir = data_dir / "subset_images"
    df_input = pl.read_csv(input_path)
    csv_columns = df_input.columns + ["wcag_description", "provider"]

    if output_path.exists() and output_path.stat().st_size > 0:
        df_done = pl.read_csv(output_path)
        done_idxs = set(df_done["original_idx"].to_list())
        logger.info(f"Возобновление: {len(done_idxs):,} уже обработано")
    else:
        done_idxs = set()
        with open(output_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(csv_columns)

    rows_todo = [r for r in df_input.to_dicts() if r["original_idx"] not in done_idxs]
    logger.info(f"Осталось обработать: {len(rows_todo):,}")

    if not rows_todo:
        logger.success("Все изображения уже обработаны!")
        return

    providers = [
        {
            "name": "mistral",
            "type": "openai",
            "client": AsyncOpenAI(
                api_key=os.getenv("MISTRAL_API_KEY"),
                base_url=os.getenv("MISTRAL_ENDPOINT"),
                max_retries=0,
            ),
            "model": os.getenv("MISTRAL_MODEL"),
            "use_json_mode": True,
        },
        {
            "name": "ollama",
            "type": "openai",
            "client": AsyncOpenAI(
                api_key=os.getenv("OLLAMA_CLOUD_API_KEY"),
                base_url=os.getenv("OLLAMA_CLOUD_ENDPOINT"),
                max_retries=0,
            ),
            "model": os.getenv("OLLAMA_CLOUD_MODEL"),
            "use_json_mode": True,
        },
        {
            "name": "gemini",
            "type": "gemini",
            "client": genai.Client(api_key=os.getenv("GEMINI_API_KEY")),
            "model": os.getenv("GEMINI_MODEL"),
        },
        {
            "name": "gemini_2",
            "type": "gemini",
            "client": genai.Client(api_key=os.getenv("GEMINI_API_KEY_2")),
            "model": os.getenv("GEMINI_MODEL"),
        },
        {
            "name": "gemini_3",
            "type": "gemini",
            "client": genai.Client(api_key=os.getenv("GEMINI_API_KEY_3")),
            "model": os.getenv("GEMINI_MODEL"),
        },
    ]

    stats = {p["name"]: ProviderStats(name=p["name"]) for p in providers}
    queue = asyncio.Queue()
    csv_lock = asyncio.Lock()
    stop_event = asyncio.Event()

    for row in rows_todo:
        queue.put_nowait(row)

    pbar = tqdm(
        total=len(rows_todo),
        desc="Аннотирование",
        unit="img",
        file=sys.stdout,
        dynamic_ncols=True,
    )

    async def watchdog():
        last_size = output_path.stat().st_size if output_path.exists() else 0
        idle_time = 0
        while not stop_event.is_set():
            await interruptible_sleep(WATCHDOG_INTERVAL, stop_event)
            if stop_event.is_set():
                break

            current_size = output_path.stat().st_size if output_path.exists() else 0
            if current_size > last_size:
                last_size = current_size
                idle_time = 0
            else:
                idle_time += WATCHDOG_INTERVAL
                logger.warning(f"Watchdog: нет прогресса {idle_time}с / {WATCHDOG_MAX_IDLE}с")

            if idle_time >= WATCHDOG_MAX_IDLE:
                logger.error("Watchdog: Лимиты или зависание. Экстренная остановка скрипта!")
                stop_event.set()

    async def worker(provider: dict):
        st = stats[provider["name"]]
        name = provider["name"]

        while not stop_event.is_set():
            if st.is_suspended():
                await interruptible_sleep(5.0, stop_event)
                continue

            try:
                row = await asyncio.wait_for(queue.get(), timeout=2.0)
            except TimeoutError:
                continue

            row["global_retries"] = row.get("global_retries", 0) + 1
            if row["global_retries"] > MAX_GLOBAL_RETRIES:
                logger.error(
                    f"[{name}] Пропуск idx={row['original_idx']}. Достигнут лимит {MAX_GLOBAL_RETRIES} попыток."
                )
                pbar.update(1)
                queue.task_done()
                continue

            image_path = images_dir / row["image_filename"]
            original_cap = row["caption"]
            result = None
            returned_to_queue = False

            if not image_path.exists():
                logger.warning(f"Файл не найден: {image_path.name}")
                pbar.update(1)
                queue.task_done()
                continue

            image_b64 = None

            for attempt in range(MAX_RETRIES):
                if stop_event.is_set() or st.is_suspended():
                    queue.put_nowait(row)
                    returned_to_queue = True
                    break

                logger.debug(f"[{name}] Запрос attempt={attempt + 1} idx={row['original_idx']}")

                if provider["type"] == "gemini":
                    desc, elapsed, error = await query_gemini(
                        provider["client"],
                        provider["model"],
                        image_path,
                        original_cap,
                    )
                else:
                    if not image_b64:
                        image_b64 = encode_image(image_path)
                    desc, elapsed, error = await query_openai_compatible(
                        provider["client"],
                        provider["model"],
                        image_b64,
                        original_cap,
                    )

                if error:
                    error_lower = error.lower()
                    is_rate = any(
                        kw in error_lower
                        for kw in [
                            "429",
                            "rate",
                            "quota",
                            "503",
                            "unavailable",
                            "overloaded",
                            "high demand",
                        ]
                    )
                    is_timeout = "timeout" in error_lower

                    if is_timeout:
                        st.timeout_errors += 1
                        st.register_fail()
                        logger.warning(f"[{name}] Таймаут запроса")
                        queue.put_nowait(row)
                        returned_to_queue = True
                        break

                    elif is_rate:
                        st.rate_errors += 1
                        logger.warning(f"[{name}] Достигнут лимит (429). Пауза {TIMEOUT_RATE_LIMIT}с")
                        await interruptible_sleep(TIMEOUT_RATE_LIMIT, stop_event)
                        queue.put_nowait(row)
                        returned_to_queue = True
                        break

                    else:
                        st.other_errors += 1
                        st.register_fail()
                        logger.error(f"[{name}] Ошибка API: {error[:120]}")
                        queue.put_nowait(row)
                        returned_to_queue = True
                        break

                elif desc is None:
                    st.format_errors += 1
                    logger.warning(f"[{name}] Невалидный формат, пауза {TIMEOUT_BAD_FORMAT}с")
                    await interruptible_sleep(TIMEOUT_BAD_FORMAT, stop_event)
                    if attempt == MAX_RETRIES - 1:
                        st.register_fail()
                        queue.put_nowait(row)
                        returned_to_queue = True

                else:
                    st.processed += 1
                    st.total_time += elapsed
                    st.reset_fails()
                    result = {
                        **row,
                        "wcag_description": desc,
                        "provider": name,
                    }
                    result.pop("global_retries", None)
                    break

            if returned_to_queue:
                queue.task_done()
                await asyncio.sleep(0.1)
                continue

            if result:
                async with csv_lock:
                    with open(output_path, "a", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(
                            f,
                            fieldnames=csv_columns,
                            extrasaction="ignore",
                            quoting=csv.QUOTE_MINIMAL,
                        )
                        writer.writerow(result)

            pbar.update(1)
            queue.task_done()

        logger.info(f"[{name}] Воркер завершён")

    workers_task = [asyncio.create_task(worker(p)) for p in providers]
    watchdog_task = asyncio.create_task(watchdog())
    queue_task = asyncio.create_task(queue.join())

    done, pending = await asyncio.wait(
        [queue_task, watchdog_task],
        return_when=asyncio.FIRST_COMPLETED,
    )

    stop_event.set()
    pbar.close()

    await asyncio.gather(
        *workers_task,
        return_exceptions=True,
    )

    print("  ИТОГОВАЯ СТАТИСТИКА")
    print("-" * 80)
    for st in stats.values():
        print(
            f"  {st.name:<15} | "
            f"Успех: {st.processed:>5} | "
            f"Rate Limit: {st.rate_errors:>3} | "
            f"Format Errs: {st.format_errors:>3} | "
            f"Timeouts: {st.timeout_errors:>3} | "
            f"Other: {st.other_errors:>3} | "
            f"Avg Time: {st.avg_time()}с"
        )

    df_out = pl.read_csv(output_path)
    print("-" * 80)
    print(f"  Итого аннотировано: {df_out.height:,} из {df_input.height:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    input_path = args.input or args.data_dir / "semantic_subset_metadata.csv"
    output_path = args.output or args.data_dir / "wcag_annotations.csv"

    try:
        asyncio.run(run_annotation(args.data_dir, input_path, output_path))
    except KeyboardInterrupt:
        logger.warning("Скрипт прерван пользователем (Ctrl+C).")
