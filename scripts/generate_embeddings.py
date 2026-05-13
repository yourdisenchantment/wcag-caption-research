# scripts/generate_embeddings.py

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from dotenv import load_dotenv
from safetensors.numpy import save_file
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

load_dotenv()
HF_TOKEN = os.getenv("HF_API_TOKEN")

DATASET_NAME = "google-research-datasets/conceptual_captions"
TOTAL_SAMPLES = 3_318_333
TARGET_DIM = 512
BATCH_SIZE = 64
MEMMAP_NAME = "cc3m_embeddinggemma_300m_512.memmap"
SAFETENSORS_NAME = "cc3m_embeddinggemma_300m_512.safetensors"


def load_model(device: str) -> SentenceTransformer:
    print(f"Загрузка модели на {device}...")
    return SentenceTransformer(
        "google/embeddinggemma-300m",
        device=device,
        token=HF_TOKEN,
    )


def open_stream(start_index: int):
    dataset = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True,
        token=HF_TOKEN,
    )
    if start_index > 0:
        dataset = dataset.skip(start_index)
    return iter(dataset)


def run_generation(device: str, data_dir: Path, start_index: int = 0):
    embeddings_dir = data_dir / "embeddings"
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    memmap_path = embeddings_dir / MEMMAP_NAME
    safetensors_path = embeddings_dir / SAFETENSORS_NAME
    checkpoint_path = embeddings_dir / "checkpoint.json"

    # Если safetensors уже есть - всё готово
    if safetensors_path.exists():
        print(f"Найден готовый файл: {safetensors_path}. Ничего не делаю.")
        return

    if checkpoint_path.exists():
        with open(checkpoint_path) as f:
            checkpoint = json.load(f)
        resume_index = checkpoint["last_written_index"]
        print(f"Найден чекпоинт. Возобновление с индекса {resume_index}...")
    else:
        resume_index = start_index
        print(f"Чекпоинт не найден. Старт с индекса {resume_index}.")

    mode = "r+" if resume_index > 0 else "w+"
    fp = np.memmap(
        memmap_path,
        dtype="float16",
        mode=mode,
        shape=(TOTAL_SAMPLES, TARGET_DIM),
    )

    model = load_model(device)
    count = resume_index
    MAX_RETRIES = 10
    retry_delay = 5

    for attempt in range(MAX_RETRIES):
        print(f"\n[Попытка {attempt + 1}/{MAX_RETRIES}] Открываю стрим с индекса {count}...")
        try:
            stream = open_stream(count)
            batch_texts = []
            pbar = tqdm(total=TOTAL_SAMPLES - count, initial=count, desc="Кодирование")

            for row in stream:
                batch_texts.append(row["caption"])

                if len(batch_texts) >= BATCH_SIZE:
                    embs = model.encode(
                        batch_texts,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        truncate_dim=TARGET_DIM,
                    )
                    fp[count : count + len(batch_texts)] = embs.astype(np.float16)
                    count += len(batch_texts)
                    batch_texts = []
                    pbar.update(BATCH_SIZE)

                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()

                    if count % 10_000 == 0:
                        fp.flush()
                        with open(checkpoint_path, "w") as f:
                            json.dump({"last_written_index": count}, f)
                        gc.collect()

            if batch_texts:
                embs = model.encode(
                    batch_texts,
                    normalize_embeddings=True,
                    convert_to_numpy=True,
                    truncate_dim=TARGET_DIM,
                )
                fp[count : count + len(batch_texts)] = embs.astype(np.float16)
                count += len(batch_texts)

            pbar.close()
            fp.flush()

            # Конвертируем memmap → safetensors
            print(f"\nКонвертация в safetensors ({safetensors_path})...")
            save_file({"embeddings": np.array(fp)}, str(safetensors_path))

            # Чистим временные файлы
            memmap_path.unlink()
            checkpoint_path.unlink(missing_ok=True)

            print(f"Готово! Обработано {count} записей.")
            return

        except Exception as e:
            print(f"\n[!] Ошибка на индексе {count}: {e}")
            fp.flush()
            with open(checkpoint_path, "w") as f:
                json.dump({"last_written_index": count}, f)
            print(f"Прогресс сохранён. Переподключение через {retry_delay}с...")
            time.sleep(retry_delay)
            retry_delay = min(retry_delay * 2, 60)

    raise RuntimeError(f"Превышено число попыток ({MAX_RETRIES}). Последний индекс: {count}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    args = parser.parse_args()

    run_generation(args.device, args.data_dir, args.start_index)
