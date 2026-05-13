# scripts/collect_images.py

import argparse
import asyncio
import logging
import os
import warnings
from io import BytesIO
from pathlib import Path

import aiohttp
import numpy as np
import polars as pl
from datasets import load_dataset
from dotenv import load_dotenv
from PIL import Image
from tqdm.auto import tqdm

load_dotenv()
HF_TOKEN = os.getenv("HF_API_TOKEN")

logging.getLogger("aiohttp").setLevel(logging.CRITICAL)
logging.getLogger("asyncio").setLevel(logging.CRITICAL)
warnings.filterwarnings("ignore")

SAMPLES_PER_CLUSTER = 20
IMAGE_SIZE = (512, 512)
TIMEOUT = 2
N_WORKERS = 32
DEAD_URLS_FILE = "dead_urls.txt"


def load_data(data_dir: Path):
    dataset = load_dataset(
        "google-research-datasets/conceptual_captions",
        split="train",
        cache_dir=str(data_dir / "raw"),
        token=HF_TOKEN,
    )
    texts = np.array(dataset["caption"])
    urls = np.array(dataset["image_url"])
    clean_labels = np.load(data_dir / "clean_labels.npy")
    valid_final_ids = np.load(data_dir / "valid_final_ids.npy")
    return texts, urls, clean_labels, valid_final_ids


async def fetch_image_async(
    session: aiohttp.ClientSession,
    url: str,
    dead_urls: set,
    dead_urls_path: Path,
    dead_lock: asyncio.Lock,
) -> bytes | None:
    if url in dead_urls:
        return None
    try:
        async with session.get(url, timeout=aiohttp.ClientTimeout(total=TIMEOUT)) as r:
            if r.status in (403, 404, 410):
                async with dead_lock:
                    dead_urls.add(url)
                    with open(dead_urls_path, "a") as f:
                        f.write(url + "\n")
                return None
            if r.status != 200:
                return None
            return await r.read()
    except TimeoutError, aiohttp.ClientError, OSError:
        return None
    except Exception:
        return None


def save_image(data: bytes, path: Path) -> bool:
    try:
        img = Image.open(BytesIO(data)).convert("RGB")
        if img.width < 150 or img.height < 150:
            return False
        img.thumbnail(IMAGE_SIZE, Image.Resampling.LANCZOS)
        img.save(path, format="JPEG", quality=85)
        return True
    except Exception:
        return False


async def fetch_one(
    session: aiohttp.ClientSession,
    cluster_id: int,
    idx: int,
    texts: np.ndarray,
    urls: np.ndarray,
    images_dir: Path,
    metadata_path: Path,
    csv_lock: asyncio.Lock,
    dead_urls: set,
    dead_urls_path: Path,
    dead_lock: asyncio.Lock,
    sem: asyncio.Semaphore,
) -> bool:
    """Скачивает одно изображение. Возвращает True если успешно."""
    async with sem:
        data = await fetch_image_async(
            session,
            str(urls[idx]),
            dead_urls,
            dead_urls_path,
            dead_lock,
        )

    if data is None:
        return False

    fname = f"cluster_{cluster_id:05d}_item_{idx}.jpg"
    if not save_image(data, images_dir / fname):
        return False

    caption_escaped = str(texts[idx]).replace('"', '""')
    async with csv_lock:
        with open(metadata_path, "a") as f:
            f.write(f'{cluster_id},{idx},"{fname}","{caption_escaped}","{urls[idx]}"\n')
    return True


async def run_collection(data_dir: Path):
    asyncio.get_event_loop().set_exception_handler(lambda loop, context: None)

    images_dir = data_dir / "subset_images"
    metadata_path = data_dir / "semantic_subset_metadata.csv"
    dead_urls_path = data_dir / DEAD_URLS_FILE
    images_dir.mkdir(parents=True, exist_ok=True)

    if dead_urls_path.exists():
        with open(dead_urls_path) as f:
            dead_urls = set(line.strip() for line in f if line.strip())
        print(f"Бан-лист: {len(dead_urls):,} мёртвых URL")
    else:
        dead_urls = set()

    texts, urls, clean_labels, valid_final_ids = load_data(data_dir)

    if metadata_path.exists() and metadata_path.stat().st_size > 0:
        df_existing = pl.read_csv(metadata_path)
        done_indices = set(df_existing["original_idx"].to_list())
        done_per_cluster = df_existing.group_by("cluster_id").agg(pl.len().alias("count"))
        full_clusters = set(done_per_cluster.filter(pl.col("count") >= SAMPLES_PER_CLUSTER)["cluster_id"].to_list())
        print(f"Возобновление: {len(done_indices):,} изображений, {len(full_clusters):,} полных кластеров")
    else:
        done_indices = set()
        full_clusters = set()
        with open(metadata_path, "w") as f:
            f.write("cluster_id,original_idx,image_filename,caption,url\n")
        print("Новый сбор.")

    cluster_candidates: dict[int, list[int]] = {}
    for cluster_id in valid_final_ids:
        cid = int(cluster_id)
        if cid in full_clusters:
            continue

        indices = np.where(clean_labels == cluster_id)[0]
        rng_c = np.random.default_rng(42 + cid)
        rng_c.shuffle(indices)

        sample_captions = [str(texts[i]) for i in rng_c.choice(indices, size=min(5, len(indices)), replace=False)]
        if len(set(sample_captions)) / len(sample_captions) < 0.3:
            continue

        candidates = [int(i) for i in indices if int(i) not in done_indices]
        if candidates:
            cluster_candidates[cid] = candidates

    tasks_queue: list[tuple[int, int]] = []
    for round_idx in range(SAMPLES_PER_CLUSTER):
        for cid, candidates in cluster_candidates.items():
            if round_idx < len(candidates):
                tasks_queue.append((cid, candidates[round_idx]))

    print(f"Задач в очереди (round-robin): {len(tasks_queue):,}")
    print(f"Кластеров к обработке:         {len(cluster_candidates):,}")

    sem = asyncio.Semaphore(N_WORKERS)
    csv_lock = asyncio.Lock()
    dead_lock = asyncio.Lock()
    total = 0

    connector = aiohttp.TCPConnector(limit=N_WORKERS, ssl=False)
    async with aiohttp.ClientSession(connector=connector) as session:

        async def process_task(cluster_id: int, idx: int) -> bool:
            return await fetch_one(
                session,
                cluster_id,
                idx,
                texts,
                urls,
                images_dir,
                metadata_path,
                csv_lock,
                dead_urls,
                dead_urls_path,
                dead_lock,
                sem,
            )

        tasks = [asyncio.create_task(process_task(cid, idx)) for cid, idx in tasks_queue]

        for coro in tqdm(
            asyncio.as_completed(tasks),
            total=len(tasks),
            desc="Изображения (round-robin)",
        ):
            try:
                if await coro:
                    total += 1
            except Exception:
                pass

    print(f"\nСбор завершён. Скачано изображений: {total:,}")
    print(f"Мёртвых URL в бан-листе:            {len(dead_urls):,}")

    df_final = pl.read_csv(metadata_path)
    print(f"Итого в датасете:                   {df_final.height:,}")
    print(f"Кластеров представлено:             {df_final['cluster_id'].n_unique():,}")

    # статистика по кластерам
    per_cluster = df_final.group_by("cluster_id").agg(pl.len().alias("count"))["count"]
    print(f"Мин на кластер:                     {per_cluster.min()}")
    print(f"Медиана на кластер:                 {per_cluster.median():.0f}")
    print(f"Макс на кластер:                    {per_cluster.max()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()

    asyncio.run(run_collection(args.data_dir))
