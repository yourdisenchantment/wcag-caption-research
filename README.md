# WCAG Caption Research

Data-Centric подход к обучению компактной VLM генерировать WCAG 2.2 описания изображений на русском языке.

Вместо классического подхода с большими "грязными" датасетами, проект использует семантическую кластеризацию для
репрезентативной выборки, переразметку через Teacher VLM и LoRA-дообучение компактной модели.

## Pipeline

```text
CC3M (3.3M пар)
-> embeddinggemma-300m embeddings
-> ACO поиск центров + абсорбция шума (intelliant-core)
-> round-robin сбор изображений (~35K пар)
-> переразметка Teacher VLM (Gemini / Mistral / Ollama)
-> LoRA fine-tuning (Qwen2.5-VL-7B-Instruct-4bit, mlx-vlm)
-> FastAPI веб-приложение

```

## Stack

- **Hardware** - MacBook Pro M5 24GB Unified Memory
- **Runtime** - Python 3.14, uv
- **Clustering** - intelliant-core (ACO), pynndescent (KNN graph)
- **Embeddings** - google/embeddinggemma-300m
- **Teacher VLM** - Gemini, Mistral, Ollama (gemma4:31b-cloud)
- **Student model** - mlx-community/Qwen2.5-VL-7B-Instruct-4bit
- **Training** - mlx-vlm (LoRA, rank=16, Apple Silicon)
- **Data** - polars, datasets
- **App** - FastAPI, uvicorn

## Structure

```tree
wcag-caption-research/
+-- app/                        # FastAPI web app
|   +-- main.py
|   +-- model.py
|   +-- static/
+-- data/
|   +-- wcag_annotations.csv   # 35,794 WCAG-описаний
|   +-- wcag_annotations.jsonl
|   +-- train.jsonl             # 32,335 пар (MLX format)
|   +-- val.jsonl               # 1,724 пар
|   +-- test.jsonl              # 1,735 пар
+-- models/
|   +-- adapter_10k/            # LoRA adapter, 10K samples
|   +-- adapter_32k/            # LoRA adapter, 32K samples
|   +-- sanity_adapter/         # LoRA adapter, 500 samples (sanity check)
+-- notebooks/
|   +-- 01_semantic_sampling.ipynb
|   +-- 02_vlm_reannotation.ipynb
|   +-- 03_export.ipynb
|   +-- 04_dataset_preparation.ipynb
|   +-- 05_lora_finetuning.ipynb
|   +-- 06_testing_lora_adapters.ipynb
+-- scripts/
|   +-- collect_images.py
|   +-- annotate_images.py
|   +-- generate_embeddings.py
+-- utils/
+-- pyproject.toml

```

## Dataset

Основан на [google-research-datasets/conceptual_captions](https://huggingface.co/datasets/google-research-datasets/conceptual_captions) (CC3M).

- 3,318,333 исходных пар
- 2,887 семантических кластеров после ACO + абсорбции
- 35,794 изображений (round-robin, ~12 на кластер)
- переразметка через несколько Teacher VLM провайдеров
- среднее описание - 101 символ, одно предложение

Экспортированный датасет: `data/cc3m_semantic_subset_wcag/`

## Models

| Adapter | Train samples | Iters | Final loss |
| ------- | ------------- | ----- | ---------- |
| sanity_adapter | 500 | 100 | 0.95 |
| adapter_10k | 10,000 | 2,000 | 0.74 |
| adapter_32k | 32,335 | 6,000 | 0.74 |

Базовая модель: [mlx-community/Qwen2.5-VL-7B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-VL-7B-Instruct-4bit) (~4.5 GB, пиковая память 6.93 GB при обучении).

## Setup

```bash
git clone <repo-url>
cd wcag-caption-research

cp .env.example .env
# заполните .env своими ключами

uv sync --all-groups
uv run pre-commit install
```

## .env

```env
HF_API_TOKEN=""

GEMINI_API_KEY=""
GEMINI_MODEL="gemini-flash-latest"

MISTRAL_API_KEY=""
MISTRAL_ENDPOINT="https://api.mistral.ai/v1"
MISTRAL_MODEL="mistral-large-latest"

OPENROUTER_API_KEY=""
OPENROUTER_ENDPOINT="https://openrouter.ai/api/v1"
OPENROUTER_MODEL="openrouter/free"

OLLAMA_CLOUD_API_KEY=""
OLLAMA_CLOUD_ENDPOINT="http://localhost:11434/v1"
OLLAMA_CLOUD_MODEL="gemma4:31b-cloud"

OLLAMA_LOCAL_ENDPOINT="http://localhost:11434/v1"
OLLAMA_LOCAL_API_KEY="ollama"
OLLAMA_LOCAL_MODEL="gemma4:latest"
```

## Notebooks

| Notebook | Description |
| -------- | ----------- |
| 01_semantic_sampling | ACO кластеризация CC3M, сбор изображений |
| 02_vlm_reannotation | переразметка через Teacher VLM |
| 03_export | экспорт датасета в CSV/JSON |
| 04_dataset_preparation | train/val/test сплиты, конвертация в JSONL |
| 05_lora_finetuning | LoRA обучение через mlx-vlm |
| 06_testing_lora_adapters | сравнение адаптеров на тестовой выборке |

## Web App

```bash
uv run uvicorn app.main:app --host 0.0.0.0 --port 8080
```

Открыть: <http://localhost:8080>

Интерфейс - чат с загрузкой изображения и выбором адаптера (none / sanity_500 / train_10k / train_32k).

## Notes

- Слияние LoRA адаптера (fuse) не реализовано в `mlx-vlm 0.5.0` для мультимодальных моделей - адаптер применяется на лету без потери скорости
- Валидация во время обучения не реализована в `mlx-vlm 0.5.0` (val_dataset захардкожен как None)
- 10K и 32K адаптеры показывают практически одинаковое качество - рекомендуется `adapter_10k`
