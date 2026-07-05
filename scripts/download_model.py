from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CACHE = ROOT / ".cache" / "huggingface"
REPO_ID = "second-state/DeepSeek-V2-Lite-Chat-GGUF"
FILENAME = "DeepSeek-V2-Lite-Chat-Q2_K.gguf"


def main() -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(CACHE)
    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=FILENAME,
        local_dir=MODELS,
        cache_dir=CACHE,
    )
    print(path)


if __name__ == "__main__":
    main()
