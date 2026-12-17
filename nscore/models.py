"""Short names for the local simulator / subject models."""

import glob
import os

HUB = os.path.expanduser("~/.cache/huggingface/hub")
MODELS = {
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "qwen3-4b-it": "mlx-community/Qwen3-4B-Instruct-2507-4bit",
    "qwen3-8b-8bit": "mlx-community/Qwen3-8B-8bit",
    "qwen3.6-27b-4bit": "mlx-community/Qwen3.6-27B-4bit",
}


def resolve(name: str) -> str:
    repo = MODELS.get(name, name)
    snaps = glob.glob(os.path.join(HUB, "models--" + repo.replace("/", "--"), "snapshots", "*"))
    if snaps:
        return snaps[0]
    return repo
