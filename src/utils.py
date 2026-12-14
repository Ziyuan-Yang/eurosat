"""Small reusable helpers for reproducible inference and demo output."""

from __future__ import annotations

import hashlib
import json
import random
import urllib.request
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(name: str = "auto") -> torch.device:
    """Select CUDA, Apple MPS, or CPU unless a device is requested."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def download_file(url: str, destination: str | Path, sha256: str | None = None) -> Path:
    """Download a file once and optionally verify its SHA-256 digest."""
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        print(f"Downloading checkpoint to {path} ...")
        urllib.request.urlretrieve(url, path)
    if sha256:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != sha256.lower():
            raise ValueError(f"SHA-256 mismatch for {path}: {digest}")
    return path


def load_checkpoint(model, checkpoint: str | Path, device: torch.device):
    """Load raw, ``state_dict``, or ``model_state_dict`` PyTorch checkpoints."""
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    if isinstance(payload, dict) and "state_dict" in payload:
        payload = payload["state_dict"]
    elif isinstance(payload, dict) and "model_state_dict" in payload:
        payload = payload["model_state_dict"]
    if not isinstance(payload, dict):
        raise TypeError("Checkpoint must contain a PyTorch state dictionary")
    state = {
        key.removeprefix("module."): value for key, value in payload.items()
    }
    model.load_state_dict(state, strict=True)
    return model


def write_json(value, destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    return path
