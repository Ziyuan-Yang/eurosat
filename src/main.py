"""Public entry point for running EuroSAT checkpoint inference."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

try:
    from .config import (
        ALL_BANDS,
        CLASSES,
        DEFAULT_MODEL,
        IMAGE_SIZE,
        PRETRAINED_MODEL_SHA256,
        PRETRAINED_MODEL_URL,
    )
    from .model import build_model
    from .utils import download_file, get_device, load_checkpoint, write_json
except ImportError:  # Support ``python src/main.py``.
    from config import (
        ALL_BANDS,
        CLASSES,
        DEFAULT_MODEL,
        IMAGE_SIZE,
        PRETRAINED_MODEL_SHA256,
        PRETRAINED_MODEL_URL,
    )
    from model import build_model
    from utils import download_file, get_device, load_checkpoint, write_json


def load_input(path: str | Path) -> np.ndarray:
    """Read a CHW or NCHW Sentinel-2 tensor from NPY/NPZ."""
    source = Path(path)
    if source.suffix == ".npy":
        images = np.load(source)
    elif source.suffix == ".npz":
        with np.load(source) as stored:
            key = "images" if "images" in stored else "image"
            images = stored[key]
    else:
        raise ValueError("Input must be a .npy or .npz file")
    images = np.asarray(images, dtype=np.float32)
    if images.ndim == 3:
        images = images[None]
    expected = (len(ALL_BANDS), IMAGE_SIZE, IMAGE_SIZE)
    if images.ndim != 4 or tuple(images.shape[1:]) != expected:
        raise ValueError(f"Expected N x {expected}, received {images.shape}")
    return images


def normalize(images: np.ndarray, model_name: str) -> torch.Tensor:
    """Apply the normalization used by the selected reported model."""
    tensor = torch.from_numpy(images).float()
    if model_name == "resnet50_satellite_13":
        return tensor / 10_000.0
    if model_name in {"resnet50_imagenet_13", "resnet50_imagenet_proj13"}:
        raise ValueError(
            "13-band ImageNet models need the training-set normalization; "
            "use the satellite model for the standalone demo"
        )
    # RGB models consume B04, B03, B02. These ImageNet normalization values
    # are only a fallback for checkpoint demos; training uses cached EuroSAT
    # train-split statistics through src/data.py.
    rgb = tensor[:, [3, 2, 1]] / 10_000.0
    mean = torch.tensor((0.485, 0.456, 0.406)).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(1, 3, 1, 1)
    return (rgb - mean) / std


@torch.inference_mode()
def predict(model, images: torch.Tensor, device: torch.device):
    probabilities = model(images.to(device)).softmax(1).cpu()
    predictions = []
    for row in probabilities:
        index = int(row.argmax())
        top = torch.topk(row, k=3)
        predictions.append(
            {
                "class_index": index,
                "class_name": CLASSES[index],
                "confidence": float(row[index]),
                "top_3": [
                    {"class_name": CLASSES[int(i)], "probability": float(p)}
                    for p, i in zip(top.values, top.indices, strict=True)
                ],
            }
        )
    return predictions


def run_demo(
    input_path: str | Path,
    checkpoint: str | Path = "checkpoints/best.pt",
    output: str | Path = "results/predictions.json",
    model_name: str = DEFAULT_MODEL,
    device_name: str = "auto",
    checkpoint_url: str | None = PRETRAINED_MODEL_URL,
):
    checkpoint = Path(checkpoint)
    if not checkpoint.exists():
        if not checkpoint_url:
            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint}. Download it first or pass "
                "--checkpoint-url."
            )
        checksum = (
            PRETRAINED_MODEL_SHA256
            if checkpoint_url == PRETRAINED_MODEL_URL
            else None
        )
        download_file(checkpoint_url, checkpoint, sha256=checksum)
    device = get_device(device_name)
    model = build_model(model_name, pretrained=False).to(device)
    load_checkpoint(model, checkpoint, device)
    model.eval()
    images = normalize(load_input(input_path), model_name)
    predictions = predict(model, images, device)
    destination = write_json(
        {
            "model": model_name,
            "checkpoint": str(checkpoint),
            "input": str(input_path),
            "device": str(device),
            "predictions": predictions,
        },
        output,
    )
    print(f"Predicted: {', '.join(item['class_name'] for item in predictions)}")
    print(f"Saved: {destination}")
    return predictions


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    root.add_argument("--input", required=True, help="13-band .npy or .npz input")
    root.add_argument("--checkpoint", default="checkpoints/best.pt")
    root.add_argument(
        "--checkpoint-url",
        default=PRETRAINED_MODEL_URL,
        help="Direct model URL used only when --checkpoint does not exist",
    )
    root.add_argument("--output", default="results/predictions.json")
    root.add_argument("--model", default=DEFAULT_MODEL)
    root.add_argument("--device", default="auto")
    return root


def main() -> None:
    args = parser().parse_args()
    run_demo(
        args.input,
        args.checkpoint,
        args.output,
        args.model,
        args.device,
        args.checkpoint_url,
    )


if __name__ == "__main__":
    main()
