"""EuroSAT loading, fixed splits, low-label sampling, and transforms."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

ALL_BANDS = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07",
    "B08", "B8A", "B09", "B10", "B11", "B12",
)
RGB_BANDS = ("B04", "B03", "B02")
BAND_GROUPS = {
    "visible": ("B02", "B03", "B04"),
    "rededge": ("B05", "B06", "B07", "B8A"),
    "nir": ("B08",),
    "swir": ("B11", "B12"),
}
RGB_MODELS = {"small_cnn", "resnet50_imagenet_rgb"}
# Setup C's weights (torchgeo ResNet50_Weights.SENTINEL2_ALL_MOCO) ship with
# Normalize(mean=0, std=10000): raw Sentinel-2 values divided by 10,000.
# Every other neural model uses the per-band train-split mean/std.
TORCHGEO_SCALED_MODELS = {"resnet50_satellite_13"}
TORCHGEO_S2_SCALE = 10_000.0
SOURCE_SPLIT_SIZES = {"train": 16_200, "val": 5_400, "test": 5_400}
PROJECT_SPLIT_SIZES = {"train": 21_600, "val": 2_700, "test": 2_700}


def load_full_dataset(root: str | Path, bands: Sequence[str], download: bool = False):
    from torchgeo.datasets import EuroSAT

    parts = [
        EuroSAT(
            root=str(root), split=split, bands=tuple(bands),
            download=download, checksum=True,
        )
        for split in ("train", "val", "test")
    ]
    sizes = {
        split: len(part)
        for split, part in zip(("train", "val", "test"), parts, strict=True)
    }
    if sizes != SOURCE_SPLIT_SIZES:
        raise RuntimeError(f"Unexpected TorchGeo split sizes: {sizes}")
    return ConcatDataset(parts)


def targets(dataset: Dataset) -> np.ndarray:
    if isinstance(dataset, ConcatDataset):
        return np.concatenate([targets(part) for part in dataset.datasets])
    return np.asarray(dataset.targets, dtype=np.int64)


def make_project_split(labels: np.ndarray, seed: int = 596) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    buckets = {"train": [], "val": [], "test": []}
    for label in np.unique(labels):
        indices = rng.permutation(np.flatnonzero(labels == label))
        train_end = round(len(indices) * 0.8)
        val_end = train_end + round(len(indices) * 0.1)
        buckets["train"].append(indices[:train_end])
        buckets["val"].append(indices[train_end:val_end])
        buckets["test"].append(indices[val_end:])
    return {
        split: rng.permutation(np.concatenate(parts)).astype(np.int64)
        for split, parts in buckets.items()
    }


def low_label_indices(labels: np.ndarray, fraction: float, seed: int) -> np.ndarray:
    if fraction == 1:
        return np.arange(len(labels), dtype=np.int64)
    rng = np.random.default_rng(seed)
    selected = []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        count = max(1, round(len(indices) * fraction))
        selected.append(rng.permutation(indices)[:count])
    return rng.permutation(np.concatenate(selected)).astype(np.int64)


def channel_stats(dataset: Dataset, batch_size: int, num_workers: int):
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
    total = square_total = None
    pixels = 0
    for batch in loader:
        images = batch["image"].double()
        batch_total = images.sum((0, 2, 3))
        batch_square = images.square().sum((0, 2, 3))
        total = batch_total if total is None else total + batch_total
        square_total = batch_square if square_total is None else square_total + batch_square
        pixels += images.shape[0] * images.shape[2] * images.shape[3]
    mean = total / pixels
    std = (square_total / pixels - mean.square()).clamp_min(0).sqrt()
    return mean.float(), std.float()


def prepare_data(
    data_root: str = "data/eurosat",
    artifacts_dir: str = "artifacts/data",
    batch_size: int = 64,
    num_workers: int = 2,
    download: bool = False,
) -> None:
    dataset = load_full_dataset(data_root, ALL_BANDS, download=download)
    split = make_project_split(targets(dataset))
    sizes = {name: len(indices) for name, indices in split.items()}
    if sizes != PROJECT_SPLIT_SIZES:
        raise RuntimeError(f"Unexpected project split sizes: {sizes}")
    destination = Path(artifacts_dir)
    destination.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination / "split_indices.npz", **split)
    mean, std = channel_stats(
        Subset(dataset, split["train"]), batch_size, num_workers
    )
    (destination / "normalization.json").write_text(
        json.dumps(
            {"bands": ALL_BANDS, "mean": mean.tolist(), "std": std.tolist()},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Prepared split: {sizes}")


class Transform:
    """Augment, normalize, and optionally replace a band group by its train mean.

    `fill` holds, per band, the normalized value of that band's train-split
    mean, so an ablated band carries no information under any normalization.
    """

    def __init__(self, mean, std, bands, augment=False, ablation=None, fill=None):
        self.mean = torch.tensor(mean).view(-1, 1, 1)
        self.std = torch.tensor(std).clamp_min(1e-6).view(-1, 1, 1)
        self.bands = tuple(bands)
        self.augment = augment
        group = BAND_GROUPS.get(ablation, ())
        self.drop = [self.bands.index(band) for band in group if band in self.bands]
        self.fill = torch.zeros(len(self.bands)) if fill is None else torch.tensor(fill)

    def __call__(self, sample):
        image = sample["image"].float()
        if self.augment:
            if torch.rand(()) < 0.5:
                image = image.flip(-1)
            if torch.rand(()) < 0.5:
                image = image.flip(-2)
            image = torch.rot90(image, int(torch.randint(0, 4, ())), (-2, -1))
        image = (image - self.mean) / self.std
        if self.drop:
            image[self.drop] = self.fill[self.drop].view(-1, 1, 1)
        return image, torch.as_tensor(sample["label"], dtype=torch.long)


class TransformedSubset(Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset, self.indices, self.transform = dataset, indices, transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.transform(self.dataset[int(self.indices[index])])


def model_bands(model_name: str) -> tuple[str, ...]:
    return RGB_BANDS if model_name in RGB_MODELS else ALL_BANDS


def input_normalization(model_name, train_mean, train_std):
    """Return the (mean, std) a model's inputs are normalized with."""
    if model_name in TORCHGEO_SCALED_MODELS:
        return [0.0] * len(train_mean), [TORCHGEO_S2_SCALE] * len(train_std)
    return list(train_mean), list(train_std)


def build_loaders(
    model_name: str,
    fraction: float,
    seed: int,
    data_root: str,
    artifacts_dir: str,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    ablation: str | None = None,
):
    bands = model_bands(model_name)
    dataset = load_full_dataset(data_root, bands)
    with np.load(Path(artifacts_dir) / "split_indices.npz") as stored:
        split = {name: stored[name] for name in ("train", "val", "test")}
    stats = json.loads((Path(artifacts_dir) / "normalization.json").read_text())
    positions = [stats["bands"].index(band) for band in bands]
    train_mean = [stats["mean"][i] for i in positions]
    train_std = [stats["std"][i] for i in positions]
    mean, std = input_normalization(model_name, train_mean, train_std)
    fill = [(m - mu) / sd for m, mu, sd in zip(train_mean, mean, std, strict=True)]
    train_positions = low_label_indices(targets(dataset)[split["train"]], fraction, seed)
    train_indices = split["train"][train_positions]
    train_transform = Transform(mean, std, bands, augment=True, ablation=ablation, fill=fill)
    eval_transform = Transform(mean, std, bands, ablation=ablation, fill=fill)
    subsets = {
        "train": TransformedSubset(dataset, train_indices, train_transform),
        "val": TransformedSubset(dataset, split["val"], eval_transform),
        "test": TransformedSubset(dataset, split["test"], eval_transform),
    }
    common = dict(
        batch_size=batch_size, num_workers=num_workers,
        pin_memory=device.type == "cuda", persistent_workers=num_workers > 0,
    )
    return (
        DataLoader(subsets["train"], shuffle=True, **common),
        DataLoader(subsets["val"], shuffle=False, **common),
        DataLoader(subsets["test"], shuffle=False, **common),
    )
