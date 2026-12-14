"""Create a deterministic, reflectance-like 13-band input for the smoke demo."""

from pathlib import Path

import numpy as np


def create_sample(path: str | Path = "demo/sample_input.npz") -> Path:
    """Write one synthetic 13 x 64 x 64 Sentinel-2-style image.

    This sample checks the complete inference pipeline without redistributing
    EuroSAT imagery. It is not intended to measure classification accuracy.
    """
    y, x = np.mgrid[0:64, 0:64].astype(np.float32)
    x, y = x / 63.0, y / 63.0
    image = np.empty((13, 64, 64), dtype=np.float32)
    base = (0.55 * x + 0.45 * y)[None]
    band_offsets = np.linspace(400, 2600, 13, dtype=np.float32)[:, None, None]
    image[:] = band_offsets + 3000 * base
    image[:, 18:46, 20:48] *= 0.72
    image[:, 26:38, :] += 450
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(destination, image=image)
    return destination


if __name__ == "__main__":
    print(create_sample())
