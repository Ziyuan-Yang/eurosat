"""One-command demonstration of checkpoint loading and EuroSAT inference."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from demo.sample_input import create_sample  # noqa: E402
from src.config import DEFAULT_MODEL, PRETRAINED_MODEL_URL  # noqa: E402
from src.main import run_demo  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--checkpoint-url", default=PRETRAINED_MODEL_URL)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    sample = create_sample()
    run_demo(
        input_path=sample,
        checkpoint=args.checkpoint,
        checkpoint_url=args.checkpoint_url,
        model_name=args.model,
        device_name=args.device,
    )


if __name__ == "__main__":
    main()
