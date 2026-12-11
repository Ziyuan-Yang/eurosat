"""Minimal command-line runner for EuroSAT baselines, methods, and summaries."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Subset

from data import ALL_BANDS, build_loaders, load_full_dataset, low_label_indices, prepare_data
from models import build_model

MODELS = (
    "random_forest", "small_cnn", "resnet50_imagenet_rgb",
    "resnet50_imagenet_13", "resnet50_imagenet_proj13", "resnet50_satellite_13",
)
SETUP_A, SETUP_B, SETUP_B2, SETUP_C = (
    "resnet50_imagenet_rgb", "resnet50_imagenet_13",
    "resnet50_imagenet_proj13", "resnet50_satellite_13",
)
LABELS = {
    "random_forest": "Random forest (baseline)",
    "small_cnn": "Small CNN (baseline)",
    SETUP_A: "A: RGB, ImageNet",
    SETUP_B: "B: 13-band, ImageNet (expanded conv1)",
    SETUP_B2: "B2: 13-band, ImageNet (1x1 projection)",
    SETUP_C: "C: 13-band, SSL4EO-S12 MoCo",
}
CORE_FRACTIONS = (.01, .05, .1, 1.)
EXTRA_FRACTIONS = (.02, .2, .5)
CLASSES = (
    "AnnualCrop", "Forest", "HerbaceousVegetation", "Highway", "Industrial",
    "Pasture", "PermanentCrop", "Residential", "River", "SeaLake",
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def device_from(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_name(model, fraction, seed, ablation=None):
    fraction_text = f"{fraction:.4f}".rstrip("0").rstrip(".").replace(".", "p")
    name = f"{model}_f{fraction_text}_s{seed}"
    return f"{name}_drop-{ablation}" if ablation else name


def metrics(labels, predictions):
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "confusion_matrix": confusion_matrix(labels, predictions, labels=range(10)).tolist(),
        "num_samples": len(labels),
    }


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    labels, predictions = [], []
    for images, target in loader:
        logits = model(images.to(device))
        labels.append(target.numpy())
        predictions.append(logits.argmax(1).cpu().numpy())
    return metrics(np.concatenate(labels), np.concatenate(predictions))


def train_neural(args, output_dir):
    """Train for max(epochs, min_steps) optimizer steps with step-based eval.

    Small label subsets have only a few batches per epoch, so a fixed epoch
    count would leave the 1% and 2% runs undertrained. Validation runs about
    `max_evals` times per run (at most once per epoch); early stopping counts
    validations without improvement.
    """
    device = device_from(args.device)
    train_loader, val_loader, test_loader = build_loaders(
        args.model, args.fraction, args.seed, args.data_root, args.artifacts_dir,
        args.batch_size, args.num_workers, device, args.ablation,
    )
    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    steps_per_epoch = len(train_loader)
    total_steps = max(args.epochs * steps_per_epoch, args.min_steps)
    eval_every = max(steps_per_epoch, math.ceil(total_steps / args.max_evals))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, total_steps)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_score, best_state, stale, history = -1, None, 0, []
    step, loss_total, examples, stop = 0, 0.0, 0, False
    print(
        f"train_samples={len(train_loader.dataset)} steps_per_epoch={steps_per_epoch} "
        f"total_steps={total_steps} eval_every={eval_every}"
    )

    while step < total_steps and not stop:
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            loss_total += loss.item() * len(labels)
            examples += len(labels)
            if step % eval_every and step != total_steps:
                continue
            validation = evaluate(model, val_loader, device)
            model.train()
            history.append({
                "step": step, "epoch": step / steps_per_epoch,
                "train_loss": loss_total / examples, "val": validation,
            })
            print(
                f"step={step:05d}/{total_steps} loss={loss_total / examples:.4f} "
                f"val_f1={validation['macro_f1']:.4f}"
            )
            loss_total, examples = 0.0, 0
            if validation["macro_f1"] > best_score:
                best_score = validation["macro_f1"]
                best_state = {
                    key: value.detach().cpu().clone()
                    for key, value in model.state_dict().items()
                }
                stale = 0
            else:
                stale += 1
                if stale >= args.patience:
                    stop = True
            if stop or step >= total_steps:
                break

    model.load_state_dict(best_state)
    torch.save(best_state, output_dir / "best.pt")
    schedule = {
        "steps_per_epoch": steps_per_epoch, "planned_steps": total_steps,
        "completed_steps": step, "eval_every": eval_every,
        "best_val_macro_f1": best_score,
    }
    return evaluate(model, test_loader, device), len(train_loader.dataset), history, schedule


def rf_features(args, split):
    cache = Path(args.artifacts_dir) / "rf_features" / f"{split}.npz"
    if cache.exists():
        stored = np.load(cache)
        return stored["features"], stored["labels"]
    dataset = load_full_dataset(args.data_root, ALL_BANDS)
    with np.load(Path(args.artifacts_dir) / "split_indices.npz") as stored:
        indices = stored[split]
    loader = DataLoader(
        Subset(dataset, indices), batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    feature_batches, label_batches = [], []
    for batch in loader:
        images = batch["image"].float()
        feature_batches.append(
            torch.cat((images.mean((-2, -1)), images.std((-2, -1), unbiased=False)), 1).numpy()
        )
        label_batches.append(batch["label"].numpy())
    features, labels = np.concatenate(feature_batches), np.concatenate(label_batches)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, features=features, labels=labels)
    return features, labels


def train_random_forest(args, output_dir):
    train_x, train_y = rf_features(args, "train")
    test_x, test_y = rf_features(args, "test")
    indices = low_label_indices(train_y, args.fraction, args.seed)
    model = RandomForestClassifier(
        n_estimators=300, class_weight="balanced",
        random_state=args.seed, n_jobs=-1,
    )
    model.fit(train_x[indices], train_y[indices])
    joblib.dump(model, output_dir / "model.joblib")
    return metrics(test_y, model.predict(test_x)), len(indices), [], {}


def run_train(args):
    set_seed(args.seed)
    name = run_name(args.model, args.fraction, args.seed, args.ablation)
    output_dir = Path(args.output_dir) / name
    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists() and not args.force:
        print(f"Skipped existing run: {name}")
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    if args.model == "random_forest":
        test, train_samples, history, schedule = train_random_forest(args, output_dir)
    else:
        test, train_samples, history, schedule = train_neural(args, output_dir)
    result = {
        "run_name": name, "model": args.model, "label_fraction": args.fraction,
        "seed": args.seed, "ablation": args.ablation, "train_samples": train_samples,
        "device": "cpu" if args.model == "random_forest" else str(device_from(args.device)),
        "hyperparameters": {
            key: getattr(args, key) for key in (
                "epochs", "min_steps", "max_evals", "learning_rate",
                "patience", "batch_size",
            )
        },
        "schedule": schedule,
        "test": test, "elapsed_seconds": time.perf_counter() - start, "history": history,
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved: {output_dir}")


def sweep_jobs(band_ablation=False, core_only=False):
    """The run matrix from the revised training plan, core fractions first.

    - A, B, C at 1/2/5/10/20% x 3 seeds, at 50% x 1 seed, at 100% x 1 seed
    - B2 at 1% and 10% x 3 seeds, and at 100% x 1 seed
    - Small CNN and random forest at the core fractions, 1 seed
    """
    if band_ablation:
        return [
            (SETUP_C, 0.01, seed, group)
            for seed in (0, 1, 2)
            for group in ("visible", "rededge", "nir", "swir")
        ]
    main = (SETUP_A, SETUP_B, SETUP_C)
    jobs = []
    for fractions in (CORE_FRACTIONS, () if core_only else EXTRA_FRACTIONS):
        for fraction in fractions:
            seeds = (0, 1, 2) if fraction <= 0.2 else (0,)
            jobs += [(model, fraction, seed, None) for seed in seeds for model in main]
            if fraction in (0.01, 0.1):
                jobs += [(SETUP_B2, fraction, seed, None) for seed in seeds]
            if fraction == 1.0:
                jobs.append((SETUP_B2, fraction, 0, None))
    jobs += [("small_cnn", fraction, 0, None) for fraction in CORE_FRACTIONS]
    jobs += [("random_forest", fraction, 0, None) for fraction in CORE_FRACTIONS]
    return jobs


def parse_shard(text):
    index, count = (int(part) for part in text.split("/"))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("--shard must look like 0/2 or 1/2")
    return index, count


def run_sweep(args):
    jobs = sweep_jobs(args.band_ablation, args.core_only)
    total = len(jobs)
    if args.shard:
        index, count = args.shard
        jobs = jobs[index::count]
        print(f"Shard {index}/{count}: {len(jobs)} of {total} runs")
    else:
        print(f"Sweep contains {total} runs")
    output_dir = Path(args.output_dir)
    for index, (model, fraction, seed, ablation) in enumerate(jobs, 1):
        name = run_name(model, fraction, seed, ablation)
        done = (output_dir / name / "metrics.json").exists()
        print(f"[{index}/{len(jobs)}] {name}{'  (done)' if done else ''}")
        if args.dry_run:
            continue
        command = [
            sys.executable, __file__, "train", "--model", model,
            "--fraction", str(fraction), "--seed", str(seed),
            "--data-root", args.data_root, "--artifacts-dir", args.artifacts_dir,
            "--output-dir", args.output_dir, "--batch-size", str(args.batch_size),
            "--num-workers", str(args.num_workers), "--min-steps", str(args.min_steps),
        ]
        if ablation:
            command += ["--ablation", ablation]
        if fraction == 1 and model.startswith("resnet"):
            command += ["--epochs", "15"]
        subprocess.run(command, check=True)


def plot_confusion(matrix, title, path):
    import matplotlib.pyplot as plt

    matrix = np.asarray(matrix, dtype=float)
    normalized = matrix / matrix.sum(1, keepdims=True).clip(min=1)
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    for row in range(10):
        for column in range(10):
            value = normalized[row, column]
            if value >= 0.005:
                axis.text(
                    column, row, f"{value:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if value > 0.5 else "black",
                )
    axis.set_xticks(range(10), CLASSES, rotation=45, ha="right", fontsize=8)
    axis.set_yticks(range(10), CLASSES, fontsize=8)
    axis.set(xlabel="Predicted", ylabel="True", title=title)
    figure.colorbar(image, ax=axis, label="Fraction of true class")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def summarize(args):
    import matplotlib.pyplot as plt

    runs = [json.loads(path.read_text()) for path in Path(args.output_dir).glob("*/metrics.json")]
    if not runs:
        raise FileNotFoundError("No completed runs found")
    runs.sort(
        key=lambda run: (
            run["model"], run["label_fraction"], run["seed"], run["ablation"] or ""
        )
    )
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "model": run["model"], "fraction": run["label_fraction"],
            "train_samples": run["train_samples"], "seed": run["seed"],
            "ablation": run["ablation"] or "none",
            "accuracy": run["test"]["accuracy"], "macro_f1": run["test"]["macro_f1"],
        }
        for run in runs
    ]
    with (report_dir / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    grouped = defaultdict(list)
    for run in runs:
        key = (run["model"], run["label_fraction"], run["ablation"] or "none")
        grouped[key].append(run)
    aggregate = []
    for (model, fraction, ablation), members in sorted(grouped.items()):
        f1 = np.array([run["test"]["macro_f1"] for run in members])
        accuracy = np.array([run["test"]["accuracy"] for run in members])
        aggregate.append({
            "model": model, "fraction": fraction,
            "train_samples": members[0]["train_samples"], "ablation": ablation,
            "seeds": len(members),
            "macro_f1_mean": f1.mean(), "macro_f1_std": f1.std(ddof=1) if len(f1) > 1 else 0.0,
            "accuracy_mean": accuracy.mean(),
            "accuracy_std": accuracy.std(ddof=1) if len(accuracy) > 1 else 0.0,
        })
    with (report_dir / "aggregate.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=aggregate[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(aggregate)

    # Main result: test macro-F1 vs number of labeled images, mean +/- std over seeds.
    main = [row for row in aggregate if row["ablation"] == "none"]
    styles = {
        "random_forest": dict(linestyle=":", marker="s", color="0.55"),
        "small_cnn": dict(linestyle=":", marker="^", color="0.3"),
        SETUP_A: dict(marker="o", color="#1f77b4"),
        SETUP_B: dict(marker="o", color="#ff7f0e"),
        SETUP_B2: dict(linestyle="--", marker="D", color="#ff7f0e", markerfacecolor="white"),
        SETUP_C: dict(marker="o", color="#2ca02c"),
    }
    figure, axis = plt.subplots(figsize=(8, 5))
    for model in MODELS:
        points = sorted(
            (row["train_samples"], row["macro_f1_mean"], row["macro_f1_std"])
            for row in main if row["model"] == model
        )
        if not points:
            continue
        x, y, error = zip(*points, strict=True)
        axis.errorbar(
            x, y, yerr=error, capsize=3, label=LABELS[model], **styles[model],
        )
    ticks = sorted({row["train_samples"] for row in main})
    axis.set_xscale("log")
    axis.set_xticks(ticks, [f"{tick:,}" for tick in ticks], rotation=45 if len(ticks) > 5 else 0)
    axis.minorticks_off()
    axis.set(
        xlabel="Labeled training images (log scale)", ylabel="Test macro-F1",
        title="Test macro-F1 vs. labeled images (mean ± std over seeds)",
    )
    axis.grid(alpha=.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(report_dir / "learning_curve.png", dpi=180)
    plt.close(figure)

    # Confusion matrices for the best setup at 1% and 100%, summed over its seeds.
    for fraction in (0.01, 1.0):
        candidates = [row for row in main if row["fraction"] == fraction]
        if not candidates:
            continue
        best = max(candidates, key=lambda row: row["macro_f1_mean"])
        members = grouped[(best["model"], fraction, "none")]
        matrix = np.sum([run["test"]["confusion_matrix"] for run in members], axis=0)
        title = (
            f"{LABELS[best['model']]} @ {fraction:.0%} labels "
            f"({len(members)} seed{'s' if len(members) > 1 else ''} summed)"
        )
        plot_confusion(matrix, title, report_dir / f"confusion_matrix_{round(fraction * 100)}pct.png")
    print(f"Saved reports: {report_dir}")


def parser():
    root = argparse.ArgumentParser()
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--download", action="store_true")
    train = commands.add_parser("train")
    train.add_argument("--model", choices=MODELS, default="small_cnn")
    train.add_argument("--fraction", type=float, default=.01)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--epochs", type=int, default=30)
    train.add_argument("--max-evals", type=int, default=30)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--patience", type=int, default=8)
    train.add_argument("--device", default="auto")
    train.add_argument("--ablation", choices=("visible", "rededge", "nir", "swir"))
    train.add_argument("--force", action="store_true")
    sweep = commands.add_parser("sweep")
    sweep.add_argument("--dry-run", action="store_true")
    sweep.add_argument("--band-ablation", action="store_true")
    sweep.add_argument(
        "--core-only", action="store_true",
        help="Only the core fractions 1/5/10/100%% (skip 2/20/50%%)",
    )
    sweep.add_argument(
        "--shard", type=parse_shard,
        help="Run every n-th job, e.g. 0/2 and 1/2 to split across two people",
    )
    report = commands.add_parser("summarize")
    for command in (train, sweep):
        command.add_argument(
            "--min-steps", type=int, default=1000,
            help="Minimum optimizer steps, so tiny label subsets are not undertrained",
        )
    for command in (prepare, train, sweep, report):
        command.add_argument("--data-root", default="data/eurosat")
        command.add_argument("--artifacts-dir", default="artifacts/data")
        command.add_argument("--output-dir", default="outputs")
        command.add_argument("--batch-size", type=int, default=64)
        command.add_argument("--num-workers", type=int, default=2)
    report.add_argument("--report-dir", default="reports")
    return root


def main():
    args = parser().parse_args()
    if args.command == "prepare":
        prepare_data(
            args.data_root, args.artifacts_dir, args.batch_size,
            args.num_workers, args.download,
        )
    elif args.command == "train":
        run_train(args)
    elif args.command == "sweep":
        run_sweep(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
