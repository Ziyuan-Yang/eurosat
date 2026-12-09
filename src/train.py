"""Minimal command-line runner for EuroSAT baselines, methods, and summaries."""

from __future__ import annotations

import argparse
import csv
import json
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
    "resnet50_imagenet_13", "resnet50_satellite_13",
)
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
    device = device_from(args.device)
    train_loader, val_loader, test_loader = build_loaders(
        args.model, args.fraction, args.seed, args.data_root, args.artifacts_dir,
        args.batch_size, args.num_workers, device, args.ablation,
    )
    model = build_model(args.model).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    criterion = nn.CrossEntropyLoss()
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    best_score, best_state, stale, history = -1, None, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = examples = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += loss.item() * len(labels)
            examples += len(labels)
        scheduler.step()
        validation = evaluate(model, val_loader, device)
        history.append(
            {"epoch": epoch, "train_loss": loss_total / examples, "val": validation}
        )
        print(
            f"epoch={epoch:02d} loss={loss_total / examples:.4f} "
            f"val_f1={validation['macro_f1']:.4f}"
        )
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
                break

    model.load_state_dict(best_state)
    torch.save(best_state, output_dir / "best.pt")
    return evaluate(model, test_loader, device), len(train_loader.dataset), history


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
    return metrics(test_y, model.predict(test_x)), len(indices), []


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
        test, train_samples, history = train_random_forest(args, output_dir)
    else:
        test, train_samples, history = train_neural(args, output_dir)
    result = {
        "run_name": name, "model": args.model, "label_fraction": args.fraction,
        "seed": args.seed, "ablation": args.ablation, "train_samples": train_samples,
        "device": "cpu" if args.model == "random_forest" else str(device_from(args.device)),
        "test": test, "elapsed_seconds": time.perf_counter() - start, "history": history,
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved: {output_dir}")


def sweep_jobs(band_ablation=False):
    if band_ablation:
        return [
            ("resnet50_satellite_13", 0.01, seed, group)
            for seed in (0, 1, 2)
            for group in ("visible", "rededge", "nir", "swir")
        ]
    jobs = [(model, fraction, 0, None) for model in MODELS[:2] for fraction in (.01, .05, .1, 1.)]
    jobs += [
        (model, fraction, seed, None)
        for model in MODELS[2:]
        for fraction in (.01, .05, .1)
        for seed in (0, 1, 2)
    ]
    jobs += [(model, 1.0, 0, None) for model in MODELS[2:]]
    return jobs


def run_sweep(args):
    jobs = sweep_jobs(args.band_ablation)
    print(f"Sweep contains {len(jobs)} runs")
    for index, (model, fraction, seed, ablation) in enumerate(jobs, 1):
        name = run_name(model, fraction, seed, ablation)
        print(f"[{index}/{len(jobs)}] {name}")
        if args.dry_run:
            continue
        command = [
            sys.executable, __file__, "train", "--model", model,
            "--fraction", str(fraction), "--seed", str(seed),
            "--data-root", args.data_root, "--artifacts-dir", args.artifacts_dir,
            "--output-dir", args.output_dir,
        ]
        if ablation:
            command += ["--ablation", ablation]
        if fraction == 1 and model.startswith("resnet"):
            command += ["--epochs", "15"]
        subprocess.run(command, check=True)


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
            "seed": run["seed"], "ablation": run["ablation"] or "none",
            "accuracy": run["test"]["accuracy"], "macro_f1": run["test"]["macro_f1"],
        }
        for run in runs
    ]
    with (report_dir / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=rows[0].keys(), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)

    grouped = defaultdict(list)
    for row in rows:
        if row["ablation"] == "none":
            grouped[(row["model"], row["fraction"])].append(row["accuracy"])
    figure, axis = plt.subplots(figsize=(8, 5))
    for model in sorted({key[0] for key in grouped}):
        points = sorted((fraction, values) for (name, fraction), values in grouped.items() if name == model)
        x = [fraction * 100 for fraction, _ in points]
        y = [np.mean(values) * 100 for _, values in points]
        error = [np.std(values, ddof=1) * 100 if len(values) > 1 else 0 for _, values in points]
        axis.errorbar(x, y, yerr=error, marker="o", capsize=3, label=model)
    axis.set_xscale("log")
    axis.set_xticks([1, 5, 10, 100], ["1%", "5%", "10%", "100%"])
    axis.set(xlabel="Training labels", ylabel="Test accuracy (%)")
    axis.grid(alpha=.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(report_dir / "learning_curve.png", dpi=180)
    plt.close(figure)

    best = max(runs, key=lambda run: run["test"]["macro_f1"])
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(best["test"]["confusion_matrix"], cmap="Blues")
    axis.set_xticks(range(10), CLASSES, rotation=45, ha="right", fontsize=8)
    axis.set_yticks(range(10), CLASSES, fontsize=8)
    axis.set(xlabel="Predicted", ylabel="True", title=best["run_name"])
    figure.colorbar(image, ax=axis)
    figure.tight_layout()
    figure.savefig(report_dir / "best_confusion_matrix.png", dpi=180)
    plt.close(figure)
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
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--patience", type=int, default=8)
    train.add_argument("--device", default="auto")
    train.add_argument("--ablation", choices=("visible", "rededge", "nir", "swir"))
    train.add_argument("--force", action="store_true")
    sweep = commands.add_parser("sweep")
    sweep.add_argument("--dry-run", action="store_true")
    sweep.add_argument("--band-ablation", action="store_true")
    report = commands.add_parser("summarize")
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
