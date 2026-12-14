# Label-Efficient EuroSAT Classification

Public repository: **https://github.com/Ziyuan-Yang/eurosat**

## Project overview

This project studies how pretraining affects land-use and land-cover
classification when labeled satellite imagery is scarce. On one fixed,
stratified EuroSAT test set, it compares:

- a 13-band Random Forest using per-band mean and standard deviation features;
- a small RGB CNN trained from scratch;
- an ImageNet ResNet-50 using RGB;
- two methods for adapting an ImageNet ResNet-50 to all 13 Sentinel-2 bands;
- a 13-band ResNet-50 initialized with SSL4EO-S12 satellite pretraining.

The primary metric is test macro-F1 as a function of the number of labeled
training images. The strongest full-data run reached **0.9875 macro-F1** and
**98.81% accuracy**; with only 1% of the training labels, satellite pretraining
reached **0.8948 ± 0.0227 macro-F1** over three seeds.

## Repository structure

```text
├── README.md
├── requirements.txt
├── src/
│   ├── main.py          # Checkpoint-inference entry point
│   ├── utils.py         # Reproducibility, download, and checkpoint helpers
│   ├── model.py         # Model definitions
│   ├── config.py        # Classes, bands, and training hyperparameters
│   ├── data.py          # Data preparation and low-label sampling
│   └── train.py         # Training, sweep, evaluation, and reporting CLI
├── data/                # Dataset instructions
├── checkpoints/         # Downloaded model weights go here
├── demo/
│   ├── demo.py          # One-command demo
│   └── sample_input.py  # Deterministic sample-input generator
├── results/             # Demo output
├── reports/             # Final tables and figures
└── notebooks/           # Local/Colab experiment walkthroughs
```

`src/models.py` remains as a compatibility import for older notebook cells;
the canonical model definitions are in `src/model.py`.

## Setup instructions

Python 3.10 or 3.11 is recommended. A GPU is optional, but is recommended for training.

```bash
git clone https://github.com/Ziyuan-Yang/eurosat.git
cd eurosat

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The demo and training code select CUDA, Apple MPS, or CPU automatically. The versions used for the final experiments were Python 3.10, PyTorch 2.10, and TorchGeo 0.6.2.

## Pre-trained model

The default demo uses `resnet50_satellite_13_f0p01_s1`: the best of the three
satellite-pretrained runs trained with only **1% of the labels** (216 training
images). It achieved 0.9091 test macro-F1 and 91.22% test accuracy.

- [1% checkpoint folder](https://drive.google.com/drive/folders/1oMQBjjycxgnkJS0a216_csYEB9eiMiQr?usp=sharing)
- [Direct `best.pt` download](https://drive.usercontent.google.com/download?id=1Lrmkq46dvTaB6um5Uus1Jv8Rbh-6xv79&export=download&confirm=t) (90.2 MB)

SHA-256: `79f641f59cc3dcbd4711e2e3c4f7a6cd760820041e670dadf895a6bc00e0add9`

For comparison, the optional [100% label checkpoint folder](https://drive.google.com/drive/folders/1wT61xkfGHdRJ_Wm3jjvvIQeNqliGUEff?usp=share_link)
contains the full-data model reported at 0.9875 macro-F1 and 98.81% accuracy.

Download the published file to the expected location:

```bash
mkdir -p checkpoints
curl -L \
  "https://drive.usercontent.google.com/download?id=1Lrmkq46dvTaB6um5Uus1Jv8Rbh-6xv79&export=download&confirm=t" \
  -o checkpoints/best.pt
```

The file must be the raw PyTorch state dictionary produced by `src/train.py`, or a dictionary containing `state_dict` or `model_state_dict`. Checkpoints saved through `torch.nn.DataParallel` are also accepted.

## How to run the demo

Run the demo from the repository root:

```bash
python demo/demo.py
```

If `checkpoints/best.pt` is absent, the script downloads the public checkpoint
automatically and verifies its SHA-256 digest. Subsequent runs reuse the local
copy.

The demo performs the complete inference path: it creates a deterministic 13-band, 64×64 reflectance-like sample, constructs the model without making a second weight download, loads the fine-tuned checkpoint, normalizes the input, and predicts one of the ten EuroSAT classes.

The generated sample is a portable pipeline smoke test, not a benchmark image. For a prediction on real data, pass an `N×13×64×64` or `13×64×64` float32 NPY or NPZ tensor containing raw Sentinel-2 values:

```bash
python src/main.py \
  --input path/to/images.npz \
  --checkpoint checkpoints/best.pt \
  --output results/predictions.json
```

NPZ inputs must use the key `image` or `images`, with bands ordered as `B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B10, B11, B12`.

## Expected output

The command prints the predicted class and output path:

```text
Predicted: AnnualCrop
Saved: results/predictions.json
```

With the linked checkpoint, the bundled deterministic sample produces the output above. `results/predictions.json` records the model, input, device, winning class, confidence, and top-three class probabilities. For example:

```json
{
  "model": "resnet50_satellite_13",
  "predictions": [
    {
      "class_index": 0,
      "class_name": "AnnualCrop",
      "confidence": 0.9854,
      "top_3": [
        {"class_name": "AnnualCrop", "probability": 0.9854}
      ]
    }
  ]
}
```

## Reproducing the experiments

### Prepare EuroSAT

The multispectral dataset is about 2 GB and is intentionally not committed. TorchGeo downloads it from the public EuroSAT source and verifies its checksum.

```bash
python src/train.py prepare --download
```

The original TorchGeo file lists are merged and re-split into one stratified, fixed-seed 80/10/10 split: 21,600 training, 2,700 validation, and 2,700 test images. Normalization statistics are computed from the training split only. The committed files in `artifacts/data/` make that split reproducible.

### Run one experiment

```bash
python src/train.py train \
  --model resnet50_satellite_13 \
  --fraction 0.01 \
  --seed 0
```

Other model names are `random_forest`, `small_cnn`, `resnet50_imagenet_rgb`, `resnet50_imagenet_13`, and `resnet50_imagenet_proj13`. Each run writes its checkpoint and metrics to a separate directory under `outputs/`.

### Run or inspect the sweep

```bash
# Print the run matrix without training.
python src/train.py sweep --dry-run

# Run the core 1%, 5%, 10%, and 100% label fractions.
python src/train.py sweep --core-only

# Regenerate CSV summaries and figures from completed runs.
python src/train.py summarize
```

For two Colab workers, use `--shard 0/2` and `--shard 1/2`. Completed runs are
skipped, so an interrupted sweep can be resumed safely. The interactive paths
are documented in `notebooks/eurosat_experiments.ipynb` and
`notebooks/colab_sweep.ipynb`.

## Training setup and hyperparameters

The authoritative defaults are in `src/config.py` and the corresponding CLI
arguments in `src/train.py`.

| Item | Value |
|---|---|
| Input | Sentinel-2, 13×64×64 (RGB models use B04/B03/B02) |
| Classes | 10 |
| Split | stratified 80/10/10, seed 596 |
| Label fractions | 1%, 5%, 10%, 100% (plus optional 2%, 20%, 50%) |
| Optimizer | AdamW |
| Learning rate | 3×10⁻⁴ with cosine decay |
| Weight decay | 1×10⁻⁴ |
| Batch size | 64 |
| Loss | cross-entropy |
| Augmentation | horizontal/vertical flips and 90° rotations |
| Training length | max(epochs × steps/epoch, 1,000 optimizer steps) |
| Model selection | highest validation macro-F1 |
| Early stopping | 8 validation checks without improvement |
| Repetitions | seeds 0, 1, and 2 for low-label ResNet runs |

The satellite-pretrained model uses its pretraining normalization (raw values divided by 10,000). Other neural models use per-band training-set mean and standard deviation. All low-label subsets are drawn only from the fixed training split; validation and test sets never change.

## Results

Committed, per-run and aggregate results are available in:

- `reports/runs.csv`
- `reports/aggregate.csv`
- `reports/learning_curve.png`
- `reports/confusion_matrix_1pct.png`
- `reports/confusion_matrix_100pct.png`

At 1% labels, the 13-band satellite-pretrained ResNet-50 achieved the best mean macro-F1. With all labels, it achieved 0.9875 macro-F1 and 98.81% accuracy.

## Acknowledgments

- EuroSAT was introduced by Patrick Helber, Benjamin Bischke, Andreas Dengel, and Damian Borth. Dataset repository: https://github.com/phelber/EuroSAT
- Dataset loading, checksum verification, and Sentinel-2 pretrained weights are provided by TorchGeo: https://torchgeo.readthedocs.io/
- ImageNet model construction uses timm: https://github.com/huggingface/pytorch-image-models
- The satellite initialization is SSL4EO-S12 MoCo, exposed through TorchGeo's `ResNet50_Weights.SENTINEL2_ALL_MOCO` weights.

No EuroSAT images or third-party model binaries are redistributed in this
repository.
