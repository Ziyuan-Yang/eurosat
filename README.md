# Label-Efficient EuroSAT

Reproducible experiment code for Project A. On a fixed EuroSAT test set, we compare a classical baseline, a CNN trained from scratch, ImageNet transfer learning, and Sentinel-2 domain-specific pretraining when labeled data is scarce.

## Setups (A / B / B2 / C in code comments and reports)

All setups use the same ResNet-50 backbone and the same training recipe; each comparison changes one factor. The 1000-class ImageNet head is replaced by a new 10-class linear layer in every setup.

| Setup | `--model` | Input | Starting weights | Compared with / isolates |
|---|---|---|---|---|
| A | `resnet50_imagenet_rgb` | RGB (B04, B03, B02), 3×64×64 | ImageNet (timm) | vs. B: effect of the 10 extra bands |
| B | `resnet50_imagenet_13` | 13 bands, 13×64×64 | ImageNet, conv1 expanded to 13 channels | vs. A and C |
| B2 | `resnet50_imagenet_proj13` | 13 bands, 13×64×64 | Learnable 1×1 conv (13→3) + unchanged ImageNet ResNet-50 | vs. B (ablation): does the way bands are added matter? |
| C | `resnet50_satellite_13` | 13 bands, 13×64×64 | SSL4EO-S12 MoCo (torchgeo `ResNet50_Weights.SENTINEL2_ALL_MOCO`) | vs. B: effect of satellite pretraining |
| Baseline | `random_forest` | Per-band mean + std of 13 bands (26 features) | — | Classical lower bound |
| Baseline | `small_cnn` | RGB | Trained from scratch | CNN without pretraining |

Initialization details (see `src/models.py`):

- **B**: ImageNet conv1 weights have shape 64×3×7×7 and are widened to 64×13×7×7. (1) Copy the pretrained R, G, B slices to B04, B03, B02; (2) initialize the other 10 bands with the mean of the three RGB slices; (3) multiply all slices by 3/13 to keep the output scale (the same idea as timm's `adapt_input_conv`).
- **B2**: the 1×1 conv is initialized to pass B04, B03, B02 straight through as R, G, B, with zero weight on the other bands, so it starts out identical to A and then learns how to use the extra bands.
- **C**: the first layer natively takes 13 channels, so no adaptation is needed; the code checks that the weights' band order matches EuroSAT (`B1…B8, B8a, B9…B12`).

## Experiment definition

- Data: 27,000 EuroSAT 64×64 Sentinel-2 images. The code merges TorchGeo's three disjoint file lists, then builds the stratified 80/10/10 split required by the proposal with a fixed seed (21,600 / 2,700 / 2,700).
- Label budget: stratified subsets are sampled from the train split only; validation and test are always fixed. Core fractions are 1%, 5%, 10%, 100%, plus 2%, 20%, 50% if time allows. For a given seed, every setup uses exactly the same subset.
- Main result: test macro-F1 vs. number of labeled images (log x-axis), one line per setup; each point is the mean ± std over seeds.
- Other metrics: accuracy; confusion matrix of the best setup at 1% and 100% (summed over seeds).
- Baselines: 13-band mean/std + Random Forest; RGB Small CNN.
- Fixed across runs: cross-entropy, AdamW, random flips + 90° rotations, checkpoint selected by validation macro-F1.
- Optional ablation (not in the revised plan): replace the visible / red-edge / NIR / SWIR group with its training mean, keeping the network unchanged.

Three details are pinned down on purpose, because getting them wrong produces results that look normal but make the comparison invalid: TorchGeo's original file lists are actually 60/20/20 and cannot be used as the proposal's 80/10/10; all low-label subsets are drawn only from the rebuilt train split; and 13-band input strictly follows the satellite weights' band order `B01...B08,B8A,B09...B12`.

## Run matrix (`sweep`, 66 runs)

| Runs | Count |
|---|---|
| A, B, C × 1%, 2%, 5%, 10%, 20% × 3 seeds | 45 |
| A, B, C × 50% × 1 seed | 3 |
| A, B, C, B2 × 100% × 1 seed | 4 |
| B2 × 1%, 10% × 3 seeds | 6 |
| Small CNN × core fractions × 1 seed | 4 |
| Random Forest × core fractions × 1 seed (CPU) | 4 |

`--core-only` runs only the core fractions (45 runs); the sweep always schedules the core fractions first.

## Training length: minimum optimizer steps

Small subsets have only a few batches per epoch (1% = 216 images ≈ 4 steps), so a fixed number of epochs would leave them badly undertrained. Each run therefore trains for `max(epochs × steps_per_epoch, --min-steps)` steps (defaults `--min-steps 1000`, `--epochs 30`; ResNets at 100% use 15 epochs), with the cosine learning-rate schedule set by the total number of steps. Validation runs about `--max-evals` times (default 30), at most once per epoch; `--patience` counts consecutive validations without improvement. The actual step counts are recorded in the `schedule` field of `metrics.json`.

## Colab (full training)

The full sweep needs a GPU and runs on a Colab T4; the Mac is only for dry runs and code checks.

```bash
# 1. Get the code and dependencies
git clone <REPO_URL> /content/eurosat && cd /content/eurosat
git checkout revised-plan
pip install -r requirements.txt

# 2. Mount Google Drive (in the notebook: from google.colab import drive; drive.mount('/content/drive'))
#    Data goes on Colab's local disk (fast reads); results and checkpoints go to Drive (survive disconnects).
python src/train.py prepare --download --data-root /content/data

# 3. Each person runs half; finished runs are skipped, so after a disconnect just rerun the same command.
OUT=/content/drive/MyDrive/eurosat/outputs
python src/train.py sweep --data-root /content/data --output-dir $OUT --shard 0/2   # person 1
python src/train.py sweep --data-root /content/data --output-dir $OUT --shard 1/2   # person 2

# 4. Merge both people's outputs into one folder, then summarize
python src/train.py summarize --output-dir $OUT
```

The split and normalization regenerated by `prepare` are determined by a fixed seed and are identical to the `artifacts/data/` committed in the repo. If GPU quota is tight, add `--core-only` first.

## Jupyter / local quick start

Python 3.10 or 3.11 is recommended. The data is about 2 GB, and model weights are downloaded separately. The project itself does not need to be installed; `requirements.txt` only lists the third-party libraries needed to run it. The combination verified on the Mac is Python 3.10, PyTorch 2.10, TorchGeo 0.6.2, with Apple MPS support.

To run interactively, open [notebooks/eurosat_experiments.ipynb](notebooks/eurosat_experiments.ipynb). The notebook covers environment checks, data preparation, a single training run, an optional sweep, and result visualization; by default it does not start the full sweep, install the project, or create an environment.

```bash
# Download data, verify checksums, and compute 13-band mean/std on the train split only.
python src/train.py prepare --download

# Minimal smoke run: about 216 training samples.
python src/train.py train \
  --model small_cnn --fraction 0.01 --seed 0

# Show the full run matrix without training.
python src/train.py sweep --dry-run

# Run sequentially; runs with an existing metrics.json are skipped.
python src/train.py sweep

# Write runs.csv / aggregate.csv, the macro-F1 learning curve, and the 1%/100% confusion matrices.
python src/train.py summarize
```

## Single runs

```bash
python src/train.py train --model random_forest --fraction 0.01 --seed 0
python src/train.py train --model small_cnn --fraction 0.05 --seed 1
python src/train.py train --model resnet50_imagenet_rgb --fraction 0.01 --seed 0
python src/train.py train --model resnet50_imagenet_13 --fraction 0.01 --seed 0
python src/train.py train --model resnet50_imagenet_proj13 --fraction 0.01 --seed 0
python src/train.py train --model resnet50_satellite_13 --fraction 0.01 --seed 0
```

Each run writes to `outputs/<model>_f<fraction>_s<seed>/`:

- `metrics.json`: run configuration, device, training schedule, validation history, test accuracy / macro-F1 / confusion matrix
- `best.pt`: neural checkpoint selected by validation macro-F1
- `model.joblib`: Random Forest model

Data and output directories can be changed with `--data-root`, `--artifacts-dir`, and `--output-dir`. Existing runs are skipped by default; use `--force` to rerun.

## Band ablation

Run this after the main experiments have shown which 13-band initialization works better:

```bash
python src/train.py sweep --band-ablation
```

This measures the effect of a band group being unavailable both in training and at inference. Removed bands are replaced with that band's training mean (converted with each model's own normalization), so they carry no information.

## Recommended order

1. `prepare --download`: prepare the data and normalization cache once.
2. Run RF and the 1% Small CNN first to check the data pipeline.
3. Run A, B, B2, C at 1%, seed 0, to check GPU memory and weight downloads, and confirm that C is clearly above chance at 1% (if not, normalization or band order is probably wrong).
4. Time one 100% run to confirm the total is about 3–4 GPU-hours.
5. Both people run the sweep with `--shard 0/2` and `--shard 1/2`; start with `--core-only`, then run the full matrix if time allows.
6. Consider the band ablation only after the main results are stable; don't expand the experiment matrix early.

## Design notes

- This is a training/evaluation codebase; the 2 GB dataset and checkpoints are not committed to Git.
- Normalization: A, B, B2 and the Small CNN use the train-split per-band mean/std; C uses the normalization torchgeo ships with its weights (raw values ÷ 10,000, i.e. `Normalize(mean=0, std=10000)`), matching its pretraining input distribution. The resize to 224 in torchgeo's bundled transform is not used: all setups take 64×64 input.
- EuroSAT classes are roughly balanced, so the neural loss uses no class weighting; the Random Forest uses `class_weight="balanced"` for robustness at very low label counts.
- The sweep runs sequentially within each shard, which suits a single Colab T4; `--shard i/n` interleaves the run matrix across n people.

## Code structure

```text
src/
  data.py                Data, fixed split, low-label sampling, augmentation
  models.py              Small CNN and the ResNet-50s for setups A / B / B2 / C
  train.py               RF and neural training, sweep, result summaries
notebooks/
  eurosat_experiments.ipynb   Interactive walkthrough: setup, single run, sweep, summary
  colab_sweep.ipynb           The Colab cells used to run the sweep for the final results
reports/
  learning_curve.png          Test macro-F1 vs. labeled images (main result)
  aggregate.csv, runs.csv     Mean/std per setup and fraction; every individual run
  confusion_matrix_*pct.png   Best setup at 1% and 100% labels
```

## References

- TorchGeo EuroSAT dataset: https://docs.torchgeo.org/en/stable/api/datasets.html#torchgeo.datasets.EuroSAT
- TorchGeo pretrained weights: https://docs.torchgeo.org/en/stable/tutorials/pretrained_weights.html
