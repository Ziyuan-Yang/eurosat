# Data

The dataset is not stored in Git because the multispectral archive is about
2 GB. `python src/train.py prepare --download` downloads EuroSAT through
TorchGeo, verifies its checksum, and creates the fixed 80/10/10 project split.

Dataset: https://github.com/phelber/EuroSAT
