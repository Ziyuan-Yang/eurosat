"""Project-wide constants and the reproducible training configuration."""

CLASSES = (
    "AnnualCrop",
    "Forest",
    "HerbaceousVegetation",
    "Highway",
    "Industrial",
    "Pasture",
    "PermanentCrop",
    "Residential",
    "River",
    "SeaLake",
)

ALL_BANDS = (
    "B01",
    "B02",
    "B03",
    "B04",
    "B05",
    "B06",
    "B07",
    "B08",
    "B8A",
    "B09",
    "B10",
    "B11",
    "B12",
)

RGB_BANDS = ("B04", "B03", "B02")
DEFAULT_MODEL = "resnet50_satellite_13"
IMAGE_SIZE = 64
NUM_CLASSES = len(CLASSES)
PRETRAINED_MODEL_FOLDER_URL = (
    "https://drive.google.com/drive/folders/"
    "1oMQBjjycxgnkJS0a216_csYEB9eiMiQr?usp=sharing"
)
PRETRAINED_MODEL_URL = (
    "https://drive.usercontent.google.com/download?"
    "id=1Lrmkq46dvTaB6um5Uus1Jv8Rbh-6xv79&export=download&confirm=t"
)
PRETRAINED_MODEL_SHA256 = (
    "79f641f59cc3dcbd4711e2e3c4f7a6cd760820041e670dadf895a6bc00e0add9"
)

# Values used for the reported experiments. The CLI can override them.
TRAINING = {
    "split_seed": 596,
    "train_fraction": 0.80,
    "validation_fraction": 0.10,
    "test_fraction": 0.10,
    "label_fractions": (0.01, 0.05, 0.10, 1.00),
    "seeds": (0, 1, 2),
    "batch_size": 64,
    "epochs": 30,
    "full_data_resnet_epochs": 15,
    "minimum_optimizer_steps": 1000,
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "early_stopping_patience": 8,
    "optimizer": "AdamW",
    "loss": "cross_entropy",
}
