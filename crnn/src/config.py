from pathlib import Path
import torch

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALPHABET = " !\"%'()+,-./0123456789:;=?R[]bcehioprstuxy«»АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюяё№-"
BLANK_ID = len(ALPHABET) - 1
NUM_CLASSES = len(ALPHABET)

DATASET_ROOT = Path("shared/dataset")
CHECKPOINT_DIR = Path("checkpoints/crnn")
BEST_CHECKPOINT = CHECKPOINT_DIR / "best.pt"
PREDICTIONS_ROOT = Path("predictions")
RUN_ID = "crnn_baseline_seed42"

IMAGE_MODE = "L"
IMAGE_HEIGHT = 64
VAL_SIZE = 0.2
BATCH_SIZE = 32
NUM_WORKERS = 4

N_HIDDEN = 256

EPOCHS = 64
LEARNING_RATE = 1e-3
GRAD_CLIP = 0.05
CHECKPOINT_EVERY = 4
PATIENCE = 10

AUGMENTATION_ENABLED = True
SLANT_PROBABILITY = 0.35
MAX_SLANT_DEGREES = 8.0
ELASTIC_PROBABILITY = 0.35
ELASTIC_STRENGTH = 0.03