from pathlib import Path
import torch

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ALPHABET = " !\"%'()+,-./0123456789:;=?R[]bcehioprstuxy«»АБВГДЕЖЗИЙКЛМНОПРСТУФХЦЧШЩЭЮЯабвгдежзийклмнопрстуфхцчшщъыьэюяё№∅"
BLANK_ID = len(ALPHABET) - 1
NUM_CLASSES = len(ALPHABET)

RUN_ID = "crnn_baseline"
CHECKPOINT_DIR = Path(f"checkpoints/{RUN_ID}")
BEST_CHECKPOINT = CHECKPOINT_DIR / "best.pt"
PREDICTIONS_ROOT = Path("predictions")

IMAGE_MODE = "L"
IMAGE_HEIGHT = 64
IMAGE_WIDTH = 512
VAL_SIZE = 0.2
BATCH_SIZE = 128
NUM_WORKERS = 0

N_HIDDEN = 256

EPOCHS = 100
LEARNING_RATE = 3e-4
MIN_LEARNING_RATE = 1e-6
GRAD_CLIP = 2.0
CHECKPOINT_EVERY = 4
METRIC_EVERY = 200
PATIENCE = 15

AUGMENTATION_ENABLED = True
SLANT_PROBABILITY = 0.35
MAX_SLANT_DEGREES = 8.0
ELASTIC_PROBABILITY = 0.35
ELASTIC_STRENGTH = 0.03