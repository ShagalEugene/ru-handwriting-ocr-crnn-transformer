from pathlib import Path
import kagglehub

DATASET_HANDLE = "constantinwerner/cyrillic-handwriting-dataset"


def download_dataset(force_download: bool = False) -> Path:
    cached_path = kagglehub.dataset_download(DATASET_HANDLE, force_download=force_download)
    return Path(cached_path)