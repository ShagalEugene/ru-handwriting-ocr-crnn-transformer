from pathlib import Path
import shutil
import kagglehub

DATASET_HANDLE = "constantinwerner/cyrillic-handwriting-dataset"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "dataset"


def download_dataset(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    force_download: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    cached_path = Path(
        kagglehub.dataset_download(
            DATASET_HANDLE,
            force_download=force_download,
        )
    )

    shutil.copytree(cached_path, output_dir, dirs_exist_ok=True)

    return output_dir
