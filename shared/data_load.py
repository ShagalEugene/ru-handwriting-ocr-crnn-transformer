import os
import subprocess
from pathlib import Path
import kagglehub

DATASET_HANDLE = "constantinwerner/cyrillic-handwriting-dataset"


def download_dataset(force_download: bool = False) -> Path:
    cached_path = Path(kagglehub.dataset_download(DATASET_HANDLE, force_download=force_download))

    if os.path.exists("/kaggle/working"):
        local_dir = Path("/tmp/cyrillic_data")
        done_flag = local_dir / ".copy_done"

        if force_download or not done_flag.exists():
            local_dir.mkdir(parents=True, exist_ok=True)
            print(f"Копируем датасет в локальный диск {local_dir}...")
            cmd = f'tar -cf - -C "{cached_path}" . | tar -xf - -C "{local_dir}"'
            subprocess.run(cmd, shell=True, check=True)
            done_flag.touch()
            print("Копирование датасета завершено")

        return local_dir

    return cached_path
