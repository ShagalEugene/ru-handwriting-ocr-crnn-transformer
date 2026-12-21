from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional, Union, Callable
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from tqdm import tqdm
from postproc_and_analysis.augmentations.augmentations import TrainAugmentation

PostTransform = Callable[[Image.Image], torch.Tensor]


class CyrillicHandwritingDataset(Dataset):
    def __init__(
        self,
        images_dir: Path,
        labels: pd.DataFrame,
        image_mode: str = "L",
        train_aug: Optional[TrainAugmentation] = None,
        post_transform: Optional[Union[transforms.Compose, transforms.ToTensor, PostTransform]] = None,
        image_size: tuple[int, int] = (256, 64),
        cache_in_ram: bool = True,
    ) -> None:
        self.images_dir = Path(images_dir)
        df = labels.copy()

        if list(df.columns) != ["filename", "text"]:
            raise ValueError(f"DataFrame должен иметь колонки ['filename', 'text'], получено: {list(df.columns)}")

        self.samples = list(zip(df["filename"], df["text"]))
        self.image_mode = image_mode
        self.train_aug = train_aug
        self.post_transform = post_transform
        self.image_size = image_size
        self.cache = self._preload_cache() if cache_in_ram else None

    def _load_one(self, idx: int) -> np.ndarray:
        filename, _ = self.samples[idx]
        with Image.open(self.images_dir / filename) as img:
            resized = img.convert(self.image_mode).resize(self.image_size, Image.Resampling.BICUBIC)
        arr = np.array(resized, dtype=np.uint8)
        if arr.ndim == 2:
            arr = arr[None, :, :]  # [1, H, W] 
        else:
            arr = np.transpose(arr, (2, 0, 1))  # [3, H, W] 
        return arr

    def _preload_cache(self, num_workers: int = 32) -> torch.Tensor:
        channels = 1 if self.image_mode == "L" else 3
        w, h = self.image_size
        cache_tensor = torch.empty((len(self.samples), channels, h, w), dtype=torch.uint8)

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for idx, arr in enumerate(tqdm(
                pool.map(self._load_one, range(len(self.samples))),
                total=len(self.samples),
                desc=f"Caching {self.images_dir.name} to RAM",
                ncols=120,
                mininterval=1.0,
            )):
                cache_tensor[idx] = torch.from_numpy(arr)

        return cache_tensor

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        _, text = self.samples[idx]

        if self.cache is not None and self.train_aug is None and self.post_transform is None:
            return self.cache[idx], text, idx

        if self.cache is not None:
            arr = self.cache[idx].numpy()
            pil_in = arr[0] if self.image_mode == "L" else np.transpose(arr, (1, 2, 0))
            image = Image.fromarray(pil_in, mode=self.image_mode)
        else:
            arr = self._load_one(idx)
            pil_in = arr[0] if self.image_mode == "L" else np.transpose(arr, (1, 2, 0))
            image = Image.fromarray(pil_in, mode=self.image_mode)

        if self.train_aug is not None:
            image = self.train_aug(image)

        if self.post_transform is not None:
            image = self.post_transform(image)

        return image, text, idx
