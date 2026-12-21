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
        self.cache = None

        if cache_in_ram:
            self.cache = self._preload_cache()

    def _load_one(self, idx: int) -> np.ndarray:
        filename, _ = self.samples[idx]
        with Image.open(self.images_dir / filename) as img:
            resized = img.convert(self.image_mode).resize(self.image_size, Image.Resampling.BICUBIC)
        return np.array(resized, dtype=np.uint8)

    def _preload_cache(self, num_workers: int = 32) -> list[np.ndarray]:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            return list(tqdm(
                pool.map(self._load_one, range(len(self.samples))),
                total=len(self.samples),
                desc=f"Caching {self.images_dir.name} to RAM",
                ncols=120,
                mininterval=1.0,
            ))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        _, text = self.samples[idx]

        if self.cache is not None:
            image = Image.fromarray(self.cache[idx], mode=self.image_mode)
        else:
            image = Image.fromarray(self._load_one(idx), mode=self.image_mode)

        if self.train_aug is not None:
            image = self.train_aug(image)

        if self.post_transform is not None:
            image = self.post_transform(image)

        return image, text, idx
