from pathlib import Path
from typing import Optional, Union, Callable
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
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
        self.cache = {} if cache_in_ram else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        filename, text = self.samples[idx]

        if self.cache is not None and idx in self.cache:
            image = Image.fromarray(self.cache[idx], mode=self.image_mode)
        else:
            with Image.open(self.images_dir / filename) as img:
                image = img.convert(self.image_mode).resize(self.image_size, Image.Resampling.BICUBIC)
            if self.cache is not None:
                self.cache[idx] = np.array(image, dtype=np.uint8)

        if self.train_aug is not None:
            image = self.train_aug(image)

        if self.post_transform is not None:
            image = self.post_transform(image)

        return image, text, idx
