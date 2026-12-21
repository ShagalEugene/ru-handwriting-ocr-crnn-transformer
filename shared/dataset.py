from pathlib import Path
from typing import Optional, Union, Callable
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from postproc_and_analysis.augmentations.augmentations import TrainAugmentation
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor


PostTransform = Callable[[Image.Image], torch.Tensor]


class CyrillicHandwritingDataset(Dataset):
    def __init__(
        self,
        images_dir: Path,
        labels: pd.DataFrame,
        image_mode: str = "L",
        train_aug: Optional[TrainAugmentation] = None,
        post_transform: Optional[Union[transforms.Compose, transforms.ToTensor, PostTransform]] = None,
    ) -> None:
        self.images_dir = Path(images_dir)

        df = labels.copy()

        if list(df.columns) != ["filename", "text"]:
            raise ValueError(f"DataFrame должен иметь колонки ['filename', 'text'], получено: {list(df.columns)}")

        self.samples = list(zip(df["filename"], df["text"]))
        self.image_mode = image_mode
        self.train_aug = train_aug
        self.post_transform = post_transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        filename, text = self.samples[idx]
        image_path = self.images_dir / filename

        with Image.open(image_path) as img:
            image = img.convert(self.image_mode)

        if self.train_aug is not None:
            image = self.train_aug(image)

        if self.post_transform is not None:
            image = self.post_transform(image)

        return image, text, idx