from pathlib import Path
from typing import Tuple
import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision import transforms
from postproc_and_analysis.augmentations.augmentations import TrainAugmentation
from shared.dataset import CyrillicHandwritingDataset
from typing import Optional
from PIL import Image
from functools import partial
from shared.data_load import download_dataset


def _resize_to_height(img: Image.Image, image_height: int) -> Image.Image:
    w = max(1, int(img.width * image_height / img.height))
    return img.resize((w, image_height), Image.Resampling.BICUBIC)


def build_datasets(
    train_augmentation: Optional[TrainAugmentation] = None,
    image_mode: str = "L",
    val_size: float = 0.2,
    image_height: int = 64,
    image_width: int = 256,
) -> Tuple[CyrillicHandwritingDataset, CyrillicHandwritingDataset, CyrillicHandwritingDataset]:
    dataset_root = dataset_root = download_dataset()

    train_full_df = pd.read_csv(
        dataset_root / "train.tsv",
        sep="\t",
        header=None,
        names=["filename", "text"],
        keep_default_na=False,
    )
    test_df = pd.read_csv(
        dataset_root / "test.tsv",
        sep="\t",
        header=None,
        names=["filename", "text"],
        keep_default_na=False,
    )

    train_df, val_df = train_test_split(
        train_full_df,
        test_size=val_size,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    post_transform = transforms.Compose([
        transforms.Resize((image_height, image_width), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,)),
    ])

    train_ds = CyrillicHandwritingDataset(
        images_dir=dataset_root / "train",
        labels=train_df,
        image_mode=image_mode,
        train_aug=train_augmentation,
        post_transform=post_transform,
    )
    val_ds = CyrillicHandwritingDataset(
        images_dir=dataset_root / "train",
        labels=val_df,
        image_mode=image_mode,
        train_aug=None,
        post_transform=post_transform,
    )
    test_ds = CyrillicHandwritingDataset(
        images_dir=dataset_root / "test",
        labels=test_df,
        image_mode=image_mode,
        train_aug=None,
        post_transform=post_transform,
    )

    return train_ds, val_ds, test_ds
