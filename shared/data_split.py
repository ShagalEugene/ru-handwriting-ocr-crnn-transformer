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

DATASET_ROOT = Path("shared/dataset")


def _resize_to_height(img: Image.Image, image_height: int) -> Image.Image:
    w = max(1, int(img.width * image_height / img.height))
    return img.resize((w, image_height), Image.Resampling.BICUBIC)


def build_datasets(
    dataset_root: Path = DATASET_ROOT,
    train_augmentation: Optional[TrainAugmentation] = None,
    image_mode: str = "L",
    val_size: float = 0.2,
    image_height: int = 64,
) -> Tuple[CyrillicHandwritingDataset, CyrillicHandwritingDataset, CyrillicHandwritingDataset]:
    download_dataset(dataset_root=DATASET_ROOT)
    dataset_root = Path(dataset_root)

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
        transforms.Lambda(partial(_resize_to_height, image_height=image_height)),
        transforms.ToTensor(),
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
