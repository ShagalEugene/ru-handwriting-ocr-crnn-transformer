from pathlib import Path
from typing import Tuple, Optional

import pandas as pd
from torchvision import transforms

from postproc_and_analysis.augmentations.augmentations import TrainAugmentation
from shared.dataset import CyrillicHandwritingDataset
from shared.data_load import download_dataset


def build_datasets(
    train_augmentation: Optional[TrainAugmentation] = None,
    image_mode: str = "L",
    val_size: float = 0.2,
    image_height: int = 64,
    image_width: int = 256,
    include_test: bool = True,
) -> Tuple[
    CyrillicHandwritingDataset,
    CyrillicHandwritingDataset,
    Optional[CyrillicHandwritingDataset],
]:
    dataset_root = download_dataset()

    train_full_df = pd.read_csv(
        dataset_root / "train.tsv",
        sep="\t",
        header=None,
        names=["filename", "text"],
        keep_default_na=False,
    )

    if include_test:
        test_df = pd.read_csv(
            dataset_root / "test.tsv",
            sep="\t",
            header=None,
            names=["filename", "text"],
            keep_default_na=False,
        )
    else:
        test_df = None

    val_df = train_full_df.sample(frac=val_size)
    train_df = train_full_df.drop(val_df.index).reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)

    post_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,)),
    ]) if train_augmentation is not None else None

    target_size = (image_width, image_height)

    train_ds = CyrillicHandwritingDataset(
        images_dir=dataset_root / "train",
        labels=train_df,
        image_mode=image_mode,
        train_aug=train_augmentation,
        post_transform=post_transform,
        image_size=target_size,
    )

    val_ds = CyrillicHandwritingDataset(
        images_dir=dataset_root / "train",
        labels=val_df,
        image_mode=image_mode,
        train_aug=None,
        post_transform=None,
        image_size=target_size,
    )

    test_ds: Optional[CyrillicHandwritingDataset] = None

    if include_test and test_df is not None:
        test_ds = CyrillicHandwritingDataset(
            images_dir=dataset_root / "test",
            labels=test_df,
            image_mode=image_mode,
            train_aug=None,
            post_transform=None,
            image_size=target_size,
        )

    return train_ds, val_ds, test_ds