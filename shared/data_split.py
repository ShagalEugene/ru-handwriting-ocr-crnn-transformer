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
    include_train: bool = True,
    include_val: bool = True,
    include_test: bool = False,
    cache_in_mem: bool = True,
    cache_train_in_mem: Optional[bool] = None,
    cache_val_in_mem: Optional[bool] = None,
    cache_test_in_mem: Optional[bool] = None,
) -> Tuple[
    Optional[CyrillicHandwritingDataset],
    Optional[CyrillicHandwritingDataset],
    Optional[CyrillicHandwritingDataset],
]:
    dataset_root = download_dataset()

    train_df: Optional[pd.DataFrame] = None
    val_df: Optional[pd.DataFrame] = None
    test_df: Optional[pd.DataFrame] = None

    if include_train or include_val:
        train_full_df = pd.read_csv(
            dataset_root / "train.tsv",
            sep="\t",
            header=None,
            names=["filename", "text"],
            keep_default_na=False,
        )

        if include_train and include_val:
            val_df = train_full_df.sample(frac=val_size)
            train_df = train_full_df.drop(val_df.index).reset_index(drop=True)
            val_df = val_df.reset_index(drop=True)

        elif include_train:
            train_df = train_full_df.reset_index(drop=True)

        else:
            val_df = train_full_df.sample(frac=val_size).reset_index(drop=True)

    if include_test:
        test_df = pd.read_csv(
            dataset_root / "test.tsv",
            sep="\t",
            header=None,
            names=["filename", "text"],
            keep_default_na=False,
        )

    post_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.5,), std=(0.5,)),
    ]) if include_train and train_augmentation is not None else None

    target_size = (image_width, image_height)

    train_cache = cache_in_mem if cache_train_in_mem is None else cache_train_in_mem
    val_cache = cache_in_mem if cache_val_in_mem is None else cache_val_in_mem
    test_cache = cache_in_mem if cache_test_in_mem is None else cache_test_in_mem

    train_ds: Optional[CyrillicHandwritingDataset] = None
    if include_train and train_df is not None:
        train_ds = CyrillicHandwritingDataset(
            images_dir=dataset_root / "train",
            labels=train_df,
            image_mode=image_mode,
            train_aug=train_augmentation,
            post_transform=post_transform,
            image_size=target_size,
            cache_in_ram=train_cache,
        )

    val_ds: Optional[CyrillicHandwritingDataset] = None
    if include_val and val_df is not None:
        val_ds = CyrillicHandwritingDataset(
            images_dir=dataset_root / "train",
            labels=val_df,
            image_mode=image_mode,
            train_aug=None,
            post_transform=None,
            image_size=target_size,
            cache_in_ram=val_cache,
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
            cache_in_ram=test_cache,
        )

    return train_ds, val_ds, test_ds