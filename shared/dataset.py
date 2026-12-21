from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
import numpy as np
from PIL import Image
from torch.utils.data import Dataset


class CyrillicHandwritingDataset(Dataset):
    def __init__(self, images_dir, labels, image_mode="L", train_aug=None, post_transform=None, cache_in_ram=True):
        self.images_dir = Path(images_dir)
        df = labels.copy()
        if list(df.columns) != ["filename", "text"]:
            raise ValueError(f"DataFrame должен иметь колонки ['filename', 'text'], получено: {list(df.columns)}")

        self.samples = list(zip(df["filename"], df["text"]))
        self.image_mode = image_mode
        self.train_aug = train_aug
        self.post_transform = post_transform
        self.cache = {} if cache_in_ram else None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        filename, text = self.samples[idx]

        if self.cache is not None and idx in self.cache:
            image = Image.fromarray(self.cache[idx], mode=self.image_mode)
        else:
            with Image.open(self.images_dir / filename) as img:
                image = img.convert(self.image_mode).resize((256, 64), Image.Resampling.BICUBIC)
            if self.cache is not None:
                self.cache[idx] = np.array(image, dtype=np.uint8)

        if self.train_aug is not None:
            image = self.train_aug(image)

        if self.post_transform is not None:
            image = self.post_transform(image)

        return image, text, idx
