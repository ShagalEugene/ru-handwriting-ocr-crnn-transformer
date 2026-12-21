import torch
import math


def collate_fn(batch, pad_multiple=64):
    images, texts, indices = zip(*batch)
    raw_max_w = max(img.size(-1) for img in images)
    max_w = math.ceil(raw_max_w / pad_multiple) * pad_multiple
    max_h = max(img.size(-2) for img in images)

    C = images[0].size(0)
    padded = torch.zeros(len(images), C, max_h, max_w)
    for i, img in enumerate(images):
        padded[i, :, : img.size(-2), : img.size(-1)] = img

    return {"img": padded, "label": list(texts), "sample_id": list(indices)}