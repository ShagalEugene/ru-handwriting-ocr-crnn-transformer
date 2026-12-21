import torch


def collate_fn(batch):
    images, texts, indices = zip(*batch)
    return {
        "img": torch.stack(images, dim=0),
        "label": list(texts),
        "sample_id": list(indices),
    }