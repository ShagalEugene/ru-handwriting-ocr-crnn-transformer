import torch
from torch.utils.data import DataLoader

from shared.data_split import build_datasets
from shared.logger import Logger, RunMetadata
from shared.seed import set_seed

from crnn.src.coder import LabelCoder
from crnn.src.data import collate_fn
from crnn.src.model import BaseCRNN
from crnn.src.eval import evaluate
from crnn.src import config 


def main():
    set_seed(config.SEED)
    coder = LabelCoder(config.ALPHABET)

    if not config.BEST_CHECKPOINT.exists():
        raise FileNotFoundError(
            f"Не найден {config.BEST_CHECKPOINT}. Сначала запустите train.py."
        )

    _, val_ds, test_ds = build_datasets(
        dataset_root=config.DATASET_ROOT, 
        train_augmentation=None,
        image_mode=config.IMAGE_MODE, 
        val_size=config.VAL_SIZE,
        image_height=config.IMAGE_HEIGHT,
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False,
        collate_fn=collate_fn, 
        num_workers=config.NUM_WORKERS
    )
    test_loader = DataLoader(
        test_ds, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False,
        collate_fn=collate_fn, 
        num_workers=config.NUM_WORKERS
    )

    model = BaseCRNN(nHidden=config.N_HIDDEN, num_classes=config.NUM_CLASSES).to(config.DEVICE)
    model.load_state_dict(torch.load(config.BEST_CHECKPOINT, map_location=config.DEVICE))
    model.eval()

    logger = Logger(
        run_id=config.RUN_ID,
        root=config.PREDICTIONS_ROOT,
        metadata=RunMetadata(
            run_id="", model_type="crnn",
            augmentation_enabled=config.AUGMENTATION_ENABLED,
            alphabet=config.ALPHABET, blank_id=config.BLANK_ID, vocab_size=config.NUM_CLASSES,
            extra={"checkpoint": str(config.BEST_CHECKPOINT), "device": str(config.DEVICE)},
        ),
    )

    with logger:
        val_metrics = evaluate(model, val_loader, coder, "val", logger=logger, save_logits=True)
        test_metrics = evaluate(model, test_loader, coder, "test", logger=logger, save_logits=True)

    print("Val:", val_metrics)
    print("Test:", test_metrics)


if __name__ == "__main__":
    main()