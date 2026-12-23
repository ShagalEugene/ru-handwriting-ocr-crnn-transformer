import json
import time
import torch
from tqdm import tqdm
from torch.nn import DataParallel
from torch.nn.utils import clip_grad_norm_
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from postproc_and_analysis.augmentations.augmentations import AugmentationConfig, build_train_augmentation
from shared.data_split import build_datasets
from shared.seed import set_seed

from crnn.src.coder import LabelCoder
from crnn.src.data import collate_fn
from crnn.src.loss import CTCLoss
from crnn.src.model import BaseCRNN
from crnn.src.eval import evaluate, calc
from crnn.src import config


def get_state_dict(model):
    if isinstance(model, DataParallel):
        return model.module.state_dict()
    return model.state_dict()


def save_metrics(history, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)


def fit(model, optimizer, scheduler, loader, coder, loss_fn, val_loader=None, patience=5, metric_every=50):
    history = []
    best_cer = float("inf")
    epochs_no_improve = 0
    use_amp = config.DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    config.BEST_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    metrics_path = config.CHECKPOINT_DIR / "metrics_history.json"

    for epoch in range(config.EPOCHS):
        zero_out_losses = 0
        model.train()

        pbar_batches = tqdm(loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}", leave=True, ncols=120)
        losses = []
        cers = []
        last_cer_str = "N/A"

        for batch_nb, batch in enumerate(pbar_batches):
            optimizer.zero_grad(set_to_none=True)
            input_ = batch["img"].to(config.DEVICE, non_blocking=True)
            if input_.dtype == torch.uint8:
                input_ = input_.float().div_(127.5).sub_(1.0)
            texts = batch["label"]

            with torch.amp.autocast("cuda", enabled=use_amp):
                logits_btc = model(input_)

            B, T, C = logits_btc.shape
            logits_tbc = logits_btc.float().permute(1, 0, 2).contiguous()

            targets_2d, lengths = coder.encode(texts)
            pred_sizes = torch.full((B,), T, dtype=torch.long, device=config.DEVICE)
            targets_flat = torch.cat([targets_2d[i, :lengths[i]] for i in range(B)]).to(config.DEVICE, non_blocking=True)
            lengths = lengths.to(config.DEVICE, non_blocking=True)

            loss = loss_fn(logits_tbc, targets_flat, pred_sizes, lengths)

            if torch.isnan(loss) or torch.isinf(loss):
                zero_out_losses += 1
                scaler.update()
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()

            current_loss = loss.item()
            losses.append(abs(current_loss))

            if batch_nb % metric_every == 0:
                _, preds_idx = logits_btc.detach().max(2)
                preds_idx = preds_idx.cpu().contiguous()
                sim_preds = coder.decode(preds_idx.view(-1), pred_sizes.cpu(), raw=False)
                batch_cer = calc.compute(texts, sim_preds).cer
                cers.append(batch_cer)
                last_cer_str = f"{batch_cer:.3f}"

            current_lr = optimizer.param_groups[0]["lr"]
            pbar_batches.set_postfix({
                "loss": f"{current_loss:.3f}",
                "cer": last_cer_str,
                "lr": f"{current_lr:.2e}",
            })

        if len(losses) == 0:
            pbar_batches.close()
            return history

        current_lr = optimizer.param_groups[0]["lr"]
        mean_loss = sum(losses) / len(losses)
        train_cer = sum(cers) / len(cers) if cers else None

        pbar_batches.set_postfix({
            "loss": f"{mean_loss:.3f}",
            "cer": f"{train_cer:.3f}" if train_cer is not None else "N/A",
            "lr": f"{current_lr:.2e}",
        })
        pbar_batches.refresh()
        pbar_batches.close()

        epoch_record = {
            "epoch": epoch + 1,
            "train_loss": round(mean_loss, 6),
            "train_cer": round(train_cer, 6) if train_cer is not None else None,
            "val_cer": None,
            "val_wer": None,
            "lr": current_lr,
            "skipped_batches": zero_out_losses,
        }

        stop_training = False

        if val_loader is not None:
            pbar_val = tqdm(val_loader, desc="Validation", leave=False, ncols=120)
            eval_model = model.module if isinstance(model, DataParallel) else model
            val_metrics = evaluate(eval_model, pbar_val, coder, "val")
            pbar_val.close()

            current_val_cer = float(val_metrics.cer)
            epoch_record["val_cer"] = round(current_val_cer, 6)
            if hasattr(val_metrics, "wer"):
                epoch_record["val_wer"] = round(float(val_metrics.wer), 6)

            print(f"Epoch {epoch+1}/{config.EPOCHS} — train_cer: {train_cer:.4f} | val_cer: {current_val_cer:.4f}")

            if scheduler is not None:
                scheduler.step(current_val_cer)

            if current_val_cer < best_cer:
                best_cer = current_val_cer
                epochs_no_improve = 0
                torch.save(get_state_dict(model), config.BEST_CHECKPOINT)
                print(f"Новый лучший CER: {best_cer:.4f}. Модель сохранена в {config.BEST_CHECKPOINT}")
            else:
                epochs_no_improve += 1
                print(f"Нет улучшений. Терпим: {epochs_no_improve}/{patience}")

                if epochs_no_improve >= patience:
                    print(f"Ранняя остановка на эпохе {epoch+1}. Лучший CER {best_cer:.4f}")
                    stop_training = True

        history.append(epoch_record)
        save_metrics(history, metrics_path)

        if (epoch + 1) % config.CHECKPOINT_EVERY == 0:
            ckpt_path = config.CHECKPOINT_DIR / f"checkpoint_epoch_{epoch+1}.pt"
            torch.save(get_state_dict(model), ckpt_path)

        if stop_training:
            return history

    return history


def main():
    torch.backends.cudnn.benchmark = True
    set_seed(config.SEED)
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    coder = LabelCoder(config.ALPHABET, blank_id=config.BLANK_ID)

    train_aug = build_train_augmentation(AugmentationConfig(
        enabled=config.AUGMENTATION_ENABLED,
        slant_probability=config.SLANT_PROBABILITY,
        max_slant_degrees=config.MAX_SLANT_DEGREES,
        elastic_probability=config.ELASTIC_PROBABILITY,
        elastic_strength=config.ELASTIC_STRENGTH,
    )) if config.AUGMENTATION_ENABLED else None

    train_ds, val_ds, _ = build_datasets(
        train_augmentation=train_aug,
        image_mode=config.IMAGE_MODE,
        val_size=config.VAL_SIZE,
        image_height=config.IMAGE_HEIGHT,
        image_width=config.IMAGE_WIDTH,
        include_train=True,
        include_val=True,
        include_test=False,
        cache_in_mem=True,
    )

    use_workers = config.NUM_WORKERS > 0
    train_loader = DataLoader(
        train_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=use_workers,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=True,
        persistent_workers=use_workers,
    )

    model = BaseCRNN(nHidden=config.N_HIDDEN, num_classes=config.NUM_CLASSES).to(config.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3,
        min_lr=config.MIN_LEARNING_RATE,
    )
    loss_fn = CTCLoss(dim=2, blank=config.BLANK_ID)

    fit(
        model,
        optimizer,
        scheduler,
        train_loader,
        coder,
        loss_fn,
        val_loader=val_loader,
        patience=config.PATIENCE,
        metric_every=config.METRIC_EVERY,
    )


if __name__ == "__main__":
    main()
