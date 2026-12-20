import time
import torch
from tqdm import tqdm
from torch.nn.utils import clip_grad_norm_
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
from torch.nn import DataParallel


def get_state_dict(model):
    if isinstance(model, DataParallel):
        return model.module.state_dict()
    return model.state_dict()


def fit(model, optimizer, loss_fn, loader, val_loader=None, coder=None, patience=5):
    report = []
    if coder is None:
        coder = LabelCoder(config.ALPHABET)
    
    best_cer = float("inf")
    epochs_no_improve = 0
    
    for epoch in range(config.EPOCHS):
        zero_out_losses = 0
        model.train()

        pbar_batches = tqdm(loader, desc=f"Epoch {epoch+1}/{config.EPOCHS}", leave=True, ncols=120)
        
        epoch_losses, epoch_cers, epoch_wers = [], [], []
        outputs = []
        
        for batch_nb, batch in enumerate(pbar_batches):
            optimizer.zero_grad()
            input_, texts = batch['img'], batch['label']

            targets_2d, lengths = coder.encode(texts)
            
            logits = model(input_.to(config.DEVICE))
            T, B, C = logits.shape
            
            pred_sizes = torch.full((B,), T, dtype=torch.long, device=config.DEVICE)
            
            targets_flat = torch.cat([
                targets_2d[i, :lengths[i]] for i in range(B)
            ]).to(config.DEVICE)
            
            lengths = lengths.to(config.DEVICE)
            
            loss = loss_fn(logits, targets_flat, pred_sizes, lengths)
            
            if torch.isnan(loss) or torch.isinf(loss):
                zero_out_losses += 1
                continue
            
            logits_cpu = logits.detach().cpu()
            _, preds_idx = logits_cpu.max(2)
            preds_idx = preds_idx.transpose(1, 0).contiguous()
            
            sim_preds = coder.decode(preds_idx.view(-1), pred_sizes.cpu(), raw=False)
            batch_metrics = calc.compute(texts, sim_preds)

            loss.backward()
            clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
            optimizer.step()

            epoch_losses.append(loss.item())
            epoch_cers.append(batch_metrics.cer)
            epoch_wers.append(batch_metrics.wer)

            current_loss = sum(epoch_losses) / len(epoch_losses)
            current_cer = sum(epoch_cers) / len(epoch_cers)
            
            pbar_batches.set_postfix({
                "loss": f"{current_loss:.3f}",
                "cer": f"{current_cer:.3f}",
            })
            
            outputs.append({
                'loss': abs(loss.item()),
                'cer': batch_metrics.cer,
                'wer': batch_metrics.wer
            })

        if len(outputs) == 0:
            pbar_batches.close()
            return None

        mean_loss = sum(o['loss'] for o in outputs) / len(outputs)
        char_error = sum(o['cer'] for o in outputs) / len(outputs)
        word_error = sum(o['wer'] for o in outputs) / len(outputs)
        
        report.append({'mean_loss': mean_loss, 'mean_cer': char_error, 'mean_wer': word_error})

        val_cer_str = "N/A"
        current_val_cer = float('inf')
        
        if val_loader is not None:
            val_metrics = evaluate(model, val_loader, coder, "val")
            current_val_cer = val_metrics.cer
            val_cer_str = f"{current_val_cer:.3f}"
            
            if current_val_cer < best_cer:
                best_cer = current_val_cer
                epochs_no_improve = 0
                torch.save(get_state_dict(model), config.BEST_CHECKPOINT)
                print(f"\nНовый лучший CER: {best_cer:.4f}. Модель сохранена")
            else:
                epochs_no_improve += 1
                print(f"\nНет улучшений. Терпение: {epochs_no_improve}/{patience}")
                
                if epochs_no_improve >= patience:
                    print(f"\nРанняя остановка на эпохе {epoch+1}. Лучший CER {best_cer:.4f}")
                    pbar_batches.set_postfix({
                        "loss": f"{mean_loss:.3f}",
                        "cer": f"{char_error:.3f}",
                        "val_cer": val_cer_str,
                    })
                    pbar_batches.refresh()
                    pbar_batches.close()
                    return report

        if epoch % config.CHECKPOINT_EVERY == 0:
            torch.save(get_state_dict(model), config.CHECKPOINT_DIR / f"checkpoint_epoch_{epoch}.pt")

        pbar_batches.set_postfix({
            "loss": f"{mean_loss:.3f}",
            "cer": f"{char_error:.3f}",
            "val_cer": val_cer_str
        })
        pbar_batches.refresh()
        pbar_batches.close()

    return report


def main():
    set_seed(config.SEED)
    config.CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    coder = LabelCoder(config.ALPHABET)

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
    )
    train_loader = DataLoader(
        train_ds, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True,
        collate_fn=collate_fn, 
        num_workers=config.NUM_WORKERS
    )
    val_loader = DataLoader(
        val_ds, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False,
        collate_fn=collate_fn, 
        num_workers=config.NUM_WORKERS
    )

    model = BaseCRNN(nHidden=config.N_HIDDEN, num_classes=config.NUM_CLASSES).to(config.DEVICE)

    if torch.cuda.device_count() > 1:
        print(f"Используем {torch.cuda.device_count()} GPU")
        model = DataParallel(model)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
    loss_fn = CTCLoss(dim=2, blank=config.BLANK_ID)

    fit(model, optimizer, loss_fn, train_loader, val_loader=val_loader, coder=coder, patience=config.PATIENCE)


if __name__ == "__main__":
    main()