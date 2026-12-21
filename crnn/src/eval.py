import torch

from shared.metrics import MetricsCalculator
from crnn.src import config as C

calc = MetricsCalculator()


@torch.no_grad()
def evaluate(model, loader, coder, split, logger=None, save_logits=False):
    model.eval()
    refs, preds, ids = [], [], []
    logits_batches, length_batches = [], []

    for batch in loader:
        input_ = batch["img"].to(C.DEVICE, non_blocking=True)
        if input_.dtype == torch.uint8:
            input_ = input_.float().div_(127.5).sub_(1.0)

        logits = model(input_).contiguous().cpu()
        B, T, H = logits.size()
        pred_sizes = torch.LongTensor([T for _ in range(B)])
        _, pred_idx = logits.max(2)
        pred_flat = pred_idx.contiguous().view(-1)
        sim_preds = coder.decode(pred_flat, pred_sizes, raw=False)

        refs.extend(batch["label"])
        preds.extend(sim_preds)
        ids.extend(batch["sample_id"])
        if save_logits:
            logits_batches.append(logits.permute(1, 0, 2).contiguous())
            length_batches.append(pred_sizes)

    metrics = calc.compute(refs, preds)

    if logger is not None:
        logger.log_predictions(ids, split, refs, preds)
        if save_logits:
            max_T = max(l.size(0) for l in logits_batches)
            padded = []
            for l in logits_batches:
                if l.size(0) < max_T:
                    pad = torch.zeros(max_T - l.size(0), l.size(1), l.size(2))
                    l = torch.cat([l, pad], dim=0)
                padded.append(l)
            logger.save_logits(split, torch.cat(padded, dim=1), torch.cat(length_batches, dim=0))

    return metrics
