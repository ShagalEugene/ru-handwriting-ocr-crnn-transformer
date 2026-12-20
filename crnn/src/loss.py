import math
import torch
from tqdm import tqdm

class CTCLoss(torch.nn.Module):
    def __init__(self, dim=2, blank=0):
        super().__init__()
        self.dim = dim
        self.ctc_loss = torch.nn.CTCLoss(blank=blank, reduction="mean", zero_infinity=True)

    def forward(self, logits, labels, prediction_sizes, target_sizes):
        log_probs = torch.log_softmax(logits, dim=self.dim)
        loss = self.ctc_loss(log_probs, labels, prediction_sizes, target_sizes)
        loss = self.sanitize(loss)
        return self.debug(loss, logits, labels, prediction_sizes, target_sizes)

    def sanitize(self, loss):
        if abs(loss.item()) > 99999:
            return torch.zeros_like(loss, requires_grad=True)
        if math.isnan(loss.item()):
            return torch.zeros_like(loss, requires_grad=True)
        return loss

    def debug(self, loss, logits, labels, prediction_sizes, target_sizes):
        if math.isnan(loss.item()):
            print("Loss:", loss)
            print("logits:", logits)
            print("labels:", labels)
            print("prediction_sizes:", prediction_sizes)
            print("target_sizes:", target_sizes)
            raise Exception("NaN loss obtained.")
        return loss