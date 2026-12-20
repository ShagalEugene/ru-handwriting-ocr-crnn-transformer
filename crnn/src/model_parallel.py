import torch
import torch.nn as nn

class ModelParallel(nn.Module):
    def __init__(self, model, loss_fn, coder, device):
        super().__init__()
        self.model = model
        self.loss_fn = loss_fn
        self.coder = coder
        self.device = device

    def forward(self, input_, texts):
        targets_2d, lengths = self.coder.encode(texts)
        
        logits = self.model(input_)
        T, B, C = logits.shape
        
        pred_sizes = torch.full((B,), T, dtype=torch.long, device=self.device)
        
        targets_flat = torch.cat([
            targets_2d[i, :lengths[i]] for i in range(B)
        ]).to(self.device)
        
        lengths = lengths.to(self.device)
        
        loss = self.loss_fn(logits, targets_flat, pred_sizes, lengths)
        
        return loss, logits, pred_sizes, lengths