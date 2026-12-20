import torch

class LabelCoder:
    def __init__(self, alphabet, blank_id=None):
        self.alphabet = alphabet
        self.blank_id = blank_id if blank_id is not None else len(alphabet) - 1
        self.char2idx = {c: i for i, c in enumerate(alphabet)}

    def encode(self, texts):
        lengths = torch.LongTensor([len(t) for t in texts])
        max_len = int(lengths.max().item())
        targets = torch.zeros(len(texts), max_len, dtype=torch.long)
        for i, t in enumerate(texts):
            for j, c in enumerate(t):
                targets[i, j] = self.char2idx[c]
        return targets, lengths

    def decode(self, preds_flat, pred_sizes, raw=False):
        B = len(pred_sizes)
        preds = preds_flat.view(B, -1)
        results = []
        for i in range(B):
            seq = preds[i, : int(pred_sizes[i])].tolist()
            if raw:
                text = "".join(self.alphabet[idx] for idx in seq)
            else:
                collapsed, prev = [], None
                for idx in seq:
                    if idx != self.blank_id and idx != prev:
                        collapsed.append(self.alphabet[idx])
                    prev = idx
                text = "".join(collapsed)
            results.append(text)
        return results