import random
from torch.utils.data import Sampler


class BucketBatchSampler(Sampler):
    def __init__(self, widths, batch_size, drop_last=True, pool_factor=20):
        self.widths = widths
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.pool_size = batch_size * pool_factor

    def __iter__(self):
        indices = list(range(len(self.widths)))
        random.shuffle(indices)

        batches = []
        for i in range(0, len(indices), self.pool_size):
            pool = indices[i : i + self.pool_size]
            pool.sort(key=lambda idx: self.widths[idx])
            for j in range(0, len(pool), self.batch_size):
                batch = pool[j : j + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    batches.append(batch)

        random.shuffle(batches)
        for batch in batches:
            yield batch

    def __len__(self):
        if self.drop_last:
            return len(self.widths) // self.batch_size
        return (len(self.widths) + self.batch_size - 1) // self.batch_size
