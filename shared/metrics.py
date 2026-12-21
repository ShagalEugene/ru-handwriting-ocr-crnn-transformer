from dataclasses import dataclass
from typing import Iterable, Sequence
import jiwer


@dataclass
class TextMetrics:
    cer: float
    wer: float
    n_samples: int

    def __repr__(self) -> str:
        return f"TextMetrics(CER={self.cer:.4f}, WER={self.wer:.4f}, n={self.n_samples})"


class MetricsCalculator:
    _CER_TRANSFORM = jiwer.Compose([
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfChars(),
    ])
    _WER_TRANSFORM = jiwer.Compose([
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ])

    def compute(
        self,
        references: Sequence[str],
        predictions: Sequence[str],
    ) -> TextMetrics:
        if len(references) != len(predictions):
            raise ValueError("references и predictions должны быть одной длины")
        if not references:
            return TextMetrics(cer=0.0, wer=0.0, n_samples=0)

        cer = jiwer.cer(
            list(references),
            list(predictions),
            reference_transform=self._CER_TRANSFORM,
            hypothesis_transform=self._CER_TRANSFORM,
        )
        wer = jiwer.wer(
            list(references),
            list(predictions),
            reference_transform=self._WER_TRANSFORM,
            hypothesis_transform=self._WER_TRANSFORM,
        )
        return TextMetrics(cer=cer, wer=wer, n_samples=len(references))

    def compute_batch(self, batches: Iterable[tuple[Sequence[str], Sequence[str]]]) -> TextMetrics:
        all_refs: list[str] = []
        all_preds: list[str] = []
        for refs, preds in batches:
            all_refs.extend(refs)
            all_preds.extend(preds)
        return self.compute(all_refs, all_preds)
