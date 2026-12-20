import csv
import json
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, Optional, Sequence
import torch

PREDICTIONS_ROOT = Path("predictions")


@dataclass
class RunMetadata:
    run_id: str
    model_type: Literal["crnn", "transformer"]
    augmentation_enabled: bool
    alphabet: list[str]                         # только для CRNN
    blank_id: Optional[int] = None              # только для CRNN
    vocab_size: Optional[int] = None            # для CRNN - длина алфавита, 
                                                # для TrOCR - размер словаря токенизатора
    tokenizer_name: Optional[str] = None        # только для TrOCR
    extra: dict[str, Any] = field(default_factory=dict)


class Logger:
    def __init__(
        self,
        run_id: Optional[str] = None,
        metadata: Optional[RunMetadata] = None,
        root: Path = PREDICTIONS_ROOT,
    ) -> None:
        self.run_id = run_id or self._generate_run_id()
        self.root = Path(root)
        self.run_dir = self.root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.metadata = metadata
        if metadata is not None:
            metadata.run_id = self.run_id
            self._write_metadata()

        self._csv_handles: dict[str, Any] = {}
        self._csv_writers: dict[str, csv.DictWriter] = {}
        self._csv_fields = ["sample_id", "split", "reference", "prediction", "cer"]

    def log(
        self,
        sample_ids: Sequence[int | str],
        split: Literal["train", "val", "test"],
        references: Sequence[str],
        predictions: Sequence[str],
    ) -> None:
        """Запись в {split}_predictions.csv."""
        if not (len(sample_ids) == len(references) == len(predictions)):
            raise ValueError("Длины sample_ids/references/predictions должны совпадать")

        writer, handle = self._get_csv_writer(split)
        for sid, ref, pred in zip(sample_ids, references, predictions):
            writer.writerow({
                "sample_id": sid,
                "split": split,
                "reference": ref,
                "prediction": pred,
            })
        handle.flush()

    def save_logits(
        self,
        split: Literal["val", "test"],
        logits: torch.Tensor,
        lengths: torch.Tensor,
    ) -> Path:
        if logits.dim() != 3:
            raise ValueError(f"Ожидается (B, T, C), получено {tuple(logits.shape)}")
        path = self.run_dir / f"{split}_logits.pt"
        torch.save({"logits": logits.detach().cpu(), "lengths": lengths.detach().cpu()}, path)
        return path

    def save_metadata(self, metadata: RunMetadata) -> Path:
        self.metadata = metadata
        metadata.run_id = self.run_id
        return self._write_metadata()


    def _get_csv_writer(self, split: str) -> tuple[csv.DictWriter, Any]:
        if split not in self._csv_writers:
            path = self.run_dir / f"{split}_predictions.csv"
            exists = path.exists() and path.stat().st_size > 0
            handle = path.open("a", newline="", encoding="utf-8")
            writer = csv.DictWriter(handle, fieldnames=self._csv_fields)
            if not exists:
                writer.writeheader()
            self._csv_handles[split] = handle
            self._csv_writers[split] = writer
        return self._csv_writers[split], self._csv_handles[split]

    def _write_metadata(self) -> Path:
        path = self.run_dir / "metadata.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump(asdict(self.metadata), f, ensure_ascii=False, indent=2)
        return path

    def close(self) -> None:
        for h in self._csv_handles.values():
            h.close()
        self._csv_handles.clear()
        self._csv_writers.clear()

    def __enter__(self) -> "Logger":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    @staticmethod
    def _generate_run_id() -> str:
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        return f"run_{stamp}_{uuid.uuid4().hex[:6]}"