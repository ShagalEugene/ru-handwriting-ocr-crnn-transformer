"""Train-time geometric augmentations for cropped handwriting lines."""

import math
import random
from dataclasses import dataclass

from PIL import Image


@dataclass(frozen=True)
class AugmentationConfig:
    enabled: bool = True
    slant_probability: float = 0.35
    max_slant_degrees: float = 8.0
    elastic_probability: float = 0.35
    elastic_strength: float = 0.03

    def __post_init__(self) -> None:
        limits = {
            "slant_probability": 1,
            "max_slant_degrees": 30,
            "elastic_probability": 1,
            "elastic_strength": 0.1,
        }
        for name, upper in limits.items():
            if not 0 <= getattr(self, name) <= upper:
                raise ValueError(f"{name} must be between 0 and {upper}")


def build_train_augmentation(config: AugmentationConfig) -> "TrainAugmentation":
    """Build a picklable PIL-to-PIL transform for a training dataset."""
    return TrainAugmentation(config)


@dataclass(frozen=True)
class TrainAugmentation:
    config: AugmentationConfig

    def __call__(self, image: Image.Image) -> Image.Image:
        """Transform a grayscale (L) or RGB line image, preserving mode and size."""
        if not self.config.enabled:
            return image
        if image.mode not in ("L", "RGB"):
            raise ValueError("Training augmentation expects a PIL image in L or RGB mode")
        if min(image.size) < 2:
            return image

        if self.config.max_slant_degrees and random.random() < self.config.slant_probability:
            angle = random.uniform(-self.config.max_slant_degrees, self.config.max_slant_degrees)
            image = _slant(image, angle)
        if self.config.elastic_strength and random.random() < self.config.elastic_probability:
            image = _elastic(image, self.config.elastic_strength)
        return image


def _slant(image: Image.Image, angle: float) -> Image.Image:
    width, height = image.size
    shear = math.tan(math.radians(angle))
    margin = abs(shear) * height / 2
    # Fit the entire sheared rectangle inside the original width. Pillow maps
    # output coordinates back to the source, so the scale expands the x range.
    scale = (width + 2 * margin) / width
    fill = 255 if image.mode == "L" else (255, 255, 255)
    return image.transform(
        image.size,
        Image.Transform.AFFINE,
        (scale, -shear, shear * height / 2 - margin, 0, 1, 0),
        resample=Image.Resampling.BICUBIC,
        fillcolor=fill,
    )


def _elastic(image: Image.Image, strength: float) -> Image.Image:
    width, height = image.size
    amplitude = strength * min(width, height)
    phase_x = random.uniform(0, math.tau)
    phase_y = random.uniform(0, math.tau)

    def source_point(x: int, y: int) -> tuple[float, float]:
        # Taper x and y displacements to zero at their respective boundaries.
        dx = amplitude * math.sin(math.pi * x / width) * math.cos(math.tau * y / height + phase_x)
        dy = amplitude * math.sin(math.pi * y / height) * math.cos(math.pi * x / height + phase_y)
        return x + dx, y + dy

    step = max(1, height // 4)
    x_edges = [*range(0, width, step), width]
    y_edges = [*range(0, height, step), height]
    mesh = []
    for top, bottom in zip(y_edges, y_edges[1:]):
        for left, right in zip(x_edges, x_edges[1:]):
            quad = (
                *source_point(left, top),
                *source_point(left, bottom),
                *source_point(right, bottom),
                *source_point(right, top),
            )
            mesh.append(((left, top, right, bottom), quad))

    return image.transform(image.size, Image.Transform.MESH, mesh, resample=Image.Resampling.BICUBIC)
