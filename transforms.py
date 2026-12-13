"""Share spatial transforms between augmentation and evaluation."""

from dataclasses import dataclass
from math import isfinite, remainder

import torch
from torch import Tensor
from torchvision.transforms import InterpolationMode
from torchvision.transforms.functional import affine


_INTERPOLATION_MODES = {
    "nearest": InterpolationMode.NEAREST,
    "bilinear": InterpolationMode.BILINEAR,
}
SHIFT_AUGMENTATION_LIMITS = {"shift_aug": 2, "shift4_aug": 4}

@dataclass(frozen=True)
class TransformSpec:
    """Describe geometry on a fixed canvas"""

    dx: int = 0
    dy: int = 0
    angle_deg: float = 0.0
    scale: float = 1.0
    interpolation: str = "bilinear"

    def __post_init__(self) -> None:
        if not isfinite(self.angle_deg):
            raise ValueError("angle_deg must be finite.")
        if not isfinite(self.scale) or self.scale <= 0.0:
            raise ValueError("scale must be finite and greater than zero.")
        if self.interpolation not in _INTERPOLATION_MODES:
            raise ValueError("interpolation must be 'nearest' or 'bilinear'.")


def apply_transform(images: Tensor, spec: TransformSpec) -> Tensor:
    """Rotate and scale on a fixed canvas, then apply an integer shift."""
    angle_deg = remainder(spec.angle_deg, 360.0)
    if spec.scale != 1.0 or angle_deg % 90 != 0:
        images = affine(
            images,
            angle=-angle_deg,
            translate=[0, 0],
            scale=spec.scale,
            shear=[0.0, 0.0],
            interpolation=_INTERPOLATION_MODES[spec.interpolation],
            fill=None,  # The tensor affine uses zero padding by default.
        )
    elif angle_deg != 0:
        quarter_turns = int(angle_deg // 90)
        images = torch.rot90(images, k=quarter_turns, dims=(-2, -1))

    height, width = images.shape[-2:]
    dx, dy = spec.dx, spec.dy
    shifted = torch.zeros_like(images)

    overlap_width = width - abs(dx)
    overlap_height = height - abs(dy)
    if overlap_width <= 0 or overlap_height <= 0:
        return shifted

    source_x, source_y = max(0, -dx), max(0, -dy)
    target_x, target_y = max(0, dx), max(0, dy)

    source_rows = slice(source_y, source_y + overlap_height)
    source_columns = slice(source_x, source_x + overlap_width)
    target_rows = slice(target_y, target_y + overlap_height)
    target_columns = slice(target_x, target_x + overlap_width)

    shifted[..., target_rows, target_columns] = images[..., source_rows, source_columns]
    return shifted

def sample_augmentation(condition: str, generator: torch.Generator) -> TransformSpec:
    """Choose transform settings for one training image."""
    if condition == "baseline":
        return TransformSpec()

    if condition in SHIFT_AUGMENTATION_LIMITS:
        limit = SHIFT_AUGMENTATION_LIMITS[condition]
        dx, dy = torch.randint(-limit, limit + 1, (2,), generator=generator).tolist()
        return TransformSpec(dx=dx, dy=dy)

    if condition == "rot_aug":
        draw = torch.rand(1, generator=generator).item()
        angle_deg = -15.0 + 30.0 * draw
        return TransformSpec(angle_deg=angle_deg)

    if condition == "scale_aug":
        draw = torch.rand(1, generator=generator).item()
        scale = 0.90 + 0.20 * draw
        return TransformSpec(scale=scale)

    raise ValueError(f"Unknown augmentation condition: {condition!r}")
