"""Compare performance inside and outside the range used for training augmentation."""

from transforms import TransformSpec


ROTATION_ANGLES = {
    "inside": (-15, -10, 10, 15),
    "outside": (-45, -30, 30, 45),
}

SCALE_FACTORS = {
    "inside": (0.90, 1.10),
    "outside": (0.80, 1.20),
}


def views() -> dict[str, list[tuple[str, TransformSpec]]]:
    """Pair each augmented model with the baseline at the selected settings."""
    rotations = [
        ("rotation", TransformSpec(angle_deg=angle))
        for angles in ROTATION_ANGLES.values()
        for angle in angles
    ]
    scales = [
        ("scale", TransformSpec(scale=factor))
        for factors in SCALE_FACTORS.values()
        for factor in factors
    ]

    return {
        "baseline": rotations + scales,
        "rot_aug": rotations,
        "scale_aug": scales,
    }
