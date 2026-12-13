"""Measure classification performance across a fixed set of rotation angles."""

from transforms import TransformSpec


def views() -> dict[str, list[tuple[str, TransformSpec]]]:
    """Evaluate both models at the same angles, using the clean view for zero."""
    rotations = [
        ("rotation", TransformSpec(angle_deg=angle))
        for angle in range(-45, 46, 5)
        if angle != 0
    ]
    return {"baseline": rotations, "rot_aug": rotations.copy()}
