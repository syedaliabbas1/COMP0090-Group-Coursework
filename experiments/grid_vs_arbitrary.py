"""Compare grid-preserving rotations with arbitrary angles and interpolation choices."""

from transforms import TransformSpec


def views() -> dict[str, list[tuple[str, TransformSpec]]]:
    """Evaluate exact turns and matched interpolation choices on the baseline."""
    cases = [
        ("rotation", TransformSpec(angle_deg=angle))
        for angle in (90, 180, 270)
    ]

    for method in ("nearest", "bilinear"):
        cases.extend(
            ("rotation", TransformSpec(angle_deg=angle, interpolation=method))
            for angle in (-37, -30, 30, 37)
        )
        cases.extend(
            ("scale", TransformSpec(scale=scale, interpolation=method))
            for scale in (0.80, 1.20)
        )

    return {"baseline": cases}
