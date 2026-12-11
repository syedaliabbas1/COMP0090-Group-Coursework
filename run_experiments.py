"""Run translation, rotation, and scaling comparisons across conditions and seeds.

Pipeline overview (see `main`):
  1. Train (or reuse) one checkpoint per (condition, seed).
  2. Evaluate every checkpoint on the clean evaluation split and on a set of
     transformed "views" of it (shifts / rotations / scales).
  3. Write three CSVs to the results dir:
       - metrics.csv         one row per (condition, seed, view)
       - per_class.csv       per-digit accuracy at the largest rotation angle
       - shift_boundary.csv  shift accuracy split by clipped vs fully-visible digits
  4. Write settings.json so the run can later be replayed with --evaluate-only.

Typical usage:
  python run_experiments.py --smoke          # quick 1-epoch, 1-seed sanity run
  python run_experiments.py                  # full run (4 conditions x 5 seeds)
  python run_experiments.py --evaluate-only --results-dir results/replay
"""

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
import torchvision

import data
from data import SPLIT_SEED
from evaluate import Predictions, predict, score_pair
from train import load_checkpoint, train_one
from transforms import TransformSpec


# Training conditions: "baseline" = no augmentation; the others augment with
# the matching transform (exact ranges are recorded in build_settings below).
CONDITIONS: tuple[str, ...] = ("baseline", "shift_aug", "rot_aug", "scale_aug")
# Model-initialisation / data-order seeds. The train/val/eval split itself is
# fixed separately by data.SPLIT_SEED, so every seed sees the same split.
SEEDS: tuple[int, ...] = (11, 22, 33, 44, 55)
# Training hyperparameters, shared by every condition so only the augmentation differs.
EPOCHS = 8  # overridden to 1 in --smoke mode
LEARNING_RATE = 0.001  # Adam
BATCH_SIZE = 128
CANVAS_WIDTH = 28  # MNIST images are 28x28; used by the shift-clipping diagnostic

# Default output locations. Smoke runs go to a separate tree so they never
# collide with (or get mistaken for) real results.
# NOTE: _DEFAULT_SETTINGS_PATH is only *read* in --evaluate-only mode. Settings
# are always *written* to <results_dir>/settings.json, so to replay a smoke run
# pass --settings-path outputs/smoke/results/settings.json explicitly.
_DEFAULT_CHECKPOINT_DIR = Path("checkpoints/core")
_DEFAULT_RESULTS_DIR = Path("results/core")
_DEFAULT_SMOKE_CHECKPOINT_DIR = Path("outputs/smoke/checkpoints")
_DEFAULT_SMOKE_RESULTS_DIR = Path("outputs/smoke/results")
_DEFAULT_SETTINGS_PATH = Path("results/core/settings.json")


# --------------------------------------------------------------------------
# Core view generation (Task 5). Extension views (angle sweep, grid vs
# arbitrary, augmentation range) are added by Task 6, which will populate
# `_extension_views` below instead of touching the functions in this section.
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class EvaluationView:
    """One held-out view: what to call it, and the transform that produces it."""

    transform: str  # "clean" | "shift" | "rotation" | "scale"
    spec: TransformSpec
    is_core: bool = True  # False for Task 6 extension-only views


def _view_key(view: EvaluationView) -> tuple[str, int, int, float, float]:
    """Hashable identity of a view: (transform, dx, dy, angle_deg, scale).

    Used both to deduplicate views and as the key into the per-checkpoint
    Predictions cache. Diagnostics index into this tuple positionally
    (key[0] = transform, key[1] = dx, key[3] = angle_deg), so keep the order.
    Interpolation is deliberately not part of the key.
    """
    return (view.transform, view.spec.dx, view.spec.dy, view.spec.angle_deg, view.spec.scale)


def _interpolation_label(spec: TransformSpec) -> str:
    """'none' for anything that needs no resampling (identity, integer shifts,
    exact quarter-turns); otherwise the interpolation the spec actually used."""
    angle_deg = spec.angle_deg % 360.0  # normalise, e.g. -90 -> 270
    # Shifts are integer pixel moves, so dx/dy never require resampling.
    if spec.scale == 1.0 and angle_deg % 90 == 0:
        return "none"
    return spec.interpolation


# Held-out test views. These deliberately go beyond the training augmentation
# ranges (e.g. shift_aug trains on |dx| <= 2 but is tested up to |dx| = 4) so
# we can see how invariance degrades outside the trained range. Smoke mode
# uses a reduced subset to keep runtime short.


def _shift_views(*, smoke: bool) -> list[EvaluationView]:
    # Horizontal-only integer shifts (dy stays 0), so no interpolation is needed.
    offsets = (-2, -1, 1, 2) if smoke else (-4, -3, -2, -1, 1, 2, 3, 4)
    return [EvaluationView("shift", TransformSpec(dx=dx)) for dx in offsets]


def _rotation_views(*, smoke: bool) -> list[EvaluationView]:
    # Symmetric +/- angles in degrees; bilinear because these aren't quarter-turns.
    angles = (-30.0, 30.0) if smoke else (-45.0, -30.0, -15.0, 15.0, 30.0, 45.0)
    return [
        EvaluationView("rotation", TransformSpec(angle_deg=angle, interpolation="bilinear"))
        for angle in angles
    ]


def _scale_views(*, smoke: bool) -> list[EvaluationView]:
    # Zoom factors around 1.0 (<1 shrinks the digit, >1 enlarges it).
    scales = (0.80, 1.20) if smoke else (0.80, 0.90, 1.10, 1.20)
    return [
        EvaluationView("scale", TransformSpec(scale=scale, interpolation="bilinear"))
        for scale in scales
    ]


def _extension_views(condition: str, *, smoke: bool) -> list[EvaluationView]:
    """Task 6 fills this in: angle sweep, grid-vs-arbitrary, augmentation range."""
    del condition, smoke  # unused for now
    return []


def core_views(condition: str, *, smoke: bool = False) -> list[EvaluationView]:
    """The held-out view set for one training condition (Task 5's core matrix)."""
    # Every condition gets the identity view (used as the reference for drop_pp
    # and agreement_pct). Baseline is tested on all three transform families;
    # each augmented model is only tested on the family it was trained on.
    clean = [EvaluationView("clean", TransformSpec())]
    if condition == "baseline":
        return [
            *clean,
            *_shift_views(smoke=smoke),
            *_rotation_views(smoke=smoke),
            *_scale_views(smoke=smoke),
        ]
    if condition == "shift_aug":
        return [*clean, *_shift_views(smoke=smoke)]
    if condition == "rot_aug":
        return [*clean, *_rotation_views(smoke=smoke)]
    if condition == "scale_aug":
        return [*clean, *_scale_views(smoke=smoke)]
    raise ValueError(f"Unknown training condition: {condition!r}")


def views_for(condition: str, *, smoke: bool, with_extensions: bool) -> list[EvaluationView]:
    """Core views, plus any requested extension views, deduplicated by (transform,
    dx, dy, angle_deg, scale), keeping is_core=True when an extension repeats a
    core view."""
    # dicts keep insertion order, so core views come first in a stable order.
    merged: dict[tuple, EvaluationView] = {_view_key(v): v for v in core_views(condition, smoke=smoke)}
    if with_extensions:
        for view in _extension_views(condition, smoke=smoke):
            key = _view_key(view)
            if key in merged:
                continue  # keep the existing (is_core=True) entry
            merged[key] = view
    return list(merged.values())


def core_view_rows(
    seeds: Sequence[int], conditions: Sequence[str], *, smoke: bool = False
) -> list[tuple[int, str, EvaluationView]]:
    """Every (seed, condition, view) combination -- usable without any training."""
    return [
        (seed, condition, view)
        for seed in seeds
        for condition in conditions
        for view in core_views(condition, smoke=smoke)
    ]


# --------------------------------------------------------------------------
# Checkpoint training / reuse
# --------------------------------------------------------------------------


def _checkpoint_matches(
    path: Path, *, condition: str, seed: int, epochs: int, learning_rate: float
) -> bool:
    """True if the saved checkpoint was produced with exactly these settings.

    Checks the metadata that train.train_one stores alongside the weights. If
    a reuse is unexpectedly rejected, load the .pt file and inspect these keys.
    """
    if not path.exists():
        return False
    # weights_only=False because the payload contains plain-Python metadata,
    # not just tensors. Only load checkpoints you produced yourself.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    settings = payload.get("training_settings", {})
    # epochs_completed guards against a run that was interrupted mid-training.
    return (
        payload.get("condition") == condition
        and payload.get("seed") == seed
        and payload.get("split_seed") == SPLIT_SEED
        and payload.get("epochs_completed") == epochs
        and settings.get("epochs") == epochs
        and settings.get("learning_rate") == learning_rate
    )


def ensure_checkpoint(
    loaders: data.Loaders,
    *,
    condition: str,
    seed: int,
    epochs: int,
    learning_rate: float,
    checkpoint_path: Path,
) -> None:
    """Train and save, unless a checkpoint already there matches these settings."""
    if checkpoint_path.exists():
        if _checkpoint_matches(
            checkpoint_path,
            condition=condition,
            seed=seed,
            epochs=epochs,
            learning_rate=learning_rate,
        ):
            return  # reuse: leave the file and its timestamp untouched
        # Fail loudly rather than overwrite: silently retraining could mix
        # results from different settings in the same checkpoint directory.
        raise RuntimeError(
            f"Existing checkpoint at {checkpoint_path} does not match the current "
            f"training settings (condition={condition!r}, seed={seed!r}, epochs={epochs!r}, "
            f"learning_rate={learning_rate!r}). Point --checkpoint-dir at a fresh, empty "
            "directory to start a new run, or remove the mismatched checkpoint first."
        )
    # No checkpoint yet: train from scratch (train_one saves to checkpoint_path).
    train_one(
        loaders.train,
        loaders.validation,
        condition=condition,
        seed=seed,
        epochs=epochs,
        learning_rate=learning_rate,
        checkpoint_path=checkpoint_path,
    )


def checkpoint_path_for(checkpoint_dir: Path, *, condition: str, seed: int) -> Path:
    """e.g. checkpoints/core/rot_aug_seed22.pt"""
    return checkpoint_dir / f"{condition}_seed{seed}.pt"


# --------------------------------------------------------------------------
# Metrics computation and export
# --------------------------------------------------------------------------

# Column order for metrics.csv. The last five columns (n, clean_accuracy_pct,
# accuracy_pct, drop_pp, agreement_pct) come from evaluate.score_pair; if that
# function's output keys change, update this list too or the CSV write fails.
#   drop_pp       = clean accuracy - transformed accuracy, in percentage points
#   agreement_pct = % of images whose predicted label is unchanged by the view
_METRICS_FIELDNAMES = [
    "condition", "seed", "transform", "dx", "dy", "angle_deg", "scale",
    "interpolation", "is_core", "n", "clean_accuracy_pct", "accuracy_pct",
    "drop_pp", "agreement_pct",
]


def compute_condition_seed_metrics(
    checkpoint_dir: Path,
    evaluation_loader,
    *,
    condition: str,
    seed: int,
    smoke: bool,
    with_extensions: bool,
) -> tuple[list[dict], dict[tuple, Predictions]]:
    """One checkpoint's clean prediction plus every view's metrics row.

    Returns the metrics rows and a cache of every Predictions object keyed by
    `_view_key`, so the diagnostics below never re-run the model.
    """
    checkpoint_path = checkpoint_path_for(checkpoint_dir, condition=condition, seed=seed)
    model = load_checkpoint(checkpoint_path, condition=condition, seed=seed)
    # Reference predictions on the untransformed images; every view is scored
    # against these.
    clean_predictions = predict(model, evaluation_loader)

    rows: list[dict] = []
    # Pre-seed the cache with the clean view (this tuple must equal
    # _view_key of a default TransformSpec()).
    cache: dict[tuple, Predictions] = {("clean", 0, 0, 0.0, 1.0): clean_predictions}

    for view in views_for(condition, smoke=smoke, with_extensions=with_extensions):
        key = _view_key(view)
        # Skip a redundant forward pass for the clean view.
        transformed = clean_predictions if view.transform == "clean" else predict(
            model, evaluation_loader, view=view.spec
        )
        cache[key] = transformed

        # Compare transformed vs clean: accuracy, drop and label agreement.
        result = score_pair(clean_predictions, transformed)
        rows.append({
            "condition": condition,
            "seed": seed,
            "transform": view.transform,
            "dx": view.spec.dx,
            "dy": view.spec.dy,
            "angle_deg": view.spec.angle_deg,
            "scale": view.spec.scale,
            "interpolation": _interpolation_label(view.spec),
            "is_core": view.is_core,
            **result,  # n, clean_accuracy_pct, accuracy_pct, drop_pp, agreement_pct
        })

    return rows, cache


def write_metrics_csv(rows: list[dict], path: Path) -> None:
    """Write metrics.csv; extra keys in a row are dropped, missing keys raise KeyError."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_METRICS_FIELDNAMES)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] for key in _METRICS_FIELDNAMES})


# --- Diagnostics: large-rotation per-class breakdown and shift clipping -----

# per_class.csv: per-digit accuracy at the largest rotation angle evaluated.
# The confused_as_* columns track the classic 6 <-> 9 rotation confusion and are
# only filled in on the digit-6 and digit-9 rows (0 elsewhere).
_PER_CLASS_FIELDNAMES = [
    "condition", "seed", "angle_deg", "digit", "n", "correct", "correct_pct",
    "confused_as_9", "confused_as_6",
]


def _large_rotation_keys(cache: dict[tuple, Predictions]) -> list[tuple]:
    """The rotation view(s) with the largest |angle| actually present in this
    cache -- so the diagnostic adapts to whatever angle set was evaluated
    (the full ±45° sweep, or a reduced smoke set) instead of a fixed angle."""
    rotation_keys = [key for key in cache if key[0] == "rotation"]
    if not rotation_keys:
        return []
    largest = max(abs(key[3]) for key in rotation_keys)
    # Usually returns two keys: +largest and -largest.
    return [key for key in rotation_keys if abs(key[3]) == largest]


def write_per_class_csv(
    caches: dict[tuple[str, int], dict[tuple, Predictions]], path: Path
) -> None:
    """Write per_class.csv: one row per (condition, seed, largest angle, digit)."""
    rows: list[dict] = []
    for (condition, seed), cache in caches.items():
        # Conditions not evaluated on rotations (shift_aug, scale_aug) have no
        # rotation keys and so contribute no rows here.
        for key in _large_rotation_keys(cache):
            angle_deg = key[3]
            transformed = cache[key]
            # targets = true labels, labels = model predictions
            targets, labels = transformed.targets, transformed.labels
            for digit in range(10):
                mask = targets == digit  # images whose true class is `digit`
                n = int(mask.sum().item())  # how many test images of this digit
                # Guard against an empty class (possible on tiny smoke splits).
                correct = int((labels[mask] == digit).sum().item()) if n else 0
                rows.append({
                    "condition": condition,
                    "seed": seed,
                    "angle_deg": angle_deg,
                    "digit": digit,
                    "n": n,
                    "correct": correct,
                    "correct_pct": (100.0 * correct / n) if n else float("nan"),
                    # true 6 predicted as 9 (digit-6 row) / true 9 predicted as 6 (digit-9 row)
                    "confused_as_9": int(((targets == 6) & (labels == 9)).sum().item()) if digit == 6 else 0,
                    "confused_as_6": int(((targets == 9) & (labels == 6)).sum().item()) if digit == 9 else 0,
                })

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_PER_CLASS_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def foreground_column_extent(image: torch.Tensor) -> tuple[int, int]:
    """(min_col, max_col) of nonzero pixels in a [1,H,W] image; (-1,-1) if blank."""
    # NOTE: assumes background pixels are exactly 0, i.e. the loader does not
    # normalise images (e.g. mean/std) before this point.
    mask = image[0] > 0
    # Collapse rows -> one bool per column, then take indices of True columns.
    cols = mask.any(dim=0).nonzero(as_tuple=True)[0]
    if cols.numel() == 0:
        return -1, -1
    return int(cols.min()), int(cols.max())


def is_clipped_by_shift(min_col: int, max_col: int, dx: int, width: int) -> bool:
    """Whether shifting by dx would push any foreground pixel off the canvas."""
    if min_col < 0:
        return False  # a blank image has nothing to clip
    # Valid column indices are 0 .. width-1; check both edges after the shift.
    return (min_col + dx < 0) or (max_col + dx > width - 1)


def _foreground_extents(evaluation_loader) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(ids, min_col, max_col) for every image in the loader, in loader order."""
    all_ids: list[int] = []
    all_min: list[int] = []
    all_max: list[int] = []
    # Each batch is (images, targets, ids); targets aren't needed here.
    for images, _, ids in evaluation_loader:
        for image, image_id in zip(images, ids):
            min_col, max_col = foreground_column_extent(image)
            all_ids.append(int(image_id))
            all_min.append(min_col)
            all_max.append(max_col)
    return (
        torch.tensor(all_ids, dtype=torch.long),
        torch.tensor(all_min, dtype=torch.long),
        torch.tensor(all_max, dtype=torch.long),
    )


# shift_boundary.csv: for each shift dx, accuracy on digits that the shift
# pushes partly off the canvas ("clipped") vs digits that stay fully visible.
# Helps separate "the model isn't shift-invariant" from "the digit got cut off".
_SHIFT_BOUNDARY_FIELDNAMES = ["condition", "seed", "dx", "group", "n", "accuracy_pct"]


def write_shift_boundary_csv(
    caches: dict[tuple[str, int], dict[tuple, Predictions]],
    evaluation_loader,
    path: Path,
) -> None:
    """Write shift_boundary.csv: clipped vs fully-visible accuracy per shift dx."""
    # Foreground extents depend only on the clean images, so compute them once
    # and reuse for every (condition, seed, dx).
    ids, min_col, max_col = _foreground_extents(evaluation_loader)
    rows: list[dict] = []

    for (condition, seed), cache in caches.items():
        # Only baseline and shift_aug have shift views; others are skipped.
        shift_keys = [key for key in cache if key[0] == "shift"]
        for key in shift_keys:
            _, dx, _dy, _angle, _scale = key
            transformed = cache[key]
            """ Sanity check: the clipped mask below is aligned to predictions by
                position, so both passes must have iterated images in the same
                order. If this fires, check the evaluation loader isn't shuffling."""
            if not torch.equal(transformed.ids, ids):
                raise ValueError(
                    """ Evaluation order changed between the foreground-extent pass 
                        and the prediction pass; the shift_boundary diagnostic needs 
                        both in the same order."""
                )
            # One bool per evaluation image: True if this dx cuts part of the digit off.
            clipped_mask = torch.tensor(
                [
                    is_clipped_by_shift(int(lo), int(hi), dx, CANVAS_WIDTH)
                    for lo, hi in zip(min_col.tolist(), max_col.tolist())
                ]
            )
            correct = transformed.labels == transformed.targets  # bool per image
            # n can be 0 for a group (e.g. no digit is clipped at dx=1),
            # in which case accuracy is reported as NaN rather than dividing by 0.
            for group_name, group_mask in (
                ("clipped", clipped_mask),
                ("fully_visible", ~clipped_mask),
            ):
                n = int(group_mask.sum().item())
                accuracy_pct = (
                    100.0 * correct[group_mask].sum().item() / n if n else float("nan")
                )
                rows.append({
                    "condition": condition,
                    "seed": seed,
                    "dx": dx,
                    "group": group_name,
                    "n": n,
                    "accuracy_pct": accuracy_pct,
                })

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=_SHIFT_BOUNDARY_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------
# Settings record
# --------------------------------------------------------------------------


def build_settings(
    *,
    smoke: bool,
    epochs: int,
    learning_rate: float,
    batch_size: int,
    seeds: Sequence[int],
    conditions: Sequence[str],
    data_dir: Path,
    checkpoint_dir: Path,
    with_extensions: bool,
) -> dict:
    """Everything needed to reproduce / replay a run, saved as settings.json.

    --evaluate-only reads seeds, conditions, epochs, learning_rate, batch_size
    and split.smoke back from this dict, so keep those keys stable.
    """
    # NOTE: the "augmentation" descriptions are documentation only; the actual
    # ranges live in the data/transforms modules. Update both together.
    # NOTE: "views" lists core views only, even when with_extensions is True.
    return {
        "split": {"split_seed": SPLIT_SEED, "smoke": smoke},
        "epochs": epochs,
        "model": "DigitCNN",
        "optimizer": {"name": "Adam", "learning_rate": learning_rate},
        "batch_size": batch_size,
        "seeds": list(seeds),
        "conditions": list(conditions),
        "augmentation": {
            "baseline": "identity",
            "shift_aug": "dx, dy drawn independently and uniformly from [-2, 2] pixels",
            "rot_aug": "angle_deg drawn uniformly from [-15, 15], scale fixed at 1.0",
            "scale_aug": "scale drawn uniformly from [0.90, 1.10], angle fixed at 0",
        },
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": "cpu",  # hard-coded: update if training moves to GPU
        },
        "views": {
            condition: [
                {
                    "transform": view.transform,
                    "dx": view.spec.dx,
                    "dy": view.spec.dy,
                    "angle_deg": view.spec.angle_deg,
                    "scale": view.spec.scale,
                }
                for view in core_views(condition, smoke=smoke)
            ]
            for condition in conditions
        },
        "with_extensions": with_extensions,
        "data_dir": str(data_dir),
        "checkpoint_dir": str(checkpoint_dir),
    }


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """Command-line options; run with --help to see them with the module docstring."""
    parser = argparse.ArgumentParser(description=__doc__)
    # Where the raw dataset lives / gets downloaded to.
    parser.add_argument("--data-dir", default="data")
    # Defaults depend on --smoke; see _resolve_paths.
    parser.add_argument("--checkpoint-dir", default=None)
    parser.add_argument("--results-dir", default=None)
    # Skip training; load existing checkpoints and recompute the CSVs using the
    # settings in --settings-path. Requires a results dir with no metrics.csv.
    parser.add_argument("--evaluate-only", action="store_true")
    # Also evaluate Task 6 extension views (currently none are defined).
    parser.add_argument("--with-extensions", action="store_true")
    # Tiny run for checking the pipeline end-to-end: 1 seed, 1 epoch, fewer views.
    parser.add_argument("--smoke", action="store_true")
    # settings.json to read in --evaluate-only mode (ignored otherwise).
    parser.add_argument("--settings-path", default=None)
    return parser


def _resolve_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path]:
    """Fill in default directories, picking the smoke tree when --smoke is set."""
    data_dir = Path(args.data_dir)
    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else (
        _DEFAULT_SMOKE_CHECKPOINT_DIR if args.smoke else _DEFAULT_CHECKPOINT_DIR
    )
    results_dir = Path(args.results_dir) if args.results_dir else (
        _DEFAULT_SMOKE_RESULTS_DIR if args.smoke else _DEFAULT_RESULTS_DIR
    )
    settings_path = Path(args.settings_path) if args.settings_path else _DEFAULT_SETTINGS_PATH
    return data_dir, checkpoint_dir, results_dir, settings_path


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point. argv=None reads sys.argv; pass a list to call it from tests.
    Returns the process exit code (0 on success)."""
    args = build_arg_parser().parse_args(argv)
    data_dir, checkpoint_dir, results_dir, settings_path = _resolve_paths(args)

    # ---- Step 0: decide the run configuration --------------------------------
    if args.evaluate_only:
        """ Replay mode: take the configuration from a previous run's settings.json
            so the evaluation exactly matches what the checkpoints were trained with.
            NOTE: --smoke is ignored here (smoke comes from the file), but
            --with-extensions is taken from the command line, not the file."""
        settings = json.loads(settings_path.read_text())
        seeds = settings["seeds"]
        conditions = settings["conditions"]
        epochs = settings["epochs"]
        learning_rate = settings["optimizer"]["learning_rate"]
        batch_size = settings["batch_size"]
        smoke = settings["split"]["smoke"]

        metrics_path = results_dir / "metrics.csv"
        if metrics_path.exists():
            raise RuntimeError(
                f"{metrics_path} already exists. Evaluation-only mode requires a fresh "
                "--results-dir so a previous replay's output is never silently overwritten."
            )
    else:
        # Normal mode: use the module-level constants (shrunk for --smoke).
        seeds = [SEEDS[0]] if args.smoke else list(SEEDS)
        conditions = list(CONDITIONS)
        epochs = 1 if args.smoke else EPOCHS
        learning_rate = LEARNING_RATE
        batch_size = BATCH_SIZE
        smoke = args.smoke

    # Train/validation/evaluation split (fixed by SPLIT_SEED; smaller if smoke).
    splits = data.load_splits(data_dir, smoke=smoke)

    # ---- Step 1: train or reuse one checkpoint per (condition, seed) ----------
    if not args.evaluate_only:
        for condition in conditions:
            for seed in seeds:
                # Loaders are per (condition, seed): augmentation and shuffle order differ.
                loaders = data.make_loaders(
                    splits, condition=condition, seed=seed, batch_size=batch_size
                )
                ensure_checkpoint(
                    loaders,
                    condition=condition,
                    seed=seed,
                    epochs=epochs,
                    learning_rate=learning_rate,
                    checkpoint_path=checkpoint_path_for(checkpoint_dir, condition=condition, seed=seed),
                )

    """---- Step 2: evaluate every checkpoint on every view ---------------------
        The evaluation split is clean and identical across conditions and seeds,
        so build its loader once (condition="baseline" just means no augmentation;
        the seed doesn't matter for the clean evaluation loader)."""
    evaluation_loader = data.make_loaders(
        splits, condition="baseline", seed=seeds[0], batch_size=batch_size
    ).evaluation

    all_rows: list[dict] = []
    # caches[(condition, seed)][view_key] -> Predictions
    # reused by the diagnostics in step 3 so the model never has to be re-run.
    caches: dict[tuple[str, int], dict[tuple, Predictions]] = {}
    for condition in conditions:
        for seed in seeds:
            rows, cache = compute_condition_seed_metrics(
                checkpoint_dir,
                evaluation_loader,
                condition=condition,
                seed=seed,
                smoke=smoke,
                with_extensions=args.with_extensions,
            )
            all_rows.extend(rows)
            caches[(condition, seed)] = cache

    # ---- Step 3: write result CSVs --------------------------------------------
    write_metrics_csv(all_rows, results_dir / "metrics.csv")
    write_per_class_csv(caches, results_dir / "per_class.csv")
    write_shift_boundary_csv(caches, evaluation_loader, results_dir / "shift_boundary.csv")

    # ---- Step 4: record settings (training runs only) -------------------------
    # Not rewritten in --evaluate-only mode, so the original record is preserved.
    if not args.evaluate_only:
        settings = build_settings(
            smoke=smoke,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
            seeds=seeds,
            conditions=conditions,
            data_dir=data_dir,
            checkpoint_dir=checkpoint_dir,
            with_extensions=args.with_extensions,
        )
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "settings.json").write_text(json.dumps(settings, indent=2))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
