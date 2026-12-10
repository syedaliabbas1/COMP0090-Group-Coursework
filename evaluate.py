"""Measure accuracy, accuracy drop, and agreement on paired clean and transformed images."""
from dataclasses import dataclass

import torch
from torch import Tensor                   
from torch.utils.data import DataLoader

from model import DigitCNN                           
from transforms import TransformSpec, apply_transform
# TransformSpec describes one shift/rotation/scale; apply_transform applies it to images.

@dataclass(frozen=True)     # frozen=True makes instances read-only
class Predictions:
    """Top-1 predictions for one pass over a loader, keyed by original MNIST index."""

    ids: Tensor
    targets: Tensor
    labels: Tensor
    
"""inference_mode turns off gradient tracking inside this function:
    faster and uses less memory, and we never train here."""
@torch.inference_mode()
def predict(
    model: DigitCNN,
    loader: DataLoader,
    *,                                   
    view: TransformSpec = TransformSpec(),  # default TransformSpec() changes nothing = clean images
) -> Predictions:
    """Predict top-1 labels for every image in the loader, after applying one view.

    The view is applied to each already-loaded clean batch, so the underlying
    source id and target are untouched -- only the pixels the model sees change.
    """
    model.eval()

    # Collect one tensor per batch and join them all together at the end.
    all_ids: list[Tensor] = []
    all_targets: list[Tensor] = []
    all_labels: list[Tensor] = []

    # Each batch from our loaders is (images, true labels, original MNIST index).
    for images, targets, ids in loader:
        # Apply the SAME transform to every image in the batch.
        # Passing the default view gives back the images unchanged.
        transformed = apply_transform(images, view)
        logits = model(transformed)
        labels = logits.argmax(dim=1) 

        # .cpu() makes sure everything ends up on the CPU, even if the model ran on a GPU.
        all_ids.append(ids.cpu())
        all_targets.append(targets.cpu())
        all_labels.append(labels.cpu())

    # torch.cat joins the per-batch tensors into one long tensor per field.
    # If the loader was empty, torch.cat would fail on an empty list, so we return empty tensors instead.
    return Predictions(
        ids=torch.cat(all_ids) if all_ids else torch.empty(0, dtype=torch.long),
        targets=torch.cat(all_targets) if all_targets else torch.empty(0, dtype=torch.long),
        labels=torch.cat(all_labels) if all_labels else torch.empty(0, dtype=torch.long),
    )


def score_pair(clean: Predictions, transformed: Predictions) -> dict:
    """Compare a clean prediction record with a transformed one for the same images."""
    # Number of images being compared.
    n = clean.ids.shape[0]

    # Check 1: same number of predictions.
    if transformed.ids.shape[0] != n:
        raise ValueError(
            f"clean has {n} predictions but transformed has "
            f"{transformed.ids.shape[0]}; cannot pair them."
        )
    # No images: return NaN ("not a number") for every metric instead of dividing by zero.
    if n == 0:
        return {
            "n": 0,
            "clean_accuracy_pct": float("nan"),
            "accuracy_pct": float("nan"),
            "drop_pp": float("nan"),
            "agreement_pct": float("nan"),
        }

    """Safety checks: make sure both records are for exactly the same images ---
        Otherwise we'd be comparing image 5's clean prediction with image 9's
        transformed prediction, and the agreement number would be meaningless."""

    # Check 2: same images, in the same order (this is why we kept the MNIST index).
    if not torch.equal(clean.ids, transformed.ids):
        raise ValueError(
            "clean and transformed predictions are not for the same images, in the "
            "same order (ids differ)."
        )
    # Check 3: same true label for each image (should always hold if check 2 passes).
    if not torch.equal(clean.targets, transformed.targets):
        raise ValueError(
            "clean and transformed predictions disagree on the target for a shared id."
        )

    # --- Compute the metrics ---
    # True/False per image: did the model get it right?
    clean_correct = clean.labels == clean.targets
    transformed_correct = transformed.labels == transformed.targets

    # Accuracy = % of images predicted correctly. .sum() counts the True values.
    clean_accuracy_pct = 100.0 * clean_correct.sum().item() / n
    accuracy_pct = 100.0 * transformed_correct.sum().item() / n
    """Agreement = % of images where the model gave the SAME answer before and after the
        transform, whether or not that answer was right. High agreement means the model
        isn't affected much by the transform."""
    agreement_pct = 100.0 * (clean.labels == transformed.labels).sum().item() / n

    return {
        "n": n,
        "clean_accuracy_pct": clean_accuracy_pct,
        "accuracy_pct": accuracy_pct,
        # How much accuracy fell, in percentage points (pp): e.g. 98% -> 90% is a drop of 8 pp.
        # A negative value means the transformed images actually scored higher.
        "drop_pp": clean_accuracy_pct - accuracy_pct,
        "agreement_pct": agreement_pct,
    }
