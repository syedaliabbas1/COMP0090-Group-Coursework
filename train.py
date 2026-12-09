"""Train one condition and seed, selecting the checkpoint on validation data."""

# --- Standard library imports ---
import os                              
from dataclasses import dataclass      
from pathlib import Path               
from typing import Any                 

# --- PyTorch imports ---
import torch
from torch import nn                       
from torch.utils.data import DataLoader    

# --- Our own modules ---
from data import SPLIT_SEED    
from model import DigitCNN     


# frozen=True makes instances read-only, so a record can't be changed by accident later.
@dataclass(frozen=True)
class EpochRecord:
    """The numbers logged at the end of a single epoch."""

    epoch: int                      
    train_loss: float               
    train_accuracy_pct: float       
    validation_accuracy_pct: float  


@dataclass(frozen=True)
class TrainResult:
    """What a finished run reports back to the caller."""

    best_epoch: int                     
    best_validation_accuracy_pct: float 
    history: list[EpochRecord]          


def _reset_seed(seed: int) -> None:
    """Make model initialization and CPU execution reproducible for this run."""
    torch.manual_seed(seed)
    # Different thread count can change the order of floating-point additions, which can give different results.
    torch.set_num_threads(2)
    # Make PyTorch use only deterministic algorithms so the same seed gives exactly the same run.
    torch.use_deterministic_algorithms(True)


def _run_training_epoch(
    model: DigitCNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
) -> tuple[float, float]:
    """One pass over the training loader. Returns (sample-weighted loss, accuracy %)."""
    # Put the model in training mode (matters for layers like dropout/batchnorm;
    # DigitCNN has none, but this is the standard habit).
    model.train()

    # Running totals across all batches in this epoch.
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    # Each batch from our loaders is (images, labels, original MNIST index).
    for images, targets, _ in loader:
        # The 5 steps of a standard training step:
        optimizer.zero_grad()               
        logits = model(images)              # forward pass: raw scores, shape (batch, 10)
        loss = criterion(logits, targets)  
        loss.backward()                     # compute gradients of the loss
        optimizer.step()                    

        # --- Bookkeeping for the epoch-level metrics ---
        batch_size = targets.shape[0]
        # Multiply it by the batch size to get the batch total
        total_loss += loss.item() * batch_size
        # argmax over the 10 classes gives the predicted digit; count how many match the label.
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_count += batch_size

    # Guard against dividing by zero if the loader was empty (e.g. a bad data split).
    if total_count == 0:
        raise ValueError("Training loader produced no batches.")

    # Return (average loss per image, accuracy as a percentage).
    return total_loss / total_count, 100.0 * total_correct / total_count


# inference_mode turns off gradient tracking inside this function:
# faster and uses less memory, and we never call backward() here.
@torch.inference_mode()
def _validation_accuracy_pct(model: DigitCNN, loader: DataLoader) -> float:
    """Clean top-1 accuracy on a loader, used only for checkpoint selection."""
    # Evaluation mode (the opposite of model.train()).
    model.eval()
    total_correct = 0
    total_count = 0

    # Forward pass only: no loss, no backward, no optimizer step.
    for images, targets, _ in loader:
        logits = model(images)
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_count += targets.shape[0]

    if total_count == 0:
        raise ValueError("Validation loader produced no batches.")
    return 100.0 * total_correct / total_count


def _atomic_save(payload: dict[str, Any], checkpoint_path: Path) -> None:
    """Write to a sibling temp file first so a crash never leaves a partial checkpoint."""
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = checkpoint_path.with_suffix(checkpoint_path.suffix + ".tmp")
    # Write the whole checkpoint to the temp file first
    torch.save(payload, temp_path)
    # Then atomically rename it to the final name, overwriting any previous checkpoint.
    os.replace(temp_path, checkpoint_path)


def train_one(
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,                       
    condition: str,          
    seed: int,               
    epochs: int,             
    learning_rate: float,    
    checkpoint_path: Path,   
) -> TrainResult:
    """Run the full epoch budget, keeping the earliest best-validation-accuracy weights."""
    if epochs < 1:
        raise ValueError("epochs must be at least 1.")

    # --- Set up the run ---
    _reset_seed(seed)                       
    model = DigitCNN()                      
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()       # standard loss for multi-class classification

    # --- Variables that track the best epoch so far ---
    history: list[EpochRecord] = []
    best_epoch = -1                                     
    best_validation_accuracy_pct = float("-inf")        # any real accuracy will beat this
    best_state_dict: dict[str, torch.Tensor] | None = None  # copy of the best weights

    # --- Main training loop: always runs all `epochs` (no early stopping) ---
    for epoch in range(1, epochs + 1):
        # Train for one epoch, then measure accuracy on the held-out validation set.
        train_loss, train_accuracy_pct = _run_training_epoch(
            model, train_loader, optimizer, criterion
        )
        validation_accuracy_pct = _validation_accuracy_pct(model, validation_loader)

        # Log this epoch's numbers.
        history.append(
            EpochRecord(epoch, train_loss, train_accuracy_pct, validation_accuracy_pct)
        )

        # Strictly greater-than keeps the EARLIEST epoch on a tie, as the plan requires.
        if validation_accuracy_pct > best_validation_accuracy_pct:
            best_validation_accuracy_pct = validation_accuracy_pct
            best_epoch = epoch
            best_state_dict = {
                name: tensor.detach().clone() for name, tensor in model.state_dict().items()
            }

    # With epochs >= 1, the first epoch always beats -inf, so we must have a snapshot by now.
    assert best_state_dict is not None  # epochs >= 1 guarantees at least one update

    # --- Save the best weights plus enough metadata to identify the run later ---
    payload = {
        "state_dict": best_state_dict,                          
        "condition": condition,                                 
        "seed": seed,                                           
        "split_seed": SPLIT_SEED,                               
        "epochs_completed": epochs,
        "best_epoch": best_epoch,
        "best_validation_accuracy_pct": best_validation_accuracy_pct,
        "training_settings": {"epochs": epochs, "learning_rate": learning_rate},
    }
    _atomic_save(payload, checkpoint_path)

    # Hand the summary back to whoever called us (e.g. the experiment runner).
    return TrainResult(
        best_epoch=best_epoch,
        best_validation_accuracy_pct=best_validation_accuracy_pct,
        history=history,
    )


def load_checkpoint(path: Path, *, condition: str, seed: int) -> DigitCNN:
    """Reload a checkpoint's weights, refusing one tagged for a different run."""
    # map_location="cpu" lets a checkpoint saved on a GPU load on a CPU-only machine.
    # weights_only=False is needed because the payload has plain Python values (strings, dicts) as well as tensors.
    payload = torch.load(path, map_location="cpu", weights_only=False)

    """Safety check 1: make sure this file is for the condition/seed we asked for,
        so we never evaluate the wrong model by mistake (e.g. a mixed-up file name)."""
    if payload["condition"] != condition or payload["seed"] != seed:
        raise ValueError(
            f"Checkpoint at {path} was trained for condition={payload['condition']!r}, "
            f"seed={payload['seed']!r}, but was requested for "
            f"condition={condition!r}, seed={seed!r}."
        )
    """Safety check 2: if SPLIT_SEED has changed since training, the "validation"
        images now could have been training images back then, which would make
        the results invalid. .get() returns None (so the check fails) if the key is missing."""
    if payload.get("split_seed") != SPLIT_SEED:
        raise ValueError(
            f"Checkpoint at {path} used split_seed={payload.get('split_seed')!r}, "
            f"which does not match the current SPLIT_SEED={SPLIT_SEED!r}."
        )

    # Rebuild an empty model with the same architecture, 
    # put the saved weights into it,
    # and switch it to eval mode so it's ready for testing.
    model = DigitCNN()
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model
