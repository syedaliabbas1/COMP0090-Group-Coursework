"""Load fixed MNIST splits and apply augmentation to training images."""

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor

from transforms import apply_transform, sample_augmentation


SPLIT_SEED = 2026
Sample = tuple[Tensor, int, int]


@dataclass(frozen=True)
class DatasetSplits:
    train: Dataset[Sample]
    validation: Dataset[Sample]
    evaluation: Dataset[Sample]


@dataclass(frozen=True)
class Loaders:
    train: DataLoader[Sample]
    validation: DataLoader[Sample]
    evaluation: DataLoader[Sample]


class _IndexedMNIST(Dataset[Sample]):
    """Keep the original MNIST index when an image moves into a subset."""

    def __init__(self, dataset: MNIST) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        image, target = self.dataset[index]
        return image, target, index


class _AugmentedTrainingSet(Dataset[Sample]):
    """Draw a fresh transform each time a training image is fetched."""

    def __init__(
        self, dataset: Dataset[Sample], condition: str, generator: torch.Generator
    ) -> None:
        self.dataset = dataset
        self.condition = condition
        self.generator = generator

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Sample:
        image, target, source_index = self.dataset[index]
        spec = sample_augmentation(self.condition, self.generator)
        return apply_transform(image, spec), target, source_index


def _load_mnist(data_dir: Path, *, train: bool) -> _IndexedMNIST:
    try:
        mnist = MNIST(data_dir, train=train, transform=ToTensor(), download=False)
    except RuntimeError as error:
        if not str(error).startswith("Dataset not found."):
            raise
        split_name = "training" if train else "test"
        raise RuntimeError(
            f"MNIST {split_name} files are missing from {data_dir.resolve()}. "
            "Run the MNIST setup command in README.md."
        ) from error
    return _IndexedMNIST(mnist)


def load_splits(data_dir: Path, *, smoke: bool = False) -> DatasetSplits:
    """Create the fixed partitions before any training condition is chosen."""
    original_train = _load_mnist(data_dir, train=True)
    split_generator = torch.Generator().manual_seed(SPLIT_SEED)
    indices = torch.randperm(len(original_train), generator=split_generator).tolist()
    validation_ids = indices[:5_000]
    train_ids = indices[5_000:]

    if smoke:
        return DatasetSplits(
            train=Subset(original_train, train_ids[:512]),
            validation=Subset(original_train, validation_ids[:128]),
            evaluation=Subset(original_train, validation_ids[128:256]),
        )

    return DatasetSplits(
        train=Subset(original_train, train_ids),
        validation=Subset(original_train, validation_ids),
        evaluation=_load_mnist(data_dir, train=False),
    )


def make_loaders(
    splits: DatasetSplits, *, condition: str, seed: int, batch_size: int = 128
) -> Loaders:
    """Shuffle training data and preserve the order of both clean splits."""
    order_generator = torch.Generator().manual_seed(seed + 1000)
    training_data = splits.train
    if condition != "baseline":
        augmentation_generator = torch.Generator().manual_seed(seed + 2000)
        training_data = _AugmentedTrainingSet(training_data, condition, augmentation_generator)

    return Loaders(
        train=DataLoader(
            training_data,
            batch_size=batch_size,
            shuffle=True,
            generator=order_generator,
            num_workers=0,
        ),
        validation=DataLoader(splits.validation, batch_size=batch_size, num_workers=0),
        evaluation=DataLoader(splits.evaluation, batch_size=batch_size, num_workers=0),
    )
