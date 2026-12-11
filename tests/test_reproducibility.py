"""Check the fixed MNIST splits, seeded loaders, and CNN output shape."""

from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PIL import Image
import torch

import data
import model
from transforms import apply_transform, sample_augmentation


class FakeMNIST:
    """Supply MNIST-shaped images without requiring the downloaded dataset."""

    def __init__(self, root, *, train, transform, download):
        self.size = 60_000 if train else 10_000
        self.transform = transform
        self.image = Image.new("L", (28, 28))
        self.image.putpixel((10, 12), 255)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        if not 0 <= index < self.size:
            raise IndexError(index)
        return self.transform(self.image), index % 10


class DataReproducibilityTests(unittest.TestCase):
    def test_full_splits_use_official_test_data_and_fixed_validation_ids(self):
        with patch("data.MNIST", side_effect=FakeMNIST, create=True) as mnist:
            full = data.load_splits(Path("data"))
            self.assertEqual(mnist.call_count, 2)
            self.assertEqual(
                [call.kwargs["train"] for call in mnist.call_args_list],
                [True, False],
            )
            self.assertTrue(all(not call.kwargs["download"] for call in mnist.call_args_list))
            smoke = data.load_splits(Path("data"), smoke=True)
            self.assertEqual(mnist.call_count, 3)
            self.assertTrue(mnist.call_args.kwargs["train"])

        self.assertEqual(
            (len(full.train), len(full.validation), len(full.evaluation)),
            (55_000, 5_000, 10_000),
        )
        self.assertEqual(
            (len(smoke.train), len(smoke.validation), len(smoke.evaluation)),
            (512, 128, 128),
        )
        train_ids = [sample[2] for sample in full.train]
        validation_ids = [sample[2] for sample in full.validation]
        self.assertEqual(set(train_ids + validation_ids), set(range(60_000)))
        self.assertTrue(set(train_ids).isdisjoint(validation_ids))
        self.assertEqual([sample[2] for sample in smoke.train], train_ids[:512])
        self.assertEqual([sample[2] for sample in smoke.validation], validation_ids[:128])
        self.assertEqual([sample[2] for sample in smoke.evaluation], validation_ids[128:256])
        self.assertEqual(full.evaluation[0][2], 0)
        self.assertEqual(full.evaluation[9_999][2], 9_999)

    def test_conditions_share_order_and_clean_validation_and_evaluation(self):
        with patch("data.MNIST", side_effect=FakeMNIST, create=True) as mnist:
            splits = data.load_splits(Path("data"), smoke=True)
            baseline = data.make_loaders(splits, condition="baseline", seed=11, batch_size=16)
            base_images, base_targets, base_ids = next(iter(baseline.train))

            self.assertEqual(base_images.shape, (16, 1, 28, 28))
            self.assertEqual(base_images.dtype, torch.float32)
            self.assertEqual((base_images.min().item(), base_images.max().item()), (0.0, 1.0))
            torch.testing.assert_close(base_targets, base_ids % 10)
            for condition in ("shift_aug", "rot_aug", "scale_aug"):
                with self.subTest(condition=condition):
                    loaders = data.make_loaders(splits, condition=condition, seed=11, batch_size=16)
                    images, targets, ids = next(iter(loaders.train))
                    torch.testing.assert_close(ids, base_ids)
                    torch.testing.assert_close(targets, base_targets)

                    generator = torch.Generator().manual_seed(2011)
                    expected = torch.stack([
                        apply_transform(image, sample_augmentation(condition, generator))
                        for image in base_images
                    ])
                    torch.testing.assert_close(images, expected, rtol=0, atol=0)
                    self.assertFalse(torch.equal(images, base_images))

                    for split_name in ("validation", "evaluation"):
                        loader = getattr(loaders, split_name)
                        expected_loader = getattr(baseline, split_name)
                        for batch, expected_batch in zip(loader, expected_loader, strict=True):
                            torch.testing.assert_close(batch, expected_batch, rtol=0, atol=0)

            self.assertEqual(mnist.call_count, 1)

    def test_same_run_seed_replays_training_batches(self):
        with patch("data.MNIST", side_effect=FakeMNIST, create=True):
            splits = data.load_splits(Path("data"), smoke=True)
        first = data.make_loaders(splits, condition="rot_aug", seed=22).train
        replay = data.make_loaders(splits, condition="rot_aug", seed=22).train

        for batch, replay_batch in islice(zip(first, replay, strict=True), 2):
            torch.testing.assert_close(batch, replay_batch, rtol=0, atol=0)

    def test_missing_data_error_points_to_setup(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "missing"
            with self.assertRaisesRegex(RuntimeError, r"README\.md") as error:
                data.load_splits(path, smoke=True)
            self.assertIn(str(path), str(error.exception))


class DigitCNNTests(unittest.TestCase):
    def test_two_images_produce_two_rows_of_ten_finite_logits(self):
        net = model.DigitCNN()
        with torch.no_grad():
            logits = net(torch.stack((torch.zeros(1, 28, 28), torch.ones(1, 28, 28))))

        self.assertEqual(logits.shape, (2, 10))
        self.assertTrue(torch.isfinite(logits).all().item())


"""Checkpoint Tests: make sure the same seed and condition give the same checkpoint, and that
    the checkpoint is tied to its run and cannot be loaded with a different seed or condition."""
class CheckpointReplayTests(unittest.TestCase):

    def _smoke_loaders(self, *, condition: str, seed: int):
        # Swap the real MNIST for FakeMNIST while loading,
        # so these tests run in seconds and don't need the downloaded dataset.
        with patch("data.MNIST", side_effect=FakeMNIST, create=True):
            # smoke=True: tiny subset (512 train / 128 validation / 128 evaluation images).
            splits = data.load_splits(Path("data"), smoke=True)
        return data.make_loaders(splits, condition=condition, seed=seed, batch_size=64)

    def test_same_seed_gives_identical_validation_selection_and_predictions(self):
        """Imported inside the test, so a problem in train.py/evaluate.py only breaks
            these tests, not every test in this file."""
        from evaluate import predict
        from train import load_checkpoint, train_one

        # TemporaryDirectory makes a throwaway folder that is deleted automatically
        # at the end of the `with` block, so the test doesn't leave checkpoint files behind.
        with TemporaryDirectory() as directory:
            first_path = Path(directory) / "first.pt"
            second_path = Path(directory) / "second.pt"

            # --- Train the same run twice: same condition, same seed (33), same settings ---
            # Fresh loaders each time, so the second run starts from the same random state
            # as the first, instead of carrying on from where the first left off.
            first_loaders = self._smoke_loaders(condition="baseline", seed=33)
            first_result = train_one(
                first_loaders.train,
                first_loaders.validation,
                condition="baseline",
                seed=33,
                epochs=1,
                learning_rate=0.001,
                checkpoint_path=first_path,
            )

            second_loaders = self._smoke_loaders(condition="baseline", seed=33)
            second_result = train_one(
                second_loaders.train,
                second_loaders.validation,
                condition="baseline",
                seed=33,
                epochs=1,
                learning_rate=0.001,
                checkpoint_path=second_path,   # saved to a different file, so we can compare the two
            )

            # --- Check 1: both runs picked the same checkpoint with the same validation score ---
            self.assertEqual(first_result.best_epoch, second_result.best_epoch)
            self.assertAlmostEqual(
                first_result.best_validation_accuracy_pct,
                second_result.best_validation_accuracy_pct,
            )

            # --- Check 2: the two saved models make exactly the same predictions ---
            # Reload both from disk, to also test that saving and loading don't change anything.
            first_model = load_checkpoint(first_path, condition="baseline", seed=33)
            second_model = load_checkpoint(second_path, condition="baseline", seed=33)

            # Both models predict on the same evaluation images.
            evaluation_loader = first_loaders.evaluation
            first_predictions = predict(first_model, evaluation_loader)
            second_predictions = predict(second_model, evaluation_loader)

            # Same images in the same order, and the same predicted digit for every image.
            # If this fails, results aren't reproducible, rerunning a seed would give different numbers.
            torch.testing.assert_close(first_predictions.ids, second_predictions.ids)
            torch.testing.assert_close(first_predictions.labels, second_predictions.labels)

    def test_checkpoint_rejects_wrong_condition_or_seed(self):
        from train import load_checkpoint, train_one

        with TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "checkpoint.pt"
            # Train and save one checkpoint for condition="baseline", seed=44.
            # We don't need its result, only the saved file.
            loaders = self._smoke_loaders(condition="baseline", seed=44)
            train_one(
                loaders.train,
                loaders.validation,
                condition="baseline",
                seed=44,
                epochs=1,
                learning_rate=0.001,
                checkpoint_path=checkpoint_path,
            )

            """"Loading it while asking for a different run must fail with a ValueError.
                This stops us from accidentally evaluating the wrong model (e.g. a mixed-up file name)."""
            # Right seed, wrong condition:
            with self.assertRaises(ValueError):
                load_checkpoint(checkpoint_path, condition="shift_aug", seed=44)
            # Right condition, wrong seed:
            with self.assertRaises(ValueError):
                load_checkpoint(checkpoint_path, condition="baseline", seed=45)

            # The correctly tagged reload still works.
            load_checkpoint(checkpoint_path, condition="baseline", seed=44)
            