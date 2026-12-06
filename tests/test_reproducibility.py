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
