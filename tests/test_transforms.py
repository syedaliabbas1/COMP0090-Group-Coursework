"""Check spatial transforms used for training and evaluation."""

import unittest

import torch

from transforms import TransformSpec, apply_transform, sample_augmentation


class TranslationTests(unittest.TestCase):
    def test_identity_keeps_pixel_values(self):
        image = torch.zeros((1, 4, 4))
        image[0, 1, 1] = 0.5

        actual = apply_transform(image, TransformSpec())

        self.assertTrue(torch.equal(actual, image))

    def test_integer_shift_moves_pixel_in_each_direction(self):
        image = torch.zeros((1, 4, 4))
        image[0, 1, 1] = 1.0

        cases = (
            (2, 0, 1, 3),    # Right
            (-1, 0, 1, 0),   # Left
            (0, 2, 3, 1),    # Down
            (0, -1, 0, 1),   # Up
            (-1, 2, 3, 0),   # Down and left
        )
        for dx, dy, expected_row, expected_column in cases:
            with self.subTest(dx=dx, dy=dy):
                expected = torch.zeros_like(image)
                expected[0, expected_row, expected_column] = 1.0
                actual = apply_transform(image, TransformSpec(dx=dx, dy=dy))
                self.assertTrue(torch.equal(actual, expected))

    def test_shift_drops_edge_pixel_and_preserves_input(self):
        image = torch.zeros((1, 4, 4))
        image[0, 1, 1] = 0.5
        image[0, 1, 3] = 1.0
        original = image.clone()
        expected = torch.zeros_like(image)
        expected[0, 1, 2] = 0.5

        actual = apply_transform(image, TransformSpec(dx=1))

        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(image, original))

    def test_shift_entirely_off_canvas_returns_zeros(self):
        image = torch.ones((1, 4, 4))

        for spec in (TransformSpec(dx=4), TransformSpec(dy=-4)):
            with self.subTest(spec=spec):
                actual = apply_transform(image, spec)
                self.assertTrue(torch.equal(actual, torch.zeros_like(image)))

    def test_batch_matches_shifting_each_image_separately(self):
        first = torch.zeros((1, 4, 4), dtype=torch.float64)
        second = torch.zeros_like(first)
        first[0, 1, 1] = 1.0
        second[0, 2, 2] = 0.5
        spec = TransformSpec(dx=-1, dy=1)

        actual = apply_transform(torch.stack((first, second)), spec)
        expected = torch.stack(
            (apply_transform(first, spec), apply_transform(second, spec))
        )

        self.assertTrue(torch.equal(actual, expected))
        self.assertEqual(actual.dtype, first.dtype)

class QuarterTurnTests(unittest.TestCase):
    def test_quarter_turn_moves_pixel_in_the_expected_direction(self):
        image = torch.zeros((1, 3, 3))
        image[0, 0, 1] = 1.0

        for angle, column in ((90.0, 0), (-90.0, 2)):
            with self.subTest(angle=angle):
                expected = torch.zeros_like(image)
                expected[0, 1, column] = 1.0

                actual = apply_transform(image, TransformSpec(angle_deg=angle))

                self.assertTrue(torch.equal(actual, expected))

    def test_rotation_happens_before_translation(self):
        image = torch.zeros((1, 3, 3))
        image[0, 0, 1] = 1.0
        expected = torch.zeros_like(image)
        expected[0, 1, 1] = 1.0

        actual = apply_transform(image, TransformSpec(dx=1, angle_deg=90.0))

        self.assertTrue(torch.equal(actual, expected))

class AffineTransformTests(unittest.TestCase):
    def test_arbitrary_rotation_moves_pixel_in_the_expected_direction(self):
        image = torch.zeros((1, 7, 7))
        image[0, 1, 3] = 1.0

        for angle, column in ((37.0, 2), (-37.0, 4), (397.0, 2), (-397.0, 4)):
            with self.subTest(angle=angle):
                expected = torch.zeros_like(image)
                expected[0, 1, column] = 1.0
                spec = TransformSpec(angle_deg=angle, interpolation="nearest")

                actual = apply_transform(image, spec)

                self.assertTrue(torch.equal(actual, expected))

    def test_scale_zoom_in_moves_pixel_away_from_center(self):
        image = torch.zeros((1, 5, 5))
        image[0, 2, 3] = 1.0
        expected = torch.tensor([[
            [0.0, 0.0, 0.0, 0.00, 0.0],
            [0.0, 0.0, 0.0, 0.25, 0.5],
            [0.0, 0.0, 0.0, 0.50, 1.0],
            [0.0, 0.0, 0.0, 0.25, 0.5],
            [0.0, 0.0, 0.0, 0.00, 0.0],
        ]])

        actual = apply_transform(image, TransformSpec(scale=2.0))

        torch.testing.assert_close(actual, expected, rtol=0.0, atol=1e-6)

    def test_interpolation_changes_values_at_the_same_angle(self):
        image = torch.zeros((1, 7, 7))
        image[0, 1, 3] = 1.0

        nearest = apply_transform(
            image, TransformSpec(angle_deg=37.0, interpolation="nearest")
        )
        bilinear = apply_transform(
            image, TransformSpec(angle_deg=37.0, interpolation="bilinear")
        )

        self.assertFalse(torch.equal(nearest, bilinear))
        self.assertTrue(((bilinear > 0) & (bilinear < 1)).any().item())

    def test_affine_batch_matches_individual_images(self):
        first = torch.zeros((1, 7, 7), dtype=torch.float64)
        second = torch.zeros_like(first)
        first[0, 1, 3] = 1.0
        second[0, 3, 4] = 0.5
        images = torch.stack((first, second))
        original = images.clone()
        spec = TransformSpec(angle_deg=-37.0, scale=1.1)

        actual = apply_transform(images, spec)
        expected = torch.stack(
            (apply_transform(first, spec), apply_transform(second, spec))
        )

        self.assertEqual(actual.shape, images.shape)
        self.assertEqual(actual.dtype, images.dtype)
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.equal(images, original))
        self.assertGreaterEqual(actual.min().item(), 0.0)
        self.assertLessEqual(actual.max().item(), 1.0)

    def test_invalid_geometry_settings_raise_value_error(self):
        invalid_settings = (
            {"angle_deg": float("nan")},
            {"angle_deg": float("inf")},
            {"scale": 0.0},
            {"scale": -1.0},
            {"scale": float("nan")},
            {"scale": float("inf")},
            {"interpolation": "bicubic"},
        )
        for settings in invalid_settings:
            with self.subTest(settings=settings):
                with self.assertRaises(ValueError):
                    TransformSpec(**settings)

class SampleAugmentationTests(unittest.TestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(7)

    def test_baseline_returns_identity(self):
        for _ in range(5):
            spec = sample_augmentation("baseline", self.generator)
            self.assertEqual(spec, TransformSpec())

    def test_shift_augmentation_draws_whole_pixel_shifts(self):
        for _ in range(20):
            spec = sample_augmentation("shift_aug", self.generator)
            self.assertIsInstance(spec.dx, int)
            self.assertIsInstance(spec.dy, int)
            self.assertIn(spec.dx, range(-2, 3))
            self.assertIn(spec.dy, range(-2, 3))
            self.assertEqual(spec.angle_deg, 0.0)
            self.assertEqual(spec.scale, 1.0)

    def test_rotation_augmentation_only_changes_angle(self):
        for _ in range(20):
            spec = sample_augmentation("rot_aug", self.generator)
            self.assertTrue(-15.0 <= spec.angle_deg <= 15.0)
            self.assertEqual(spec.scale, 1.0)
            self.assertEqual((spec.dx, spec.dy), (0, 0))

    def test_scale_augmentation_only_changes_scale(self):
        for _ in range(20):
            spec = sample_augmentation("scale_aug", self.generator)
            self.assertTrue(0.90 <= spec.scale <= 1.10)
            self.assertEqual(spec.angle_deg, 0.0)
            self.assertEqual((spec.dx, spec.dy), (0, 0))

    def test_same_seed_repeats_the_sequence(self):
        for condition in ("shift_aug", "rot_aug", "scale_aug"):
            with self.subTest(condition=condition):
                first = torch.Generator().manual_seed(7)
                second = torch.Generator().manual_seed(7)
                first_specs = [sample_augmentation(condition, first) for _ in range(20)]
                second_specs = [sample_augmentation(condition, second) for _ in range(20)]

                self.assertEqual(first_specs, second_specs)
                self.assertGreater(len(set(first_specs)), 1)

    def test_unknown_condition_raises_value_error(self):
        with self.assertRaises(ValueError):
            sample_augmentation("unknown", self.generator)