"""Check global averaging and fixed-stride max pooling under circular shifts."""

import unittest

import torch
from torch.nn import functional as F


class PoolingTests(unittest.TestCase):
    def test_global_average_invariant_under_wrap(self):
        signal = torch.tensor([[[0.0, 1.0, 2.0, 0.0]]])
        original_mean = signal.mean().item()
        self.assertEqual(original_mean, 0.75)

        for offset in (1, 2):
            with self.subTest(offset=offset):
                shifted = torch.roll(signal, offset, dims=-1)
                self.assertEqual(shifted.mean().item(), original_mean)

    def test_stride_two_pooling_depends_on_shift_alignment(self):
        signal = torch.tensor([[[0.0, 1.0, 2.0, 0.0]]])
        shifted_one = torch.roll(signal, 1, dims=-1)
        shifted_two = torch.roll(signal, 2, dims=-1)

        original = F.max_pool1d(signal, kernel_size=2, stride=2)
        pooled_one = F.max_pool1d(shifted_one, kernel_size=2, stride=2)
        pooled_two = F.max_pool1d(shifted_two, kernel_size=2, stride=2)

        self.assertEqual(original.flatten().tolist(), [1.0, 2.0])
        self.assertEqual(pooled_one.flatten().tolist(), [0.0, 2.0])
        self.assertEqual(pooled_two.flatten().tolist(), [2.0, 1.0])
        self.assertTrue(torch.equal(pooled_two, torch.roll(original, 1, dims=-1)))