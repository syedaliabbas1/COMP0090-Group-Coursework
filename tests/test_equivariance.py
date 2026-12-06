"""Check translation equivariance of stride-1 convolution and its boundaries."""

import unittest

import torch
from torch.nn import functional as F


class TranslationEquivarianceTests(unittest.TestCase):
    def test_circular_stride_one_convolution_commutes_with_shift(self):
        signal = torch.tensor([[[1.0, 0.0, 3.0, -1.0, 2.0, 4.0, 0.0, 5.0]]])
        kernel = torch.tensor([[[1.0, -2.0, 0.5]]])

        def convolve(values):
            padded = F.pad(values, (1, 1), mode="circular")
            return F.conv1d(padded, kernel, stride=1)

        # Compare the two operation orders
        features = convolve(signal)
        for offset in (-2, -1, 1, 2):
            with self.subTest(offset=offset):
                shift_then_conv = convolve(torch.roll(signal, offset, dims=-1))
                conv_then_shift = torch.roll(features, offset, dims=-1)
                torch.testing.assert_close(
                    shift_then_conv, conv_then_shift, rtol=0.0, atol=1e-6
                )

    def test_zero_boundary_changes_the_result(self):
        signal = torch.tensor([[[1.0, 0.0, 0.0, 0.0]]])
        kernel = torch.ones((1, 1, 3))

        shifted_signal = F.pad(signal[..., :-1], (1, 0), value=0.0)
        shift_then_conv = F.conv1d(shifted_signal, kernel, padding=1)

        features = F.conv1d(signal, kernel, padding=1)
        conv_then_shift = F.pad(features[..., :-1], (1, 0), value=0.0)

        self.assertEqual(shift_then_conv.flatten().tolist(), [1.0, 1.0, 1.0, 0.0])
        self.assertEqual(conv_then_shift.flatten().tolist(), [0.0, 1.0, 1.0, 0.0])
        self.assertFalse(torch.equal(shift_then_conv, conv_then_shift))