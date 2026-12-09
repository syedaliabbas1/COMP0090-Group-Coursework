"""Check accuracy, drop, and agreement scoring for paired predictions."""

# How to run these tests (from the coursework folder):
#   .\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_evaluate.py" -v
# Each method whose name starts with "test_" is run automatically and reports ok / FAIL / ERROR.

import unittest    # Python's built-in testing framework

import torch
from torch.utils.data import DataLoader, TensorDataset
# TensorDataset wraps ready-made tensors as a dataset, so we can test with
# a few fake images instead of loading real MNIST.

from evaluate import Predictions, predict, score_pair   # the code being tested
from model import DigitCNN

def _predictions(ids, targets, labels) -> Predictions:
    """Helper: build a Predictions record from plain Python lists, to keep the tests short."""
    return Predictions(
        ids=torch.tensor(ids, dtype=torch.long),           # long = integer tensor
        targets=torch.tensor(targets, dtype=torch.long),
        labels=torch.tensor(labels, dtype=torch.long),
    )

# Tests for score_pair(): are the metrics calculated correctly,
# and does it refuse to compare records that don't match?
class ScorePairTests(unittest.TestCase):
    def test_matches_the_worked_example(self):
        """A small example worked out by hand, to check every metric gives the right number."""
        # labels (targets) = [2, 1, 0]; clean predictions = [2, 1, 1]; transformed = [1, 1, 0]
        # Arguments are: ids, true digits (targets), predicted digits (labels).
        clean = _predictions([0, 1, 2], [2, 1, 0], [2, 1, 1])
        transformed = _predictions([0, 1, 2], [2, 1, 0], [1, 1, 0])

        result = score_pair(clean, transformed)

        """Working it out by hand, image by image:
            image 0: target 2, clean 2 (right), transformed 1 (wrong), predictions differ
            image 1: target 1, clean 1 (right), transformed 1 (right), predictions same
            image 2: target 0, clean 1 (wrong), transformed 0 (right), predictions differ"""
        self.assertEqual(result["n"], 3)
        # clean: 2 out of 3 right = 66.67%
        self.assertAlmostEqual(result["clean_accuracy_pct"], 200.0 / 3.0)
        # transformed: also 2 out of 3 right = 66.67%
        self.assertAlmostEqual(result["accuracy_pct"], 200.0 / 3.0)
        # same accuracy, so the drop is 0
        self.assertAlmostEqual(result["drop_pp"], 0.0)
        # only image 1 got the same prediction both times: 1 out of 3 = 33.33%.
        # Shows that agreement is NOT the same as accuracy: equal accuracy, but low agreement.
        self.assertAlmostEqual(result["agreement_pct"], 100.0 / 3.0)
        # assertAlmostEqual (not assertEqual) because decimals like 66.666... can't be stored exactly.

    def test_handles_empty_predictions_explicitly(self):
        """With no images, score_pair should return NaN instead of crashing (dividing by zero)."""
        empty = _predictions([], [], [])
        result = score_pair(empty, empty)
        self.assertEqual(result["n"], 0)
        # NaN is the only value that is not equal to itself, so `v != v` is True only for NaN.
        # This checks that every float in the result is NaN.
        self.assertTrue(all(v != v for v in result.values() if isinstance(v, float)))  # NaNs

    """The next three tests check the safety checks: each one passes in a mismatched
        record and expects score_pair to raise a ValueError.
        `with self.assertRaises(ValueError):` means "this test passes only if the code
        inside raises a ValueError"."""

    def test_rejects_reordered_ids(self):
        """Same images but in a different order: must be rejected, or the pairing would be wrong."""
        clean = _predictions([0, 1, 2], [2, 1, 0], [2, 1, 1])
        reordered = _predictions([0, 2, 1], [2, 0, 1], [2, 1, 1])   # images 1 and 2 swapped

        with self.assertRaises(ValueError):
            score_pair(clean, reordered)

    def test_rejects_mismatched_targets_for_the_same_ids(self):
        """Same ids but a different true digit for one of them: must be rejected."""
        clean = _predictions([0, 1, 2], [2, 1, 0], [2, 1, 1])
        wrong_targets = _predictions([0, 1, 2], [2, 1, 9], [2, 1, 1])   # image 2: target 0 vs 9

        with self.assertRaises(ValueError):
            score_pair(clean, wrong_targets)

    def test_rejects_mismatched_counts(self):
        """Different numbers of images (3 vs 2): must be rejected."""
        clean = _predictions([0, 1, 2], [2, 1, 0], [2, 1, 1])
        shorter = _predictions([0, 1], [2, 1], [2, 1])

        with self.assertRaises(ValueError):
            score_pair(clean, shorter)


# Tests for predict(): does it join the per-batch results correctly?
class PredictTests(unittest.TestCase):
    def test_uneven_batches_match_a_single_batch(self):
        """The batch size should not change the results.

        If the joining of batches were buggy (e.g. losing the last, smaller batch,
        or mixing up the order), the two runs below would give different results.
        """
        
        # fixed seed so the model and fake images are the same every run
        torch.manual_seed(0)              
        model = DigitCNN()
        # 3 random fake "images" (batch, channel, height, width)             
        images = torch.rand(3, 1, 28, 28) 
        targets = torch.tensor([0, 1, 2])
        ids = torch.tensor([10, 11, 12])
        # Same (image, target, id) format as our real MNIST loaders, so predict() can use it.
        dataset = TensorDataset(images, targets, ids)

        # The same 3 images, loaded two different ways.
        single_batch = DataLoader(dataset, batch_size=3)
        uneven_batches = DataLoader(dataset, batch_size=2)

        single_result = predict(model, single_batch)
        uneven_result = predict(model, uneven_batches)

        # Both ways must give identical ids, targets and predictions, in the same order.
        self.assertTrue(torch.equal(single_result.ids, uneven_result.ids))
        self.assertTrue(torch.equal(single_result.targets, uneven_result.targets))
        self.assertTrue(torch.equal(single_result.labels, uneven_result.labels))

if __name__ == "__main__":
    unittest.main()
