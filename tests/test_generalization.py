import unittest
from project.generalization import aggregate, select_indices, shifted_targets


class GeneralizationTests(unittest.TestCase):
    def test_prompt_mask_is_shifted_with_targets(self):
        x, y = shifted_targets([10, 20, 30, 40, 50], [0, 0, 0, 1, 1])
        self.assertEqual(x, [10, 20, 30, 40])
        self.assertEqual(y, [-1, -1, 40, 50])

    def test_token_weighting_not_mean_of_sequence_losses(self):
        result = aggregate([
            dict(supervised_tokens=1, nll_sum=4., truncated=False),
            dict(supervised_tokens=3, nll_sum=3., truncated=True)])
        self.assertAlmostEqual(result['nll_nats_per_token'], 1.75)
        self.assertEqual(result['truncated_examples'], 1)

    def test_sampling_small_heldout_is_unique_and_repeatable(self):
        self.assertEqual(select_indices(3, 64, 1274), [0, 1, 2])
        self.assertEqual(select_indices(100, 8, 1274), select_indices(100, 8, 1274))
        with self.assertRaises(ValueError):
            select_indices(0, 8, 1274)

    def test_empty_supervision_fails_instead_of_reporting_zero(self):
        with self.assertRaises(ValueError):
            aggregate([dict(supervised_tokens=0, nll_sum=0, truncated=False)])
