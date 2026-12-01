import importlib.util
import unittest

ML_AVAILABLE = all(importlib.util.find_spec(name) for name in ("numpy", "sklearn"))
if ML_AVAILABLE:
    import numpy as np
    from portfolio_lab import income_cascade as income


@unittest.skipUnless(ML_AVAILABLE, "Install requirements-ml.txt for income model tests")
class IncomeCascadeTest(unittest.TestCase):
    def test_wmae_respects_weights_and_rejects_misaligned_arrays(self):
        self.assertEqual(income.wmae([10, 20], [8, 14], [1, 3]), 5.0)
        with self.assertRaises(ValueError):
            income.wmae([10, 20], [8], [1, 3])

    def test_hard_route_uses_probabilities_only(self):
        prediction = income.hard_route(np.array([.2, .6, .5]), np.array([10, 10, 10]),
                                       np.array([99, 99, 99]), .5)
        np.testing.assert_array_equal(prediction, [10, 99, 99])

    def test_months_are_disjoint(self):
        train, val, test = income.chronological_split(income.generate(rows_per_month=100))
        self.assertEqual((len(train), len(val), len(test)), (800, 200, 200))
        self.assertLess(train.month.max(), val.month.min())
        self.assertLess(val.month.max(), test.month.min())

    def test_threshold_is_selected_by_validation_wmae(self):
        validation = income.Sample(np.zeros((3, 7)), np.array([10, 100, 100]), np.ones(3), np.full(3, 9))
        cutoff, losses = income.choose_threshold(validation, np.array([.2, .35, .7]),
                                                 np.full(3, 10), np.full(3, 100))
        self.assertEqual(cutoff, .35)
        self.assertEqual(losses[cutoff], 0)
        self.assertGreater(losses[.5], 0)


if __name__ == "__main__":
    unittest.main()
