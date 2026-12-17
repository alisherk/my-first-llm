import unittest

from torch.utils.data import DataLoader

from src.pretraining.training_code.utils import create_validation_eval_loader


class ValidationSamplingTests(unittest.TestCase):
    def test_evenly_spaced_samples(self):
        loader = create_validation_eval_loader(
            DataLoader(range(100)), batch_size=2, sample_size=10
        )

        self.assertEqual(list(loader.dataset), list(range(5, 100, 10)))
        self.assertEqual(len(loader), 5)

    def test_sample_size_is_capped_at_dataset_size(self):
        loader = create_validation_eval_loader(DataLoader(range(3)), sample_size=10)

        self.assertEqual(list(loader.dataset), [0, 1, 2])

    def test_nonpositive_sample_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "sample_size must be positive"):
            create_validation_eval_loader(DataLoader(range(3)), sample_size=0)


if __name__ == "__main__":
    unittest.main()
