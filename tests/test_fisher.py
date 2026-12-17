import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from utils.fisher import compute_fisher


class TestFisher(unittest.TestCase):
    def test_per_example_squares_do_not_cancel_with_opposing_gradients(self):
        model = nn.Linear(1, 2, bias=False)
        with torch.no_grad():
            model.weight.zero_()
        model.train()
        loader = DataLoader(
            TensorDataset(
                torch.ones(2, 1),
                torch.tensor([0, 1]),
            ),
            batch_size=2,
        )

        fisher = compute_fisher(
            model,
            loader,
            torch.device("cpu"),
            chunk_size=2,
        )

        self.assertTrue((fisher["weight"] > 0).all().item())
        self.assertTrue(model.training)

    def test_empty_loader_is_rejected(self):
        model = nn.Linear(1, 2)
        loader = DataLoader(
            TensorDataset(
                torch.empty(0, 1),
                torch.empty(0, dtype=torch.long),
            ),
            batch_size=2,
        )

        with self.assertRaisesRegex(ValueError, "empty data loader"):
            compute_fisher(model, loader, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
