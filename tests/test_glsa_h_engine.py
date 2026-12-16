"""Unit tests for the canonical GLSA_H_Engine implementation."""

import unittest

import torch
import torch.nn as nn

from optimizers.glsa_h import GLSA_H_Engine


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2, bias=False)
        self.frozen = nn.Parameter(torch.tensor([3.0]), requires_grad=False)

        with torch.no_grad():
            self.fc.weight.copy_(
                torch.tensor([[0.2, -0.1], [-0.3, 0.4]])
            )

    def forward(self, inputs):
        return self.fc(inputs)


class TestGLSAHEngine(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = TinyModel()
        self.fisher = {
            name: torch.zeros_like(parameter)
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }
        self.theta_star = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }
        self.engine = GLSA_H_Engine(
            model=self.model,
            fisher=self.fisher,
            theta_star=self.theta_star,
            lr_init=1e-4,
            beta_eta=1e-5,
            beta_m=0.9,
            alpha_init=0.618,
            cf_weight=2.0,
            eps_min=1e-5,
            eps_max=1e-2,
            k_decay=0.5,
        )
        self.inputs = torch.tensor([[1.0, 0.5], [-0.5, 1.0]])
        self.targets = torch.tensor([0, 1])

    def test_train_step_returns_finite_loss(self):
        loss = self.engine.train_step(self.inputs, self.targets)
        self.assertTrue(torch.isfinite(torch.tensor(loss)).item())

    def test_zero_fisher_and_zero_prior_do_not_create_nan(self):
        self.engine.train_step(self.inputs, self.targets)
        for parameter in self.model.parameters():
            self.assertTrue(torch.isfinite(parameter).all().item())

    def test_trainable_parameters_are_updated(self):
        before = self.model.fc.weight.detach().clone()
        self.engine.train_step(self.inputs, self.targets)
        after = self.model.fc.weight.detach()
        self.assertFalse(torch.equal(before, after))

    def test_frozen_parameter_is_not_updated(self):
        before = self.model.frozen.detach().clone()
        self.engine.train_step(self.inputs, self.targets)
        self.assertTrue(torch.equal(before, self.model.frozen.detach()))

    def test_epoch_counter_advances(self):
        self.assertEqual(self.engine.current_epoch, 0)
        self.engine.update_epoch()
        self.assertEqual(self.engine.current_epoch, 1)


if __name__ == "__main__":
    unittest.main()
