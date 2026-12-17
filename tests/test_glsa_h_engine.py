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

    def test_learning_rate_tracks_gradient_alignment(self):
        initial_lr = self.engine.lr
        self.engine._adapt_learning_rate(1.0)
        self.assertGreater(self.engine.lr, initial_lr)

        aligned_lr = self.engine.lr
        self.engine._adapt_learning_rate(-1.0)
        self.assertLess(self.engine.lr, aligned_lr)

    def test_learning_rate_normalizes_by_trainable_parameters(self):
        self.engine.lr = 1e-4
        self.engine.beta_eta = 1e-4
        self.engine._adapt_learning_rate(4.0)
        self.assertAlmostEqual(self.engine.lr, 2e-4)

    def test_fixed_learning_rate_ablation_keeps_learning_rate_constant(self):
        engine = GLSA_H_Engine(
            model=self.model,
            fisher=self.fisher,
            theta_star=self.theta_star,
            lr_init=1e-4,
            beta_eta=1e3,
            adapt_learning_rate=False,
        )
        engine.train_step(self.inputs, self.targets)
        engine.train_step(self.inputs, self.targets)
        self.assertEqual(engine.lr, 1e-4)

    def test_missing_fisher_entry_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing Fisher"):
            GLSA_H_Engine(
                model=self.model,
                fisher={},
                theta_star=self.theta_star,
            )
        with self.assertRaisesRegex(ValueError, "Missing anchor"):
            GLSA_H_Engine(
                model=self.model,
                fisher=self.fisher,
                theta_star={},
            )

    def test_zero_fisher_does_not_scale_task_gradient_by_jitter(self):
        model = TinyModel()
        fisher = {
            "fc.weight": torch.zeros_like(model.fc.weight),
        }
        anchor = {
            "fc.weight": model.fc.weight.detach().clone(),
        }
        engine = GLSA_H_Engine(
            model=model,
            fisher=fisher,
            theta_star=anchor,
            lr_init=1e-4,
            beta_m=0.0,
            alpha_init=0.1,
            eps_min=1e-5,
            eps_max=1e-5,
        )
        inputs = self.inputs * 0.01
        targets = self.targets

        loss = nn.CrossEntropyLoss()(model(inputs), targets)
        expected_gradient = torch.autograd.grad(
            loss,
            model.fc.weight,
        )[0]
        before = model.fc.weight.detach().clone()
        engine.train_step(inputs, targets)
        expected = before - engine.lr * 0.9 * expected_gradient

        torch.testing.assert_close(model.fc.weight, expected)
        self.assertEqual(engine.last_clip_fraction["fc.weight"], 0.0)


if __name__ == "__main__":
    unittest.main()
