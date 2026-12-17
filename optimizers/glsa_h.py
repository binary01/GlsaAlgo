import numpy as np
import torch
import torch.nn as nn
from torch.optim import Optimizer


class GLSA_H_Engine:
    """
    Canonical GLSA-H training engine.

    Includes decaying jitter, hypergradient learning-rate adaptation,
    momentum updates, conflict factor scaling, and clipped updates.
    """

    def __init__(
        self,
        model,
        fisher,
        theta_star,
        lr_init=1e-4,
        beta_eta=1e-5,
        beta_m=0.9,
        alpha_init=0.618,
        cf_weight=2.0,
        eps_min=1e-5,
        eps_max=1e-2,
        k_decay=0.5,
        adapt_learning_rate=True,
        adaptive_conflict=True,
        precondition_anchor=True,
    ):
        trainable_parameters = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        if not trainable_parameters:
            raise ValueError("GLSA-H requires at least one trainable parameter.")

        missing_fisher = set(trainable_parameters) - set(fisher)
        missing_anchor = set(trainable_parameters) - set(theta_star)
        if missing_fisher:
            raise ValueError(
                f"Missing Fisher tensors for: {sorted(missing_fisher)}"
            )
        if missing_anchor:
            raise ValueError(
                f"Missing anchor tensors for: {sorted(missing_anchor)}"
            )

        validated_fisher = {}
        validated_anchor = {}
        for name, parameter in trainable_parameters.items():
            fisher_tensor = fisher[name]
            anchor_tensor = theta_star[name]
            for label, tensor in (
                ("Fisher", fisher_tensor),
                ("anchor", anchor_tensor),
            ):
                if not torch.is_tensor(tensor):
                    raise TypeError(f"{label} for {name} must be a tensor.")
                if tensor.shape != parameter.shape:
                    raise ValueError(
                        f"{label} shape for {name} does not match the parameter."
                    )
                if tensor.device != parameter.device:
                    raise ValueError(
                        f"{label} for {name} must be on {parameter.device}."
                    )
                if tensor.dtype != parameter.dtype:
                    raise ValueError(
                        f"{label} for {name} must have dtype {parameter.dtype}."
                    )
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"{label} for {name} must be finite.")
            if (fisher_tensor < 0).any():
                raise ValueError(f"Fisher values for {name} must be nonnegative.")

            validated_fisher[name] = fisher_tensor.detach().clone()
            validated_anchor[name] = anchor_tensor.detach().clone()

        self.model = model
        self.fisher = validated_fisher
        self.theta_star = validated_anchor
        self.criterion = nn.CrossEntropyLoss()
        self.trainable_parameter_count = sum(
            parameter.numel()
            for parameter in trainable_parameters.values()
        )

        self.lr = lr_init
        self.beta_eta = beta_eta
        self.beta_m = beta_m
        self.alpha = alpha_init
        self.cf_weight = cf_weight
        self.adapt_learning_rate = adapt_learning_rate
        self.adaptive_conflict = adaptive_conflict
        self.precondition_anchor = precondition_anchor

        device = next(model.parameters()).device

        self.momentum = {
            name: torch.zeros_like(parameter, device=device)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        self.prev_g = {
            name: torch.zeros_like(parameter, device=device)
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }

        self.current_epoch = 0
        self.eps_max = eps_max
        self.eps_min = eps_min
        self.k_decay = k_decay
        self.last_clip_fraction = {}

    def _adapt_learning_rate(self, dot_product):
        self.lr = float(
            np.clip(
                self.lr
                + self.beta_eta
                * (dot_product / (self.trainable_parameter_count + 1e-8)),
                1e-6,
                5e-4,
            )
        )

    def train_step(self, inputs, targets):
        """Perform one GLSA-H training update."""
        self.model.train()

        device = next(self.model.parameters()).device
        inputs = inputs.to(device)
        targets = targets.to(device)

        outputs = self.model(inputs)
        data_loss = self.criterion(outputs, targets)

        self.model.zero_grad()
        data_loss.backward()

        data_gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad and parameter.grad is not None
        }

        # 1. Hypergradient learning-rate adaptation.
        dot_product = sum(
            (
                data_gradients[name] * self.prev_g[name]
            ).sum().item()
            for name in data_gradients
            if name in self.prev_g
        )

        if self.adapt_learning_rate:
            self._adapt_learning_rate(dot_product)

        for name in data_gradients:
            self.prev_g[name] = data_gradients[name].clone()

        # 2. Decaying numerical jitter.
        jitter = self.eps_min + (
            self.eps_max - self.eps_min
        ) * np.exp(-self.k_decay * self.current_epoch)

        # 3. GLSA-H update.
        with torch.no_grad():
            self.last_clip_fraction = {}
            for name, parameter in self.model.named_parameters():
                if (
                    not parameter.requires_grad
                    or name not in data_gradients
                ):
                    continue

                momentum = self.momentum[name]
                momentum.mul_(self.beta_m).add_(
                    data_gradients[name],
                    alpha=1.0 - self.beta_m,
                )

                prior_gradient = self.fisher[name] * (
                    parameter.detach() - self.theta_star[name]
                )

                momentum_vector = momentum.view(-1)
                prior_vector = prior_gradient.view(-1)

                momentum_norm = torch.linalg.vector_norm(momentum_vector)
                prior_norm = torch.linalg.vector_norm(prior_vector)
                if (
                    self.adaptive_conflict
                    and momentum_norm > 1e-12
                    and prior_norm > 1e-12
                ):
                    cosine_similarity = torch.dot(
                        momentum_vector,
                        prior_vector,
                    ) / (momentum_norm * prior_norm)
                    conflict_factor = float(
                        torch.clamp(
                            (1.0 - cosine_similarity) / 2.0,
                            0.0,
                            1.0,
                        )
                    )
                else:
                    conflict_factor = 0.0

                if self.adaptive_conflict:
                    layer_alpha = float(
                        np.clip(
                            self.alpha
                            * (1.0 + conflict_factor * self.cf_weight),
                            0.1,
                            0.95,
                        )
                    )
                else:
                    layer_alpha = self.alpha

                if self.precondition_anchor:
                    prior_step = prior_gradient / (
                        self.fisher[name] + jitter
                    )
                else:
                    prior_step = prior_gradient
                direction = (
                    (1.0 - layer_alpha) * momentum
                    + layer_alpha * prior_step
                )

                self.last_clip_fraction[name] = (
                    (direction.abs() >= 0.01).float().mean().item()
                )
                clipped_step = torch.clamp(
                    direction,
                    -0.01,
                    0.01,
                )

                parameter.sub_(self.lr * clipped_step)

        return data_loss.item()

    def update_epoch(self):
        """Advance the decaying-jitter epoch counter."""
        self.current_epoch += 1


class GLSA_H(Optimizer):
    """Legacy optimizer variant; not equivalent to GLSA_H_Engine.

    Kept for backwards compatibility. The experiment in main.py uses
    GLSA_H_Engine, which is the canonical implementation.
    """

    def __init__(
        self,
        params,
        lr=1e-3,
        alpha_base=1.0,
        alpha_min=0.1,
        alpha_max=5.0,
        w_cf=2.0,
        beta_m=0.9,
        eps=1e-5,
        delta_clip=0.1,
    ):
        defaults = {
            "lr": lr,
            "alpha_base": alpha_base,
            "alpha_min": alpha_min,
            "alpha_max": alpha_max,
            "w_cf": w_cf,
            "beta_m": beta_m,
            "eps": eps,
            "delta_clip": delta_clip,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def set_anchor_and_fisher(self, fisher_dict):
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter in fisher_dict:
                    state = self.state[parameter]
                    state["theta_star"] = parameter.detach().clone()
                    state["fisher"] = fisher_dict[parameter].detach().clone()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None

        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            alpha_base = group["alpha_base"]
            alpha_min = group["alpha_min"]
            alpha_max = group["alpha_max"]
            w_cf = group["w_cf"]
            beta_m = group["beta_m"]
            eps = group["eps"]
            delta_clip = group["delta_clip"]

            for parameter in group["params"]:
                if parameter.grad is None:
                    continue

                grad_data = parameter.grad
                state = self.state[parameter]

                if "momentum" not in state:
                    state["momentum"] = torch.zeros_like(parameter)

                momentum = state["momentum"]

                if "theta_star" not in state or "fisher" not in state:
                    momentum.mul_(beta_m).add_(
                        grad_data,
                        alpha=1.0 - beta_m,
                    )
                    parameter.add_(momentum, alpha=-lr)
                    continue

                momentum.mul_(beta_m).add_(
                    grad_data,
                    alpha=1.0 - beta_m,
                )

                theta_star = state["theta_star"]
                fisher = state["fisher"]
                grad_prior = fisher * (parameter - theta_star)

                momentum_norm = torch.linalg.vector_norm(momentum)
                prior_norm = torch.linalg.vector_norm(grad_prior)

                if prior_norm > 0 and momentum_norm > 0:
                    grad_prior = grad_prior * (
                        momentum_norm / (prior_norm + eps)
                    )

                cosine = torch.dot(
                    momentum.view(-1),
                    grad_prior.view(-1),
                ) / (
                    torch.linalg.vector_norm(momentum)
                    * torch.linalg.vector_norm(grad_prior)
                    + eps
                )

                cf = torch.clamp((1.0 - cosine) / 2.0, 0.0, 1.0)
                alpha = torch.clamp(
                    alpha_base * (1.0 + w_cf * cf),
                    alpha_min,
                    alpha_max,
                )

                direction = (
                    (1.0 - alpha) * momentum
                    + alpha * grad_prior
                )
                delta_theta = torch.clamp(
                    direction,
                    -delta_clip,
                    delta_clip,
                )

                parameter.add_(delta_theta, alpha=-lr)

        return loss