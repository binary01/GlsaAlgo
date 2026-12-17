"""Self-contained GLSA-H experiment runner for Kaggle notebooks."""

import copy
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as functional
import torch.optim as optim
import torchvision
from torch.func import functional_call, grad, vmap
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


# Final evaluation: settings selected using seed 7 validation results.
SEEDS = [7, 17, 27, 37, 47]
VALIDATION_FRACTION = 0.1
CF_WEIGHT = 0.0
ALPHA_INIT_CANDIDATES = [0.25]
LR_T2_CANDIDATES = [5e-4]
ALGORITHMS = [
    "finetune",
    "fisher_anchor",
    "glsa_h_no_precondition",
    "glsa_h_fixed_lr",
]
EPOCHS_T1 = 5
EPOCHS_T2 = 5
BATCH_SIZE = 64
LR_T1 = 1e-4
LR_T2 = 5e-4
FISHER_BATCHES = None
FISHER_CHUNK_SIZE = 8
FISHER_ANCHOR_LAMBDA = 1.0
PRETRAINED = True
DATA_DIR = Path("/kaggle/working/data")
RESULTS_PATH = Path("/kaggle/working/glsa_h_experiments.json")

GLSA_H_CONFIG = {
    "alpha_init": 0.25,
    "beta_m": 0.9,
    "beta_eta": 1e-5,
    "eps_min": 1e-5,
    "eps_max": 1e-2,
    "k_decay": 0.5,
}
ALGORITHMS_SUPPORTED = {
    "glsa_h",
    "finetune",
    "fisher_anchor",
    "glsa_h_no_precondition",
    "glsa_h_fixed_conflict",
    "glsa_h_fixed_lr",
}
METRICS = (
    "task1_initial_accuracy",
    "task1_final_accuracy",
    "task2_final_accuracy",
    "task1_forgetting_percentage_points",
    "average_final_accuracy",
)


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def make_model(num_classes=10):
    weights = (
        models.ResNet18_Weights.DEFAULT
        if PRETRAINED
        else None
    )
    backbone = models.resnet18(weights=weights)
    for name, parameter in backbone.named_parameters():
        parameter.requires_grad = "layer4" in name or "fc" in name
    backbone.fc = nn.Linear(backbone.fc.in_features, num_classes)
    return backbone


class GLSAHEngine:
    """Canonical GLSA-H update and isolated component ablations."""

    def __init__(
        self,
        model,
        fisher,
        theta_star,
        lr_init,
        alpha_init,
        cf_weight,
        adapt_learning_rate=True,
        adaptive_conflict=True,
        precondition_anchor=True,
    ):
        trainable = {
            name: parameter
            for name, parameter in model.named_parameters()
            if parameter.requires_grad
        }
        missing_fisher = set(trainable) - set(fisher)
        missing_anchor = set(trainable) - set(theta_star)
        if missing_fisher:
            raise ValueError(f"Missing Fisher tensors: {sorted(missing_fisher)}")
        if missing_anchor:
            raise ValueError(f"Missing anchor tensors: {sorted(missing_anchor)}")

        self.model = model
        self.fisher = {}
        self.theta_star = {}
        for name, parameter in trainable.items():
            for label, tensor in (
                ("Fisher", fisher[name]),
                ("anchor", theta_star[name]),
            ):
                if tensor.shape != parameter.shape:
                    raise ValueError(f"{label} shape mismatch for {name}.")
                if tensor.device != parameter.device:
                    raise ValueError(f"{label} device mismatch for {name}.")
                if tensor.dtype != parameter.dtype:
                    raise ValueError(f"{label} dtype mismatch for {name}.")
                if not torch.isfinite(tensor).all():
                    raise ValueError(f"{label} must be finite for {name}.")
            if (fisher[name] < 0).any():
                raise ValueError(f"Fisher must be nonnegative for {name}.")
            self.fisher[name] = fisher[name].detach().clone()
            self.theta_star[name] = theta_star[name].detach().clone()

        self.parameter_count = sum(p.numel() for p in trainable.values())
        self.momentum = {name: torch.zeros_like(p) for name, p in trainable.items()}
        self.previous_gradient = {
            name: torch.zeros_like(p) for name, p in trainable.items()
        }
        self.lr = lr_init
        self.alpha_init = alpha_init
        self.cf_weight = cf_weight
        self.epoch = 0
        self.adapt_learning_rate = adapt_learning_rate
        self.adaptive_conflict = adaptive_conflict
        self.precondition_anchor = precondition_anchor
        self.last_clip_fraction = {}
        self.last_alpha_mean = None
        self.last_alpha_by_parameter = {}
        self.criterion = nn.CrossEntropyLoss()

    def train_step(self, inputs, targets):
        self.model.train()
        device = next(self.model.parameters()).device
        inputs, targets = inputs.to(device), targets.to(device)

        loss = self.criterion(self.model(inputs), targets)
        self.model.zero_grad()
        loss.backward()
        gradients = {
            name: parameter.grad.detach().clone()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad and parameter.grad is not None
        }

        dot = sum(
            (gradients[name] * self.previous_gradient[name]).sum().item()
            for name in gradients
        )
        if self.adapt_learning_rate:
            self.lr = float(
                np.clip(
                    self.lr + GLSA_H_CONFIG["beta_eta"]
                    * dot / (self.parameter_count + 1e-8),
                    1e-6,
                    5e-4,
                )
            )
        for name, gradient in gradients.items():
            self.previous_gradient[name] = gradient.clone()

        jitter = GLSA_H_CONFIG["eps_min"] + (
            GLSA_H_CONFIG["eps_max"] - GLSA_H_CONFIG["eps_min"]
        ) * np.exp(-GLSA_H_CONFIG["k_decay"] * self.epoch)

        self.last_clip_fraction = {}
        self.last_alpha_by_parameter = {}
        alpha_values = []
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                if not parameter.requires_grad or name not in gradients:
                    continue
                momentum = self.momentum[name]
                momentum.mul_(GLSA_H_CONFIG["beta_m"]).add_(
                    gradients[name],
                    alpha=1.0 - GLSA_H_CONFIG["beta_m"],
                )
                prior = self.fisher[name] * (
                    parameter - self.theta_star[name]
                )
                momentum_norm = torch.linalg.vector_norm(momentum)
                prior_norm = torch.linalg.vector_norm(prior)
                if (
                    self.adaptive_conflict
                    and momentum_norm > 1e-12
                    and prior_norm > 1e-12
                ):
                    cosine = torch.dot(momentum.flatten(), prior.flatten()) / (
                        momentum_norm * prior_norm
                    )
                    conflict = torch.clamp((1.0 - cosine) / 2.0, 0.0, 1.0)
                    alpha = float(
                        np.clip(
                            self.alpha_init
                            * (
                                1.0
                                + self.cf_weight * float(conflict)
                            ),
                            0.1,
                            0.95,
                        )
                    )
                else:
                    alpha = self.alpha_init
                alpha_values.append(alpha)
                self.last_alpha_by_parameter[name] = alpha

                if self.precondition_anchor:
                    prior_step = prior / (self.fisher[name] + jitter)
                else:
                    prior_step = prior
                direction = (1.0 - alpha) * momentum + alpha * prior_step
                self.last_clip_fraction[name] = (
                    (direction.abs() >= 0.01).float().mean().item()
                )
                parameter.sub_(
                    self.lr * torch.clamp(direction, -0.01, 0.01)
                )
        self.last_alpha_mean = (
            float(np.mean(alpha_values)) if alpha_values else None
        )
        return loss.item()


def compute_fisher(model, loader, device):
    trainable = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    fisher = {name: torch.zeros_like(parameter) for name, parameter in trainable.items()}
    buffers = dict(model.named_buffers())
    was_training = model.training
    model.eval()

    def per_example_loss(parameters, inputs, targets):
        logits = functional_call(
            model,
            (parameters, buffers),
            (inputs.unsqueeze(0),),
        )
        return functional.cross_entropy(logits, targets.unsqueeze(0))

    per_example_grad = vmap(
        grad(per_example_loss),
        in_dims=(None, 0, 0),
        chunk_size=FISHER_CHUNK_SIZE,
    )
    processed_examples = 0
    try:
        for batch_index, (inputs, targets) in enumerate(loader):
            if FISHER_BATCHES is not None and batch_index >= FISHER_BATCHES:
                break
            gradients = per_example_grad(
                trainable,
                inputs.to(device),
                targets.to(device),
            )
            with torch.no_grad():
                for name, gradient_batch in gradients.items():
                    fisher[name].add_(gradient_batch.square().sum(dim=0))
            processed_examples += targets.size(0)
    finally:
        model.train(was_training)

    if processed_examples == 0:
        raise ValueError("Cannot estimate Fisher from an empty loader.")
    with torch.no_grad():
        for estimate in fisher.values():
            estimate.div_(processed_examples)
    print(f"Fisher estimated using {processed_examples} examples.")
    return fisher


def evaluate_task(model, loader, classes, device):
    model.eval()
    class_indices = torch.tensor(classes, device=device)
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            predictions = model(inputs)[:, class_indices].argmax(dim=1)
            correct += (class_indices[predictions] == targets).sum().item()
            total += targets.size(0)
    return 100.0 * correct / max(1, total)


def make_validation_split(targets, seed):
    rng = np.random.default_rng(seed)
    train_indices = []
    validation_indices = []
    for label in range(10):
        class_indices = np.flatnonzero(np.asarray(targets) == label)
        rng.shuffle(class_indices)
        validation_count = max(
            1,
            int(round(len(class_indices) * VALIDATION_FRACTION)),
        )
        validation_indices.extend(class_indices[:validation_count].tolist())
        train_indices.extend(class_indices[validation_count:].tolist())
    return sorted(train_indices), sorted(validation_indices)


def make_loaders(
    train_augmented,
    train_deterministic,
    test_dataset,
    seed,
    device,
):
    train_indices, validation_indices = make_validation_split(
        train_augmented.targets,
        seed,
    )
    task1_indices = [
        i for i in train_indices if train_augmented.targets[i] < 5
    ]
    task2_indices = [
        i for i in train_indices if train_augmented.targets[i] >= 5
    ]
    task1_validation = [
        i for i in validation_indices if train_augmented.targets[i] < 5
    ]
    task2_validation = [
        i for i in validation_indices if train_augmented.targets[i] >= 5
    ]
    task1_test = [i for i, label in enumerate(test_dataset.targets) if label < 5]
    task2_test = [i for i, label in enumerate(test_dataset.targets) if label >= 5]
    workers = 2 if device.type == "cuda" else 0
    options = {
        "num_workers": workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
    }
    return {
        "task1_train": DataLoader(
            Subset(train_augmented, task1_indices),
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(seed),
            **options,
        ),
        "task2_train": DataLoader(
            Subset(train_augmented, task2_indices),
            batch_size=BATCH_SIZE,
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(seed + 1),
            **options,
        ),
        "fisher": DataLoader(
            Subset(train_deterministic, task1_indices),
            batch_size=BATCH_SIZE,
            shuffle=False,
            drop_last=False,
            **options,
        ),
        "task1_validation": DataLoader(
            Subset(train_deterministic, task1_validation),
            batch_size=128,
            shuffle=False,
            **options,
        ),
        "task2_validation": DataLoader(
            Subset(train_deterministic, task2_validation),
            batch_size=128,
            shuffle=False,
            **options,
        ),
        "task1_test": DataLoader(
            Subset(test_dataset, task1_test),
            batch_size=128,
            shuffle=False,
            **options,
        ),
        "task2_test": DataLoader(
            Subset(test_dataset, task2_test),
            batch_size=128,
            shuffle=False,
            **options,
        ),
    }


def train_task1(model, loader, device):
    optimizer = optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=LR_T1,
    )
    criterion = nn.CrossEntropyLoss()
    for epoch in range(EPOCHS_T1):
        model.train()
        total_loss = 0.0
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(
            f"Task 1 epoch {epoch + 1}/{EPOCHS_T1} "
            f"loss={total_loss / max(1, len(loader)):.4f}"
        )


def train_task2(
    model,
    algorithm,
    alpha_init,
    lr_t2,
    cf_weight,
    loaders,
    fisher,
    anchor,
    device,
):
    criterion = nn.CrossEntropyLoss()
    engine = None
    optimizer = None
    if algorithm.startswith("glsa_h"):
        engine = GLSAHEngine(
            model,
            fisher,
            anchor,
            lr_t2,
            alpha_init=alpha_init,
            cf_weight=cf_weight,
            adapt_learning_rate=algorithm != "glsa_h_fixed_lr",
            adaptive_conflict=algorithm != "glsa_h_fixed_conflict",
            precondition_anchor=algorithm != "glsa_h_no_precondition",
        )
    else:
        optimizer = optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr_t2,
        )

    epoch_metrics = []
    best_clip_fraction = {}
    best_alpha_mean = None
    best_lr = None
    best_validation = None
    best_score = float("-inf")
    best_state = None
    for epoch in range(EPOCHS_T2):
        model.train()
        total_loss = 0.0
        clip_sums = {}
        clip_coordinate_sum = 0.0
        clip_coordinate_count = 0
        alpha_coordinate_sum = 0.0
        alpha_coordinate_count = 0
        for inputs, targets in loaders["task2_train"]:
            inputs, targets = inputs.to(device), targets.to(device)
            if engine is not None:
                total_loss += engine.train_step(inputs, targets)
                parameter_sizes = {
                    name: parameter.numel()
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                }
                for name, fraction in engine.last_clip_fraction.items():
                    clip_sums[name] = clip_sums.get(name, 0.0) + fraction
                    clip_coordinate_sum += fraction * parameter_sizes[name]
                    clip_coordinate_count += parameter_sizes[name]
                for name, alpha in engine.last_alpha_by_parameter.items():
                    alpha_coordinate_sum += alpha * parameter_sizes[name]
                    alpha_coordinate_count += parameter_sizes[name]
                continue

            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            if algorithm == "fisher_anchor":
                penalty = sum(
                    (
                        fisher[name]
                        * (parameter - anchor[name]).square()
                    ).sum()
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                )
                loss = loss + 0.5 * FISHER_ANCHOR_LAMBDA * penalty
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if engine is not None:
            engine.epoch += 1
        task1_validation = evaluate_task(
            model, loaders["task1_validation"], range(5), device
        )
        task2_validation = evaluate_task(
            model, loaders["task2_validation"], range(5, 10), device
        )
        validation_score = (task1_validation + task2_validation) / 2.0
        weighted_clip = (
            clip_coordinate_sum / clip_coordinate_count
            if clip_coordinate_count
            else None
        )
        weighted_alpha = (
            alpha_coordinate_sum / alpha_coordinate_count
            if alpha_coordinate_count
            else None
        )
        mean_lr = engine.lr if engine is not None else None
        epoch_metrics.append(
            {
                "epoch": epoch + 1,
                "mean_loss": total_loss / max(1, len(loaders["task2_train"])),
                "task1_validation_accuracy": task1_validation,
                "task2_validation_accuracy": task2_validation,
                "validation_average_accuracy": validation_score,
                "weighted_clipped_fraction": weighted_clip,
                "parameter_weighted_alpha": weighted_alpha,
                "learning_rate": mean_lr,
            }
        )
        print(
            f"{algorithm} epoch {epoch + 1}/{EPOCHS_T2} "
            f"loss={epoch_metrics[-1]['mean_loss']:.4f} "
            f"val-T1={task1_validation:.2f}% "
            f"val-T2={task2_validation:.2f}% "
            f"val-avg={validation_score:.2f}% "
            f"clip={weighted_clip if weighted_clip is not None else 'n/a'} "
            f"alpha={weighted_alpha if weighted_alpha is not None else 'n/a'} "
            f"lr={mean_lr if mean_lr is not None else 'n/a'}"
        )
        if validation_score > best_score:
            best_score = validation_score
            best_validation = {
                "task1_accuracy": task1_validation,
                "task2_accuracy": task2_validation,
                "average_accuracy": validation_score,
                "epoch": epoch + 1,
            }
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_clip_fraction = {
                name: value / max(1, len(loaders["task2_train"]))
                for name, value in clip_sums.items()
            }
            best_alpha_mean = weighted_alpha
            best_lr = mean_lr
    if best_state is None:
        raise RuntimeError("Task-2 training did not produce a validation checkpoint.")
    model.load_state_dict(best_state)
    return {
        "epoch_metrics": epoch_metrics,
        "best_state": best_state,
        "best_validation": best_validation,
        "best_clip_fraction_by_parameter": best_clip_fraction,
        "best_parameter_weighted_alpha": best_alpha_mean,
        "best_learning_rate": best_lr,
    }


def summarize_runs(runs):
    summaries = {}
    for algorithm in sorted({run["algorithm"] for run in runs}):
        selected = [run for run in runs if run["algorithm"] == algorithm]
        summary = {"algorithm": algorithm, "runs": len(selected)}
        for metric in METRICS:
            values = [run[metric] for run in selected]
            summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
        summaries[algorithm] = summary
    return summaries


def experiment_specs():
    specs = [
        (
            f"glsa_h_alpha_{alpha:g}_lr_{lr:g}",
            "glsa_h",
            alpha,
            lr,
            CF_WEIGHT,
        )
        for alpha in ALPHA_INIT_CANDIDATES
        for lr in LR_T2_CANDIDATES
    ]
    specs.extend(
        (
            algorithm,
            algorithm,
            GLSA_H_CONFIG["alpha_init"],
            LR_T2,
            CF_WEIGHT,
        )
        for algorithm in ALGORITHMS
    )
    return specs


def save_results(runs, tuning_runs, device, completed_seeds):
    summary = summarize_runs(runs)
    payload = {
        "metadata": {
            "completed_seeds": sorted(set(completed_seeds)),
            "seeds_with_saved_results": sorted(
                {run["seed"] for run in runs + tuning_runs}
            ),
            "configured_seeds": SEEDS,
            "completed_algorithms": sorted(
                {run["algorithm"] for run in runs}
                | {run["candidate"] for run in tuning_runs}
            ),
            "configured_algorithms": [
                name for name, _, _, _, _ in experiment_specs()
            ],
            "cf_weight": CF_WEIGHT,
            "alpha_init_candidates": ALPHA_INIT_CANDIDATES,
            "lr_t2_candidates": LR_T2_CANDIDATES,
            "validation_fraction": VALIDATION_FRACTION,
            "evaluation_protocol": "Task-IL",
            "pretrained_resnet18": PRETRAINED,
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "cuda_version": torch.version.cuda,
            "device": str(device),
            "gpu_name": (
                torch.cuda.get_device_name(device)
                if torch.cuda.is_available()
                else None
            ),
            "fisher_examples_per_seed": (
                tuning_runs[-1]["fisher_examples"]
                if tuning_runs
                else None
            ),
            "fisher_batches_limit": FISHER_BATCHES,
            "fisher_chunk_size": FISHER_CHUNK_SIZE,
            "fisher_anchor_lambda": FISHER_ANCHOR_LAMBDA,
        },
        "summary": summary,
        "runs": runs,
        "validation_tuning_runs": tuning_runs,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_PATH.open("w", encoding="utf-8") as results_file:
        json.dump(payload, results_file, indent=2)
    return summary


def main():
    if not SEEDS or not ALGORITHMS:
        raise ValueError("Configure at least one seed and comparison method.")
    if not 0.0 < VALIDATION_FRACTION < 1.0:
        raise ValueError("VALIDATION_FRACTION must be between zero and one.")
    if FISHER_BATCHES is not None and FISHER_BATCHES <= 0:
        raise ValueError("FISHER_BATCHES must be positive or None.")
    if not ALPHA_INIT_CANDIDATES or any(
        not np.isfinite(alpha) or not 0.1 <= alpha <= 0.95
        for alpha in ALPHA_INIT_CANDIDATES
    ):
        raise ValueError("alpha_init candidates must be in [0.1, 0.95].")
    if not LR_T2_CANDIDATES or any(
        not np.isfinite(lr) or not 1e-6 <= lr <= 5e-4
        for lr in LR_T2_CANDIDATES
    ):
        raise ValueError("lr_t2 candidates must be in [1e-6, 5e-4].")
    unknown = set(ALGORITHMS) - ALGORITHMS_SUPPORTED
    if unknown:
        raise ValueError(f"Unknown algorithms: {sorted(unknown)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type != "cuda":
        print("WARNING: GPU unavailable; this experiment will run slowly.")

    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    deterministic_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_augmented = datasets.CIFAR10(
        str(DATA_DIR),
        train=True,
        download=True,
        transform=train_transform,
    )
    train_deterministic = datasets.CIFAR10(
        str(DATA_DIR),
        train=True,
        download=True,
        transform=deterministic_transform,
    )
    test_dataset = datasets.CIFAR10(
        str(DATA_DIR),
        train=False,
        download=True,
        transform=deterministic_transform,
    )
    runs = []
    tuning_runs = []
    completed_seeds = []
    for seed in SEEDS:
        set_random_seed(seed)
        loaders = make_loaders(
            train_augmented,
            train_deterministic,
            test_dataset,
            seed,
            device,
        )
        task1_model = make_model().to(device)
        train_task1(task1_model, loaders["task1_train"], device)
        task1_validation_initial = evaluate_task(
            task1_model, loaders["task1_validation"], range(5), device
        )
        print(
            "Task 1 initial validation accuracy: "
            f"{task1_validation_initial:.2f}%"
        )

        fisher = compute_fisher(task1_model, loaders["fisher"], device)
        anchor = {
            name: parameter.detach().clone()
            for name, parameter in task1_model.named_parameters()
            if parameter.requires_grad
        }
        task1_state = copy.deepcopy(task1_model.state_dict())

        glsa_candidates = []
        specifications = experiment_specs()
        for experiment_name, algorithm, alpha_init, lr_t2, cf_weight in specifications:
            print(
                f"\n=== Task 2: {experiment_name}; seed {seed} "
                f"(alpha_init={alpha_init:g}, lr_t2={lr_t2:g}, "
                f"cf_weight={cf_weight:g}) ==="
            )
            set_random_seed(seed + 100)
            loaders["task2_train"].generator.manual_seed(seed + 1)
            model = make_model().to(device)
            model.load_state_dict(task1_state)
            training = train_task2(
                model,
                algorithm,
                alpha_init,
                lr_t2,
                cf_weight,
                loaders,
                fisher,
                anchor,
                device,
            )
            model_state = training.pop("best_state")
            tuning_run = {
                "candidate": experiment_name,
                "method": algorithm,
                "seed": seed,
                "alpha_init": alpha_init if algorithm == "glsa_h" else None,
                "lr_t2": lr_t2 if algorithm == "glsa_h" else None,
                "cf_weight": cf_weight,
                "task1_validation_initial_accuracy": (
                    task1_validation_initial
                ),
                "best_validation": training["best_validation"],
                "epoch_metrics": training["epoch_metrics"],
                "best_clip_fraction_by_parameter": (
                    training["best_clip_fraction_by_parameter"]
                ),
                "best_parameter_weighted_alpha": (
                    training["best_parameter_weighted_alpha"]
                ),
                "best_learning_rate": training["best_learning_rate"],
                "fisher_examples": (
                    len(loaders["fisher"].dataset)
                    if FISHER_BATCHES is None
                    else min(
                        len(loaders["fisher"].dataset),
                        FISHER_BATCHES * BATCH_SIZE,
                    )
                ),
            }
            if algorithm == "glsa_h":
                glsa_candidates.append(
                    {
                        "alpha_init": alpha_init,
                        "lr_t2": lr_t2,
                        "cf_weight": cf_weight,
                        "model_state": model_state,
                        "tuning_run": tuning_run,
                    }
                )
                tuning_runs.append(tuning_run)
            else:
                task1_test_initial = evaluate_task(
                    task1_model, loaders["task1_test"], range(5), device
                )
                task1_test_final = evaluate_task(
                    model, loaders["task1_test"], range(5), device
                )
                task2_test_final = evaluate_task(
                    model, loaders["task2_test"], range(5, 10), device
                )
                runs.append(
                    {
                        "algorithm": experiment_name,
                        "method": algorithm,
                        "seed": seed,
                        "alpha_init": alpha_init,
                        "lr_t2": lr_t2,
                        "cf_weight": None,
                        "evaluation_protocol": "Task-IL",
                        "task1_initial_accuracy": task1_test_initial,
                        "task1_final_accuracy": task1_test_final,
                        "task2_final_accuracy": task2_test_final,
                        "task1_forgetting_percentage_points": (
                            task1_test_initial - task1_test_final
                        ),
                        "average_final_accuracy": (
                            task1_test_final + task2_test_final
                        ) / 2.0,
                        "best_validation": training["best_validation"],
                        "epoch_metrics": training["epoch_metrics"],
                        "final_clip_fraction_by_parameter": (
                            training["best_clip_fraction_by_parameter"]
                        ),
                        "parameter_weighted_alpha": (
                            training["best_parameter_weighted_alpha"]
                        ),
                        "learning_rate": training["best_learning_rate"],
                    }
                )
            save_results(
                runs,
                tuning_runs,
                device,
                completed_seeds,
            )
            del model

        if not glsa_candidates:
            raise RuntimeError("No GLSA-H conflict-weight candidates were run.")
        selected_candidate = max(
            glsa_candidates,
            key=lambda candidate: candidate["tuning_run"]["best_validation"][
                "average_accuracy"
            ],
        )
        selected_model = make_model().to(device)
        selected_model.load_state_dict(selected_candidate["model_state"])
        task1_test_initial = evaluate_task(
            task1_model, loaders["task1_test"], range(5), device
        )
        task1_test_final = evaluate_task(
            selected_model, loaders["task1_test"], range(5), device
        )
        task2_test_final = evaluate_task(
            selected_model, loaders["task2_test"], range(5, 10), device
        )
        selected_validation = selected_candidate["tuning_run"]["best_validation"]
        runs.append(
            {
                "algorithm": "glsa_h_selected",
                "method": "glsa_h",
                "seed": seed,
                "alpha_init": selected_candidate["alpha_init"],
                "lr_t2": selected_candidate["lr_t2"],
                "cf_weight": selected_candidate["cf_weight"],
                "evaluation_protocol": "Task-IL",
                "task1_initial_accuracy": task1_test_initial,
                "task1_final_accuracy": task1_test_final,
                "task2_final_accuracy": task2_test_final,
                "task1_forgetting_percentage_points": (
                    task1_test_initial - task1_test_final
                ),
                "average_final_accuracy": (
                    task1_test_final + task2_test_final
                ) / 2.0,
                "best_validation": selected_validation,
                "epoch_metrics": selected_candidate["tuning_run"]["epoch_metrics"],
                "final_clip_fraction_by_parameter": (
                    selected_candidate["tuning_run"][
                        "best_clip_fraction_by_parameter"
                    ]
                ),
                "parameter_weighted_alpha": (
                    selected_candidate["tuning_run"][
                        "best_parameter_weighted_alpha"
                    ]
                ),
                "learning_rate": selected_candidate["tuning_run"][
                    "best_learning_rate"
                ],
            }
        )
        completed_seeds.append(seed)
        summary = save_results(
            runs,
            tuning_runs,
            device,
            completed_seeds,
        )
        print(
            f"\nSeed {seed}: fixed alpha_init="
            f"{selected_candidate['alpha_init']:g}, lr_t2="
            f"{selected_candidate['lr_t2']:g}; official-test "
            f"T1={task1_test_final:.2f}% T2={task2_test_final:.2f}%"
        )
        del selected_model
        del task1_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = save_results(runs, tuning_runs, device, completed_seeds)
    print(f"\nResults saved to: {RESULTS_PATH}")
    for algorithm, metrics in summary.items():
        accuracy = metrics["average_final_accuracy"]
        forgetting = metrics["task1_forgetting_percentage_points"]
        accuracy_std = (
            f"{accuracy['std']:.2f}" if accuracy["std"] is not None else "n/a"
        )
        forgetting_std = (
            f"{forgetting['std']:.2f}"
            if forgetting["std"] is not None
            else "n/a"
        )
        print(
            f"{algorithm}: average accuracy {accuracy['mean']:.2f} "
            f"+/- {accuracy_std}%; forgetting "
            f"{forgetting['mean']:.2f} +/- {forgetting_std} pp"
        )


if __name__ == "__main__":
    main()
