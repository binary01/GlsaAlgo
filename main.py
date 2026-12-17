import copy
import json
import platform
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.resnet import SingleHeadResNet18
from optimizers.glsa_h import GLSA_H_Engine
from utils.fisher import compute_fisher


ALGORITHMS = {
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


def seed_worker(_worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def evaluate_task(model, loader, task_classes, device):
    """Evaluate model accuracy in Task-Incremental (Task-IL) mode."""
    model.eval()
    correct = 0
    total = 0
    task_classes_tensor = torch.tensor(task_classes, device=device)

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            logits = model(inputs)
            task_logits = logits[:, task_classes_tensor]
            local_predictions = task_logits.argmax(dim=1)
            global_predictions = task_classes_tensor[local_predictions]

            correct += (global_predictions == targets).sum().item()
            total += targets.size(0)

    return 100.0 * correct / max(1, total)


def create_loaders(config, seed, datasets_by_name, indices, device):
    train_dataset = datasets_by_name["train_augmented"]
    fisher_dataset = datasets_by_name["train_deterministic"]
    test_dataset = datasets_by_name["test"]
    task1_indices, task2_indices, task1_test_indices, task2_test_indices = indices

    loader_options = (
        {
            "num_workers": 2,
            "pin_memory": True,
            "worker_init_fn": seed_worker,
        }
        if device.type == "cuda"
        else {}
    )
    return {
        "task1_train": DataLoader(
            Subset(train_dataset, task1_indices),
            batch_size=config["batch_size"],
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(seed),
            **loader_options,
        ),
        "task2_train": DataLoader(
            Subset(train_dataset, task2_indices),
            batch_size=config["batch_size"],
            shuffle=True,
            drop_last=True,
            generator=torch.Generator().manual_seed(seed + 1),
            **loader_options,
        ),
        "fisher": DataLoader(
            Subset(fisher_dataset, task1_indices),
            batch_size=config["batch_size"],
            shuffle=False,
            drop_last=False,
            **loader_options,
        ),
        "task1_test": DataLoader(
            Subset(test_dataset, task1_test_indices),
            batch_size=128,
            shuffle=False,
            **loader_options,
        ),
        "task2_test": DataLoader(
            Subset(test_dataset, task2_test_indices),
            batch_size=128,
            shuffle=False,
            **loader_options,
        ),
    }


def train_task1(model, loader, config, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=config["lr_t1"],
    )
    print("\n[=== Training Task 1 (Classes 0-4) ===]")
    for epoch in range(config["epochs_t1"]):
        model.train()
        running_loss = 0.0
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        print(
            f"Epoch {epoch + 1}/{config['epochs_t1']} | "
            f"Loss: {running_loss / max(1, len(loader)):.4f}"
        )


def train_task2(
    model,
    algorithm,
    loaders,
    config,
    fisher,
    theta_star,
    device,
):
    criterion = nn.CrossEntropyLoss()
    glsa_config = config["glsa_h"]
    engine = None

    if algorithm.startswith("glsa_h"):
        engine_options = {
            "adapt_learning_rate": algorithm != "glsa_h_fixed_lr",
            "adaptive_conflict": algorithm != "glsa_h_fixed_conflict",
            "precondition_anchor": algorithm != "glsa_h_no_precondition",
        }
        engine = GLSA_H_Engine(
            model=model,
            fisher=fisher,
            theta_star=theta_star,
            lr_init=config["lr_t2"],
            beta_eta=glsa_config["beta_eta"],
            beta_m=glsa_config["beta_m"],
            alpha_init=glsa_config["alpha_init"],
            cf_weight=glsa_config["cf_weight"],
            eps_min=glsa_config["eps_min"],
            eps_max=glsa_config["eps_max"],
            k_decay=glsa_config["k_decay"],
            **engine_options,
        )
    else:
        optimizer = optim.Adam(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            lr=config["lr_t2"],
        )

    epoch_metrics = []
    final_clip_fraction_by_parameter = {}
    for epoch in range(config["epochs_t2"]):
        model.train()
        total_loss = 0.0
        clip_fraction_sums = {}

        for inputs, targets in loaders["task2_train"]:
            inputs = inputs.to(device)
            targets = targets.to(device)

            if engine is not None:
                total_loss += engine.train_step(inputs, targets)
                for name, fraction in engine.last_clip_fraction.items():
                    clip_fraction_sums[name] = (
                        clip_fraction_sums.get(name, 0.0) + fraction
                    )
                continue

            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            if algorithm == "fisher_anchor":
                penalty = sum(
                    (
                        fisher[name]
                        * (parameter - theta_star[name]).square()
                    ).sum()
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                )
                loss = loss + 0.5 * config["fisher_anchor_lambda"] * penalty
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if engine is not None:
            engine.update_epoch()
            final_clip_fraction_by_parameter = {
                name: fraction / max(1, len(loaders["task2_train"]))
                for name, fraction in clip_fraction_sums.items()
            }

        task1_accuracy = evaluate_task(
            model, loaders["task1_test"], list(range(5)), device
        )
        task2_accuracy = evaluate_task(
            model, loaders["task2_test"], list(range(5, 10)), device
        )
        epoch_metrics.append(
            {
                "epoch": epoch + 1,
                "mean_loss": total_loss / max(1, len(loaders["task2_train"])),
                "task1_accuracy": task1_accuracy,
                "task2_accuracy": task2_accuracy,
                "mean_clipped_fraction": (
                    float(np.mean(list(final_clip_fraction_by_parameter.values())))
                    if final_clip_fraction_by_parameter
                    else None
                ),
            }
        )

        clip_text = (
            f"{epoch_metrics[-1]['mean_clipped_fraction']:.4f}"
            if epoch_metrics[-1]["mean_clipped_fraction"] is not None
            else "n/a"
        )
        print(
            f"{algorithm} epoch {epoch + 1}/{config['epochs_t2']} | "
            f"Loss: {epoch_metrics[-1]['mean_loss']:.4f} | "
            f"T1 Acc: {task1_accuracy:.2f}% | "
            f"T2 Acc: {task2_accuracy:.2f}% | "
            f"Mean clipped fraction: {clip_text}"
        )

    return epoch_metrics, final_clip_fraction_by_parameter


def run_algorithm(
    algorithm,
    seed,
    config,
    loaders,
    device,
    task1_state,
    fisher,
    theta_star,
    task1_initial_accuracy,
):
    set_random_seed(seed + 100)
    loaders["task2_train"].generator.manual_seed(seed + 1)
    model = SingleHeadResNet18(num_classes=10).to(device)
    model.load_state_dict(task1_state)
    epoch_metrics, clip_fractions = train_task2(
        model,
        algorithm,
        loaders,
        config,
        fisher,
        theta_star,
        device,
    )

    task1_final = evaluate_task(
        model, loaders["task1_test"], list(range(5)), device
    )
    task2_final = evaluate_task(
        model, loaders["task2_test"], list(range(5, 10)), device
    )
    return {
        "algorithm": algorithm,
        "seed": seed,
        "evaluation_protocol": "Task-IL",
        "task1_initial_accuracy": task1_initial_accuracy,
        "task1_final_accuracy": task1_final,
        "task2_final_accuracy": task2_final,
        "task1_forgetting_percentage_points": (
            task1_initial_accuracy - task1_final
        ),
        "average_final_accuracy": (task1_final + task2_final) / 2.0,
        "epoch_metrics": epoch_metrics,
        "final_clip_fraction_by_parameter": clip_fractions,
        "device": str(device),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": (
            torch.cuda.get_device_name(device)
            if torch.cuda.is_available()
            else None
        ),
        "pretrained_weights": "ResNet18_Weights.DEFAULT",
        "config": config,
    }


def summarize_runs(runs):
    summaries = {}
    for algorithm in sorted({run["algorithm"] for run in runs}):
        algorithm_runs = [
            run for run in runs if run["algorithm"] == algorithm
        ]
        summary = {"algorithm": algorithm, "runs": len(algorithm_runs)}
        for metric in METRICS:
            values = [run[metric] for run in algorithm_runs]
            summary[metric] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            }
        summaries[algorithm] = summary
    return summaries


def main():
    with open("config.yaml", "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    seeds = config.get("seeds", [config.get("seed", 7)])
    algorithms = config.get("algorithms", ["glsa_h"])
    unknown_algorithms = set(algorithms) - ALGORITHMS
    if unknown_algorithms:
        raise ValueError(f"Unknown algorithms: {sorted(unknown_algorithms)}")
    if not seeds:
        raise ValueError("At least one seed is required.")
    if not algorithms:
        raise ValueError("At least one algorithm is required.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"--> Operating on device: {device}")

    transform_train = transforms.Compose(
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
    transform_deterministic = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    train_augmented = datasets.CIFAR10(
        "./data", train=True, download=True, transform=transform_train
    )
    train_deterministic = datasets.CIFAR10(
        "./data", train=True, download=True, transform=transform_deterministic
    )
    test_dataset = datasets.CIFAR10(
        "./data", train=False, download=True, transform=transform_deterministic
    )

    indices = (
        [i for i, label in enumerate(train_augmented.targets) if label < 5],
        [i for i, label in enumerate(train_augmented.targets) if label >= 5],
        [i for i, label in enumerate(test_dataset.targets) if label < 5],
        [i for i, label in enumerate(test_dataset.targets) if label >= 5],
    )
    datasets_by_name = {
        "train_augmented": train_augmented,
        "train_deterministic": train_deterministic,
        "test": test_dataset,
    }

    runs = []
    for seed in seeds:
        set_random_seed(seed)
        loaders = create_loaders(
            config,
            seed,
            datasets_by_name,
            indices,
            device,
        )
        task1_model = SingleHeadResNet18(num_classes=10).to(device)
        train_task1(task1_model, loaders["task1_train"], config, device)
        task1_initial_accuracy = evaluate_task(
            task1_model, loaders["task1_test"], list(range(5)), device
        )
        print(f"--> Task 1 accuracy before Task 2: {task1_initial_accuracy:.2f}%")

        print("\n[=== Estimating per-example empirical Fisher ===]")
        fisher = compute_fisher(
            task1_model,
            loaders["fisher"],
            device,
            n_batches=config.get("fisher_batches"),
            chunk_size=config.get("fisher_chunk_size", 8),
        )
        theta_star = {
            name: parameter.detach().clone()
            for name, parameter in task1_model.named_parameters()
            if parameter.requires_grad
        }
        task1_state = copy.deepcopy(task1_model.state_dict())

        for algorithm in algorithms:
            print(f"\n[=== Task 2: {algorithm}, seed {seed} ===]")
            run = run_algorithm(
                algorithm,
                seed,
                config,
                loaders,
                device,
                task1_state,
                fisher,
                theta_star,
                task1_initial_accuracy,
            )
            runs.append(run)
            print(
                f"Final T1: {run['task1_final_accuracy']:.2f}% | "
                f"Final T2: {run['task2_final_accuracy']:.2f}% | "
                f"Forgetting: "
                f"{run['task1_forgetting_percentage_points']:.2f} pp"
            )

    output_path = Path(config.get("results_path", "results/glsa_h_results.json"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = summarize_runs(runs)
    payload = {
        "metadata": {
            "seeds": seeds,
            "algorithms": algorithms,
            "evaluation_protocol": "Task-IL",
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
        },
        "summary": summary,
        "runs": runs,
    }
    with output_path.open("w", encoding="utf-8") as results_file:
        json.dump(payload, results_file, indent=2)
    print(f"--> Per-run results and mean/std summary saved to {output_path}")
    for algorithm, metrics in summary.items():
        accuracy = metrics["average_final_accuracy"]
        forgetting = metrics["task1_forgetting_percentage_points"]
        print(
            f"{algorithm}: average accuracy "
            f"{accuracy['mean']:.2f} +/- {accuracy['std']:.2f}% | "
            f"forgetting {forgetting['mean']:.2f} "
            f"+/- {forgetting['std']:.2f} pp"
        )


if __name__ == "__main__":
    main()
