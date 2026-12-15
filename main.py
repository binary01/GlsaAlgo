import random

import torch
import torch.nn as nn
import torch.optim as optim
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.resnet import SingleHeadResNet18
from optimizers.glsa_h import GLSA_H_Engine
from utils.fisher import compute_fisher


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

            correct += (
                global_predictions == targets
            ).sum().item()
            total += targets.size(0)

    return 100.0 * correct / max(1, total)


def main():
    with open("config.yaml", "r", encoding="utf-8") as config_file:
        config = yaml.safe_load(config_file)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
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
    transform_test = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    train_dataset = datasets.CIFAR10(
        "./data",
        train=True,
        download=True,
        transform=transform_train,
    )
    test_dataset = datasets.CIFAR10(
        "./data",
        train=False,
        download=True,
        transform=transform_test,
    )

    task1_train_indices = [
        index
        for index, (_, label) in enumerate(train_dataset)
        if label < 5
    ]
    task2_train_indices = [
        index
        for index, (_, label) in enumerate(train_dataset)
        if label >= 5
    ]
    task1_test_indices = [
        index
        for index, (_, label) in enumerate(test_dataset)
        if label < 5
    ]
    task2_test_indices = [
        index
        for index, (_, label) in enumerate(test_dataset)
        if label >= 5
    ]

    loader_options = (
        {"num_workers": 2, "pin_memory": True}
        if torch.cuda.is_available()
        else {}
    )

    task1_train_loader = DataLoader(
        Subset(train_dataset, task1_train_indices),
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
        **loader_options,
    )
    task2_train_loader = DataLoader(
        Subset(train_dataset, task2_train_indices),
        batch_size=config["batch_size"],
        shuffle=True,
        drop_last=True,
        **loader_options,
    )
    task1_test_loader = DataLoader(
        Subset(test_dataset, task1_test_indices),
        batch_size=128,
        shuffle=False,
        **loader_options,
    )
    task2_test_loader = DataLoader(
        Subset(test_dataset, task2_test_indices),
        batch_size=128,
        shuffle=False,
        **loader_options,
    )

    model = SingleHeadResNet18(num_classes=10).to(device)
    criterion = nn.CrossEntropyLoss()

    task1_optimizer = optim.Adam(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=config["lr_t1"],
    )

    print("\n[=== Training Task 1 (Classes 0-4) ===]")

    for epoch in range(config["epochs_t1"]):
        model.train()
        running_loss = 0.0

        for inputs, targets in task1_train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            task1_optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            task1_optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / max(
            1,
            len(task1_train_loader),
        )
        print(
            f"Epoch {epoch + 1}/{config['epochs_t1']} | "
            f"Loss: {average_loss:.4f}"
        )

    task1_classes = list(range(0, 5))
    task2_classes = list(range(5, 10))

    task1_before = evaluate_task(
        model,
        task1_test_loader,
        task1_classes,
        device,
    )
    print(
        f"--> Task 1 Initial Accuracy: "
        f"{task1_before:.2f}%"
    )

    print("\n[=== Computing Fisher Matrix & Setting Anchor ===]")

    fisher = compute_fisher(
        model,
        task1_train_loader,
        device,
        n_batches=50,
        ema_decay=0.9,
    )

    theta_star = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    glsa_config = config["glsa_h"]

    print("\n[=== Training Task 2 (Classes 5-9) via GLSA-H ===]")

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
    )

    for epoch in range(config["epochs_t2"]):
        total_loss = 0.0

        for inputs, targets in task2_train_loader:
            total_loss += engine.train_step(inputs, targets)

        engine.update_epoch()

        task1_accuracy = evaluate_task(
            model,
            task1_test_loader,
            task1_classes,
            device,
        )
        task2_accuracy = evaluate_task(
            model,
            task2_test_loader,
            task2_classes,
            device,
        )

        average_loss = total_loss / max(
            1,
            len(task2_train_loader),
        )
        print(
            f"Epoch {epoch + 1}/{config['epochs_t2']} | "
            f"Loss: {average_loss:.4f} | "
            f"T1 Acc: {task1_accuracy:.2f}% | "
            f"T2 Acc: {task2_accuracy:.2f}%"
        )

    task1_after = evaluate_task(
        model,
        task1_test_loader,
        task1_classes,
        device,
    )
    task2_final = evaluate_task(
        model,
        task2_test_loader,
        task2_classes,
        device,
    )

    forgetting = task1_before - task1_after
    average_accuracy = (task1_after + task2_final) / 2.0

    print("\n[=== FINAL EVALUATION RESULTS ===]")
    print(f"Task 1 Initial Acc : {task1_before:.2f}%")
    print(f"Task 1 Final Acc : {task1_after:.2f}%")
    print(f"Task 2 Final Acc : {task2_final:.2f}%")
    print(f"Forgetting (T1) : {forgetting:.2f}%")
    print(f"Average Accuracy : {average_accuracy:.2f}%")


if __name__ == "__main__":
    main()