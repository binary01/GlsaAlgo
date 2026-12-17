"""GLSA Studio: small Streamlit prototype for sequential continual learning."""

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models.resnet import SingleHeadResNet18
from optimizers.glsa_h import GLSA_H_Engine
from utils.fisher import compute_fisher


DATA_DIR = Path("./data")
RESULTS_DIR = Path("./results/glsa_studio")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_transforms():
    train = transforms.Compose(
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
    evaluation = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    return train, evaluation


def select_task_indices(dataset, task, limit=None):
    if task == 1:
        indices = [index for index, label in enumerate(dataset.targets) if label < 5]
    else:
        indices = [index for index, label in enumerate(dataset.targets) if label >= 5]
    if limit is not None:
        indices = indices[:limit]
    return indices


def evaluate_task(model, loader, classes, device):
    model.eval()
    correct = 0
    total = 0
    class_tensor = torch.tensor(classes, device=device)
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            logits = model(inputs)[:, class_tensor]
            predictions = class_tensor[logits.argmax(dim=1)]
            correct += (predictions == targets).sum().item()
            total += targets.size(0)
    return 100.0 * correct / max(total, 1)


def train_task1(model, loader, epochs, lr, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=lr,
    )
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return history


def train_task2_finetune(model, loader, epochs, lr, device):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=lr,
    )
    history = []
    for epoch in range(epochs):
        model.train()
        losses = []
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        history.append(float(np.mean(losses)))
    return history


def train_task2_glsa(model, loader, epochs, lr, fisher, anchor, device):
    engine = GLSA_H_Engine(
        model=model,
        fisher=fisher,
        theta_star=anchor,
        lr_init=lr,
        beta_m=0.9,
        beta_eta=1e-5,
        alpha_init=0.25,
        cf_weight=0.0,
        eps_min=1e-5,
        eps_max=1e-2,
        k_decay=0.5,
    )
    history = []
    for epoch in range(epochs):
        losses = []
        for inputs, targets in loader:
            losses.append(engine.train_step(inputs, targets))
        engine.update_epoch()
        history.append(float(np.mean(losses)))
    return history


def save_experiment(results, method_name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{timestamp}-{method_name}.json"
    with path.open("w", encoding="utf-8") as output:
        json.dump(results, output, indent=2)
    return path


def save_checkpoint(model, method_name):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    path = RESULTS_DIR / f"{timestamp}-{method_name}.pth"
    torch.save(model.state_dict(), path)
    return path


def run_demo(seed, epochs_task1, epochs_task2, batch_size, task1_limit, fisher_limit):
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_transform, evaluation_transform = make_transforms()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_augmented = datasets.CIFAR10(
        DATA_DIR,
        train=True,
        download=True,
        transform=train_transform,
    )
    train_deterministic = datasets.CIFAR10(
        DATA_DIR,
        train=True,
        download=True,
        transform=evaluation_transform,
    )
    test_dataset = datasets.CIFAR10(
        DATA_DIR,
        train=False,
        download=True,
        transform=evaluation_transform,
    )

    task1_indices = select_task_indices(train_augmented, 1, task1_limit)
    task2_indices = select_task_indices(train_augmented, 2, task1_limit)
    task1_test_indices = select_task_indices(test_dataset, 1)
    task2_test_indices = select_task_indices(test_dataset, 2)
    fisher_indices = task1_indices[:fisher_limit]

    generator = torch.Generator().manual_seed(seed)
    task1_loader = DataLoader(
        Subset(train_augmented, task1_indices),
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        drop_last=True,
    )
    task2_loader = DataLoader(
        Subset(train_augmented, task2_indices),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed + 1),
        drop_last=True,
    )
    fisher_loader = DataLoader(
        Subset(train_deterministic, fisher_indices),
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
    )
    task1_test_loader = DataLoader(
        Subset(test_dataset, task1_test_indices),
        batch_size=batch_size,
        shuffle=False,
    )
    task2_test_loader = DataLoader(
        Subset(test_dataset, task2_test_indices),
        batch_size=batch_size,
        shuffle=False,
    )

    model = SingleHeadResNet18(num_classes=10).to(device)
    task1_losses = train_task1(model, task1_loader, epochs_task1, 1e-4, device)
    task1_initial = evaluate_task(model, task1_test_loader, range(5), device)
    task1_state = copy.deepcopy(model.state_dict())

    fisher = compute_fisher(model, fisher_loader, device, chunk_size=8)
    anchor = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    glsa_model = SingleHeadResNet18(num_classes=10).to(device)
    glsa_model.load_state_dict(task1_state)
    glsa_losses = train_task2_glsa(
        glsa_model,
        task2_loader,
        epochs_task2,
        5e-4,
        fisher,
        anchor,
        device,
    )
    glsa_t1 = evaluate_task(glsa_model, task1_test_loader, range(5), device)
    glsa_t2 = evaluate_task(glsa_model, task2_test_loader, range(5, 10), device)

    finetune_model = SingleHeadResNet18(num_classes=10).to(device)
    finetune_model.load_state_dict(task1_state)
    finetune_losses = train_task2_finetune(
        finetune_model,
        task2_loader,
        epochs_task2,
        5e-4,
        device,
    )
    finetune_t1 = evaluate_task(
        finetune_model,
        task1_test_loader,
        range(5),
        device,
    )
    finetune_t2 = evaluate_task(
        finetune_model,
        task2_test_loader,
        range(5, 10),
        device,
    )

    results = {
        "seed": seed,
        "device": str(device),
        "epochs_task1": epochs_task1,
        "epochs_task2": epochs_task2,
        "batch_size": batch_size,
        "task1_initial_accuracy": task1_initial,
        "task1_loss_history": task1_losses,
        "methods": {
            "glsa_h": {
                "task1_final_accuracy": glsa_t1,
                "task2_final_accuracy": glsa_t2,
                "average_final_accuracy": (glsa_t1 + glsa_t2) / 2.0,
                "forgetting_percentage_points": task1_initial - glsa_t1,
                "task2_loss_history": glsa_losses,
            },
            "finetune": {
                "task1_final_accuracy": finetune_t1,
                "task2_final_accuracy": finetune_t2,
                "average_final_accuracy": (finetune_t1 + finetune_t2) / 2.0,
                "forgetting_percentage_points": task1_initial - finetune_t1,
                "task2_loss_history": finetune_losses,
            },
        },
    }
    return results, glsa_model, finetune_model


def main():
    st.set_page_config(page_title="GLSA Studio", layout="wide")
    st.title("GLSA Studio")
    st.caption(
        "Research prototype for comparing rehearsal-free GLSA-H with fine-tuning "
        "on CIFAR-10 Task-Incremental Learning."
    )

    with st.sidebar:
        st.header("Experiment settings")
        seed = st.number_input("Seed", min_value=0, max_value=10000, value=7)
        epochs_task1 = st.slider("Task 1 epochs", 1, 5, 2)
        epochs_task2 = st.slider("Task 2 epochs", 1, 5, 3)
        batch_size = st.select_slider("Batch size", options=[32, 64, 128], value=64)
        task1_limit = st.select_slider(
            "Training examples per task",
            options=[2000, 5000, 10000, 25000],
            value=5000,
        )
        fisher_limit = st.select_slider(
            "Fisher examples",
            options=[500, 1000, 2500, 5000],
            value=2500,
        )
        st.caption("GLSA-H is fixed to alpha=0.25, lr=0.0005, cf_weight=0.")

    if "results" not in st.session_state:
        st.session_state.results = None

    if st.button("Run experiment", type="primary"):
        progress = st.progress(0)
        try:
            progress.progress(10, text="Preparing CIFAR-10 and model")
            results, glsa_model, finetune_model = run_demo(
                int(seed),
                epochs_task1,
                epochs_task2,
                batch_size,
                task1_limit,
                fisher_limit,
            )
            progress.progress(100, text="Experiment complete")
            st.session_state.results = results
            st.session_state.glsa_model = glsa_model
            st.session_state.finetune_model = finetune_model
        except Exception as error:
            st.error(f"Experiment failed: {error}")

    results = st.session_state.results
    if results is None:
        st.info("Configure the experiment and press Run experiment.")
        return

    glsa = results["methods"]["glsa_h"]
    finetune = results["methods"]["finetune"]

    st.subheader("Final task accuracy")
    columns = st.columns(2)
    columns[0].metric(
        "GLSA-H average",
        f"{glsa['average_final_accuracy']:.2f}%",
        f"{glsa['forgetting_percentage_points']:.2f} pp forgetting",
    )
    columns[1].metric(
        "Fine-tuning average",
        f"{finetune['average_final_accuracy']:.2f}%",
        f"{finetune['forgetting_percentage_points']:.2f} pp forgetting",
    )

    comparison = {
        "Metric": ["Task 1", "Task 2", "Average", "Forgetting"],
        "GLSA-H": [
            glsa["task1_final_accuracy"],
            glsa["task2_final_accuracy"],
            glsa["average_final_accuracy"],
            glsa["forgetting_percentage_points"],
        ],
        "Fine-tuning": [
            finetune["task1_final_accuracy"],
            finetune["task2_final_accuracy"],
            finetune["average_final_accuracy"],
            finetune["forgetting_percentage_points"],
        ],
    }
    st.dataframe(comparison, use_container_width=True)

    st.subheader("Task 2 loss")
    chart = {
        "GLSA-H": glsa["task2_loss_history"],
        "Fine-tuning": finetune["task2_loss_history"],
    }
    st.line_chart(chart)

    st.caption(
        f"Task 1 initial accuracy: {results['task1_initial_accuracy']:.2f}% "
        f"| Device: {results['device']}"
    )

    col_save, col_checkpoint = st.columns(2)
    with col_save:
        if st.button("Save experiment JSON"):
            path = save_experiment(results, "comparison")
            st.success(f"Saved: {path}")
    with col_checkpoint:
        if st.button("Save GLSA-H checkpoint"):
            path = save_checkpoint(st.session_state.glsa_model, "glsa_h")
            st.success(f"Saved: {path}")


if __name__ == "__main__":
    main()
