import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LR_T1 = 1e-4
LR_T2 = 1e-4
BETA_ETA = 1e-5
BETA_M = 0.9
ALPHA_INIT = 0.618
EPOCHS_T1 = 5
EPOCHS_T2 = 15
BATCH = 64
SEED = 42

torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("--> Running on Device:", DEVICE)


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


def get_loaders():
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
        batch_size=BATCH,
        shuffle=True,
        drop_last=True,
        **loader_options,
    )
    task2_train_loader = DataLoader(
        Subset(train_dataset, task2_train_indices),
        batch_size=BATCH,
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

    return (
        task1_train_loader,
        task2_train_loader,
        task1_test_loader,
        task2_test_loader,
    )


class SingleHeadResNet18(nn.Module):
    """Pretrained ResNet18 with a trainable layer4 and classifier head."""

    def __init__(self, num_classes=10):
        super().__init__()

        backbone = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        for name, parameter in backbone.named_parameters():
            if not any(layer in name for layer in ("layer4", "fc")):
                parameter.requires_grad = False

        backbone.fc = nn.Linear(
            backbone.fc.in_features,
            num_classes,
        )
        self.backbone = backbone

    def forward(self, inputs):
        return self.backbone(inputs)


def compute_fisher(
    model,
    loader,
    device,
    n_batches=50,
    ema_decay=0.9,
):
    fisher = {
        name: torch.zeros_like(parameter, device=device)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    model.eval()
    criterion = nn.CrossEntropyLoss()

    processed_batches = 0

    for batch_index, (inputs, targets) in enumerate(loader):
        if batch_index >= n_batches:
            break

        inputs = inputs.to(device)
        targets = targets.to(device)

        model.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()

        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and parameter.grad is not None:
                    squared_gradient = parameter.grad.detach().square()
                    fisher[name].mul_(ema_decay).add_(
                        squared_gradient,
                        alpha=1.0 - ema_decay,
                    )

        processed_batches += 1

    print(
        "--> Fisher calculated from "
        f"{processed_batches} batches with EMA={ema_decay}"
    )

    return fisher


class GLSA_H_Engine:
    """Numerically stable GLSA-H training engine."""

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
    ):
        self.model = model
        self.fisher = fisher
        self.theta_star = theta_star
        self.criterion = nn.CrossEntropyLoss()

        self.lr = lr_init
        self.beta_eta = beta_eta
        self.beta_m = beta_m
        self.alpha = alpha_init
        self.cf_weight = cf_weight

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
        self.eps_max = 1e-2
        self.eps_min = 1e-5
        self.k_decay = 0.5

    def train_step(self, inputs, targets):
        self.model.train()

        device = next(self.model.parameters()).device
        inputs = inputs.to(device)
        targets = targets.to(device)

        data_loss = self.criterion(self.model(inputs), targets)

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
        parameter_count = sum(
            parameter.numel()
            for parameter in self.model.parameters()
        )

        self.lr = float(
            np.clip(
                self.lr
                - self.beta_eta
                * (dot_product / (parameter_count + 1e-8)),
                1e-6,
                5e-4,
            )
        )

        for name in data_gradients:
            self.prev_g[name] = data_gradients[name].clone()

        # 2. Decaying numerical jitter.
        jitter = self.eps_min + (
            self.eps_max - self.eps_min
        ) * np.exp(
            -self.k_decay * self.current_epoch
        )

        # 3. GLSA-H weight update.
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                if (
                    not parameter.requires_grad
                    or name not in self.fisher
                    or name not in data_gradients
                    or name not in self.theta_star
                ):
                    continue

                momentum = self.beta_m * self.momentum[name]
                momentum = momentum + (
                    (1.0 - self.beta_m) * data_gradients[name]
                )
                self.momentum[name] = momentum

                prior_gradient = self.fisher[name] * (
                    parameter.detach() - self.theta_star[name]
                )

                momentum_vector = momentum.view(-1)
                prior_vector = prior_gradient.view(-1)

                cosine_similarity = torch.dot(
                    momentum_vector,
                    prior_vector,
                ) / (
                    torch.linalg.vector_norm(momentum_vector)
                    * torch.linalg.vector_norm(prior_vector)
                    + 1e-8
                )

                conflict_factor = float(
                    torch.clamp(
                        (1.0 - cosine_similarity) / 2.0,
                        0.0,
                        1.0,
                    )
                )

                layer_alpha = float(
                    np.clip(
                        self.alpha
                        * (
                            1.0
                            + conflict_factor * self.cf_weight
                        ),
                        0.1,
                        0.95,
                    )
                )

                direction = (
                    (1.0 - layer_alpha) * momentum
                    + layer_alpha * prior_gradient
                )

                newton_step = torch.clamp(
                    direction / (self.fisher[name] + jitter),
                    -0.01,
                    0.01,
                )
                parameter.data.sub_(self.lr * newton_step)

        return data_loss.item()

    def update_epoch(self):
        self.current_epoch += 1


def evaluate(model, loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(inputs)
            _, predictions = torch.max(outputs, dim=1)

            total += targets.size(0)
            correct += (predictions == targets).sum().item()

    return 100.0 * correct / max(1, total)


def class_wise_evaluate(
    model,
    loader,
    num_classes=10,
    label_offset=0,
):
    model.eval()
    class_correct = [0] * num_classes
    class_total = [0] * num_classes

    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs = model(inputs)
            _, predictions = torch.max(outputs, dim=1)

            for i in range(targets.size(0)):
                global_label = targets[i].item()
                local_label = global_label - label_offset

                if 0 <= local_label < num_classes:
                    class_correct[local_label] += (
                        predictions[i].item() == global_label
                    )
                    class_total[local_label] += 1

    class_wise_accuracy = [
        100.0 * correct / total if total > 0 else 0.0
        for correct, total in zip(class_correct, class_total)
    ]

    return class_wise_accuracy


def evaluate_task(model, loader, task_classes, device=DEVICE):
    """Evaluate in Task-IL mode using only the task-specific output classes."""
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

            total += targets.size(0)
            correct += (
                global_predictions == targets
            ).sum().item()

    return 100.0 * correct / max(1, total)


T1_CLASSES = list(range(0, 5))
T2_CLASSES = list(range(5, 10))


def main():
    task1_train_loader, task2_train_loader, task1_test_loader, task2_test_loader = get_loaders()

    model = SingleHeadResNet18(num_classes=10).to(DEVICE)
    criterion = nn.CrossEntropyLoss()

    task1_optimizer = optim.Adam(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=LR_T1,
    )

    print("\n" + "=" * 50)
    print("TASK 1 TRAINING (Adam)")
    print("=" * 50)

    for epoch in range(EPOCHS_T1):
        model.train()
        running_loss = 0.0

        for inputs, targets in task1_train_loader:
            inputs = inputs.to(DEVICE)
            targets = targets.to(DEVICE)

            task1_optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )
            task1_optimizer.step()

            running_loss += loss.item()

        average_loss = running_loss / max(
            1,
            len(task1_train_loader),
        )
        print(
            f"Epoch {epoch + 1}/{EPOCHS_T1} | "
            f"Loss: {average_loss:.4f}"
        )

    task1_before = evaluate_task(model, task1_test_loader, T1_CLASSES)
    print(
        f"\n--> Task 1 Accuracy "
        f"(Before Task 2): {task1_before:.2f}%"
    )

    print("\n" + "=" * 50)
    print("COMPUTING FISHER & ANCHOR")
    print("=" * 50)

    fisher = compute_fisher(
        model,
        task1_train_loader,
        DEVICE,
        n_batches=50,
        ema_decay=0.9,
    )

    theta_star = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }

    print("\n" + "=" * 50)
    print("TASK 2 TRAINING (GLSA-H)")
    print("=" * 50)

    engine = GLSA_H_Engine(
        model,
        fisher,
        theta_star,
        lr_init=LR_T2,
        alpha_init=ALPHA_INIT,
        cf_weight=2.0,
    )

    for epoch in range(EPOCHS_T2):
        total_loss = 0.0

        for inputs, targets in task2_train_loader:
            total_loss += engine.train_step(inputs, targets)

        engine.update_epoch()

        task1_accuracy = evaluate_task(model, task1_test_loader, T1_CLASSES)
        task2_accuracy = evaluate_task(model, task2_test_loader, T2_CLASSES)
        average_loss = total_loss / max(
            1,
            len(task2_train_loader),
        )

        print(
            f"Epoch {epoch + 1}/{EPOCHS_T2} | "
            f"Loss: {average_loss:.4f} | "
            f"T1 Acc: {task1_accuracy:.2f}% | "
            f"T2 Acc: {task2_accuracy:.2f}%"
        )

    task1_after = evaluate_task(model, task1_test_loader, T1_CLASSES)
    task2_final = evaluate_task(model, task2_test_loader, T2_CLASSES)
    forgetting = task1_before - task1_after
    average_accuracy = (task1_after + task2_final) / 2.0

    print("\n" + "=" * 50)
    print("FINAL EXPERIMENTAL RESULTS")
    print("=" * 50)
    print(f"Task 1 Initial Accuracy : {task1_before:.2f}%")
    print(f"Task 1 Final Accuracy : {task1_after:.2f}%")
    print(f"Task 2 Final Accuracy : {task2_final:.2f}%")
    print(f"Forgetting (T1 Loss) : {forgetting:.2f}%")
    print(f"Average Accuracy : {average_accuracy:.2f}%")

    print("\n" + "=" * 50)
    print("CLASS-WISE EVALUATION")
    print("=" * 50)

    print("\nTask 1 Class-wise Accuracy:")
    t1_class_wise_accuracy = class_wise_evaluate(model, task1_test_loader, num_classes=5)
    for class_idx, accuracy in enumerate(t1_class_wise_accuracy):
        print(f"Class {class_idx} : {accuracy:.2f}%")

    print("\nTask 2 Class-wise Accuracy:")
    t2_class_wise_accuracy = class_wise_evaluate(
        model,
        task2_test_loader,
        num_classes=5,
        label_offset=5,
    )
    for class_idx, accuracy in enumerate(t2_class_wise_accuracy):
        print(f"Class {class_idx + 5} : {accuracy:.2f}%")


if __name__ == "__main__":
    main()
