import torch
import torch.nn as nn


def compute_fisher(
    model,
    loader,
    device,
    n_batches=50,
    ema_decay=0.9,
):
    """
    Estimate the diagonal Fisher information matrix using
    exponential moving average (EMA).
    """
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
                    fisher[name].mul_(ema_decay).add_(
                        parameter.grad.detach().square(),
                        alpha=1.0 - ema_decay,
                    )

        processed_batches += 1

    print(
        "--> Fisher calculated from "
        f"{processed_batches} batches (EMA={ema_decay})"
    )

    return fisher