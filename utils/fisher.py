import torch
import torch.nn.functional as functional
from torch.func import functional_call, grad, vmap


def compute_fisher(
    model,
    loader,
    device,
    n_batches=None,
    chunk_size=8,
):
    """Estimate the diagonal empirical Fisher from per-example gradients."""
    if n_batches is not None and n_batches <= 0:
        raise ValueError("n_batches must be positive or None.")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")

    trainable_parameters = {
        name: parameter
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if not trainable_parameters:
        raise ValueError("Fisher estimation requires trainable parameters.")

    fisher = {
        name: torch.zeros_like(parameter, device=device)
        for name, parameter in trainable_parameters.items()
    }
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
        chunk_size=chunk_size,
    )

    processed_batches = 0
    processed_examples = 0
    try:
        for batch_index, (inputs, targets) in enumerate(loader):
            if n_batches is not None and batch_index >= n_batches:
                break

            inputs = inputs.to(device)
            targets = targets.to(device)
            gradients = per_example_grad(
                trainable_parameters,
                inputs,
                targets,
            )

            with torch.no_grad():
                for name, gradient_batch in gradients.items():
                    fisher[name].add_(
                        gradient_batch.square().sum(dim=0)
                    )

            processed_batches += 1
            processed_examples += targets.size(0)
    finally:
        model.train(was_training)

    if processed_examples == 0:
        raise ValueError("Cannot estimate Fisher from an empty data loader.")

    with torch.no_grad():
        for estimate in fisher.values():
            estimate.div_(processed_examples)

    print(
        "--> Empirical Fisher calculated from "
        f"{processed_examples} examples in {processed_batches} batches"
    )
    return fisher
