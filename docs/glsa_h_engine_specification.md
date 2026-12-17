# GLSA-H: implementation specification (current engine)

This document describes the behavior implemented by `GLSA_H_Engine` in
`optimizers/glsa_h.py`. It is an implementation description, not a claim
that every design choice has been theoretically validated.

## Reference implementation

The experiment entry point imports and instantiates `GLSA_H_Engine`.
The separate `GLSA_H(Optimizer)` class in the same module is a legacy,
non-equivalent variant and is not used by `main.py`.

## State

For each trainable parameter tensor `theta`, the engine stores:

- an anchor `theta_star`, captured after Task 1;
- a diagonal empirical Fisher estimate `F`;
- an exponential moving average of data gradients `m`;
- the previous data gradient `g_prev`.

The Fisher dictionary and anchor dictionary are keyed by parameter names.
Their keys, shapes, devices, dtypes, and finite values are validated at
initialization; Fisher values must also be nonnegative.

## Per-step computation

For a Task-2 minibatch, the engine computes the cross-entropy data loss and
its gradient:

`g_t = grad_theta L_t(theta_t)`.

The momentum state is updated as:

`m_t = beta_m * m_(t-1) + (1 - beta_m) * g_t`.

The learning rate uses the inner product of consecutive minibatch gradients:

`lr_t = clip(lr_(t-1) + beta_eta * dot(g_t, g_(t-1)) / (N_trainable + 1e-8), 1e-6, 5e-4)`.

`N_trainable` counts only trainable parameters. The positive hypergradient
sign increases the learning rate for aligned gradients and decreases it for
opposing gradients.

For each parameter tensor, the anchor-related term is:

`p_t = F * (theta_t - theta_star)`.

Cosine similarity is computed between `m_t` and `p_t`. If either vector has a
norm at or below `1e-12`, the conflict factor is set to zero; otherwise:

`CF = clip((1 - cosine(m_t, p_t)) / 2, 0, 1)`.

The mixing coefficient is:

`alpha = clip(alpha_init * (1 + cf_weight * CF), 0.1, 0.95)`.

The epoch-dependent jitter is:

`jitter = eps_min + (eps_max - eps_min) * exp(-k_decay * epoch)`.

Only the anchor direction is Fisher-preconditioned:

`prior_step = p_t / (F + jitter)`

`d_t = (1 - alpha) * m_t + alpha * prior_step`.

The task-gradient momentum is not divided by Fisher. The final update is:

`delta_t = clip(d_t, -0.01, 0.01)`

`theta_(t+1) = theta_t - lr_t * delta_t`.

## Fisher estimator

For each labeled example `n`, the engine computes its cross-entropy gradient
`g_n` in evaluation mode and accumulates:

`F = (1 / M) * sum_n(g_n ** 2)`.

This is the diagonal empirical Fisher using observed labels. It is not the
square of a minibatch-mean gradient or the model-predicted Fisher. The default
configuration processes the complete Task-1 training loader. `fisher_batches`
can cap the number of batches, and `fisher_chunk_size` bounds the vectorized
per-example gradient work. The model's prior training/evaluation mode is
restored after estimation.

## Important interpretation and limitations

- The anchor term is a diagonal-Fisher-weighted displacement from the
  Task-1 parameters. It is not itself the Fisher matrix.
- The anchor direction is divided elementwise by `F + jitter`; the update is
  clipped to a fixed interval of [-0.01, 0.01].
- The engine records the fraction of coordinates at the clipping boundary for
  each parameter tensor after every step. The experiment reports epoch means
  and saves the final epoch's per-parameter fractions.
- Ablations are implemented with explicit engine switches: disabling anchor
  preconditioning, conflict-adaptive mixing, or hypergradient learning-rate
  adaptation leaves the other GLSA-H components unchanged.
- Cosine similarity and conflict are calculated separately for each
  parameter tensor, not globally across the complete model.
- Per-example Fisher computation is more expensive than squaring a
  minibatch-mean gradient. Its implementation is vectorized in chunks to
  limit memory use.
- The experiment evaluates each task using only that task's output classes.
  This is Task-Incremental Learning (Task-IL), not Class-Incremental Learning
  (Class-IL).
- Reported metrics do not establish performance claims. Comparisons require
  multiple seeds, the exact configuration and software environment, and the
  complete evaluation protocol.

## Ablations before a research release

1. Compare empirical Fisher, anchor preconditioning, and clipping, using the
   recorded fraction of coordinates that hit the clipping limits.
2. Keep Task-IL and Class-IL results separate.
3. Report multiple seeds and all task-wise accuracies and forgetting metrics.
4. Tune the Fisher-anchor baseline strength only on a separate validation set;
   the configured default is exploratory, not a validated comparison.

## Fixed comparison configuration

The repository release configuration for the reproducible CIFAR-10 Task-IL
comparison uses:

- seeds: `[7, 17, 27, 37, 47]`;
- Task-2 learning rate: `0.0005`;
- GLSA-H initial alpha: `0.25`;
- conflict weight: `0.0`;
- five epochs per task;
- Fisher estimated from 22,500 Task-1 examples per seed;
- official test data excluded from parameter selection.
