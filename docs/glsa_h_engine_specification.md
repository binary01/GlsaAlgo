# GLSA-H: implementation specification (current engine)

This document describes the behavior implemented by `GLSA_H_Engine` in
`optimizers/glsa_h.py`. It is an implementation description, not a claim
that every design choice has been theoretically validated.

## Reference implementation

The experiment entry point imports and instantiates `GLSA_H_Engine`.
The separate `GLSA_H(Optimizer)` class in the same module is not used by
`main.py` and is not the reference implementation for this experiment.

## State

For each trainable parameter tensor `theta`, the engine stores:

- an anchor `theta_star`, captured after Task 1;
- a diagonal Fisher estimate `F`;
- an exponential moving average of data gradients `m`;
- the previous data gradient `g_prev`.

The Fisher dictionary and anchor dictionary are keyed by parameter names.

## Per-step computation

For a Task-2 minibatch, the engine computes the cross-entropy data loss and
its gradient:

`g_t = grad_theta L_t(theta_t)`.

The momentum state is updated as:

`m_t = beta_m * m_(t-1) + (1 - beta_m) * g_t`.

The current implementation adapts the scalar learning rate using the
dot product with the previous minibatch gradient:

`lr_t = clip(lr_(t-1) - beta_eta * dot(g_t, g_(t-1)) / (N + 1e-8), 1e-6, 5e-4)`.

Here `N` is currently the number of elements in all model parameters, including
parameters that may be frozen. This is the behavior of the current code and
is flagged for review before changing the published algorithm.

For each parameter tensor, the anchor-related term is:

`p_t = F * (theta_t - theta_star)`.

The implementation computes cosine similarity between `m_t` and `p_t`,
then:

`CF = clip((1 - cosine(m_t, p_t)) / 2, 0, 1)`.

The mixing coefficient is:

`alpha = clip(alpha_init * (1 + cf_weight * CF), 0.1, 0.95)`.

The mixed direction is:

`d_t = (1 - alpha) * m_t + alpha * p_t`.

The epoch-dependent jitter is:

`jitter = eps_min + (eps_max - eps_min) * exp(-k_decay * epoch)`.

Finally, the current engine applies:

`delta_t = clip(d_t / (F + jitter), -0.01, 0.01)`

`theta_(t+1) = theta_t - lr_t * delta_t`.

## Important interpretation and limitations

- The anchor term is a diagonal-Fisher-weighted displacement from the
  Task-1 parameters. It is not itself the Fisher matrix.
- The division by `F + jitter` is an elementwise diagonal preconditioner.
  Its behavior, especially for very small Fisher entries, must be covered by
  numerical tests and ablations.
- The current implementation clips the preconditioned update to a fixed
  interval of [-0.01, 0.01].
- The current cosine similarity and conflict factor are calculated separately
  for each parameter tensor, not globally across the complete model.
- The current Fisher estimate is produced by `utils/fisher.py` from squared
  minibatch-mean loss gradients combined with an EMA. This should be described
  precisely as the implemented estimator; it should not be conflated with
  every possible empirical-Fisher estimator.
- The current experiment evaluates each task using only that task's output
  classes. This is Task-Incremental Learning (Task-IL) evaluation, not
  Class-Incremental Learning (Class-IL).
- This specification does not establish performance claims. Reported metrics
  must be accompanied by reproducible runs, seeds, environment details, and
  complete evaluation protocol.

## Review items before a research release

1. Decide whether the hypergradient denominator should count only trainable
   parameters and whether the update should use a batch-averaged or
   parameter-wise normalization.
2. Define and test behavior for missing gradients, zero-norm vectors, and
   missing Fisher/anchor entries.
3. Validate the Fisher estimator and its normalization.
4. Compare the current elementwise Fisher preconditioning and clipping against
   clearly specified ablations.
5. Keep Task-IL and Class-IL results separate.
6. Add deterministic seed control and machine-readable result logging.
