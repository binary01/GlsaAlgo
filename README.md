# GLSA-H

**GLSA-H** (Global-Local Structural Plasticity-Stability Alignment — Hybrid)
is a PyTorch research implementation of a rehearsal-free continual-learning
approach intended to mitigate catastrophic forgetting.

> **Research status:** This repository is under active methodological and
> reproducibility review. Reported numbers are preliminary repository results,
> not independently reproduced benchmarks. Please consult the experimental
> protocol and report the exact commit, configuration, seed, and environment
> when reproducing them.

## Current experiment

The current `main.py` experiment uses split CIFAR-10:

- Task 1: classes 0–4
- Task 2: classes 5–9
- Evaluation: task-specific output subsets are selected during evaluation.
  This is **Task-Incremental Learning (Task-IL)** evaluation, not
  Class-Incremental Learning (Class-IL).

The repository currently lists the following preliminary results:

| Metric | Reported result |
| --- | ---: |
| Task 1 initial accuracy | 95.48% |
| Task 1 final accuracy | 79.42% |
| Task 2 final accuracy | 88.02% |
| Task 1 forgetting | 16.06 percentage points |
| Average final task accuracy | 83.72% |

These values are retained for traceability but should not be treated as
verified until the experiment is rerun with documented seeds and environment.

## Method components in the current engine

- Rehearsal-free sequential training (no replay buffer in the current script).
- A diagonal Fisher estimate and Task-1 parameter anchor.
- Momentum over Task-2 data gradients.
- A cosine-similarity-derived conflict factor.
- An adaptive mixing coefficient.
- Epoch-decaying numerical jitter and clipped Fisher-preconditioned updates.

The precise operations implemented by the reference engine are documented in
[`docs/glsa_h_engine_specification.md`](docs/glsa_h_engine_specification.md).

## Repository structure

```text
.
├── config.yaml
├── main.py
├── requirements.txt
├── models/
│   ├── simple_cnn.py
│   └── resnet.py
├── optimizers/
│   └── glsa_h.py
├── utils/
│   └── fisher.py
└── docs/
    └── glsa_h_engine_specification.md
```

## Requirements and installation

- Python 3.9+
- PyTorch 2.0+
- torchvision 0.15+
- NumPy
- PyYAML

Install dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

The current `config.yaml` keys are:

```yaml
dataset: cifar10
num_tasks: 2
epochs_t1: 5
epochs_t2: 5
batch_size: 64
lr_t1: 0.0001
lr_t2: 0.0001

glsa_h:
  alpha_init: 0.618
  beta_m: 0.9
  beta_eta: 0.00001
  cf_weight: 2.0
  eps_min: 0.00001
  eps_max: 0.01
  k_decay: 0.5
```

## Run

From the repository root:

```bash
python main.py
```

The first run downloads CIFAR-10 and the pretrained ResNet-18 weights used by
`models/resnet.py`. The current model freezes the early ResNet feature layers
and trains `layer4` and the classifier.

## Reference implementation

`main.py` currently imports `GLSA_H_Engine` from
`optimizers/glsa_h.py`. The separate `GLSA_H(Optimizer)` class in that file
is not used by this experiment and is not the reference implementation for
the current reported results.

## Reproducibility and contributions

Before comparing results, record:

- Git commit and configuration;
- random seeds (Python, NumPy, PyTorch and data-loader workers);
- Python, PyTorch, torchvision and CUDA versions;
- hardware and pretrained-weight source;
- evaluation protocol (Task-IL or Class-IL);
- all task-wise accuracies and forgetting metrics.

See [`CONTRIBUTING.md`](CONTRIBUTING.md) when available and open an issue
for reproduction reports, methodological questions, or proposed experiments.
