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

The fixed Kaggle configuration produced five-seed results on CIFAR-10
Task-IL with `alpha_init=0.25`, `lr_t2=0.0005`, and `cf_weight=0`.

| Method | Task 1 final | Task 2 final | Average final | Task 1 forgetting |
| --- | ---: | ---: | ---: | ---: |
| Fine-tuning | 35.42 +/- 5.52% | 96.20 +/- 0.38% | 65.81 +/- 2.83% | 59.70 +/- 5.48 pp |
| Fisher anchor | 35.57 +/- 5.31% | 96.13 +/- 0.38% | 65.85 +/- 2.73% | 59.55 +/- 5.28 pp |
| GLSA-H selected | 83.22 +/- 1.98% | 86.00 +/- 2.12% | 84.61 +/- 1.27% | 11.90 +/- 1.96 pp |

These results are research evidence on CIFAR-10 Task-IL. They do not establish
universal continual-learning superiority or medical, industrial, or real-time
readiness.

The Kaggle run used a Tesla T4 with PyTorch `2.11.0+cu130` and Torchvision
`0.26.0+cu130`.

## Method components in the current engine

- Rehearsal-free sequential training (no replay buffer in the current script).
- A per-example diagonal empirical Fisher estimate and Task-1 parameter anchor.
- Momentum over Task-2 data gradients.
- A cosine-similarity-derived conflict factor.
- An adaptive mixing coefficient.
- Epoch-decaying numerical jitter, Fisher-preconditioned anchor updates, and
  clipped parameter updates.

The precise operations implemented by the reference engine are documented in
[`docs/glsa_h_engine_specification.md`](docs/glsa_h_engine_specification.md).

## Comparative experiments

The default configuration runs five seeds for these Task-2 methods:

- `glsa_h`: full reference engine;
- `finetune`: ordinary Adam fine-tuning without a Task-1 retention term;
- `fisher_anchor`: Adam fine-tuning with a diagonal Fisher-weighted
  quadratic Task-1 anchor (EWC-style);
- `glsa_h_no_precondition`: GLSA-H without Fisher preconditioning of the
  anchor direction;
- `glsa_h_fixed_conflict`: GLSA-H with the conflict factor disabled;
- `glsa_h_fixed_lr`: GLSA-H without hypergradient learning-rate adaptation.

All methods for a seed start from the same Task-1 checkpoint and use the same
Task-2 batch order. Fisher is estimated on a separate, deterministic Task-1
loader with `drop_last=False`, so the last partial batch is included and no
random horizontal flip is applied.

Results are written to the configured JSON path with per-seed runs, epoch
metrics, clipping fractions, environment metadata, and mean/standard deviation
summaries. The default sweep is computationally expensive (30 Task-2 runs);
use fewer entries in `seeds` or `algorithms` for a smoke test. The
`fisher_anchor_lambda` value is a starting point for exploration, not a tuned
or validated hyperparameter; comparisons should use validation data if tuning
it.

## GLSA Studio prototype

Run the first Streamlit prototype from the repository root:

```bash
pip install -r requirements.txt
streamlit run glsa_studio.py
```

The prototype trains Task 1 (CIFAR-10 classes 0-4), then compares GLSA-H and
fine-tuning on Task 2 (classes 5-9). It provides the fixed research
configuration (`alpha_init=0.25`, `lr_t2=0.0005`, `cf_weight=0`), task-wise
accuracy metrics, loss visualization, JSON experiment export, and GLSA-H
checkpoint export.

This is a research demo, not a validated production service. GPU acceleration
is used automatically when available.

## Kaggle standalone runner

[`kaggle_experiment.py`](kaggle_experiment.py) contains the model, GLSA-H
engine, Fisher estimator, baselines, ablations, and experiment loop in one
file. In Kaggle, enable Internet and a GPU accelerator, upload/run this file,
and keep `PRETRAINED = True` to use the same pretrained ResNet-18 setup. It
downloads CIFAR-10 and the pretrained weights into the Kaggle working area
and checkpoints its JSON results after every completed method/seed run.

The runner reserves a stratified 10% of each class in the CIFAR-10 training
set for validation and fixes `cf_weight=0`. The final multi-seed evaluation
freezes the values selected on seed 7 validation (`alpha_init=0.25`,
`lr_t2=0.0005`) and uses seeds 7, 17, 27, 37, and 47. Fine-tuning, Fisher
anchor, and GLSA-H ablations use the same Task-2 learning rate for a fairer
comparison. Each method's best epoch is selected using validation accuracy;
the official test set is used only for final evaluation. Results include
completed/configured seeds separately, validation curves, learning-rate and
alpha diagnostics, and coordinate-weighted clipping rates.

This is a fixed-configuration evaluation, not another hyperparameter search.
Standard deviations are reported across completed seeds and remain unavailable
until at least two runs have completed.

## Repository structure

```text
.
├── config.yaml
├── kaggle_experiment.py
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
seeds: [7, 17, 27, 37, 47]
algorithms:
  - glsa_h
  - finetune
  - fisher_anchor
  - glsa_h_no_precondition
  - glsa_h_fixed_conflict
  - glsa_h_fixed_lr
epochs_t1: 5
epochs_t2: 5
batch_size: 64
lr_t1: 0.0001
lr_t2: 0.0005
fisher_batches: null
fisher_chunk_size: 8
fisher_anchor_lambda: 1.0
results_path: results/glsa_h_experiments.json

glsa_h:
  alpha_init: 0.25
  beta_m: 0.9
  beta_eta: 0.00001
  cf_weight: 0.0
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
and trains `layer4` and the classifier. Fisher estimation processes all
Task-1 examples by default and may take additional time. The configured
multi-seed, multi-method sweep may take substantially longer than one training
run.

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
