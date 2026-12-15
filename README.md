# GLSA-H

**GLSA-H** (Global-Local Structural Plasticity-Stability Alignment — Hybrid) is a PyTorch implementation of a **rehearsal-free, buffer-free** continual-learning framework designed to mitigate catastrophic forgetting.

## Experimental Results

The experiment uses split CIFAR-10:

- **Task 1:** Classes 0–4
- **Task 2:** Classes 5–9

| Metric | Result |
| :--- | ---: |
| **Task 1 Initial Accuracy** | **95.48%** |
| **Task 1 Final Accuracy** | **79.42%** |
| **Task 2 Final Accuracy** | **88.02%** |
| **Forgetting Rate (Task 1)** | **16.06%** |
| **Average Task Accuracy** | **83.72%** |

> Results should be reproduced with the same seed, environment, hardware, and hyperparameters.

## Key Features

- **Rehearsal-free:** Uses no replay buffer or stored past-task samples.
- **Dynamic conflict factor:** Measures gradient conflict using cosine similarity.
- **Fisher-guided updates:** Uses diagonal Fisher information for stability-aware scaling.
- **Momentum adaptation:** Stabilizes data-gradient updates across training steps.
- **Numerical protection:** Uses jitter and update clipping to reduce instability.

## Project Structure

```text
glsa-h-continual-learning/
├── config.yaml
├── main.py
├── requirements.txt
├── README.md
├── models/
│   ├── simple_cnn.py
│   └── resnet.py
├── optimizers/
│   └── glsa_h.py
└── utils/
    └── fisher.py
```

## Requirements

- Python 3.9 or later
- PyTorch 2.0 or later
- torchvision 0.15 or later
- NumPy
- PyYAML

Install the dependencies:

```bash
pip install -r requirements.txt
```

## Configuration

The main hyperparameters are stored in `config.yaml`:

```yaml
dataset: cifar10
num_tasks: 2
epochs_per_task: 5
batch_size: 64
lr: 0.0001

glsa_h:
  alpha_base: 0.618
  alpha_min: 0.1
  alpha_max: 0.95
  w_cf: 2.0
  beta_m: 0.9
  beta_eta: 0.00001
  eps_min: 0.00001
  eps_max: 0.01
```

## Run the Experiment

From the project root, run:

```bash
python main.py
```

The script performs the following steps:

1. Downloads and splits CIFAR-10 into two tasks.
2. Trains Task 1.
3. Computes diagonal Fisher information and stores anchor weights.
4. Trains Task 2 with GLSA-H.
5. Reports task accuracies and forgetting.

## Core Components

- `main.py`: Runs the continual-learning experiment.
- `models/resnet.py`: Defines the pretrained ResNet18 model.
- `optimizers/glsa_h.py`: Implements the GLSA-H engine.
- `utils/fisher.py`: Estimates diagonal Fisher information using EMA.

## Output

The experiment reports:

- Training loss for each epoch
- Task 1 initial and final accuracy
- Task 2 final accuracy
- Forgetting rate on Task 1
- Average task accuracy