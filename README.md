<div align="center">

# 📉 Logistic Regression from Scratch

**Vectorized Binary Classification in Pure NumPy — From Forward Pass to Live Gradient Descent**

[![Python 3.9+](https://shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![NumPy](https://shields.io/badge/NumPy-2.0%2B-013243?logo=numpy&logoColor=white)](https://numpy.org)
[![Matplotlib](https://shields.io/badge/Matplotlib-3.9%2B-11557C)](https://matplotlib.org)
[![uv](https://shields.io/badge/Built%20with-uv-DE5FE9)](https://github.com)
[![License: MIT](https://shields.io/badge/License-MIT-green.svg)](LICENSE)

<br>

[Overview](#-overview) •
[Live Demo](#-gradient-descent-in-action) •
[Project Structure](#-project-structure) •
[Installation](#-installation) •
[Usage](#-usage) •
[Math](#-mathematical-formulation)

</div>

---

## 📖 Overview

**`logistic-regression-from-scratch`** strips away high-level machine learning abstractions to expose the raw linear algebra and calculus behind binary classification.

Built cleanly as an installable Python package (`src/` layout) managed with [`uv`](https://github.com), it separates activation functions, clipped binary cross-entropy loss, gradient updates, and Matplotlib training animations into cohesive, single-responsibility modules.

---

## ✨ Key Features

* **Pure NumPy Vectorization:** Uses column-major feature matrices $X \in \mathbb{R}^{n \times m}$ and labels $Y \in \mathbb{R}^{1 \times m}$ for fast matrix-based forward and backward passes.
* **Numerical Stability Safeguards:**
  * Clips logits \(z \in [-500, 500]\) inside `ActivationFunction.sigmoid` to prevent `exp()` overflow.
  * Clips predicted probabilities $\hat{y} \in [10^{-15}, 1 - 10^{-15}]$
 inside `ErrorFunction.BinaryCrossEntropy` to prevent `log(0)` `-inf` errors.
* **Explicit Training Loop Control:** Exposes `forward_pass`, `predict_proba`, `backprop`, and `update_rule` separately so you can inspect gradients (`dw`, `db`) at every epoch.
* **Real-Time Convergence Animation:** Includes `animate_gradient_descent` powered by `matplotlib.animation.FuncAnimation` to visualize epoch-by-epoch cost decay.

---

## 🎬 Gradient Descent in Action

`plot_utils.animate_gradient_descent()` renders an interactive frame-by-frame animation tracking cost convergence on the marketing dataset (`examples/marketing_demo.py`):

<div align="center">

<!-- Replace with your GIF or drag-and-drop your Mac .mov screen recording on GitHub! -->
<img src="assets/marketing_convergence.gif" alt="Marketing Gradient Descent Animation" width="650">

</div>

---

## 🗂️ Project Structure

```text
logistic-regression-from-scratch/
├── assets/                                  # Exported training GIFs / screenshots
├── examples/
│   └── marketing_demo.py                    # End-to-end marketing conversion classification demo
├── src/
│   └── logistic_regression_from_scratch/
│       ├── __init__.py                      # Package exports (LogisticRegression, ErrorFunction, etc.)
│       ├── activations.py                   # Numerically stable Sigmoid activation
│       ├── loss.py                          # Clipped Binary Cross-Entropy & Cost computation
│       ├── model.py                         # Forward pass, backprop, parameter updates, & inference
│       └── plot_utils.py                    # Real-time Matplotlib FuncAnimation visualizer
├── pyproject.toml                           # Package metadata & uv_build configuration
├── uv.lock                                  # Deterministic dependency lockfile
├── .python-version                          # Pinned Python version
├── .gitignore
├── LICENSE
└── README.md
```

---

## 🚀 Installation

### Option 1: Using `uv` (Recommended)

This project is built and locked with **`uv`**. Clone the repository and sync the environment in seconds:

```bash
git clone https://github.com/Suriyaa-P/logistic-regression-from-scratch.git
cd logistic-regression-from-scratch

# Create virtual environment and install package + dependencies
uv sync
```

### Option 2: Using Standard `pip`

If you prefer standard `pip`, install the package in editable mode from the root directory:

```bash
git clone https://github.com/Suriyaa-P/logistic-regression-from-scratch.git
cd logistic-regression-from-scratch

python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -e .
```

---

## 💻 Usage

### 1. Running the Marketing Demo

Run the included marketing conversion demo directly from your terminal:

```bash
uv run python examples/marketing_demo.py
```

### 2. Custom Training Loop

> **Note on Matrix Shapes:** Following standard vectorized conventions, `LogisticRegression` expects features `X` of shape **`(n_features, m_samples)`** and labels `Y` of shape **`(1, m_samples)`**.

```python
import numpy as np
from logistic_regression_from_scratch import (
    LogisticRegression,
    ErrorFunction,
    animate_gradient_descent,
)

# Example dataset: 2 features, 4 samples -> X shape: (2, 4), Y shape: (1, 4)
X = np.array([
    [0.5, 1.2, 2.5, 3.1],
    [1.0, 0.8, 2.2, 2.9],
])
Y = np.array([[0, 0, 1, 1]])

n_inputs, m = X.shape

# Initialize model & loss function
model = LogisticRegression(n_inputs=n_inputs)
error = ErrorFunction()

learning_rate = 0.1
epochs = 200
cost_history = []

# Training loop
for epoch in range(epochs):
    # 1. Forward pass (probabilities)
    y_hat = model.predict_proba(X)

    # 2. Compute Binary Cross-Entropy cost
    cost = criterion.Cost(Y, y_hat, m)
    cost_history.append(cost)

    # 3. Backward pass (compute gradients)
    dw, db = model.backprop(X, Y, y_hat)

    # 4. Gradient descent parameter update
    model.update_rule(dw, db, lr=learning_rate)

# Inference & learned parameters
weights, bias = model.parameters()
predictions = model.predict(X, threshold=0.5)

print(f"Final Cost: {cost_history[-1]:.4f}")
print(f"Predictions: {predictions}")

# Launch real-time training animation
animate_gradient_descent(cost_history, interval=30)
```

---

## 🧮 Mathematical Formulation

### 1. Hypothesis & Sigmoid Activation (`activations.py`)
Given input matrix $X \in \mathbb{R}^{n \times m}$, weights $W \in \mathbb{R}^{n \times 1}$, and scalar bias $b \in \mathbb{R}$:

$$Z = W^T X + b$$

$$\hat{Y} = \sigma(Z) = \frac{1}{1 + e^{-\text{clip}(Z, -500, 500)}}$$

### 2. Clipped Binary Cross-Entropy Cost (`loss.py`)
Predictions are clipped to $\hat{y} \in [\epsilon, 1 - \epsilon]$ where $\epsilon = 10^{-15}$:

$$J(W, b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(\hat{y}^{(i)}) + (1 - y^{(i)}) \log(1 - \hat{y}^{(i)}) \right]$$

### 3. Vectorized Backpropagation (`model.py`)
Gradients with respect to weights and bias are computed and applied at learning rate $\alpha$:

$$dZ = \hat{Y} - Y, \qquad dW = \frac{1}{m} X dZ^T, \qquad db = \frac{1}{m} \sum_{i=1}^{m} dZ^{(i)}$$

$$W := W - \alpha \, dW, \qquad b := b - \alpha \, db$$

---

## 🏗️ Code Architecture

| Class / Function | Module | Key Methods | Description |
| :--- | :--- | :--- | :--- |
| **`LogisticRegression`** | `model.py` | `forward_pass(X)`<br>`predict_proba(X)`<br>`backprop(X, Y, Y_hat)`<br>`update_rule(dw, db, lr)`<br>`predict(X, threshold=0.5)`<br>`parameters()` | Core classifier holding `weights` and `bias` state. |
| **`ActivationFunction`** | `activations.py` | `sigmoid(z)` | Numerically clipped logistic sigmoid function. |
| **`ErrorFunction`** | `loss.py` | `BinaryCrossEntropy(y, y_hat)`<br>`Cost(y, y_hat, m)` | Element-wise log loss and scalar mean cost. |
| **`animate_gradient_descent`** | `plot_utils.py` | `(cost_history, interval=50, repeat=False)` | Renders an animated Matplotlib convergence curve. |

---

## 👤 Author & License

**Suriyaa-P** — [GitHub Profile](https://github.com/Suriyaa-P)

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.
