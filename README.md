# Self-Pruning Neural Network — CIFAR-10

A neural network that **learns to prune itself during training** using learnable gate parameters and L1 sparsity regularization.

---

## Quick Start

### Step 1 — Create a virtual environment (recommended)
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On Mac/Linux:
source venv/bin/activate
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Train the model
```bash
python train.py
```

This will:
- Download CIFAR-10 automatically (into `./data/`)
- Train 3 models with different lambda values (`1e-5`, `1e-4`, `1e-3`)
- Print a results table to the terminal
- Save gate distribution plots to `./outputs/`

> ⚠️ Training takes ~10–30 minutes on CPU, ~5–10 minutes with a GPU.

---

## Project Structure

```
self_pruning_nn/
├── train.py          ← Main script (model + training + evaluation)
├── REPORT.md         ← Written analysis and results
├── requirements.txt  ← Python dependencies
├── README.md         ← This file
├── data/             ← CIFAR-10 downloaded here (auto-created)
└── outputs/          ← Gate distribution plots saved here (auto-created)
```

---

## Expected Output (terminal)

```
🖥️  Using device: cpu

📦 Loading CIFAR-10...

=======================================================
  Training with λ = 1e-05
=======================================================
  Epoch   1/30 | Total Loss: 1.8823 | Cls: 1.8821 | Sparsity Loss: 11.23 | Test Acc: 38.12% | Sparsity: 2.1%
  Epoch   5/30 | ...
  ...
  ✓ Final Test Accuracy: 53.40%
  ✓ Final Sparsity Level: 15.2%
  ...

============================================================
  RESULTS SUMMARY
============================================================
  Lambda         Test Accuracy      Sparsity Level (%)
  ----------     --------------     ------------------
  1e-05          53.40%             15.2%
  0.0001         49.80%             52.7%
  0.001          38.60%             83.4%
============================================================
```

---

## Key Concepts

- **PrunableLinear**: Custom layer with a `gate_scores` parameter (same shape as weights). Gates = `sigmoid(gate_scores)`. Effective weight = `weight × gate`.
- **Sparsity Loss**: L1 norm of all gate values. Constant gradient encourages gates → 0.
- **Lambda (λ)**: Trade-off hyperparameter. Higher λ = more pruning, potentially less accuracy.

See `REPORT.md` for full analysis.
