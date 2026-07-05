# LDAT

**Learning Dynamics-Aware Training (LDAT)** is a closed-loop optimization framework for long-tailed medical image classification that regulates per-class loss weights according to observed learning dynamics — velocity, acceleration, and relative progress — rather than static class frequencies. It achieves **84.0% accuracy on ISIC2018 in just 50 epochs**, outperforming methods that require 200–1,000 epochs, with negligible computational overhead beyond standard training.

```mermaid
flowchart LR
    subgraph CLOSED["Closed-Loop LDAT Pipeline"]
        direction LR
        A["🏋️ Train\nWeighted CE Loss\nw_c · ℓ(f(x), y)"] --> B["📊 Evaluate\nPer-Class\nVal Accuracy"]
        B --> C["📈 Estimate\nVelocity · EMA\nAcceleration"]
        C --> D["⚖️ Regulate\nRelative Progress\nMomentum Update\nDecay + Clamp"]
        D -->|"Updated w_c"| A
    end

    I["🔢 Init\nw_c = 1 + log(n_max/n_c)"] --> A

    style CLOSED fill:#1a1a2e,stroke:#e94560,stroke-width:2px,color:#eee
    style A fill:#16213e,stroke:#0f3460,color:#eee
    style B fill:#16213e,stroke:#0f3460,color:#eee
    style C fill:#16213e,stroke:#0f3460,color:#eee
    style D fill:#16213e,stroke:#0f3460,color:#eee
    style I fill:#0f3460,stroke:#e94560,color:#eee
```

> **Diagram ↔ Code**: `Train` → training loop in `train_ldat.py` (weighted `CrossEntropyLoss`); `Evaluate` → `evaluate()` function; `Estimate` → velocity/EMA computation within each experiment function; `Regulate` → momentum update + decay + clamp logic; `Init` → log-frequency initialization at experiment start.

## Installation

```bash
git clone https://github.com/parthupman/learning-dynamics-aware-training.git
cd learning-dynamics-aware-training
pip install -r requirements.txt
```

**Requirements**: Python ≥ 3.8, PyTorch ≥ 1.10, a CUDA-capable GPU (recommended).

## Quick Start

```python
# Run LDAT on ISIC2018 (HAM10000) for 50 epochs
python train_ldat.py --dataset 9 --experiment 5 --epochs 50
```

The script will automatically download the dataset (HAM10000 via Google Drive, ~3 GB), train an ImageNet-pretrained ResNet-50, and report per-class accuracy, macro F1, tail accuracy, and conformal prediction metrics.

<details>
<summary>Dataset index reference</summary>

| Index | Dataset | Classes | Image Size | Notes |
|:---:|:---|:---:|:---:|:---|
| 1 | DermaMNIST | 7 | 28 | MedMNIST |
| 2 | RetinaMNIST | 5 | 28 | MedMNIST |
| 3 | OrganAMNIST | 11 | 28 | MedMNIST |
| 4 | TissueMNIST | 8 | 28 | MedMNIST |
| 5 | CIFAR-100 | 100 | 32 | |
| 6 | ChestMNIST | 14 | 28 | MedMNIST |
| 7 | PathMNIST | 9 | 28 | MedMNIST |
| 8 | BloodMNIST | 8 | 28 | MedMNIST |
| 9 | HAM10000 (ISIC2018) | 7 | 224 | ResNet-50 |
| 10 | PneumoniaMNIST | 2 | 28 | MedMNIST |
| 11 | OCTMNIST | 4 | 28 | MedMNIST |
| 12 | OrganCMNIST | 11 | 28 | MedMNIST |
| 13 | OrganSMNIST | 11 | 28 | MedMNIST |
| 14 | CIFAR-100-LT | 100 | 32 | Long-tailed |
| 15 | APTOS2019 | 5 | 224 | Kaggle, ResNet-50 |
| 16 | OCTA-500 | 7 | 224 | ResNet-50 |

</details>

## Reproducing the Paper

All results in the paper use the LDAT method (Experiment 5: HAB-v11 Optimal) with **50 epochs**, **Adam optimizer** (lr=1e-4, weight decay=1e-4), **StepLR scheduler** (step=20, γ=0.1), and an ImageNet-pretrained **ResNet-50** backbone.

**ISIC2018** (corresponding to Table 1):
```bash
python train_ldat.py --dataset 9 --experiment 5 --epochs 50
```
This should give: `Overall Accuracy: 84.03% | F1-score: 83.94%`

**APTOS2019** (corresponding to Table 1):
```bash
python train_ldat.py --dataset 15 --experiment 5 --epochs 50
```
This should give: `Overall Accuracy: 69.7% | F1-score: 68.9%`

**OCTA-500** (corresponding to Table 1):
```bash
python train_ldat.py --dataset 16 --experiment 5 --epochs 50
```
This should give: `Overall Accuracy: 42.9% | F1-score: 33.3%`

> **Note**: APTOS2019 requires Kaggle API credentials. Set up your `~/.kaggle/kaggle.json` before running. OCTA-500 is downloaded automatically.

**Run all baselines** (ERM, Focal Loss, cRT, Weight Balancing, etc.):
```bash
python train_ldat.py --dataset 9 --experiment ALL --epochs 50
```

**Run ablation studies** (corresponding to Tables 2 & 3):
```bash
# Table 2: High-level progressive ablation
python train_ldat.py --dataset 9 --experiment 7 --epochs 50

# Table 3: Design-choice ablation
python train_ldat.py --dataset 9 --experiment 6 --epochs 50
```

## Results

### Comparison to State-of-the-Art (Table 1)

| Method | Epochs | ISIC2018 Acc | ISIC2018 F1 | APTOS2019 Acc | APTOS2019 F1 | OCTA500 Acc | OCTA500 F1 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| CE - resample | 200 | 0.742 | 0.725 | 0.536 | 0.509 | 0.333 | 0.214 |
| Focal Loss | 200 | 0.781 | 0.748 | 0.660 | 0.632 | 0.383 | 0.204 |
| LDAM | 200 | 0.752 | 0.715 | 0.593 | 0.580 | 0.278 | 0.124 |
| Decouple-cRT | 90+10 | 0.685 | 0.613 | 0.422 | 0.403 | 0.254 | 0.105 |
| Decouple-τ-norm | 90+10 | 0.699 | 0.654 | 0.431 | 0.407 | 0.255 | 0.102 |
| MiSLAS | 180+10 | 0.800 | 0.798 | 0.464 | 0.430 | 0.200 | 0.071 |
| ResLT | 200+30 | 0.621 | 0.615 | 0.444 | 0.403 | 0.240 | 0.100 |
| BCL | 800 | 0.786 | 0.786 | 0.660 | 0.654 | 0.400 | 0.214 |
| GPaCo | 400+30 | 0.800 | 0.803 | 0.596 | 0.518 | 0.260 | 0.186 |
| BPaCo | 1000 | 0.822 | 0.820 | 0.676 | 0.671 | 0.400 | 0.216 |
| LOS | 200+20 | 0.762 | 0.741 | 0.592 | 0.535 | 0.259 | 0.196 |
| FCB | 200 | 0.771 | 0.749 | 0.597 | 0.527 | 0.289 | 0.193 |
| LFN | 100 | 0.768 | 0.778 | 0.581 | 0.505 | 0.376 | 0.211 |
| **LDAT (Ours)** | **50** | **0.840** | **0.839** | **0.697** | **0.689** | **0.429** | **0.333** |

### High-Level Ablation (Table 2, ISIC2018)

| Variant | Accuracy |
|:---|:---:|
| ERM (baseline) | 0.718 |
| + Static Weighting | 0.762 |
| + Velocity | 0.785 |
| + EMA | 0.801 |
| + Relative Velocity | 0.814 |
| + Acceleration | 0.825 |
| + Adaptive Interval | 0.829 |
| + Momentum | 0.834 |
| **Full Method (+ Decay)** | **0.840** |

### Design-Choice Ablation (Table 3, ISIC2018)

Default configuration: 84.03% Accuracy, 83.94% F1-score.

| Factor | Setting | Accuracy (%) | F1-score |
|:---|:---|:---:|:---:|
| Update scope | Tail-only (default) | 84.03 | 83.94 |
| | All classes | 81.51 | 81.70 |
| Velocity window K | K=2 | 79.83 | 80.16 |
| | K=3 | 81.51 | 81.43 |
| | K=5 (default) | 84.03 | 83.94 |
| | K=7 | 83.51 | 82.48 |
| | K=10 | 82.35 | 82.67 |
| Weight decay γ | γ=1.0 (none) | 83.19 | 83.29 |
| | γ=0.995 (default) | 84.03 | 83.94 |
| | γ=0.992 | 82.35 | 82.79 |
| | γ=0.990 | 81.51 | 81.68 |
| | γ=0.988 | 81.51 | 81.65 |
| | γ=0.98 | 80.67 | 80.90 |
| Weight step ηw | ηw=0.1 | 78.15 | 78.40 |
| | ηw=0.2 | 82.51 | 82.56 |
| | ηw=0.3 (default) | 84.03 | 83.94 |
| | ηw=0.4 | 82.67 | 82.10 |
| | ηw=0.5 | 81.51 | 81.72 |

## Repository Structure

```
learning-dynamics-aware-training/
├── train_ldat.py       # Main experiment runner (~4,600 lines): LDAT, baselines, ablations
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── LICENSE             # Apache-2.0
├── CITATION.cff        # Citation metadata
└── .gitignore          # ML-standard ignores
```

`train_ldat.py` is a self-contained experiment runner. It includes dataset loading (MedMNIST, HAM10000, APTOS2019, OCTA-500, CIFAR-100-LT), model definitions (ResNet-18/32/50), all training methods (LDAT, ERM, Focal Loss, LDAM, cRT, Weight Balancing, LOS, FCB, Focal-SAM), ablation configurations, evaluation with conformal prediction, and result reporting — all in a single file.

## Pre-trained Models

⟨▢⟩ *Coming soon.* Pre-trained checkpoints will be released after the review process.

## Citation

If you use this code, please cite:

```bibtex
@inproceedings{ldat2026,
  title={Learning Dynamics-Aware Training for Long-Tailed Medical Imaging},
  author={Anonymous},
  year={2026}
}
```

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
