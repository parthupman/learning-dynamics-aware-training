# LDAT: Learning Dynamics-Aware Training

Code for the paper **"Learning to Reweight Long-Tailed Medical Images"** (under review).

Medical image datasets are often long-tailed: rare diseases have far fewer samples than common ones. Most long-tailed methods fix the importance of a class from its sample count before training starts. But a class with few samples is not necessarily hard to learn, and how hard it is can change during training.

**Learning Dynamics-Aware Training (LDAT)** uses per-class validation accuracy to estimate how each class is learning. It then adapts the cross-entropy loss weights of the tail classes during training. The weights are regulated using relative learning speed, acceleration, momentum and decay. LDAT does not change the network and adds no auxiliary learning objective.

On ISIC2018, APTOS2019 and OCTA-500, LDAT trained for 50 epochs obtains higher accuracy and macro-F1 than the compared methods under their reported training schedules (Table 1). It also improves tail-class accuracy by 10.4 to 24.4 percentage points (Table 4). Table 1 reports single runs; the multi-seed results are in Table 7.

## Method

```mermaid
flowchart LR
    subgraph TRAIN["Training pipeline"]
        direction LR
        X["Image"] --> E["ResNet-50<br/>encoder + classifier"] --> L["Class-weighted CE<br/>w_c · ℓ(f(x), y)"]
    end
    subgraph REG["Dynamics-aware weight regulator (after every epoch)"]
        direction LR
        A["Per-class<br/>val accuracy a_c"] --> V["Velocity v_c<br/>window K = 5"] --> S["EMA ṽ_c<br/>α = 0.9"]
        S --> R["Relative velocity<br/>r_c = ṽ_c − mean"]
        S --> C["Acceleration<br/>Δ_c = ṽ_c(t) − ṽ_c(t−1)"]
        R --> D["Decision rule, tail only<br/>δ_c ∈ {+1.5, +1.0, −0.5, 0}<br/>adaptive interval 3–15"]
        C --> D
        D --> M["Momentum β = 0.8<br/>step η_w = 0.3"] --> W["Decay to 1, γ = 0.995<br/>clip to [1, 12]"]
    end
    I["Init<br/>w_c = 1 + log(n_max / n_c)"] --> L
    L -- "model after epoch t" --> A
    W -- "weights for epoch t+1" --> L
```

The classifier is trained with class-weighted cross-entropy:

$$\mathcal{L}(\theta^{(t)}) = \frac{1}{B}\sum_{i\in\mathcal{B}} w^{(t)}_{y_i}\,\ell\big(f_{\theta^{(t)}}(x_i), y_i\big), \qquad w^{(0)}_c = 1 + \log\frac{n_{\max}}{n_c}.$$

After each epoch, the per-class validation accuracy $a_c^{(t)}$ (in %) drives the weight update:

| Step | Rule |
|:---|:---|
| Velocity | $v_c^{(t)} = (a_c^{(t)} - a_c^{(t-K)})/K$ |
| EMA smoothing | $\tilde v_c^{(t)} = \alpha\,\tilde v_c^{(t-1)} + (1-\alpha)\,v_c^{(t)}$ |
| Relative velocity | $r_c^{(t)} = \tilde v_c^{(t)} - \frac{1}{C}\sum_{c'} \tilde v_{c'}^{(t)}$ |
| Acceleration | $\Delta_c^{(t)} = \tilde v_c^{(t)} - \tilde v_c^{(t-1)}$ |
| Target adjustment (tail classes) | $\delta_c = \delta_1$ if $\Delta_c < \tau_{\text{dec}}$; else $\delta_2$ if $r_c < -\tau_r$; else $-\delta_3$ if $r_c > \tau_r$; else $0$ |
| Momentum | $m_c^{(t)} = \beta\,m_c^{(t-1)} + (1-\beta)\,\delta_c^{(t)}$ |
| Weight update | $w_c^{(t+1)} = w_c^{(t)} + \eta_w\,m_c^{(t)}$ |
| Neutral decay | $w_c \leftarrow 1 + \gamma\,(w_c - 1)$ |
| Clipping | $w_c \leftarrow \mathrm{clip}(w_c, 1, 12)$ |

| Hyperparameter | Value | | Hyperparameter | Value |
|:---|:---:|---|:---|:---:|
| Velocity window $K$ | 5 | | Target adjustments $\delta_1, \delta_2, \delta_3$ | 1.5, 1.0, 0.5 |
| EMA coefficient $\alpha$ | 0.9 | | Momentum $\beta$ | 0.8 |
| Deceleration threshold $\tau_{\text{dec}}$ | −0.1 | | Weight step $\eta_w$ | 0.3 |
| Relative threshold $\tau_r$ | 0.3 | | Decay $\gamma$ | 0.995 |
| Weight bounds | [1, 12] | | Update interval | 3–15 epochs (adaptive) |

All controller constants were selected on ISIC2018 validation and used unchanged on APTOS2019 and OCTA-500.

**Adaptive update interval.** Each tail class is checked every $I_c$ epochs, starting at $I_c = 10$. A deceleration correction shortens the interval by 2 and a slower-than-average correction shortens it by 1. A faster-than-average correction lengthens it by 1. A dead-zone check leaves it unchanged. The interval is kept within [3, 15] epochs.

**Training setup.** ImageNet-pretrained ResNet-50, 224×224 inputs with ImageNet normalization, Adam (lr 1e-4, weight decay 1e-4), StepLR (×0.1 every 20 epochs), 50 epochs.

**Code map.** LDAT is `exp4_hab_v11` in `train_ldat.py` (run by default):
- weighted loss: `(losses * current_boosts[labels]).mean()`
- per-class validation accuracy: `evaluate()`
- velocity, EMA, relative velocity, acceleration, the decision rule, the adaptive interval, momentum, decay and clipping: the per-epoch update block of `exp4_hab_v11`
- initial weights: `np.log(max_count / train_counts[c]) + 1.0`

`HAB-v11` is the method's internal name in the code.

## Installation

```bash
git clone https://github.com/parthupman/learning-dynamics-aware-training.git
cd learning-dynamics-aware-training
pip install -r requirements.txt
```

**Requirements**: Python ≥ 3.8, PyTorch ≥ 1.10, a CUDA-capable GPU (recommended).

## Datasets and protocol

| `--dataset` | Dataset | Classes | How to obtain |
|:---:|:---|:---:|:---|
| 9 | ISIC2018 (HAM10000), dermoscopy, training imbalance ≈ 58:1 | 7 | Downloaded automatically (Google Drive via `gdown`), or place the Kaggle *skin-cancer-mnist-ham10000* files in `./archive` or `./ham10000_data` |
| 15 | APTOS2019, fundus, 5 DR grades | 5 | Kaggle API (`~/.kaggle/kaggle.json`) or a pre-attached Kaggle input; the script tries several sources |
| 16 | OCTA-500, 7-class disease setting, training imbalance ≈ 103:1 | 7 | **Not downloaded automatically.** Get it from IEEE DataPort or Kaggle and place it in `./OCTA-500` or `./octa500_data` (needs `Text labels 3mm.csv`, `Text labels 6mm.csv` and the `OCTA(FULL)` projection maps) |

Following BPaCo (Cai et al., 2024), training data are long-tailed and the test set is class-balanced:

- Each dataset is split into stratified train/validation/test sets (70/15/15) with a fixed seed (42).
- The test split is then balanced by subsampling every class to the size of its smallest test class. On a balanced test set, accuracy equals balanced accuracy.
- The validation set keeps the natural distribution. It provides the per-class accuracies that drive LDAT's weight updates.
- No extra training data, ensembling or test-time augmentation is used.

The script also supports MedMNIST variants, CIFAR-100 and CIFAR-100-LT (`--dataset 1`–`14`); these are not used in the paper.

<details>
<summary>All dataset indices</summary>

| Index | Dataset | Classes | Image size |
|:---:|:---|:---:|:---:|
| 1 | DermaMNIST | 7 | 28 |
| 2 | RetinaMNIST | 5 | 28 |
| 3 | OrganAMNIST | 11 | 28 |
| 4 | TissueMNIST | 8 | 28 |
| 5 | CIFAR-100 | 100 | 32 |
| 6 | ChestMNIST | 14 | 28 |
| 7 | PathMNIST | 9 | 28 |
| 8 | BloodMNIST | 8 | 28 |
| 9 | HAM10000 (ISIC2018) | 7 | 224 |
| 10 | PneumoniaMNIST | 2 | 28 |
| 11 | OCTMNIST | 4 | 28 |
| 12 | OrganCMNIST | 11 | 28 |
| 13 | OrganSMNIST | 11 | 28 |
| 14 | CIFAR-100-LT | 100 | 32 |
| 15 | APTOS2019 | 5 | 224 |
| 16 | OCTA-500 | 7 | 224 |

</details>

## Running LDAT

```bash
python train_ldat.py --dataset 9    # ISIC2018
python train_ldat.py --dataset 15   # APTOS2019
python train_ldat.py --dataset 16   # OCTA-500

# another seed (training randomness and the balanced test subsample)
python train_ldat.py --dataset 9 --seed 43

# ablations on ISIC2018
python train_ldat.py --dataset 9 --experiment 7   # Table 3, cumulative component ablation
python train_ldat.py --dataset 9 --experiment 6   # Table 5, design-choice ablation
```

By default the script trains LDAT for 50 epochs. Each run prints per-epoch train/validation/test accuracy and validation tail accuracy. At the end it prints test accuracy, macro (balanced) accuracy, macro-F1, head/tail accuracy, rarest-class accuracy and conformal-prediction statistics. It writes these, plus per-class accuracy and the confusion matrix, to `./<dataset>_exp<N>_results.json`. `python train_ldat.py --help` lists the baselines (focal loss, ERM, cRT, LOS, FCB and others) and all options.

Not included in this repository: LFN (Table 2), the Table 6 sensitivity runs, and the Table 7 variants other than seed variation (accuracy-level feedback, cosine schedule, independent test draws, full stratified test).

## Results

All numbers below are copied from the paper. "Acc." is accuracy on the class-balanced test set; "F1" is macro-F1.

### Table 1: Comparison under reported training schedules

LOS, FCB and LFN were rerun on these datasets; the other baseline rows are results reported in earlier work on the same medical benchmarks. Epoch counts include both stages for methods with classifier retraining.

| Method | Epochs | ISIC2018 Acc. | ISIC2018 F1 | APTOS2019 Acc. | APTOS2019 F1 | OCTA500 Acc. | OCTA500 F1 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| CE - resample | 200 | 0.742 | 0.725 | 0.536 | 0.509 | 0.333 | 0.214 |
| Focal loss | 200 | 0.781 | 0.748 | 0.660 | 0.632 | 0.383 | 0.204 |
| LDAM | 200 | 0.752 | 0.715 | 0.593 | 0.580 | 0.278 | 0.124 |
| Decouple-cRT | 90+10 | 0.685 | 0.613 | 0.422 | 0.403 | 0.254 | 0.105 |
| Decouple-τ-norm | 90+10 | 0.699 | 0.654 | 0.431 | 0.407 | 0.255 | 0.102 |
| MiSLAS | 180+10 | 0.800 | 0.798 | 0.464 | 0.430 | 0.200 | 0.071 |
| ResLT | 200+30 | 0.621 | 0.615 | 0.444 | 0.403 | 0.240 | 0.100 |
| CL | 1,000 | 0.350 | 0.304 | 0.464 | 0.441 | 0.293 | 0.226 |
| CL - resample | 1,000 | 0.600 | 0.602 | 0.460 | 0.452 | 0.267 | 0.108 |
| SCL | 350+10 | 0.594 | 0.435 | 0.604 | 0.585 | 0.213 | 0.105 |
| BCL | 800 | 0.786 | 0.786 | 0.660 | 0.654 | 0.400 | 0.214 |
| PaCo | 400+30 | 0.715 | 0.702 | 0.596 | 0.517 | 0.240 | 0.149 |
| GPaCo | 400+30 | 0.800 | 0.803 | 0.596 | 0.518 | 0.260 | 0.186 |
| BPaCo | 1000 | 0.822 | 0.820 | 0.676 | 0.671 | 0.400 | 0.216 |
| LOS | 200+20 | 0.762 | 0.741 | 0.592 | 0.535 | 0.259 | 0.196 |
| FCB | 200 | 0.771 | 0.749 | 0.597 | 0.527 | 0.289 | 0.193 |
| LFN | 100 | 0.768 | 0.778 | 0.581 | 0.505 | 0.376 | 0.211 |
| **LDAT (ours)** | **50** | **0.840** | **0.839** | **0.697** | **0.689** | **0.429** | **0.333** |

These results are not directly comparable to reduced-label-space tasks (e.g. binary skin-lesion detection, 3- or 4-class OCTA-500) or to naturally imbalanced test sets.

### Table 2: Fixed 50-epoch budget

LOS, FCB and LDAT are controlled reruns (same split, harness and checkpoint rule). Focal loss and LFN are additional 50-epoch results. The original LDAT reference run is listed for comparison. BCL and BPaCo are not truncated to 50 epochs, because their contrastive schedules are much longer.

| Method | ISIC2018 Acc. | ISIC2018 F1 | APTOS2019 Acc. | APTOS2019 F1 | OCTA500 Acc. | OCTA500 F1 |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| Focal loss | .496 | .441 | .426 | .343 | .228 | .134 |
| LFN | .695 | .711 | .507 | .439 | .328 | .174 |
| LOS | .445 | .446 | .366 | .293 | .143 | .041 |
| FCB | .454 | .423 | .386 | .330 | .143 | .041 |
| **LDAT (controlled rerun)** | **.815** | **.818** | **.655** | **.638** | **.429** | **.333** |
| LDAT (reference run) | .840 | .839 | .697 | .689 | .429 | .333 |

With a cosine schedule instead of StepLR, LDAT obtains 82.35% accuracy and 82.54% macro-F1 on ISIC2018. On ISIC2018, LDAT reaches 95% of its 50-epoch best by epoch 22.

### Table 3: Cumulative ablation (ISIC2018)

Components are added one at a time and kept in later rows.

| Variant | Init | Vel | EMA | Rel | Accel | Int | Mom | Decay | Acc. |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| ERM | – | – | – | – | – | – | – | – | .718 |
| Static weighting | ✓ | – | – | – | – | – | – | – | .762 |
| + Velocity | ✓ | ✓ | – | – | – | – | – | – | .785 |
| + EMA | ✓ | ✓ | ✓ | – | – | – | – | – | .801 |
| + Relative velocity | ✓ | ✓ | ✓ | ✓ | – | – | – | – | .814 |
| + Acceleration | ✓ | ✓ | ✓ | ✓ | ✓ | – | – | – | .825 |
| + Adaptive interval | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | – | .829 |
| + Momentum | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | – | .834 |
| **+ Decay (LDAT)** | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | **.840** |

### Table 4: Head and tail accuracy (%)

"Best prior" is the comparison method used in the paper's head–tail analysis.

| Dataset | Head: best prior | Head: LDAT | Tail: best prior | Tail: LDAT | Tail gain (pp) |
|:---|:---:|:---:|:---:|:---:|:---:|
| ISIC2018 | 94.1 | 93.5 | 59.9 | 71.1 | +11.2 |
| APTOS2019 | 92.7 | 89.6 | 58.3 | 68.7 | +10.4 |
| OCTA500 | 58.1 | 54.5 | 14.9 | 39.3 | +24.4 |

### Table 5: Design-choice ablation (ISIC2018)

Each row changes one design choice and keeps the rest at the default (84.03% accuracy, 83.94% F1).

| Factor | Setting | Accuracy (%) | F1-score |
|:---|:---|:---:|:---:|
| Update scope | **Tail-only (default)** | **84.03** | **83.94** |
| | All classes | 81.51 | 81.70 |
| Velocity window K | K = 2 | 79.83 | 80.16 |
| | K = 3 | 81.51 | 81.43 |
| | **K = 5 (default)** | **84.03** | **83.94** |
| | K = 7 | 83.51 | 82.48 |
| | K = 10 | 82.35 | 82.67 |
| Weight decay γ | γ = 1.0 (none) | 83.19 | 83.29 |
| | **γ = 0.995 (default)** | **84.03** | **83.94** |
| | γ = 0.992 | 82.35 | 82.79 |
| | γ = 0.990 | 81.51 | 81.68 |
| | γ = 0.988 | 81.51 | 81.65 |
| | γ = 0.98 | 80.67 | 80.90 |
| Weight step η_w | η_w = 0.1 | 78.15 | 78.40 |
| | η_w = 0.2 | 82.51 | 82.56 |
| | **η_w = 0.3 (default)** | **84.03** | **83.94** |
| | η_w = 0.4 | 82.67 | 82.10 |
| | η_w = 0.5 | 81.51 | 81.72 |

### Table 6: Additional controller sensitivity (ISIC2018, separate diagnostic setting)

This setting has a different reference accuracy from Table 5, so compare values within this table only.

| Parameter | Settings | Accuracy (%) |
|:---|:---|:---|
| EMA α | 0.80 / 0.90 / 0.95 | 78.99 / 80.67 / 81.51 |
| Momentum β | 0.70 / 0.80 / 0.90 | 80.67 / 80.67 / 81.51 |
| Relative threshold τ_r | 0.15 / 0.30 / 0.60 | 78.99 / 80.67 / 78.99 |
| Upper bound | 8 / 12 | 81.51 / 80.67 |

### Table 7: Robustness diagnostics (accuracy, %)

| Dataset | Setting | Accuracy (%) |
|:---|:---|:---:|
| ISIC2018 | 5 seeds, velocity | 80.0 ± 4.0 |
| ISIC2018 | 5 seeds, accuracy level | 80.3 ± 4.4 |
| ISIC2018 | 5 seeds, cosine schedule | 81.2 ± 3.2 |
| ISIC2018 | 5 independent test draws | 83.0 ± 2.9 |
| ISIC2018 | Full stratified test, 5 seeds (n = 1503) | 81.34 ± 1.25 |
| APTOS2019 | 10 seeds, original study | 68.69 ± 2.74 |
| APTOS2019 | 5 seeds, best-epoch diagnostic | 69.7 ± 2.04 |
| APTOS2019 | 5 independent test draws | 71.7 ± 1.5 |
| OCTA500 | 10 seeds, best-epoch diagnostic | 42.9 ± 16.5 |
| OCTA500 | 10 seeds, validation-selected | 38.6 ± 15.1 |
| OCTA500 | 5 independent test draws | 50.0 ± 10.1 |

The ten-seed APTOS2019 study gives 68.69 ± 2.74% accuracy and 68.00 ± 2.75% macro-F1. The variation on OCTA-500 is large, so the single-run OCTA-500 result should not be read as evidence of consistently large gains over every baseline. A best-epoch test result is not a substitute for validation-based checkpoint selection. "Accuracy level" is a variant driven by the current validation accuracy instead of its velocity; it performs comparably.

### Table 8: Extended training (APTOS2019, %)

| Epochs | Accuracy | Macro-F1 | Tail accuracy |
|:---:|:---:|:---:|:---:|
| 50 | 70.3 | 69.6 | 51.7 |
| 100 | 71.0 | 69.8 | 48.3 |
| 200 | 71.0 | 69.8 | 48.3 |

In a separate 150-epoch run, tail validation accuracy peaks at 76.8% by epoch 17 and stays at about 73% from epoch 100 onwards. Mean tail weight decreases from 3.84 at epoch 1 to 3.50, 3.03 and 2.59 at epochs 50, 100 and 150. This is consistent with neutral decay as the model converges, not with uncontrolled weight growth.

### Class-weight analysis (logged runs)

- **ISIC2018:** the weight of *vasc* (n = 99) is increased eight times (mean weight 4.81). *bkl* is reduced four times (mean 2.55). *df* (n = 81) receives five upward corrections (mean 4.67). The head class *nv* receives no corrections and stays at weight 1.
- **OCTA-500:** RVO (7 training samples) learns slower than average in 37 of 49 epochs and receives sustained increases (mean weight 4.12).
- All three non-zero branches of the decision rule occur. On ISIC2018, per tail class and run, the deceleration branch fires 6–13 times, the slower-than-average branch 0–6 times and the faster-than-average branch 0–14 times.

## Reproducibility notes

- **Variance.** The balanced test sets are small, so single runs move noticeably between seeds and hardware. Read the single-run numbers in Tables 1–5 together with the multi-seed statistics in Table 7.
- **Determinism.** The script enables deterministic PyTorch/cuDNN settings. Results can still differ across GPUs and library versions.

### Implementation notes

Settings used by `train_ldat.py` as released:

- **Batch size:** 128 for training and evaluation.
- **Velocity window:** the velocity is computed from the last five recorded validation accuracies as $(a_c^{(t)} - a_c^{(t-4)})/5$.
- **Tail classes:** a class is tail if it is below the median training count, below 20% of the largest class, or among the rarest 30% of classes. On ISIC2018 this marks every class except *nv* as tail. Head/tail accuracies use the same grouping.
- **Decay and head classes:** neutral decay is applied to all classes every epoch, so the initial weights of non-tail classes decay towards 1. Adaptive corrections apply to tail classes only. The most frequent class starts at weight 1 and stays there.

## Repository structure

```
learning-dynamics-aware-training/
├── train_ldat.py       # Single-file experiment runner (~4,700 lines): LDAT, baselines, ablations
├── requirements.txt    # Python dependencies
├── README.md           # This file
├── LICENSE             # Apache-2.0
├── CITATION.cff        # Citation metadata
└── .gitignore
```

`train_ldat.py` contains data loading (HAM10000, APTOS2019, OCTA-500, MedMNIST, CIFAR-100(-LT)), the models (ImageNet-pretrained ResNet-50 for the 224×224 datasets; ResNet-18 for MedMNIST, ResNet-32 for CIFAR), LDAT, the baselines (ERM, focal loss, cRT, weight balancing, LOS, FCB, Focal-SAM), the ablation runners, and evaluation including conformal prediction.

## Pre-trained models

Checkpoints will be released after the review process.

## Citation

```bibtex
@misc{ldat2027,
  title  = {Learning to Reweight Long-Tailed Medical Images},
  author = {Anonymous},
  year   = {2027},
  note   = {Under review}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
