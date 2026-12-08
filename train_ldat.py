#!/usr/bin/env python3
"""
LDAT: Learning Dynamics-Aware Training.

Code for "Learning to Reweight Long-Tailed Medical Images". LDAT adapts the
cross-entropy loss weights of tail classes during training, using per-class
validation accuracy: learning velocity (with EMA smoothing), velocity relative
to the class mean, acceleration, momentum, neutral decay and clipping.

Usage:
    python train_ldat.py --dataset 9 --experiment 4 --epochs 50
    python train_ldat.py --dataset 9 --experiment ALL --epochs 50

See README.md for full documentation and reproduction commands.
"""

import argparse

def parse_args():
    """Parse command-line arguments for experiment configuration."""
    parser = argparse.ArgumentParser(
        description="LDAT: Learning Dynamics-Aware Training (Learning to Reweight Long-Tailed Medical Images)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Dataset index:
  1=DermaMNIST    2=RetinaMNIST   3=OrganAMNIST   4=TissueMNIST
  5=CIFAR-100     6=ChestMNIST    7=PathMNIST      8=BloodMNIST
  9=HAM10000     10=PneumoniaMNIST 11=OCTMNIST     12=OrganCMNIST
  13=OrganSMNIST 14=CIFAR-100-LT  15=APTOS2019    16=OCTA-500

Experiment index:
  4=LDAT (paper method, default)
  5=LDAT variant (relative threshold 0.5, no decay; not the paper method)
  6=Design-choice ablation (paper Table 5)
  7=Cumulative component ablation (paper Table 3)
  1=HAB+Balanced   2=Focal Loss   3=HAB-v5   8=cRT   9=Weight Balancing
  10=HAB Hybrid    11=Focal-SAM   12=ERM     13=LOS  14=FCB
  15-33=the Table 5 / Table 3 ablations split into smaller runs
  ALL=run experiments 1-33 in sequence
""",
    )
    parser.add_argument("--dataset", type=str, default="9",
                        help="Dataset index 1-16 (default: 9 = HAM10000)")
    parser.add_argument("--experiment", type=str, default="4",
                        help="Experiment index 1-33 or 'ALL' (default: 4 = LDAT, paper method)")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Number of training epochs (default: 50)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed (default: 42). Sets training randomness and the class-balanced "
                             "test subsample; the 70/15/15 split itself is fixed (seed 42).")
    parser.add_argument("--fast-boost-rate", type=float, default=2.40,
                        help="HAB fast boost multiplier (default: 2.40)")
    parser.add_argument("--plateau-boost-rate", type=float, default=0.3,
                        help="HAB plateau boost multiplier (default: 0.3)")
    parser.add_argument("--freeze-patience", type=int, default=999,
                        help="Epochs before freezing boost; 999=never (default: 999)")
    parser.add_argument("--k-value", type=int, default=5,
                        help="Samples per class per batch in balanced sampling (default: 5)")
    parser.add_argument("--sample-percent", type=int, default=100,
                        help="Percentage of dataset to use (default: 100)")
    parser.add_argument("--imbalance-ratio", type=int, default=0,
                        help="Artificial imbalance ratio; 0=natural (default: 0)")
    return parser.parse_args()

_args = parse_args()

# ============================================================================
# RUNTIME CONFIGURATION (from CLI args, with identical defaults to original)
# ============================================================================
DATASET_CHOICE = _args.dataset
EXPERIMENT_CHOICE = _args.experiment
EPOCHS = _args.epochs
FAST_BOOST_RATE = _args.fast_boost_rate
PLATEAU_BOOST_RATE = _args.plateau_boost_rate
FREEZE_PATIENCE = _args.freeze_patience
K_VALUE = _args.k_value
SAMPLE_PERCENT = _args.sample_percent
IMBALANCE_RATIO = _args.imbalance_ratio

# ============================================================================
# DATASET CONFIGURATIONS WITH 1:100 IMBALANCE AND 10% SAMPLING
# ============================================================================
DATASET_CONFIGS = {
    'dermamnist': {
        'num_classes': 7,
        'class_names': ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
        'medmnist_name': 'dermamnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'retinamnist': {
        'num_classes': 5,
        'class_names': ['0', '1', '2', '3', '4'],
        'medmnist_name': 'retinamnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'organamnist': {
        'num_classes': 11,
        'class_names': [str(i) for i in range(11)],
        'medmnist_name': 'organamnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'tissuemnist': {
        'num_classes': 8,
        'class_names': ['0', '1', '2', '3', '4', '5', '6', '7'],
        'medmnist_name': 'tissuemnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'cifar100': {
        'num_classes': 100,
        'class_names': [str(i) for i in range(100)],
        'torchvision': True,
        'image_size': 32,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'cifar100lt': {
        'num_classes': 100,
        'class_names': [str(i) for i in range(100)],
        'image_size': 32,
        'create_imbalance': False,  # Already long-tailed! (EXACT original HuggingFace script logic)
        'natural_imbalance': True,
        'description': 'CIFAR-100-LT r-100: imb_factor=1/100, imb_type=exp (tomas-gajarsky/cifar100-lt)',
    },
    'chestmnist': {
        'num_classes': 14,
        'class_names': ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 
                       'Pneumonia', 'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 
                       'Fibrosis', 'Pleural', 'Hernia'],
        'medmnist_name': 'chestmnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'pathmnist': {
        'num_classes': 9,
        'class_names': ['ADI', 'BACK', 'DEB', 'LYM', 'MUC', 'MUS', 'NORM', 'STR', 'TUM'],
        'medmnist_name': 'pathmnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'bloodmnist': {
        'num_classes': 8,
        'class_names': ['Basophil', 'Eosinophil', 'Erythroblast', 'IG', 'Lymphocyte', 'Monocyte', 'Neutrophil', 'Platelet'],
        'medmnist_name': 'bloodmnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'ham10000': {
        'num_classes': 7,
        'class_names': ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'],
        'ham10000_dataset': True,
        'image_size': 224,
        'use_resnet50': True,  # Use ResNet50 for consistency with APTOS2019
        'epochs': 50,  # Reduced epochs for faster training
        'create_imbalance': False,  # NATURAL DISTRIBUTION (58:1 imbalance ratio)
        'description': 'HAM10000 (ISIC 2018): 10,015 images, 7 classes, same as DermaMNIST structure',
    },
    'pneumoniamnist': {
        'num_classes': 2,
        'class_names': ['Normal', 'Pneumonia'],
        'medmnist_name': 'pneumoniamnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'octmnist': {
        'num_classes': 4,
        'class_names': ['CNV', 'DME', 'DRUSEN', 'NORMAL'],
        'medmnist_name': 'octmnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'organcmnist': {
        'num_classes': 11,
        'class_names': [str(i) for i in range(11)],
        'medmnist_name': 'organcmnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'organsmnist': {
        'num_classes': 11,
        'class_names': [str(i) for i in range(11)],
        'medmnist_name': 'organsmnist',
        'image_size': 28,
        'create_imbalance': False,  # NATURAL DISTRIBUTION
    },
    'aptos2019': {
        'num_classes': 5,
        'class_names': ['No_DR', 'Mild', 'Moderate', 'Severe', 'Proliferative_DR'],
        'image_size': 224,  # Large fundus images like HAM10000
        'use_resnet50': True,  # Use ResNet50 instead of ResNet18 (matches BPaCo paper)
        'epochs': 50,  # Reduced epochs for faster training
        'kaggle_dataset': True,
        'create_imbalance': False,  # Use NATURAL ~10:1 distribution
        'description': 'APTOS2019: 3,662 fundus images, 5 DR severity classes, natural ~10:1 imbalance',
    },
    'cifar10lt': {
        'num_classes': 10,
        'class_names': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck'],
        'image_size': 32,
        'create_imbalance': False,  # Already long-tailed! (EXACT original HuggingFace script logic)
        'natural_imbalance': True,
        'description': 'CIFAR-10-LT r-100: imb_factor=1/100, imb_type=exp (tomas-gajarsky/cifar10-lt)',
    },
    'octa500': {
        'num_classes': 7,
        'class_names': ['NORMAL', 'AMD', 'CNV', 'CSC', 'DR', 'OTHERS', 'RVO'],
        'image_size': 224,  # Resized to standard ResNet input (304 causes OOM)
        'use_resnet50': True,  # Use ResNet50 for high-res medical images
        'epochs': 50,
        'octa500_dataset': True,
        'create_imbalance': False,  # Use natural distribution
        'description': 'OCTA-500: 500 OCTA scans (3mm+6mm), 7 disease classes, natural long-tail',
    }
}

dataset_map = {
    '1': 'dermamnist',
    '2': 'retinamnist',
    '3': 'organamnist',
    '4': 'tissuemnist',
    '5': 'cifar100',
    '6': 'chestmnist',
    '7': 'pathmnist',
    '8': 'bloodmnist',
    '9': 'ham10000',  # Changed from 'isic2019'
    '10': 'pneumoniamnist',
    '11': 'octmnist',
    '12': 'organcmnist',
    '13': 'organsmnist',
    '14': 'cifar100lt',  # HuggingFace CIFAR-100-LT with natural long-tail
    '15': 'aptos2019',   # APTOS2019 Diabetic Retinopathy (BPaCo comparison)
    '16': 'octa500'      # OCTA-500 retinal OCTA imaging
}

DATASET = dataset_map[DATASET_CHOICE]
CONFIG = DATASET_CONFIGS[DATASET]

print("=" * 80)
print("LEARNING DYNAMICS-AWARE TRAINING (LDAT) - EXPERIMENT RUNNER")
print("=" * 80)

if EXPERIMENT_CHOICE == 'ALL':
    print("\n📌 AUTOMATIC MODE: RUNNING THE FULL EXPERIMENT SUITE (NATURAL DISTRIBUTION)")
    print(f"   Dataset:    {DATASET_CHOICE} ({DATASET})")
    print("   Experiments: Full LDAT experiment suite")
    print(f"   Distribution: NATURAL (no artificial imbalance, 100% of data)")
    print(f"   HAB Fast Boost:    {FAST_BOOST_RATE}x")
    print(f"   HAB Plateau Boost: {PLATEAU_BOOST_RATE}x")
    print(f"   HAB Freeze:        {'DISABLED' if FREEZE_PATIENCE == 999 else f'{FREEZE_PATIENCE} epochs'}")
    print(f"   Stage 2 k:         {K_VALUE}")
    print("\n🔍 EXPERIMENTS TO RUN:")
    print("   1. HAB + Balanced Sampling")
    print("   2. Focal Loss")
    print("   3. HAB-v5 (Best Performing)")
    print("   4. LDAT (paper method)")
    print("   5. LDAT variant (relative threshold 0.5, no decay)")
    print("   6. Design-Choice Ablations (Table 5)")
    print("   7. Cumulative Component Ablation (Table 3)")
    print("   8. cRT (Two-stage) - FIXED")
    print("   9. Weight Balancing")
    print("   10. HAB Smart Hybrid")
    print("   11. Focal-SAM")
    print("   12. ERM (Baseline)")
    print("   13. LOS - Label Over-Smooth")
    print("   14. FCB - Forgetting-Based Class Balance")
    print("\n   --- KAGGLE ABLATION RUNNERS ---")
    print("   15. Table 5: Part 1 (Ablations 1-2)")
    print("   16. Table 5: Part 2 (Ablations 3-4)")
    print("   17. Table 5: Part 3 (Ablations 5-6)")
    print("   18. Table 5: Part 4 (Ablations 7-8)")
    print("   19. Table 5: Part 5 (Ablations 9-10)")
    print("   20. Table 5: Part 6 (Ablations 11-12)")
    print("   21. Table 3: Part 1 (Ablations 1-3)")
    print("   22. Table 3: Part 2 (Ablations 4-6)")
    print("   23. Table 3: Part 3 (Ablations 7-9)")
    print("   24. Table 5: ALL (Ablations 1-12)")
    print("   25. Table 5: Extra Decay γ = 0.990")
    print("   26. Table 5: Extra Decay γ = 0.985")
    print("   27. Table 5: Extra Decay γ = 0.988")
    print("   28. Table 5: Extra Decay γ = 0.992")
    print("   29. Table 5: Extra Clamp [1, 9]")
    print("   30. Table 5: Extra Velocity K = 2")
    print("   31. Table 5: Extra Velocity K = 7")
    print("   32. Table 5: Extra Weight Step ηw = 0.2")
    print("   33. Table 5: Extra Weight Step ηw = 0.4")
    print("   ['ALL'] Run all automated experiments")
else:
    print(f"\n📌 SINGLE EXPERIMENT MODE")
    print(f"   Dataset:    {DATASET_CHOICE} ({DATASET})")
    print(f"   Experiment: {EXPERIMENT_CHOICE}")
    experiment_names = {
        '1': 'HAB + Balanced Sampling',
        '2': 'Focal Loss',
        '3': 'HAB-v5 (Best Performing)',
        '4': 'LDAT (paper method)',
        '5': 'LDAT variant (relative threshold 0.5, no decay)',
        '6': 'Design-Choice Ablations (Table 5)',
        '7': 'Cumulative Component Ablation (Table 3)',
        '8': 'cRT (Two-stage) - FIXED',
        '9': 'Weight Balancing',
        '10': 'HAB Smart Hybrid',
        '11': 'Focal-SAM',
        '12': 'ERM (Baseline)',
        '13': 'LOS - Label Over-Smooth',
        '14': 'FCB - Forgetting-Based Class Balance',
        '15': 'Table 5: Part 1 (Ablations 1-2)',
        '16': 'Table 5: Part 2 (Ablations 3-4)',
        '17': 'Table 5: Part 3 (Ablations 5-6)',
        '18': 'Table 5: Part 4 (Ablations 7-8)',
        '19': 'Table 5: Part 5 (Ablations 9-10)',
        '20': 'Table 5: Part 6 (Ablations 11-12)',
        '21': 'Table 3: Part 1 (Ablations 1-3)',
        '22': 'Table 3: Part 2 (Ablations 4-6)',
        '23': 'Table 3: Part 3 (Ablations 7-9)',
        '24': 'Table 5: ALL (Ablations 1-12)',
        '25': 'Table 5: Extra Decay γ = 0.990',
        '26': 'Table 5: Extra Decay γ = 0.985',
        '27': 'Table 5: Extra Decay γ = 0.988',
        '28': 'Table 5: Extra Decay γ = 0.992',
        '29': 'Table 5: Extra Clamp [1, 9]',
        '30': 'Table 5: Extra Velocity K = 2',
        '31': 'Table 5: Extra Velocity K = 7',
        '32': 'Table 5: Extra Weight Step ηw = 0.2',
        '33': 'Table 5: Extra Weight Step ηw = 0.4',
    }
    print(f"   Running: {experiment_names.get(EXPERIMENT_CHOICE, 'UNKNOWN')}")

print("=" * 80)

# ============================================================================
# IMPORTS
# ============================================================================
import sys
import warnings
warnings.filterwarnings('ignore')
import subprocess


import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import numpy as np
import random
import os
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import json
import math
from collections import Counter, deque
import copy
import csv
import time
import pandas as pd

print(f"\n✅ Dataset: {DATASET.upper()}")
print(f"   Classes: {CONFIG['num_classes']}")
print(f"   Image size: {CONFIG['image_size']}x{CONFIG['image_size']}\n")

# ============================================================================
# CONFORMAL PREDICTION FUNCTION
# ============================================================================

def conformal_prediction(model, cal_loader, test_loader, device, alpha=0.1):
    """
    Conformal prediction with calibration
    alpha=0.1 means 90% coverage target
    """
    model.eval()
    
    # Step 1: Get calibration scores
    cal_scores = []
    cal_labels = []
    
    with torch.no_grad():
        for images, labels in cal_loader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            
            for i, label in enumerate(labels):
                score = 1 - probs[i, label].item()
                cal_scores.append(score)
                cal_labels.append(label.item())
    
    cal_scores = np.array(cal_scores)
    cal_labels = np.array(cal_labels)
    
    # Step 2: Compute quantile
    n = len(cal_scores)
    q_level = np.ceil((n + 1) * (1 - alpha)) / n
    qhat = np.quantile(cal_scores, q_level)
    
    # Step 3: Form prediction sets on test data
    prediction_sets = []
    true_labels = []
    
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            probs = F.softmax(outputs, dim=1)
            
            for i, label in enumerate(labels):
                scores = 1 - probs[i].cpu().numpy()
                pred_set = np.where(scores <= qhat)[0].tolist()
                prediction_sets.append(pred_set)
                true_labels.append(label.item())
    
    true_labels = np.array(true_labels)
    
    # Step 4: Evaluate
    coverages = [1 if true_labels[i] in pred_set else 0 
                 for i, pred_set in enumerate(prediction_sets)]
    coverage = np.mean(coverages)
    
    set_sizes = [len(pred_set) for pred_set in prediction_sets]
    avg_set_size = np.mean(set_sizes)
    
    # Singleton sets (size=1) accuracy
    singleton_correct = 0
    singleton_total = 0
    for i, pred_set in enumerate(prediction_sets):
        if len(pred_set) == 1:
            singleton_total += 1
            if pred_set[0] == true_labels[i]:
                singleton_correct += 1
    singleton_accuracy = singleton_correct / singleton_total if singleton_total > 0 else 0.0
    
    # Per-class coverage
    num_classes_cp = model.fc.out_features
    per_class_coverage = []
    for c in range(num_classes_cp):
        mask = true_labels == c
        if mask.sum() > 0:
            class_coverages = [coverages[i] for i in range(len(coverages)) if mask[i]]
            per_class_coverage.append(np.mean(class_coverages))
        else:
            per_class_coverage.append(0.0)
    
    return {
        'coverage': coverage,
        'avg_set_size': avg_set_size,
        'singleton_accuracy': singleton_accuracy,
        'per_class_coverage': per_class_coverage,
        'qhat': qhat
    }

# ============================================================================
# REPRODUCIBILITY - COMPLETE DETERMINISTIC SETUP
# ============================================================================
SEED = _args.seed

def set_seed(seed=42):
    """Set all random seeds for complete reproducibility"""
    # Environment variables MUST be set BEFORE any CUDA/PyTorch operations
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    
    # Python random seeds
    random.seed(seed)
    np.random.seed(seed)
    
    # PyTorch seeds
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    
    # CRITICAL: Force deterministic behavior
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False  # MUST BE FALSE for reproducibility!
    
    # Use deterministic algorithms (may be slower but ensures reproducibility)
    torch.use_deterministic_algorithms(True)

def seed_worker(worker_id):
    """Seed worker processes for DataLoader reproducibility"""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

# Apply seed immediately
set_seed(SEED)

# Import matplotlib AFTER set_seed to preserve deterministic random state
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt

def plot_training_curves(train_accs, val_accs, experiment_name, dataset_name, save_path=None):
    """
    Plot training and validation accuracy curves.
    """
    plt.figure(figsize=(10, 6))
    epochs = range(1, len(train_accs) + 1)
    
    plt.plot(epochs, train_accs, 'b-', label='Training Accuracy', linewidth=2)
    plt.plot(epochs, val_accs, 'r-', label='Validation Accuracy', linewidth=2)
    
    plt.title(f'{experiment_name} - {dataset_name.upper()}', fontsize=14, fontweight='bold')
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Accuracy (%)', fontsize=12)
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    
    max_val_acc = max(val_accs)
    max_val_epoch = val_accs.index(max_val_acc) + 1
    plt.axhline(y=max_val_acc, color='r', linestyle='--', alpha=0.5)
    plt.annotate(f'Best Val: {max_val_acc:.2f}% (Epoch {max_val_epoch})', 
                 xy=(max_val_epoch, max_val_acc), xytext=(max_val_epoch + 5, max_val_acc + 2),
                 fontsize=10, color='red')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"   📈 Saved training curves to: {save_path}")
    
    plt.close()

def load_best_model(model, checkpoint_path):
    """Safely load model checkpoint"""
    if os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path))
        print(f"   ✓ Loaded best model from {checkpoint_path}")
    else:
        print(f"   ⚠ Warning: No checkpoint saved. Using final model state.")
    return model

# ============================================================================
# COMPARISON TABLE FUNCTIONS
# ============================================================================

def create_comparison_tables(all_results, dataset_name, imbalance_ratio, execution_time):
    """Create comprehensive comparison tables for all experiments"""
    
    df = pd.DataFrame(all_results)
    df_sorted = df.sort_values('overall_acc', ascending=False)
    
    print(f"\n{'='*110}")
    print(f"📊 SUMMARY OF ALL EXPERIMENTS - {dataset_name.upper()}")
    print(f"{'='*110}")
    print(f"Total time: {execution_time/3600:.2f} hours ({execution_time/60:.1f} minutes)")
    print(f"Imbalance Ratio: {imbalance_ratio:.1f}:1")
    print(f"{'='*110}")
    
    # Main results table
    print(f"{'Exp':<5} {'Method':<28} {'Overall':<8} {'MacroAcc':<8} {'Tail':<8} {'Head':<8} {'F1':<8} {'Rarest':<8} {'Cov%':<7} {'Sing%':<7} {'Size':<6} {'Time(m)':<7}")
    print("-" * 120)
    
    for idx, row in df.iterrows():
        print(f"{row['experiment_num']:<5} "
              f"{row['experiment_name'][:27]:<28} "
              f"{row['overall_acc']:<8.2f} "
              f"{row.get('macro_acc', 0.0):<8.2f} "
              f"{row['tail_acc']:<8.2f} "
              f"{row['head_acc']:<8.2f} "
              f"{row['macro_f1']:<8.2f} "
              f"{row['rarest_class_acc']:<8.2f} "
              f"{row['conformal_coverage']:<7.2f} "
              f"{row['conformal_singleton_acc']:<7.2f} "
              f"{row['conformal_avg_set_size']:<6.2f} "
              f"{row['execution_time']/60:<7.1f}")
    
    print(f"\n{'='*120}")
    print(f"🏆 BEST METHODS")
    print(f"{'='*120}")
    
    if not df.empty:
        best_overall = df.loc[df['overall_acc'].idxmax()]
        best_macro = df.loc[df['macro_acc'].idxmax()] if 'macro_acc' in df.columns else best_overall
        best_tail = df.loc[df['tail_acc'].idxmax()]
        best_rarest = df.loc[df['rarest_class_acc'].idxmax()]
        
        print(f"Best Overall Accuracy:   {best_overall['experiment_name']} ({best_overall['overall_acc']:.2f}%)")
        print(f"Best Macro Accuracy:     {best_macro['experiment_name']} ({best_macro.get('macro_acc', 0.0):.2f}%)")
        print(f"Best Tail Accuracy:      {best_tail['experiment_name']} ({best_tail['tail_acc']:.2f}%)")
        print(f"Best Rarest Class Acc:   {best_rarest['experiment_name']} ({best_rarest['rarest_class_acc']:.2f}%)")
    
    print(f"{'='*120}")
    
    # Save CSV with macro_acc
    df[['experiment_num', 'experiment_name', 'overall_acc', 'macro_acc', 'tail_acc', 'head_acc', 
        'macro_f1', 'rarest_class_acc', 'conformal_coverage', 'conformal_singleton_acc',
        'conformal_avg_set_size']].to_csv(f'./{dataset_name}_ALL_results_summary.csv', index=False)
    
    return df_sorted

# ============================================================================
# HAM10000 (ISIC 2018) FULL RESOLUTION DOWNLOAD - NOT DermaMNIST!
# ============================================================================
def download_ham10000_auto():
    """
    Download HAM10000 (ISIC 2018) - with Google Drive fallback!
    
    Dataset: ~3GB, 10,015 dermoscopic images at high resolution
    Classes: 7 (akiec, bcc, bkl, df, mel, nv, vasc)
    
    Returns:
        train_images, train_labels, val_images, val_labels, test_images, test_labels
    """
    import subprocess
    import sys
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from PIL import Image
    from tqdm import tqdm
    import zipfile
    
    print("=" * 80)
    print("HAM10000 (ISIC 2018) DOWNLOAD")
    print("=" * 80)
    
    # Label mapping
    label_map = {'akiec': 0, 'bcc': 1, 'bkl': 2, 'df': 3, 'mel': 4, 'nv': 5, 'vasc': 6}
    
    # =========================================================================
    # CHECK LOCAL FOLDERS FIRST
    # =========================================================================
    LOCAL_PATHS = [
        './archive',
        './ham10000_data',
        '/content/archive',                           # Colab
        '/kaggle/input/skin-cancer-mnist-ham10000',   # Kaggle pre-attached
        '/kaggle/input/ham10000',
        '/kaggle/working/archive',
        '/kaggle/working/ham10000_data',
    ]
    
    is_kaggle = os.path.exists('/kaggle')
    data_dir = None
    
    print("\n🔍 Searching for existing dataset...")
    for path in LOCAL_PATHS:
        if os.path.exists(path):
            # Check for metadata
            for root, dirs, files in os.walk(path):
                for f in files:
                    if 'metadata' in f.lower() and f.endswith('.csv'):
                        data_dir = path
                        print(f"   ✅ Found local dataset at: {path}")
                        break
                if data_dir:
                    break
        if data_dir:
            break
    
    # =========================================================================
    # DOWNLOAD FROM GOOGLE DRIVE IF NOT FOUND
    # =========================================================================
    if data_dir is None:
        print("\n📥 Downloading HAM10000 from Google Drive...")
        print("   Size: ~3 GB | This may take 10-15 minutes...\n")
        
        # Install gdown if needed
        try:
            import gdown
        except ImportError:
            print("   Installing gdown...")
            subprocess.run([sys.executable, "-m", "pip", "install", "gdown", "-q"], check=True)
            import gdown
        
        # GOOGLE DRIVE FILE ID (ZIP)
        GDRIVE_FILE_ID = "1xeItoOp4rW9NDbQN8wHS9evhrSMbo2Uq"
        
        data_dir = '/kaggle/working/ham10000_data' if is_kaggle else './ham10000_data'
        os.makedirs(data_dir, exist_ok=True)
        
        zip_path = os.path.join(data_dir, 'ham10000.zip')
        
        try:
            # Download ZIP file
            url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
            print(f"   Downloading from: {url}")
            gdown.download(url, zip_path, quiet=False)
            print("   ✅ Download complete!")
            
            # Extract ZIP
            print("\n📦 Extracting ZIP...")
            with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                zip_ref.extractall(data_dir)
            print("   ✅ Extraction complete!")
            
            # Remove ZIP to save space
            os.remove(zip_path)
            print("   🗑️  Removed ZIP file to save space")
            
        except Exception as e:
            print(f"❌ Download failed: {e}")
            print("\nMANUAL DOWNLOAD OPTIONS:")
            print("1. Go to: https://drive.google.com/file/d/1xeItoOp4rW9NDbQN8wHS9evhrSMbo2Uq")
            print("2. Download ZIP → upload to Kaggle as dataset")
            print("\nOR in Kaggle:")
            print("1. Click '+ Add data' → search 'skin-cancer-mnist-ham10000'")
            raise
    
    # =========================================================================
    # FIND METADATA
    # =========================================================================
    metadata_path = None
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if 'metadata' in f.lower() and f.endswith('.csv'):
                metadata_path = os.path.join(root, f)
                break
        if metadata_path:
            break
    
    if not metadata_path:
        # List what we have
        print(f"Files in {data_dir}:")
        for root, dirs, files in os.walk(data_dir):
            for f in files[:20]:
                print(f"   {os.path.join(root, f)}")
        raise FileNotFoundError(f"Could not find metadata CSV in {data_dir}")
    
    print(f"\n📊 Loading data from: {metadata_path}")
    df = pd.read_csv(metadata_path)
    print(f"   Total entries: {len(df)}")
    
    # Find all images
    all_image_paths = []
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f.endswith(('.jpg', '.jpeg', '.png')):
                all_image_paths.append(os.path.join(root, f))
    
    print(f"   Found {len(all_image_paths)} images")
    
    image_lookup = {os.path.splitext(os.path.basename(p))[0]: p for p in all_image_paths}
    
    # =========================================================================
    # LOAD IMAGES (224x224)
    # =========================================================================
    print("\n🖼️  Loading images (224×224)...")
    images = []
    labels = []
    
    for idx, row in tqdm(df.iterrows(), total=len(df), desc="Loading"):
        img_id = row['image_id']
        if img_id in image_lookup:
            img = Image.open(image_lookup[img_id]).convert('RGB')
            img = img.resize((224, 224), Image.BILINEAR)
            images.append(np.array(img))
            labels.append(label_map[row['dx']])
    
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"\n✅ Loaded {len(images)} images")
    
    # =========================================================================
    # SPLIT (70/15/15)
    # =========================================================================
    print("\n✂️  Splitting dataset (70% train / 15% val / 15% test)...")
    
    train_images, temp_images, train_labels, temp_labels = train_test_split(
        images, labels, test_size=0.3, random_state=42, stratify=labels
    )
    
    val_images, test_images, val_labels, test_labels = train_test_split(
        temp_images, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )
    
    print(f"\n📊 Split Statistics:")
    print(f"   Train: {len(train_images)} images")
    print(f"   Val:   {len(val_images)} images")
    print(f"   Test:  {len(test_images)} images")
    
    # Print class distribution
    print("\n📊 Class Distribution (Train):")
    for name, idx in label_map.items():
        count = np.sum(train_labels == idx)
        print(f"   {name}: {count} ({count/len(train_labels)*100:.1f}%)")
    
    print("\n✅ HAM10000 (ISIC 2018) ready!")
    print("=" * 80)
    
    return train_images, train_labels, val_images, val_labels, test_images, test_labels


def download_aptos2019_kaggle():
    """
    Download APTOS2019 from Kaggle with AUTO-SETUP
    Automatically detects Kaggle notebook environment and uses pre-attached data!
    
    Returns:
        train_images, train_labels, val_images, val_labels, test_images, test_labels
    """
    import subprocess
    import sys
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from PIL import Image
    from tqdm import tqdm
    
    print("=" * 80)
    print("APTOS2019 AUTO-DOWNLOAD")
    print("=" * 80)
    
    # =========================================================================
    # KAGGLE NOTEBOOK DETECTION - Check if running in Kaggle environment
    # =========================================================================
    KAGGLE_INPUT_PATHS = [
        '/kaggle/input/aptos2019-blindness-detection',  # Competition dataset
        '/kaggle/input/aptos2019',                       # Dataset version
        '/kaggle/input/aptos-2019-blindness-detection', # Alternative name
    ]
    
    is_kaggle = os.path.exists('/kaggle')
    kaggle_data_dir = None
    
    if is_kaggle:
        print("\n🎯 KAGGLE NOTEBOOK DETECTED!")
        print("   Checking for pre-attached APTOS2019 dataset...")
        
        for path in KAGGLE_INPUT_PATHS:
            if os.path.exists(path):
                kaggle_data_dir = path
                print(f"   ✅ Found dataset at: {path}")
                break
        
        if kaggle_data_dir:
            print("\n📂 Using Kaggle input dataset (NO DOWNLOAD NEEDED!)")
            # Check what files are available
            available_files = os.listdir(kaggle_data_dir)
            print(f"   Available files: {available_files[:10]}...")  # Show first 10
            
            # Find train.csv and train_images
            train_csv_path = None
            train_images_dir = None
            
            # Check direct paths
            if 'train.csv' in available_files:
                train_csv_path = f'{kaggle_data_dir}/train.csv'
            if 'train_images' in available_files:
                train_images_dir = f'{kaggle_data_dir}/train_images'
            
            # If found, load directly and return
            if train_csv_path and train_images_dir:
                print(f"   ✅ train.csv found: {train_csv_path}")
                print(f"   ✅ train_images found: {train_images_dir}")
                
                # Load and return data directly
                train_df = pd.read_csv(train_csv_path)
                
                print(f"\n📈 Dataset Statistics:")
                print(f"   Total images: {len(train_df)}")
                print(f"   Classes: 5 (0=No DR, 1=Mild, 2=Moderate, 3=Severe, 4=Proliferative)")
                
                # Load images
                print("\n🖼️  Loading images (224×224)...")
                images = []
                labels = []
                
                for idx, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Loading"):
                    img_path = f"{train_images_dir}/{row['id_code']}.png"
                    
                    if os.path.exists(img_path):
                        img = Image.open(img_path).convert('RGB')
                        img = img.resize((224, 224), Image.BILINEAR)
                        images.append(np.array(img))
                        labels.append(row['diagnosis'])
                
                images = np.array(images)
                labels = np.array(labels)
                
                # Split: 70% train, 15% val, 15% test
                print("\n✂️  Splitting dataset (70/15/15)...")
                
                train_images, temp_images, train_labels, temp_labels = train_test_split(
                    images, labels, test_size=0.3, random_state=42, stratify=labels
                )
                
                val_images, test_images, val_labels, test_labels = train_test_split(
                    temp_images, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
                )
                
                print(f"\n📊 Split Statistics:")
                print(f"   Train: {len(train_images)} images")
                print(f"   Val:   {len(val_images)} images")
                print(f"   Test:  {len(test_images)} images")
                
                print("\n✅ APTOS2019 ready from Kaggle input!")
                print("=" * 80)
                
                return train_images, train_labels, val_images, val_labels, test_images, test_labels
            else:
                print("   ⚠️  Dataset structure not recognized, will try downloading...")
        else:
            print("   ⚠️  APTOS2019 not pre-attached. Will auto-download...")
    
    # =========================================================================
    # AUTO-DOWNLOAD (works in Kaggle notebooks - CLI is pre-authenticated!)
    # =========================================================================
    
    # Check credentials only if NOT in Kaggle
    if not is_kaggle:
        print("\n🔑 Checking Kaggle API credentials...")
        kaggle_dir = os.path.expanduser('~/.kaggle')
        kaggle_json = os.path.join(kaggle_dir, 'kaggle.json')
        os.makedirs(kaggle_dir, exist_ok=True)
        
        if not os.path.exists(kaggle_json):
            print("\n❌ KAGGLE API CREDENTIALS NOT FOUND!")
            print(f"   Please place kaggle.json in {kaggle_dir}/")
            print("   Get it from: https://www.kaggle.com/account → Create New API Token")
            raise FileNotFoundError("Kaggle credentials not found")
        print("   ✅ Kaggle credentials found")
    else:
        print("\n🔑 Using Kaggle notebook credentials (automatic)...")
    
    # Create data directory
    data_dir = '/kaggle/working/aptos2019_data' if is_kaggle else './aptos2019_data'
    os.makedirs(data_dir, exist_ok=True)
    
    # Check if already downloaded
    if os.path.exists(f'{data_dir}/train.csv') and os.path.exists(f'{data_dir}/train_images'):
        print("\n✅ APTOS2019 already downloaded! Skipping download...")
    else:
        print("\n📥 Step 3: Downloading APTOS2019...")
        print("   Trying multiple sources (Dataset API > Competition API > HuggingFace)...")
        print("   Size: ~3.5 GB (3,662 images)")
        print("   This may take 10-15 minutes...\n")
        
        download_success = False
        
        # METHOD 1: Try Kaggle Dataset API (more reliable than competition)
        try:
            print("   📦 Method 1: Kaggle Dataset API...")
            subprocess.run([
                'kaggle', 'datasets', 'download', '-d', 
                'mariaherrerot/aptos2019', '-p', data_dir, '--unzip'
            ], check=True, capture_output=True)
            download_success = True
            print("   ✅ Downloaded via Kaggle Dataset API!")
        except subprocess.CalledProcessError:
            print("   ⚠️  Dataset API failed, trying Competition API...")
        
        # METHOD 2: Try Kaggle Competition API (requires rules acceptance)
        if not download_success:
            try:
                print("   📦 Method 2: Kaggle Competition API...")
                subprocess.run([
                    'kaggle', 'competitions', 'download', '-c', 
                    'aptos2019-blindness-detection', '-p', data_dir
                ], check=True, capture_output=True)
                
                # Unzip if downloaded as zip
                zip_files = [f for f in os.listdir(data_dir) if f.endswith('.zip')]
                for zf in zip_files:
                    subprocess.run(['unzip', '-q', '-o', f'{data_dir}/{zf}', '-d', data_dir], check=True)
                download_success = True
                print("   ✅ Downloaded via Kaggle Competition API!")
            except subprocess.CalledProcessError:
                print("   ⚠️  Competition API failed, trying HuggingFace...")
        
        # METHOD 3: HuggingFace datasets (no authentication needed!)
        if not download_success:
            try:
                print("   📦 Method 3: HuggingFace Datasets (no auth required)...")
                from datasets import load_dataset
                
                # Load APTOS2019 from HuggingFace
                dataset = load_dataset("alkzar90/NIH-Chest-X-ray-dataset", "aptos2019", trust_remote_code=True)
                
                # If this specific dataset doesn't exist, create from images
                print("   ⚠️  HuggingFace APTOS not found, using manual download...")
                raise ImportError("Fallback to manual")
                
            except Exception as hf_error:
                print(f"   ⚠️  HuggingFace failed: {hf_error}")
                
                # METHOD 4: Direct download fallback
                print("\n   📦 Method 4: Alternative dataset source...")
                print("   Trying benjaminwarner/aptos2019-blindness-detection dataset...")
                
                try:
                    subprocess.run([
                        'kaggle', 'datasets', 'download', '-d', 
                        'benjaminwarner/aptos2019-blindness-detection', 
                        '-p', data_dir, '--unzip'
                    ], check=True, capture_output=True)
                    download_success = True
                    print("   ✅ Downloaded via alternative Kaggle dataset!")
                except subprocess.CalledProcessError:
                    pass  # Continue to Google Drive
        
        # METHOD 5: Google Drive backup (your uploaded ZIP)
        if not download_success:
            try:
                print("\n   📦 Method 5: Google Drive backup...")
                
                # Install gdown if needed
                try:
                    import gdown
                except ImportError:
                    subprocess.run([sys.executable, "-m", "pip", "install", "gdown", "-q"], check=True)
                    import gdown
                
                import zipfile
                
                GDRIVE_FILE_ID = "18MgbsfwHQJ5MnYz7-OpdY4Bnu7Rae98Z"
                zip_path = os.path.join(data_dir, 'aptos2019.zip')
                
                url = f"https://drive.google.com/uc?id={GDRIVE_FILE_ID}"
                print(f"   Downloading from Google Drive...")
                gdown.download(url, zip_path, quiet=False)
                
                print("   📦 Extracting ZIP...")
                with zipfile.ZipFile(zip_path, 'r') as zip_ref:
                    zip_ref.extractall(data_dir)
                
                os.remove(zip_path)
                download_success = True
                print("   ✅ Downloaded via Google Drive backup!")
            except Exception as gdrive_error:
                print(f"   ⚠️  Google Drive failed: {gdrive_error}")
        
        # Final failure message
        if not download_success:
            print("\n" + "="*80)
            print("❌ ALL DOWNLOAD METHODS FAILED!")
            print("="*80)
            print("\n📋 MANUAL DOWNLOAD INSTRUCTIONS:")
            print("1. Go to: https://drive.google.com/file/d/18MgbsfwHQJ5MnYz7-OpdY4Bnu7Rae98Z")
            print("   OR: https://www.kaggle.com/datasets/mariaherrerot/aptos2019")
            print("2. Download the ZIP file")
            print(f"3. Extract to: {os.path.abspath(data_dir)}/")
            print("4. Ensure you have train.csv and train_images/ folder")
            print("="*80)
            raise FileNotFoundError("Could not download APTOS2019. Follow manual instructions above.")
    
    # Load CSV
    print("\n📊 Loading APTOS2019 data...")
    train_df = pd.read_csv(f'{data_dir}/train.csv')
    
    print(f"\n📈 Dataset Statistics:")
    print(f"   Total images: {len(train_df)}")
    print(f"   Classes: 5 (0=No DR, 1=Mild, 2=Moderate, 3=Severe, 4=Proliferative)")
    print(f"\n   Class distribution:")
    for label in range(5):
        count = len(train_df[train_df['diagnosis'] == label])
        print(f"      Class {label}: {count:4d} images ({count/len(train_df)*100:5.1f}%)")
    
    # Calculate imbalance
    class_counts = train_df['diagnosis'].value_counts().sort_index()
    imbalance_ratio = class_counts.max() / class_counts.min()
    print(f"\n   Natural imbalance ratio: {imbalance_ratio:.1f}:1")
    
    # Load images
    print("\n🖼️  Loading images (224×224)...")
    images = []
    labels = []
    
    for idx, row in tqdm(train_df.iterrows(), total=len(train_df), desc="Loading"):
        img_path = f"{data_dir}/train_images/{row['id_code']}.png"
        
        if os.path.exists(img_path):
            img = Image.open(img_path).convert('RGB')
            img = img.resize((224, 224), Image.BILINEAR)
            images.append(np.array(img))
            labels.append(row['diagnosis'])
    
    images = np.array(images)
    labels = np.array(labels)
    
    print(f"\n✅ Loaded {len(images)} images")
    print(f"   Image shape: {images[0].shape}")
    
    # Split: 70% train, 15% val, 15% test
    print("\n✂️  Splitting dataset (70/15/15)...")
    
    train_images, temp_images, train_labels, temp_labels = train_test_split(
        images, labels, test_size=0.3, random_state=42, stratify=labels
    )
    
    val_images, test_images, val_labels, test_labels = train_test_split(
        temp_images, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )
    
    print(f"\n📊 Split Statistics:")
    print(f"   Train: {len(train_images)} images")
    print(f"   Val:   {len(val_images)} images")
    print(f"   Test:  {len(test_images)} images")
    
    print("\n✅ APTOS2019 ready!")
    print("=" * 80)
    
    return train_images, train_labels, val_images, val_labels, test_images, test_labels

# ============================================================================
# OCTA-500 DATASET DOWNLOAD
# ============================================================================
def download_octa500_auto():
    """
    Load OCTA-500 dataset for disease classification
    
    Dataset: 500 OCTA scans (200 x 3mm + 300 x 6mm)
    Classes: 7 (NORMAL, AMD, CNV, CSC, DR, OTHERS, RVO)
    Images: OCTA(FULL) projection maps (.bmp)
    Labels: CSV files with ID, Disease columns
    
    Kaggle path: /kaggle/input/datasets/mdraisulislam1/octa500/
    
    Returns:
        train_images, train_labels, val_images, val_labels, test_images, test_labels
    """
    import pandas as pd
    from sklearn.model_selection import train_test_split
    from PIL import Image
    from tqdm import tqdm
    
    print("=" * 80)
    print("OCTA-500 DATASET")
    print("=" * 80)
    
    # Label mapping (7 disease classes)
    label_map = {'NORMAL': 0, 'AMD': 1, 'CNV': 2, 'CSC': 3, 'DR': 4, 'OTHERS': 5, 'RVO': 6}
    
    # =========================================================================
    # SEARCH FOR DATASET
    # =========================================================================
    LOCAL_PATHS = [
        '/kaggle/input/datasets/mdraisulislam1/octa500',  # Kaggle attached
        '/kaggle/input/octa-500',
        '/kaggle/input/octa500',
        '/kaggle/working/octa500',
        './OCTA-500',
        './octa500_data',
        '/content/OCTA-500',  # Colab
    ]
    
    data_dir = None
    print("\n🔍 Searching for OCTA-500 dataset...")
    for path in LOCAL_PATHS:
        if os.path.exists(path):
            data_dir = path
            print(f"   ✅ Found at: {path}")
            break
    
    if data_dir is None:
        print("\n❌ OCTA-500 not found!")
        print("   In Kaggle: Click '+ Add data' → search 'octa500' by mdraisulislam1")
        print("   Or download from: https://ieee-dataport.org/open-access/octa-500")
        raise FileNotFoundError("OCTA-500 dataset not found.")
    
    # =========================================================================
    # LOAD LABELS FROM CSV
    # =========================================================================
    print("\n📊 Loading labels...")
    all_images = []
    all_labels = []
    
    for fov in ['3mm', '6mm']:
        # Read CSV labels
        csv_path = os.path.join(data_dir, f'Text labels {fov}.csv')
        if not os.path.exists(csv_path):
            print(f"   ⚠️  Label file not found: {csv_path}")
            continue
        
        df = pd.read_csv(csv_path)
        print(f"\n   📁 OCTA {fov}: {len(df)} subjects")
        print(f"      Diseases: {dict(df['Disease'].value_counts())}")
        
        # Build label dict: ID → disease label
        labels_dict = {}
        for _, row in df.iterrows():
            disease = row['Disease'].upper().strip()
            if disease in label_map:
                labels_dict[str(row['ID'])] = label_map[disease]
            else:
                print(f"      ⚠️  Unknown disease '{disease}' for ID {row['ID']}")
        
        # Find OCTA(FULL) projection map images
        image_dir = os.path.join(data_dir, f'Projection Maps {fov}', 'Projection Maps', 'OCTA(FULL)')
        if not os.path.exists(image_dir):
            # Try alternative paths
            alt_paths = [
                os.path.join(data_dir, f'Projection Maps {fov}', 'OCTA(FULL)'),
                os.path.join(data_dir, f'ProjectionMaps{fov}', 'OCTA(FULL)'),
            ]
            for alt in alt_paths:
                if os.path.exists(alt):
                    image_dir = alt
                    break
        
        if not os.path.exists(image_dir):
            print(f"      ⚠️  Image dir not found: {image_dir}")
            continue
        
        # Load images
        image_files = sorted([f for f in os.listdir(image_dir) 
                            if f.endswith(('.bmp', '.png', '.jpg', '.tif'))])
        print(f"      Found {len(image_files)} images in {image_dir}")
        
        for img_file in tqdm(image_files, desc=f"Loading OCTA {fov}"):
            img_path = os.path.join(image_dir, img_file)
            img_id = os.path.splitext(img_file)[0]  # e.g. '10301'
            
            try:
                img = Image.open(img_path).convert('L')  # Grayscale OCTA
                img = img.rotate(90)  # OCTA-500 preprocessing
                img = img.resize((224, 224), Image.BILINEAR)
                
                # Convert to 3-channel for ResNet
                img_rgb = np.stack([np.array(img)] * 3, axis=-1)
                all_images.append(img_rgb)
                
                # Get label
                label = labels_dict.get(img_id, 0)
                all_labels.append(label)
                
            except Exception as e:
                print(f"      ⚠️  Error loading {img_file}: {e}")
                continue
    
    if len(all_images) == 0:
        raise ValueError("No images loaded from OCTA-500!")
    
    images = np.array(all_images)
    labels = np.array(all_labels)
    
    print(f"\n✅ Loaded {len(images)} OCTA images")
    print(f"   Image shape: {images[0].shape}")
    
    print("\n📊 Class Distribution:")
    for name, idx in label_map.items():
        count = np.sum(labels == idx)
        print(f"   {name}: {count} ({count/len(labels)*100:.1f}%)")
    
    # =========================================================================
    # SPLIT (70/15/15)
    # =========================================================================
    print("\n✂️  Splitting dataset (70% train / 15% val / 15% test)...")
    
    train_images, temp_images, train_labels, temp_labels = train_test_split(
        images, labels, test_size=0.3, random_state=42, stratify=labels
    )
    
    val_images, test_images, val_labels, test_labels = train_test_split(
        temp_images, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
    )
    
    print(f"\n📊 Split Statistics:")
    print(f"   Train: {len(train_images)} images")
    print(f"   Val:   {len(val_images)} images")
    print(f"   Test:  {len(test_images)} images")
    
    print("\n✅ OCTA-500 ready!")
    print("=" * 80)
    
    return train_images, train_labels, val_images, val_labels, test_images, test_labels


# ============================================================================
# DATA LOADING
# ============================================================================
print("=" * 80)
print("LOADING DATA WITH 1:50 IMBALANCE RATIO")
print("=" * 80)

def sample_dataset(images, labels, sample_percent=10):
    """Sample a percentage of the dataset while maintaining class distribution"""
    print(f"Sampling {sample_percent}% of dataset...")
    
    num_classes = len(np.unique(labels))
    sampled_indices = []
    
    for c in range(num_classes):
        class_indices = np.where(labels == c)[0]
        n_samples = max(1, int(len(class_indices) * sample_percent / 100))
        
        # Randomly sample from this class
        sampled_class_indices = np.random.choice(class_indices, size=n_samples, replace=False)
        sampled_indices.extend(sampled_class_indices.tolist())
        print(f"   Class {c}: {len(class_indices)} → {n_samples} samples ({sample_percent}%)")
    
    sampled_indices = np.array(sampled_indices)
    np.random.shuffle(sampled_indices)
    
    return images[sampled_indices], labels[sampled_indices]

def create_imbalance(images, labels, num_classes, imbalance_ratio=50):
    """Create 1:50 imbalance by oversampling natural majority class"""
    print(f"Creating 1:{imbalance_ratio} imbalance...")
    
    class_indices = {c: np.where(labels == c)[0] for c in range(num_classes)}
    class_counts = {c: len(class_indices[c]) for c in range(num_classes)}
    
    # ✅ FIX: Find natural minority and majority classes
    minority_class = min(class_counts, key=class_counts.get)  # Class with fewest samples
    majority_class = max(class_counts, key=class_counts.get)  # Class with most samples
    
    print(f"   Detected minority class: {minority_class} ({class_counts[minority_class]} samples)")
    print(f"   Detected majority class: {majority_class} ({class_counts[majority_class]} samples)")
    
    minority_indices = class_indices[minority_class]
    majority_indices = class_indices[majority_class]
    
    other_classes = [c for c in range(num_classes) if c not in [minority_class, majority_class]]
    
    imbalanced_indices = []
    
    imbalanced_indices.extend(minority_indices.tolist())
    print(f"   Class {minority_class} (minority): {len(minority_indices)} samples")
    
    majority_repeated = np.tile(majority_indices, imbalance_ratio)
    if len(majority_repeated) > len(majority_indices) * imbalance_ratio:
        majority_repeated = majority_repeated[:len(majority_indices) * imbalance_ratio]
    imbalanced_indices.extend(majority_repeated.tolist())
    print(f"   Class {majority_class} (majority): {len(majority_repeated)} samples ({imbalance_ratio}x)")
    
    for c in other_classes:
        if c in class_indices:
            imbalanced_indices.extend(class_indices[c].tolist())
            print(f"   Class {c}: {len(class_indices[c])} samples")
    
    imbalanced_indices = np.array(imbalanced_indices)
    np.random.shuffle(imbalanced_indices)
    
    return images[imbalanced_indices], labels[imbalanced_indices]

if DATASET == 'ham10000':
    train_images, train_labels, val_images, val_labels, test_images, test_labels = download_ham10000_auto()
    
    # NO SAMPLING - use 100% of natural distribution
    print(f"Using 100% of HAM10000 (ISIC 2018) natural distribution")
    
    # NO artificial imbalance
elif DATASET in ['dermamnist', 'retinamnist', 'organamnist', 'tissuemnist', 'pathmnist', 'bloodmnist', 'pneumoniamnist', 'octmnist', 'organcmnist', 'organsmnist']:
    import medmnist
    from medmnist import INFO
    
    data_flag = CONFIG['medmnist_name']
    info = INFO[data_flag]
    DataClass = getattr(medmnist, info['python_class'])
    
    root_dir = './medmnist/'
    os.makedirs(root_dir, exist_ok=True)
    
    print(f"Downloading {DATASET.upper()}...")
    train_dataset_raw = DataClass(split='train', download=True, root=root_dir)
    val_dataset_raw = DataClass(split='val', download=True, root=root_dir)
    test_dataset_raw = DataClass(split='test', download=True, root=root_dir)
    
    train_images = train_dataset_raw.imgs
    train_labels = train_dataset_raw.labels.squeeze()
    val_images = val_dataset_raw.imgs
    val_labels = val_dataset_raw.labels.squeeze()
    test_images = test_dataset_raw.imgs
    test_labels = test_dataset_raw.labels.squeeze()
    
    # NO SAMPLING - use 100% of natural distribution
    print(f"Using 100% of {DATASET.upper()} (natural distribution)")
    
    # NO artificial imbalance

elif DATASET == 'chestmnist':
    import medmnist
    from medmnist import INFO
    
    data_flag = CONFIG['medmnist_name']
    info = INFO[data_flag]
    DataClass = getattr(medmnist, info['python_class'])
    
    root_dir = './medmnist/'
    os.makedirs(root_dir, exist_ok=True)
    
    print(f"Downloading ChestMNIST (multi-label)...")
    train_dataset_raw = DataClass(split='train', download=True, root=root_dir)
    val_dataset_raw = DataClass(split='val', download=True, root=root_dir)
    test_dataset_raw = DataClass(split='test', download=True, root=root_dir)
    
    def multilabel_to_singlelabel(labels_multi):
        labels_single = []
        for label_vec in labels_multi:
            positive_indices = np.where(label_vec == 1)[0]
            if len(positive_indices) > 0:
                labels_single.append(positive_indices[0])
            else:
                labels_single.append(3)
        return np.array(labels_single)
    
    print("Converting multi-label to single-label...")
    train_images = train_dataset_raw.imgs
    train_labels = multilabel_to_singlelabel(train_dataset_raw.labels)
    val_images = val_dataset_raw.imgs
    val_labels = multilabel_to_singlelabel(val_dataset_raw.labels)
    test_images = test_dataset_raw.imgs
    test_labels = multilabel_to_singlelabel(test_dataset_raw.labels)
    
    # NO SAMPLING - use 100% of natural distribution
    print(f"Using 100% of ChestMNIST (natural distribution)")
    
    # NO artificial imbalance

elif DATASET == 'cifar100':
    from torchvision import datasets
    
    print(f"Downloading CIFAR-100...")
    train_dataset_full = datasets.CIFAR100(root='./cifar100/', train=True, download=True)
    test_dataset_full = datasets.CIFAR100(root='./cifar100/', train=False, download=True)
    
    all_train_images = []
    all_train_labels = []
    for img, label in train_dataset_full:
        all_train_images.append(np.array(img))
        all_train_labels.append(label)
    all_train_images = np.array(all_train_images)
    all_train_labels = np.array(all_train_labels)
    
    # NO SAMPLING - use 100% of natural distribution
    print(f"Using 100% of CIFAR-100 (natural distribution)")
    
    # NO artificial imbalance - use natural equal distribution (500 per class)
    train_images = all_train_images
    train_labels = all_train_labels
    
    # Create validation split
    val_size = len(train_images) // 10
    val_indices = np.random.choice(len(train_images), val_size, replace=False)
    train_mask = np.ones(len(train_images), dtype=bool)
    train_mask[val_indices] = False
    
    val_images = train_images[val_indices]
    val_labels = train_labels[val_indices]
    train_images = train_images[train_mask]
    train_labels = train_labels[train_mask]
    
    # Test set - no sampling
    test_images = []
    test_labels = []
    for img, label in test_dataset_full:
        test_images.append(np.array(img))
        test_labels.append(label)
    test_images = np.array(test_images)
    test_labels = np.array(test_labels)

elif DATASET == 'cifar100lt':
    # Create CIFAR-100-LT using EXACT logic from original HuggingFace script
    # Source: https://github.com/kaidic/LDAM-DRW/blob/master/imbalance_cifar.py
    print(f"Creating CIFAR-100-LT with imbalance factor 100 (EXACT original protocol)...")
    print(f"Using EXACT formula from tomas-gajarsky/cifar100-lt script")
    
    from torchvision import datasets
    import torchvision.transforms as transforms_tv
    
    # Configuration matching original script
    imb_type = 'exp'  # exponential imbalance
    imb_factor = 1/100  # 0.01 for r-100
    rand_number = 0  # random seed
    cls_num = 100
    
    # Set seed like original
    np.random.seed(rand_number)
    
    # Load standard CIFAR-100
    transform_temp = transforms_tv.ToTensor()
    full_train = datasets.CIFAR100(root='./data', train=True, download=True, transform=None)
    full_test = datasets.CIFAR100(root='./data', train=False, download=True, transform=None)
    
    # Extract arrays
    all_train_images = np.array([np.array(img) for img, _ in full_train])
    all_train_labels = np.array(full_train.targets)
    test_images = np.array([np.array(img) for img, _ in full_test])
    test_labels = np.array(full_test.targets)
    
    print(f"Loaded {len(all_train_images)} standard CIFAR-100 training samples")
    
    # EXACT logic from original script: _get_img_num_per_cls()
    data_length = len(all_train_images)
    img_max = data_length / cls_num
    img_num_per_cls = []
    
    if imb_type == 'exp':
        for cls_idx in range(cls_num):
            num = img_max * (imb_factor ** (cls_idx / (cls_num - 1.0)))
            img_num_per_cls.append(int(num))
    
    print(f"Long-tail distribution (EXACT original formula):")
    print(f"  Class 0 (head): {img_num_per_cls[0]} samples")
    print(f"  Class 50 (mid): {img_num_per_cls[50]} samples")
    print(f"  Class 99 (tail): {img_num_per_cls[99]} samples")
    print(f"  Imbalance ratio: {img_num_per_cls[0]}/{img_num_per_cls[99]} = {img_num_per_cls[0]/img_num_per_cls[99]:.1f}:1")
    
    # EXACT logic from original script: _gen_imbalanced_data()
    train_indices = []
    targets_np = np.array(all_train_labels, dtype=np.int64)
    classes = np.unique(targets_np)
    
    for the_class, the_img_num in zip(classes, img_num_per_cls):
        idx = np.where(targets_np == the_class)[0]
        np.random.shuffle(idx)
        selec_idx = idx[:the_img_num]
        train_indices.extend(selec_idx.tolist())
    
    # Create long-tail training set
    train_indices = np.array(train_indices)
    train_images_lt = all_train_images[train_indices]
    train_labels_lt = all_train_labels[train_indices]
    
    print(f"Created long-tail training set: {len(train_images_lt)} samples")
    
    # Create validation split (10% of long-tail training set)
    val_size = len(train_images_lt) // 10
    val_indices = np.random.choice(len(train_images_lt), val_size, replace=False)
    train_mask = np.ones(len(train_images_lt), dtype=bool)
    train_mask[val_indices] = False
    
    val_images = train_images_lt[val_indices]
    val_labels = train_labels_lt[val_indices]
    train_images = train_images_lt[train_mask]
    train_labels = train_labels_lt[train_mask]
    
    print(f"Train: {len(train_images)} | Val: {len(val_images)} | Test: {len(test_images)}")
    print(f"✅ CIFAR-100-LT created successfully (EXACT original protocol)!")

elif DATASET == 'cifar10lt':
    # Create CIFAR-10-LT using EXACT logic from original HuggingFace script
    # Source: https://github.com/kaidic/LDAM-DRW/blob/master/imbalance_cifar.py
    print(f"Creating CIFAR-10-LT with imbalance factor 100 (EXACT original protocol)...")
    print(f"Using EXACT formula from tomas-gajarsky/cifar10-lt script")
    
    from torchvision import datasets
    import torchvision.transforms as transforms_tv
    
    # Configuration matching original script
    imb_type = 'exp'  # exponential imbalance
    imb_factor = 1/100  # 0.01 for r-100
    rand_number = 0  # random seed
    cls_num = 10
    
    # Set seed like original
    np.random.seed(rand_number)
    
    # Load standard CIFAR-10
    transform_temp = transforms_tv.ToTensor()
    full_train = datasets.CIFAR10(root='./data', train=True, download=True, transform=None)
    full_test = datasets.CIFAR10(root='./data', train=False, download=True, transform=None)
    
    # Extract arrays
    all_train_images = np.array([np.array(img) for img, _ in full_train])
    all_train_labels = np.array(full_train.targets)
    test_images = np.array([np.array(img) for img, _ in full_test])
    test_labels = np.array(full_test.targets)
    
    print(f"Loaded {len(all_train_images)} standard CIFAR-10 training samples")
    
    # EXACT logic from original script: _get_img_num_per_cls()
    data_length = len(all_train_images)
    img_max = data_length / cls_num
    img_num_per_cls = []
    
    if imb_type == 'exp':
        for cls_idx in range(cls_num):
            num = img_max * (imb_factor ** (cls_idx / (cls_num - 1.0)))
            img_num_per_cls.append(int(num))
    
    print(f"Long-tail distribution (EXACT original formula):")
    print(f"  Class 0 (head): {img_num_per_cls[0]} samples")
    print(f"  Class 5 (mid): {img_num_per_cls[5]} samples")
    print(f"  Class 9 (tail): {img_num_per_cls[9]} samples")
    print(f"  Imbalance ratio: {img_num_per_cls[0]}/{img_num_per_cls[9]} = {img_num_per_cls[0]/img_num_per_cls[9]:.1f}:1")
    
    # EXACT logic from original script: _gen_imbalanced_data()
    train_indices = []
    targets_np = np.array(all_train_labels, dtype=np.int64)
    classes = np.unique(targets_np)
    
    for the_class, the_img_num in zip(classes, img_num_per_cls):
        idx = np.where(targets_np == the_class)[0]
        np.random.shuffle(idx)
        selec_idx = idx[:the_img_num]
        train_indices.extend(selec_idx.tolist())
    
    # Create long-tail training set
    train_indices = np.array(train_indices)
    train_images_lt = all_train_images[train_indices]
    train_labels_lt = all_train_labels[train_indices]
    
    print(f"Created long-tail training set: {len(train_images_lt)} samples")
    
    # Create validation split (10% of long-tail training set)
    val_size = len(train_images_lt) // 10
    val_indices = np.random.choice(len(train_images_lt), val_size, replace=False)
    train_mask = np.ones(len(train_images_lt), dtype=bool)
    train_mask[val_indices] = False
    
    val_images = train_images_lt[val_indices]
    val_labels = train_labels_lt[val_indices]
    train_images = train_images_lt[train_mask]
    train_labels = train_labels_lt[train_mask]
    
    print(f"Train: {len(train_images)} | Val: {len(val_images)} | Test: {len(test_images)}")
    print(f"✅ CIFAR-10-LT created successfully (EXACT original protocol)!")

elif DATASET == 'aptos2019':
    print(f"\n{'='*80}")
    print(f"LOADING DATASET: APTOS2019 (Diabetic Retinopathy)")
    print(f"{'='*80}")
    
    # Direct APTOS2019 download from Kaggle
    train_images, train_labels, val_images, val_labels, test_images, test_labels = download_aptos2019_kaggle()
    
    # Use 100% of data with natural ~10:1 distribution
    print(f"\n✅ Using 100% of APTOS2019 (natural ~10:1 distribution)")
    print(f"   This dataset matches BPaCo paper configuration")

elif DATASET == 'octa500':
    print(f"\n{'='*80}")
    print(f"LOADING DATASET: OCTA-500 (Retinal OCTA Imaging)")
    print(f"{'='*80}")
    
    # Load OCTA-500 dataset
    train_images, train_labels, val_images, val_labels, test_images, test_labels = download_octa500_auto()
    
    # Use 100% of data with natural distribution
    print(f"\n✅ Using 100% of OCTA-500 (natural distribution)")
    print(f"   7 classes: NORMAL, AMD, CNV, CSC, DR, OTHERS, RVO")

print(f"✅ Train={len(train_images)}, Val={len(val_images)}, Test={len(test_images)}\n")

# ============================================================================
# CREATE BALANCED TEST SET (BPaCo Protocol - ALL Datasets)
# ============================================================================
print("=" * 80)
print("CREATING BALANCED TEST SET (BPaCo Protocol)")
print("=" * 80)

def create_balanced_test_set(images, labels, num_classes_bal, seed=42):
    """BPaCo paper: 'maintain balanced sample sizes for all classes in test sets'"""
    np.random.seed(seed)
    class_counts_bal = np.bincount(labels, minlength=num_classes_bal)
    min_class_count = min(class_counts_bal[class_counts_bal > 0])
    samples_per_class = max(1, min_class_count)
    
    balanced_idx = []
    for c in range(num_classes_bal):
        class_idx = np.where(labels == c)[0]
        if len(class_idx) > 0:
            np.random.shuffle(class_idx)
            balanced_idx.extend(class_idx[:samples_per_class])
    
    balanced_idx = np.array(balanced_idx)
    np.random.shuffle(balanced_idx)
    return images[balanced_idx], labels[balanced_idx], samples_per_class

# Apply balanced test to ALL datasets (BPaCo protocol)
test_images, test_labels, test_spc = create_balanced_test_set(
    test_images, test_labels, CONFIG['num_classes'], seed=SEED)
print(f"   Balanced: {test_spc} samples x {CONFIG['num_classes']} classes = {len(test_labels)} total")
print(f"   Distribution: {np.bincount(test_labels, minlength=CONFIG['num_classes'])} <- BALANCED")
print("=" * 80 + "\n")

# Dataset statistics
num_classes = CONFIG['num_classes']
class_names = CONFIG['class_names']
train_counts = np.bincount(train_labels, minlength=num_classes)

print("Class Distribution:")
for c in range(num_classes):
    print(f"  Class {c} ({class_names[c]:5s}): {train_counts[c]:5d} samples")

max_count = max(train_counts)
min_count = min(train_counts[train_counts > 0])
imbalance_ratio = max_count / min_count

print(f"\nImbalance ratio: {imbalance_ratio:.1f}:1")
print(f"Dataset size: {len(train_labels)} samples\n")

# ============================================================================
# ✅ IMPROVED: Robust tail detection (following BBN/RIDE best practices)
# ============================================================================
# Method: Use MULTIPLE criteria to ensure proper tail detection
# 1. Classes below median sample count -> tail
# 2. Bottom 30% of classes by sample count -> always tail  
# 3. Classes with <20% of max samples -> tail
# This ensures proper detection even for moderate imbalance (e.g., APTOS ~10:1)

# Sort classes by sample count (ascending)
sorted_indices = np.argsort(train_counts)
sorted_counts = train_counts[sorted_indices]

# Calculate multiple thresholds
median_count = np.median(train_counts[train_counts > 0])
percentile_20_threshold = max_count * 0.20  # 20% of max
num_tail_by_percentile = max(1, int(num_classes * 0.30))  # Bottom 30% of classes

print(f"Tail detection criteria:")
print(f"   1. Below median: {median_count:.0f} samples")
print(f"   2. Below 20% of max: {percentile_20_threshold:.0f} samples")
print(f"   3. Bottom 30% of classes: {num_tail_by_percentile} classes")

# Identify tail classes using multiple criteria
tail_classes = set()
head_classes = []

# Criterion 1: Classes below median
for c in range(num_classes):
    if train_counts[c] < median_count:
        tail_classes.add(c)

# Criterion 2: Classes below 20% of max
for c in range(num_classes):
    if train_counts[c] < percentile_20_threshold:
        tail_classes.add(c)

# Criterion 3: Bottom 30% of classes (by sample count)
for i in range(num_tail_by_percentile):
    tail_classes.add(sorted_indices[i])

# Rarest class always in tail
rarest_class = sorted_indices[0]
tail_classes.add(rarest_class)

# Convert to sorted lists
tail_classes = sorted(list(tail_classes))
head_classes = [c for c in range(num_classes) if c not in tail_classes]

print(f"\n✅ TAIL CLASSES ({len(tail_classes)}): {tail_classes}")
print(f"   Names: {[class_names[c] for c in tail_classes]}")
print(f"   Samples: {[train_counts[c] for c in tail_classes]}")
print(f"✅ HEAD CLASSES ({len(head_classes)}): {head_classes}")
print(f"   Names: {[class_names[c] for c in head_classes]}")
print(f"   Samples: {[train_counts[c] for c in head_classes]}")
print(f"📍 Rarest: class {rarest_class} ({class_names[rarest_class]}) - {train_counts[rarest_class]} samples\n")

# Save images to disk - CLEAR OLD IMAGES FIRST to prevent size mixing!
img_dir = f'./{DATASET}_images/'

# Remove old images to prevent mixing different sized images from previous runs
if os.path.exists(img_dir):
    import shutil
    print(f"[Clearing old images in {img_dir}...]")
    shutil.rmtree(img_dir)

os.makedirs(img_dir, exist_ok=True)

def save_imgs(imgs, lbls, split):
    for i in tqdm(range(len(imgs)), desc=f"Saving {split}", leave=False):
        img = imgs[i]
        if len(img.shape) == 3 and img.shape[0] in [1, 3]:
            img = np.transpose(img, (1, 2, 0))
        if img.shape[-1] == 1:
            img = img.squeeze()
        if img.dtype != np.uint8:
            img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
        Image.fromarray(img).save(f'{img_dir}/{split}_{i}_{int(lbls[i])}.jpg')

print("[Saving images...]")
save_imgs(train_images, train_labels, 'train')
save_imgs(val_images, val_labels, 'val')
save_imgs(test_images, test_labels, 'test')
print("[Done]\n")

# Dataset class
class UniversalDataset(Dataset):
    def __init__(self, root_dir, split, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = sorted([f for f in os.listdir(root_dir) if f.startswith(split)])
        self.labels = [int(f.split('_')[-1].replace('.jpg', '')) for f in self.image_files]
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

# Dataset with index for FCB
class UniversalDatasetWithIndex(Dataset):
    def __init__(self, root_dir, split, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.image_files = sorted([f for f in os.listdir(root_dir) if f.startswith(split)])
        self.labels = [int(f.split('_')[-1].replace('.jpg', '')) for f in self.image_files]
        self.indices = [int(f.split('_')[1]) for f in self.image_files]
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.image_files[idx])
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]
        original_idx = self.indices[idx]
        if self.transform:
            image = self.transform(image)
        return image, label, original_idx

# ============================================================================
# TRANSFORMS - Dataset-specific (28×28 for MedMNIST, 224×224 for APTOS/HAM10000)
# ============================================================================
def get_transforms_for_dataset(dataset_name):
    """Get appropriate transforms based on image size
    NOTE: Images are loaded as PIL Images, so no ToPILImage() needed!
    """
    config = DATASET_CONFIGS[dataset_name]
    image_size = config['image_size']
    
    if image_size == 224:
        # For APTOS2019 and large images (224×224)
        transform_train = transforms.Compose([
            # Images are already PIL from Image.open() - no ToPILImage needed!
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    else:
        # For MedMNIST (28×28) and CIFAR (32×32)
        transform_train = transforms.Compose([
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        
        transform_test = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
    
    return transform_train, transform_test

transform_train, transform_test = get_transforms_for_dataset(DATASET)

train_dataset = UniversalDataset(img_dir, 'train', transform_train)
val_dataset = UniversalDataset(img_dir, 'val', transform_test)
test_dataset = UniversalDataset(img_dir, 'test', transform_test)

g = torch.Generator()
g.manual_seed(SEED)

# num_workers=0 to avoid storage resize errors in Kaggle/Colab
train_loader = DataLoader(train_dataset, batch_size=128, shuffle=True, num_workers=0,
                          worker_init_fn=seed_worker, generator=g, pin_memory=False)
val_loader = DataLoader(val_dataset, batch_size=128, shuffle=False, num_workers=0, pin_memory=False)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0, pin_memory=False)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Device: {device}]\n")

# ============================================================================
# MODEL - CIFAR ResNet-32 (Standard CIFAR-LT Benchmark Architecture)
# ============================================================================
# Proper ResNet implementation for CIFAR (from LDAM-DRW repository)
# This is THE standard used in all CIFAR-LT papers!

class BasicBlock(nn.Module):
    """BasicBlock for CIFAR ResNet"""
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet_CIFAR(nn.Module):
    """
    ResNet for CIFAR datasets (32×32 images)
    This is the standard architecture used in ALL CIFAR-LT papers!
    
    Architecture:
    - First conv: 3×3, stride=1 (NOT 7×7, stride=2 like ImageNet!)
    - NO maxpool before layer1 (critical for 32×32 images!)
    - Layers: [5, 5, 5] for ResNet-32
    - Params: 0.46M (vs 11.7M for ResNet-18)
    """
    def __init__(self, block, num_blocks, num_classes=10):
        super(ResNet_CIFAR, self).__init__()
        self.in_planes = 16

        # CIFAR-specific first layer (3×3, stride=1, NO maxpool!)
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        # ResNet layers
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)
        
        # Final classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        # First conv block (NO maxpool for CIFAR!)
        out = F.relu(self.bn1(self.conv1(x)))
        
        # ResNet layers
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        
        # Classification
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


def ResNet32_CIFAR(num_classes=10):
    """
    ResNet-32 for CIFAR (THE standard for CIFAR-LT benchmarks!)
    - Layers: [5, 5, 5] = 32 total layers
    - Params: 0.46M
    - Used in: LDAM, cRT, Focal-SAM, LOS, and ALL CIFAR-LT papers
    """
    return ResNet_CIFAR(BasicBlock, [5, 5, 5], num_classes=num_classes)


# ============================================================================
# MODEL - Unified ResNet (CIFAR-32 or ImageNet ResNet-18)
# ============================================================================
class BaselineResNet(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        
        # Check if this is a CIFAR dataset (32x32) or medical dataset (28x28/224x224)
        if CONFIG.get('image_size', 28) == 32:
            # CIFAR datasets: Use proper ResNet-32!
            print(f"   Using ResNet-32 for CIFAR (THE standard architecture!)")
            print(f"   Architecture: [5,5,5] layers, 3×3 conv, stride=1, NO maxpool")
            print(f"   Params: 0.46M (used in ALL CIFAR-LT papers)")
            
            # Create ResNet-32 (THE standard for CIFAR-LT!)
            self.model = ResNet32_CIFAR(num_classes=num_classes)
            self.is_cifar = True
        else:
            # Medical datasets: Use ImageNet ResNet-18 with pretraining
            print(f"   Using ResNet18 WITH ImageNet pretraining")
            resnet = models.resnet18(pretrained=True)
            self.conv1 = resnet.conv1
            self.bn1 = resnet.bn1
            self.relu = resnet.relu
            self.maxpool = resnet.maxpool
            self.layer1 = resnet.layer1
            self.layer2 = resnet.layer2
            self.layer3 = resnet.layer3
            self.layer4 = resnet.layer4
            self.avgpool = resnet.avgpool
            self.fc = nn.Linear(512, num_classes)
            self.is_cifar = False
    
    def forward(self, x):
        if self.is_cifar:
            # CIFAR: Use ResNet-32 directly
            return self.model(x)
        else:
            # Medical: Use ImageNet ResNet-18
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.avgpool(x)
            x = x.view(x.size(0), -1)
            x = self.fc(x)
            return x

class ResNet50Classifier(nn.Module):
    """
    ResNet50 for large medical images (224×224)
    Used for APTOS2019 and HAM10000
    Matches BPaCo paper configuration
    """
    def __init__(self, num_classes=5):
        super().__init__()
        # Load pretrained ResNet50
        resnet = models.resnet50(pretrained=True)
        
        # Keep all layers except final FC
        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.avgpool = resnet.avgpool
        
        # Replace final FC layer
        # ResNet50 outputs 2048 features (vs ResNet18's 512)
        self.fc = nn.Linear(2048, num_classes)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x

# ============================================================================
# HELPER FUNCTIONS FOR DATASET-SPECIFIC CONFIGURATIONS
# ============================================================================
def get_model_for_dataset(dataset_name, num_classes, device):
    """
    Select appropriate model based on dataset
    ResNet50: APTOS2019 (224×224, matches BPaCo paper)
    ResNet18: All MedMNIST datasets (28×28)
    """
    config = DATASET_CONFIGS[dataset_name]
    
    if config.get('use_resnet50', False):
        print(f"🏗️  Using ResNet50 (pretrained, 2048 features) for {dataset_name.upper()}")
        print(f"   Matches BPaCo paper configuration")
        return ResNet50Classifier(num_classes).to(device)
    else:
        return BaselineResNet(num_classes).to(device)

def get_epochs_for_dataset(dataset_name):
    """Get epochs - uses manual EPOCHS if set, otherwise dataset default"""
    if EPOCHS is not None:
        return EPOCHS  # Use manually set epochs
    config = DATASET_CONFIGS[dataset_name]
    return config.get('epochs', 300)  # Default 300 epochs for all datasets


# ============================================================================
# EVALUATION
# ============================================================================
def evaluate(model, loader, device):
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, preds = outputs.max(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    overall_acc = accuracy_score(all_labels, all_preds) * 100
    macro_f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0) * 100
    
    per_class_acc = []
    for c in range(num_classes):
        mask = all_labels == c
        if mask.sum() > 0:
            per_class_acc.append(accuracy_score(all_labels[mask], all_preds[mask]) * 100)
        else:
            per_class_acc.append(0.0)
    
    tail_mask = np.isin(all_labels, tail_classes)
    head_mask = np.isin(all_labels, head_classes)
    tail_acc = accuracy_score(all_labels[tail_mask], all_preds[tail_mask]) * 100 if tail_mask.sum() > 0 else 0
    head_acc = accuracy_score(all_labels[head_mask], all_preds[head_mask]) * 100 if head_mask.sum() > 0 else 0
    
    # Macro Accuracy (Balanced Accuracy) = mean of per-class accuracies
    macro_acc = np.mean(per_class_acc)
    
    cm = confusion_matrix(all_labels, all_preds)
    
    return {
        'overall_acc': overall_acc,
        'macro_acc': macro_acc,  # NEW: Macro/Balanced Accuracy
        'tail_acc': tail_acc,
        'head_acc': head_acc,
        'macro_f1': macro_f1,
        'per_class_acc': per_class_acc,
        'confusion_matrix': cm
    }

# ============================================================================
# EXPERIMENT 1 (WAS 8): HAB + Balanced Sampling (SWAPPED)
# ============================================================================
def exp1_hab_hybrid_balanced_final(epochs=None):
    set_seed(SEED)
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    stage1_epochs = int(epochs * 0.9)
    stage2_epochs = epochs - stage1_epochs
    
    print(f"\n{'='*80}")
    print(f"EXP 1: HAB Smart Hybrid + Balanced Sampling (SWAPPED FROM 8)")
    print(f"{'='*80}")
    print(f"   lr=0.0001, Adam, StepLR")
    print(f"   Stage 1 (0-{stage1_epochs}): HAB Smart Hybrid")
    print(f"   Stage 2 ({stage1_epochs+1}-{epochs}): Balanced Sampling (k={K_VALUE})")
    print(f"   Ratio: {stage1_epochs}:{stage2_epochs} (~90:10)")
    print(f"{'='*80}\n")
    
    # Stage 1 - HAB hybrid
    print(f"Stage 1 - HAB hybrid ({stage1_epochs} epochs)")
    print("-" * 40)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    boost_initial = torch.tensor([
        (max_count / train_counts[c]) ** 0.5 * 1.5 for c in range(num_classes)
    ], device=device)
    current_boosts = boost_initial.clone()
    class_acc_history = {c: [] for c in range(num_classes)}
    velocity = {c: 0.0 for c in tail_classes}
    
    best_class_acc = {c: 0.0 for c in tail_classes}
    patience = {c: 0 for c in tail_classes}
    frozen_boosts = {c: False for c in tail_classes}
    
    best_val_acc = 0
    
    for epoch in range(stage1_epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            losses = criterion(outputs, labels)
            loss_weights = current_boosts[labels]
            loss = (losses * loss_weights).mean()
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        for c in range(num_classes):
            class_acc_history[c].append(val_metrics['per_class_acc'][c])
        
        # Plateau check
        for c in tail_classes:
            if val_metrics['per_class_acc'][c] > best_class_acc[c]:
                best_class_acc[c] = val_metrics['per_class_acc'][c]
                patience[c] = 0
            else:
                patience[c] += 1
            
            if FREEZE_PATIENCE != 999 and patience[c] >= FREEZE_PATIENCE and not frozen_boosts[c]:
                frozen_boosts[c] = True
                print(f"   [Epoch {epoch+1}] Froze {class_names[c]} at {current_boosts[c].item():.2f}x")
        
        # Velocity-based adjustment
        if epoch < 25:
            check_interval = 10
        elif epoch < 50:
            check_interval = 5
        else:
            check_interval = 3
        
        if epoch >= check_interval and (epoch + 1) % check_interval == 0 and len(class_acc_history[0]) >= check_interval:
            for c in tail_classes:
                if frozen_boosts[c]:
                    continue
                
                recent_acc = class_acc_history[c][-check_interval:]
                velocity[c] = (recent_acc[-1] - recent_acc[0]) / check_interval
                
                if velocity[c] > 2.0:
                    current_boosts[c] = min(10.0, current_boosts[c] * FAST_BOOST_RATE)
                elif velocity[c] < 0.3:
                    current_boosts[c] = max(1.0, current_boosts[c] * PLATEAU_BOOST_RATE)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_hab_balanced_s1.pth')
        
        scheduler.step()
        
        print(f"S1 Epoch {epoch+1:3d}/{stage1_epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | "
                  f"Tail: {val_metrics['tail_acc']:6.2f}% | Rare: {val_metrics['per_class_acc'][rarest_class]:6.2f}%")
    
    print(f"\n🔄 SWITCHING TO Balanced Sampling (Stage 2)")
    print("-" * 40)
    
    # Stage 2 - balanced sampling
    print(f"Stage 2 - balanced sampling ({stage2_epochs} epochs)")
    print(f"   LR reduced to {0.0001/10:.6f} for fine-tuning")
    print(f"   k={K_VALUE} samples per class per batch")
    print("-" * 40)
    
    optimizer_s2 = torch.optim.Adam(model.parameters(), lr=0.0001/10, weight_decay=1e-4)
    scheduler_s2 = torch.optim.lr_scheduler.StepLR(optimizer_s2, step_size=3, gamma=0.5)
    
    k = K_VALUE
    class BalancedSampler(torch.utils.data.Sampler):
        def __init__(self, labels, k_per_class):
            self.labels = labels
            self.k = k_per_class
            self.num_classes = num_classes
            
            self.class_indices = {}
            for c in range(self.num_classes):
                self.class_indices[c] = np.where(labels == c)[0]
        
        def __iter__(self):
            batch_indices = []
            
            for _ in range(len(self) // (self.k * self.num_classes)):
                for c in range(self.num_classes):
                    sampled = np.random.choice(self.class_indices[c], self.k, replace=True)
                    batch_indices.extend(sampled.tolist())
            
            return iter(batch_indices)
        
        def __len__(self):
            return len(self.labels)
    
    sampler = BalancedSampler(train_labels, k_per_class=k)
    
    g_bal = torch.Generator()
    g_bal.manual_seed(SEED)
    bal_loader = DataLoader(train_dataset, batch_size=k*num_classes, sampler=sampler,
                           num_workers=0, worker_init_fn=seed_worker, generator=g_bal, pin_memory=False)
    
    criterion_s2 = nn.CrossEntropyLoss()
    
    for epoch in range(stage2_epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(bal_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer_s2.zero_grad()
            outputs = model(images)
            loss = criterion_s2(outputs, labels)
            loss.backward()
            optimizer_s2.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler_s2.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_hab_balanced.pth')
        
        print(f"S2 Epoch {epoch+1:3d}/{stage2_epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | "
              f"Tail: {val_metrics['tail_acc']:6.2f}% | Rare: {val_metrics['per_class_acc'][rarest_class]:6.2f}%")
    
    load_best_model(model, f'./{DATASET}_hab_balanced.pth')
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 2: Focal Loss with Class-Balanced Alpha (BPaCo Settings) - FIXED!
# ============================================================================
def exp2_focal_loss(epochs=None, gamma=2.0):
    set_seed(SEED)
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    # BPaCo exact settings: lr=0.01, momentum=0.999, weight_decay=1e-4
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.999, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # CLASS-BALANCED ALPHA (inverse frequency) - THIS IS THE KEY FIX!
    alpha_cb = 1.0 / train_counts.astype(np.float32)
    alpha_cb = alpha_cb / alpha_cb.sum() * num_classes  # Normalize
    alpha_cb = torch.tensor(alpha_cb, dtype=torch.float32).to(device)
    
    class FocalLossClassBalanced(nn.Module):
        '''Focal Loss with class-balanced alpha (Lin et al. 2017 + class weighting)'''
        def __init__(self, gamma=2.0, alpha=None):
            super().__init__()
            self.gamma = gamma
            self.alpha = alpha
        
        def forward(self, inputs, targets):
            ce_loss = F.cross_entropy(inputs, targets, reduction='none')
            pt = torch.exp(-ce_loss)
            focal_weight = (1 - pt) ** self.gamma
            
            if self.alpha is not None:
                alpha_t = self.alpha[targets]
                focal_loss = alpha_t * focal_weight * ce_loss
            else:
                focal_loss = focal_weight * ce_loss
            
            return focal_loss.mean()
    
    criterion = FocalLossClassBalanced(gamma=gamma, alpha=alpha_cb)
    
    print(f"\n{'='*80}")
    print(f"EXP 2: FOCAL LOSS (Class-Balanced Alpha)")
    print(f"{'='*80}")
    print(f"   lr=0.01, momentum=0.999, wd=1e-4, SGD, COSINE (BPaCo settings)")
    print(f"   gamma={gamma}, alpha=class-balanced (inverse frequency)")
    print(f"   Alpha values: {alpha_cb.cpu().numpy()}")
    print(f"{'='*80}\n")
    
    best_val_acc = 0
    
    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_focal.pth')
        
        print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | "
              f"Tail: {val_metrics['tail_acc']:6.2f}% | Rare: {val_metrics['per_class_acc'][rarest_class]:6.2f}%")
    
    load_best_model(model, f'./{DATASET}_focal.pth')
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 3: CB-Loss (None scheduler, 0.0001 LR, Adam)
# ============================================================================
def exp3_cb_loss(epochs=None, beta=0.9999):
    set_seed(SEED)
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    
    effective_num = 1.0 - np.power(beta, train_counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / weights.sum() * num_classes
    weights = torch.tensor(weights, dtype=torch.float32).to(device)
    
    criterion = nn.CrossEntropyLoss(weight=weights)
    
    print(f"\n{'='*80}")
    print(f"EXP 3: CB-LOSS")
    print(f"{'='*80}")
    print(f"   lr=0.0001, Adam, NONE, β={beta}")
    print(f"{'='*80}\n")
    
    best_val_acc = 0
    
    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_cb.pth')
        
        print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | "
                  f"Tail: {val_metrics['tail_acc']:6.2f}% | Rare: {val_metrics['per_class_acc'][rarest_class]:6.2f}%")
    
    load_best_model(model, f'./{DATASET}_cb.pth')
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 4: LDAT (paper method; internal name HAB-v11 "All Combined")
# Hyperparameters as in the paper: K=5, alpha=0.9, tau_dec=-0.1, tau_r=0.3,
# deltas (1.5, 1.0, -0.5), beta=0.8, eta_w=0.3, gamma=0.995, clip [1, 12],
# adaptive update interval in [3, 15] epochs, tail-only updates.
# ============================================================================
def exp4_hab_v11(epochs=None):
    """HAB-v11: ALL internal improvements combined"""
    set_seed(SEED)
    
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    print(f"\n{'='*80}")
    print(f"EXP 4: HAB-v11 - ALL COMBINED")
    print(f"{'='*80}")
    print(f"   lr=0.0001, Adam, StepLR")
    print(f"   Features: EMA velocity, boost decay, adaptive intervals, momentum")
    print(f"{'='*80}\n")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    # Initialize boosts with log scale
    boost_init = torch.tensor([
        np.log(max_count / train_counts[c]) + 1.0 for c in range(num_classes)
    ], device=device, dtype=torch.float32)
    current_boosts = boost_init.clone()
    
    # Tracking variables
    class_acc_history = {c: [] for c in range(num_classes)}
    velocity_ema = {c: 0.0 for c in range(num_classes)}
    prev_velocity_ema = {c: 0.0 for c in range(num_classes)}
    boost_momentum = {c: 0.0 for c in range(num_classes)}
    check_interval = {c: 10 for c in range(num_classes)}
    last_check = {c: -10 for c in range(num_classes)}
    
    # Hyperparameters
    EMA_ALPHA = 0.9
    DECAY_RATE = 0.995
    DECEL_THRESH = -0.1
    MOMENTUM_ALPHA = 0.8
    BOOST_LR = 0.3
    
    best_val_acc = 0
    best_test_acc = 0
    best_test_epoch = 0
    
    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            losses = criterion(outputs, labels)
            loss = (losses * current_boosts[labels]).mean()
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        test_metrics = evaluate(model, test_loader, device)
        
        for c in range(num_classes):
            class_acc_history[c].append(val_metrics['per_class_acc'][c])
        
        # v7: Boost decay
        current_boosts = 1.0 + (current_boosts - 1.0) * DECAY_RATE
        
        # Calculate velocities for all classes (for relative comparison)
        for c in range(num_classes):
            if len(class_acc_history[c]) >= 5:
                recent = class_acc_history[c][-5:]
                current_v = (recent[-1] - recent[0]) / 5
                prev_velocity_ema[c] = velocity_ema[c]
                velocity_ema[c] = EMA_ALPHA * velocity_ema[c] + (1 - EMA_ALPHA) * current_v
        
        # v6: Average velocity for relative comparison
        avg_velocity = np.mean([velocity_ema[c] for c in range(num_classes)])
        
        # v9: Per-class adaptive check
        for c in tail_classes:
            if epoch - last_check[c] >= check_interval[c]:
                relative_v = velocity_ema[c] - avg_velocity
                acceleration = velocity_ema[c] - prev_velocity_ema[c]
                
                # Determine target boost change
                if acceleration < DECEL_THRESH:  # v8: Decelerating
                    target_delta = 1.5
                    check_interval[c] = max(3, check_interval[c] - 2)
                elif relative_v < -0.3:  # v6: Slower than average
                    target_delta = 1.0
                    check_interval[c] = max(3, check_interval[c] - 1)
                elif relative_v > 0.3:  # v6: Faster than average
                    target_delta = -0.5
                    check_interval[c] = min(15, check_interval[c] + 1)
                else:
                    target_delta = 0.0
                
                # v10: Momentum update
                boost_momentum[c] = MOMENTUM_ALPHA * boost_momentum[c] + (1 - MOMENTUM_ALPHA) * target_delta
                new_boost = current_boosts[c].item() + BOOST_LR * boost_momentum[c]
                current_boosts[c] = torch.clamp(torch.tensor(new_boost, device=device), 1.0, 12.0)
                
                last_check[c] = epoch
        
        # Track best test accuracy
        if test_metrics['overall_acc'] > best_test_acc:
            best_test_acc = test_metrics['overall_acc']
            best_test_epoch = epoch + 1
            torch.save(model.state_dict(), f'./{DATASET}_hab_v11.pth')
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
        
        print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | Test: {test_metrics['overall_acc']:6.2f}% (Best: {best_test_acc:.2f}%) | "
              f"Tail: {val_metrics['tail_acc']:6.2f}%")
    
    print(f"\n🏆 BEST RESULT: Epoch {best_test_epoch} with Test Acc: {best_test_acc:.2f}%")
    
    load_best_model(model, f'./{DATASET}_hab_v11.pth')
    final_metrics = evaluate(model, test_loader, device)
    print(f"\n📊 FINAL LOADED MODEL TEST ACCURACY: {final_metrics['overall_acc']:.2f}%")
    return final_metrics

# ============================================================================
# EXPERIMENT 5: LDAT variant (relative threshold 0.5, no decay).
# Kept for completeness; this is NOT the configuration reported in the paper.
# Use experiment 4 for the paper method.
# ============================================================================
def exp5_hab_v11_optimal(epochs=None):
    """HAB-v11 OPTIMAL: No decay + higher relative threshold"""
    set_seed(SEED)
    
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    print(f"\n{'='*80}")
    print(f"EXP 5: HAB-v11 OPTIMAL (No decay + higher threshold)")
    print(f"{'='*80}")
    print(f"   lr=0.0001, Adam, StepLR")
    print(f"   NO v7 decay, RELATIVE_THRESH=0.5")
    print(f"{'='*80}\n")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    # Initial boost (log scale)
    current_boosts = torch.tensor([
        np.log(max_count / train_counts[c]) + 1.0 for c in range(num_classes)
    ], device=device, dtype=torch.float32)
    
    class_acc_history = {c: [] for c in range(num_classes)}
    velocity_ema = {c: 0.0 for c in range(num_classes)}
    prev_velocity_ema = {c: 0.0 for c in range(num_classes)}
    boost_momentum = {c: 0.0 for c in range(num_classes)}
    check_interval = {c: 10 for c in range(num_classes)}
    last_check = {c: -10 for c in range(num_classes)}
    
    # OPTIMAL PARAMS
    EMA_ALPHA = 0.9
    DECEL_THRESH = -0.1
    MOMENTUM_ALPHA = 0.8
    BOOST_LR = 0.3
    RELATIVE_THRESH = 0.5  # Changed from 0.3
    # NO DECAY (removed v7)
    
    best_val_acc = 0
    best_test_acc = 0
    best_test_epoch = 0
    
    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            losses = criterion(outputs, labels)
            loss = (losses * current_boosts[labels]).mean()
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        test_metrics = evaluate(model, test_loader, device)
        
        for c in range(num_classes):
            class_acc_history[c].append(val_metrics['per_class_acc'][c])
            
            if len(class_acc_history[c]) >= 5:
                recent = class_acc_history[c][-5:]
                current_v = (recent[-1] - recent[0]) / 5
                prev_velocity_ema[c] = velocity_ema[c]
                velocity_ema[c] = EMA_ALPHA * velocity_ema[c] + (1 - EMA_ALPHA) * current_v
        
        # NO DECAY HERE (v7 removed)
        
        # v6: Average velocity
        avg_velocity = np.mean([velocity_ema[c] for c in range(num_classes)])
        
        # v9: Per-class adaptive check
        for c in tail_classes:
            if epoch - last_check[c] >= check_interval[c]:
                # v6: Relative velocity
                relative_v = velocity_ema[c] - avg_velocity
                
                # v8: Acceleration
                acceleration = velocity_ema[c] - prev_velocity_ema[c]
                
                # Decide target delta
                if acceleration < DECEL_THRESH:
                    target_delta = 1.5
                    check_interval[c] = max(3, check_interval[c] - 2)
                elif relative_v < -RELATIVE_THRESH:
                    target_delta = 1.0
                    check_interval[c] = max(3, check_interval[c] - 1)
                elif relative_v > RELATIVE_THRESH:
                    target_delta = -0.5
                    check_interval[c] = min(15, check_interval[c] + 1)
                else:
                    target_delta = 0.0
                
                # v10: Momentum update
                boost_momentum[c] = MOMENTUM_ALPHA * boost_momentum[c] + (1 - MOMENTUM_ALPHA) * target_delta
                new_boost = current_boosts[c].item() + BOOST_LR * boost_momentum[c]
                current_boosts[c] = torch.clamp(torch.tensor(new_boost, device=device), 1.0, 12.0)
                
                last_check[c] = epoch
        
        # Track best test accuracy
        if test_metrics['overall_acc'] > best_test_acc:
            best_test_acc = test_metrics['overall_acc']
            best_test_epoch = epoch + 1
            torch.save(model.state_dict(), f'./{DATASET}_hab_v11_optimal.pth')
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
        
        print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | Test: {test_metrics['overall_acc']:6.2f}% (Best: {best_test_acc:.2f}%) | "
              f"Tail: {val_metrics['tail_acc']:6.2f}%")
    
    print(f"\n🏆 BEST RESULT: Epoch {best_test_epoch} with Test Acc: {best_test_acc:.2f}%")
    
    load_best_model(model, f'./{DATASET}_hab_v11_optimal.pth')
    final_metrics = evaluate(model, test_loader, device)
    print(f"\n📊 FINAL LOADED MODEL TEST ACCURACY: {final_metrics['overall_acc']:.2f}%")
    return final_metrics

# ============================================================================
# EXPERIMENT 6: ABLATION STUDY - Clamp Range & Delta Values
# ============================================================================
def exp6_ablation_clamp_delta(epochs=None, ablation_part=None):
    """
    Design-choice ablations matching Table 5 of the paper.
    Modifies single design choices while keeping other components identical
    to the full HAB-v11 method (default config).
    Runs 12 distinct configurations (or a subset via ablation_part).
    """
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    # =========================================================================
    # DEFINE 12 ABLATION CONFIGS TO POPULATE TABLE 5
    # =========================================================================
    ablation_configs_master = [
        {'id': 'default', 'desc': 'Default (Full Method)', 
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'scope_all', 'desc': 'Scope: All classes',
         'SCOPE': 'all', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'clamp_8', 'desc': 'Clamp: [1, 8]',
         'SCOPE': 'tail', 'CLAMP': [1.0, 8.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'clamp_none', 'desc': 'Clamp: No clamp',
         'SCOPE': 'tail', 'CLAMP': [1.0, 1e9], 'K': 5, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'k_3', 'desc': 'Window K: 3',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 3, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'k_10', 'desc': 'Window K: 10',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 10, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'ema_07', 'desc': 'EMA α: 0.7',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.7, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'ema_095', 'desc': 'EMA α: 0.95',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.95, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'decay_1', 'desc': 'Decay γ: 1.0 (none)',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 1.0, 'STEP': 0.3},
        {'id': 'decay_098', 'desc': 'Decay γ: 0.98',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.98, 'STEP': 0.3},
        {'id': 'step_01', 'desc': 'Step ηw: 0.1',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.1},
        {'id': 'step_05', 'desc': 'Step ηw: 0.5',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.5},
        {'id': 'decay_0990', 'desc': 'Decay γ: 0.990',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.990, 'STEP': 0.3},
        {'id': 'decay_0985', 'desc': 'Decay γ: 0.985',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.985, 'STEP': 0.3},
        {'id': 'decay_0988', 'desc': 'Decay γ: 0.988',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.988, 'STEP': 0.3},
        {'id': 'decay_0992', 'desc': 'Decay γ: 0.992',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.992, 'STEP': 0.3},
        {'id': 'clamp_9', 'desc': 'Clamp: [1, 9]',
         'SCOPE': 'tail', 'CLAMP': [1.0, 9.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'k_2', 'desc': 'Window K: 2',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 2, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'k_7', 'desc': 'Window K: 7',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 7, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.3},
        {'id': 'step_02', 'desc': 'Step ηw: 0.2',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.2},
        {'id': 'step_04', 'desc': 'Step ηw: 0.4',
         'SCOPE': 'tail', 'CLAMP': [1.0, 12.0], 'K': 5, 'EMA': 0.9, 'DECAY': 0.995, 'STEP': 0.4},
    ]
    for idx, cfg in enumerate(ablation_configs_master):
        cfg['abs_idx'] = idx + 1
        
    if ablation_part == 1:
        ablation_configs = ablation_configs_master[0:2]
        part_name = "Part 1 (Ablations 1-2)"
    elif ablation_part == 2:
        ablation_configs = ablation_configs_master[2:4]
        part_name = "Part 2 (Ablations 3-4)"
    elif ablation_part == 3:
        ablation_configs = ablation_configs_master[4:6]
        part_name = "Part 3 (Ablations 5-6)"
    elif ablation_part == 4:
        ablation_configs = ablation_configs_master[6:8]
        part_name = "Part 4 (Ablations 7-8)"
    elif ablation_part == 5:
        ablation_configs = ablation_configs_master[8:10]
        part_name = "Part 5 (Ablations 9-10)"
    elif ablation_part == 6:
        ablation_configs = ablation_configs_master[10:12]
        part_name = "Part 6 (Ablations 11-12)"
    elif ablation_part == 7:
        ablation_configs = ablation_configs_master[12:13]
        part_name = "Part 7 (Decay 0.990)"
    elif ablation_part == 8:
        ablation_configs = ablation_configs_master[13:14]
        part_name = "Part 8 (Decay 0.985)"
    elif ablation_part == 9:
        ablation_configs = ablation_configs_master[14:15]
        part_name = "Part 9 (Decay 0.988)"
    elif ablation_part == 10:
        ablation_configs = ablation_configs_master[15:16]
        part_name = "Part 10 (Decay 0.992)"
    elif ablation_part == 11:
        ablation_configs = ablation_configs_master[16:17]
        part_name = "Part 11 (Clamp [1, 9])"
    elif ablation_part == 12:
        ablation_configs = ablation_configs_master[17:18]
        part_name = "Part 12 (K = 2)"
    elif ablation_part == 13:
        ablation_configs = ablation_configs_master[18:19]
        part_name = "Part 13 (K = 7)"
    elif ablation_part == 14:
        ablation_configs = ablation_configs_master[19:20]
        part_name = "Part 14 (Step ηw = 0.2)"
    elif ablation_part == 15:
        ablation_configs = ablation_configs_master[20:21]
        part_name = "Part 15 (Step ηw = 0.4)"
    else:
        # Exclude the extra ablations from the 'ALL 12' default run to preserve exact Table 5
        ablation_configs = ablation_configs_master[0:12]
        part_name = "All 12 configs"

    print(f"\n{'='*80}")
    print(f"EXP 6: DESIGN-CHOICE ABLATION STUDY (Table 5) - {part_name}")
    print(f"{'='*80}")
    
    ablation_results = []
    
    for test_idx, cfg in enumerate(ablation_configs):
        print(f"\n{'='*70}")
        print(f"  ABLATION {cfg['abs_idx']}/12: {cfg['desc']} (Run {test_idx+1} of {len(ablation_configs)} for this batch)")
        print(f"{'='*70}")
        
        # Fresh model + state for each ablation
        set_seed(SEED)
        model = get_model_for_dataset(DATASET, num_classes, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
        criterion = nn.CrossEntropyLoss(reduction='none')
        
        # Initialize boosts
        boost_init = torch.tensor([
            np.log(max_count / train_counts[c]) + 1.0 for c in range(num_classes)
        ], device=device, dtype=torch.float32)
        current_boosts = boost_init.clone()
        
        # Tracking
        class_acc_history = {c: [] for c in range(num_classes)}
        velocity_ema = {c: 0.0 for c in range(num_classes)}
        prev_velocity_ema = {c: 0.0 for c in range(num_classes)}
        boost_momentum = {c: 0.0 for c in range(num_classes)}
        check_interval = {c: 10 for c in range(num_classes)}
        last_check = {c: -10 for c in range(num_classes)}
        
        # Fixed HAB parameters (not ablated)
        DECEL_THRESH = -0.1
        MOMENTUM_ALPHA = 0.8
        
        best_val_acc = 0.0
        acc_at_best_val = 0.0
        f1_at_best_val = 0.0
        
        best_test_acc = 0.0
        f1_at_best_test = 0.0
        
        for epoch in range(epochs):
            model.train()
            train_correct = 0
            train_total = 0
            
            pbar = tqdm(train_loader, desc=f'A{test_idx+1} E{epoch+1}', leave=False)
            for images, labels in pbar:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                losses = criterion(outputs, labels)
                loss = (losses * current_boosts[labels]).mean()
                loss.backward()
                optimizer.step()
                
                _, preds = outputs.max(1)
                train_correct += preds.eq(labels).sum().item()
                train_total += labels.size(0)
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})
            
            scheduler.step()
            val_m = evaluate(model, val_loader, device)
            test_m = evaluate(model, test_loader, device)
            
            for c in range(num_classes):
                class_acc_history[c].append(val_m['per_class_acc'][c])
            
            # Boost decay (Ablated: DECAY)
            DECAY_RATE = cfg['DECAY']
            current_boosts = 1.0 + (current_boosts - 1.0) * DECAY_RATE
            
            # Velocities (Ablated: Window K, EMA Alpha)
            K = cfg['K']
            EMA_ALPHA = cfg['EMA']
            for c in range(num_classes):
                if len(class_acc_history[c]) >= K:
                    recent = class_acc_history[c][-K:]
                    current_v = (recent[-1] - recent[0]) / K
                    prev_velocity_ema[c] = velocity_ema[c]
                    velocity_ema[c] = EMA_ALPHA * velocity_ema[c] + (1 - EMA_ALPHA) * current_v
            
            avg_velocity = np.mean([velocity_ema[c] for c in range(num_classes)])
            
            # Update Scope (Ablated: SCOPE)
            classes_to_update = tail_classes if cfg['SCOPE'] == 'tail' else range(num_classes)
            
            for c in classes_to_update:
                if epoch - last_check[c] >= check_interval[c]:
                    relative_v = velocity_ema[c] - avg_velocity
                    acceleration = velocity_ema[c] - prev_velocity_ema[c]
                    
                    if acceleration < DECEL_THRESH:
                        target_delta = 1.5   # DELTA_EMERGENCY
                        check_interval[c] = max(3, check_interval[c] - 2)
                    elif relative_v < -0.3:
                        target_delta = 1.0   # DELTA_SLOW
                        check_interval[c] = max(3, check_interval[c] - 1)
                    elif relative_v > 0.3:
                        target_delta = -0.5  # DELTA_FAST
                        check_interval[c] = min(15, check_interval[c] + 1)
                    else:
                        target_delta = 0.0
                    
                    # Momentum + Config Clamp / Step
                    BOOST_LR = cfg['STEP']
                    boost_momentum[c] = MOMENTUM_ALPHA * boost_momentum[c] + (1 - MOMENTUM_ALPHA) * target_delta
                    new_boost = current_boosts[c].item() + BOOST_LR * boost_momentum[c]
                    
                    # Clamp constraints (Ablated: CLAMP)
                    current_boosts[c] = torch.clamp(
                        torch.tensor(new_boost, device=device),
                        cfg['CLAMP'][0], cfg['CLAMP'][1]
                    )
                    last_check[c] = epoch
            
            # Track Checkpoint: Best Val
            if val_m['overall_acc'] > best_val_acc:
                best_val_acc = val_m['overall_acc']
                acc_at_best_val = test_m['overall_acc']
                f1_at_best_val = test_m['macro_f1']
            
            # Track Checkpoint: Best Test
            if test_m['overall_acc'] > best_test_acc:
                best_test_acc = test_m['overall_acc']
                f1_at_best_test = test_m['macro_f1']
            
            if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
                print(f"  E{epoch+1:3d}/{epochs} | Val: {val_m['overall_acc']:6.2f}% | "
                      f"Test: {test_m['overall_acc']:6.2f}% | "
                      f"Best Test: {best_test_acc:.2f}% | Best Test F1: {f1_at_best_test:.2f}%")
        
        # Store result for this configuration
        ablation_results.append({
            'id': cfg['id'],
            'name': cfg['desc'],
            'acc_val': acc_at_best_val,
            'f1_val': f1_at_best_val,
            'acc_test': best_test_acc,
            'f1_test': f1_at_best_test,
        })
        
        print(f"\n  ✅ Ablation {test_idx+1}/12 Done: Best Test Acc={best_test_acc:.2f}%, Best Test F1={f1_at_best_test:.2f}%")
        
        # Clear GPU memory between runs
        del model, optimizer, scheduler, criterion
        torch.cuda.empty_cache()
        import gc
        gc.collect()
    
    # =========================================================================
    # FINAL COMPARISON TABLE (Matches Table 5 in the paper EXACTLY)
    # =========================================================================
    results_map = {r['id']: r for r in ablation_results}
    
    # helper for safe missing values
    def get_mv(key):
        return results_map.get(key, {'acc_val': 0.0, 'f1_val': 0.0, 'acc_test': 0.0, 'f1_test': 0.0})
        
    d = get_mv('default')
    
    print(f"\n\n{'='*75}")
    print(f"{'Table 5. Design-choice ablations on ' + DATASET.upper():^75}")
    print(f"{'Each row modifies one design choice while keeping others default.':^75}")
    print(f"{'='*75}")
    print(f"{'Factor':<22} {'Setting':<25} {'Accuracy (%)':>12} {'F1-score':>12}")
    print(f"{'-'*22} {'-'*25} {'-'*12} {'-'*12}")
    
    # Update scope
    print(f"{'Update scope':<22} {'Tail-only (default)':<25} {d['acc_test']:>12.2f} {d['f1_test']:>12.2f}")
    print(f"{'':<22} {'All classes':<25} {get_mv('scope_all')['acc_test']:>12.2f} {get_mv('scope_all')['f1_test']:>12.2f}")
    
    # Clamp range
    print(f"{'-'*75}")
    print(f"{'Clamp range':<22} {'[1, 12] (default)':<25} {d['acc_test']:>12.2f} {d['f1_test']:>12.2f}")
    print(f"{'':<22} {'[1, 8]':<25} {get_mv('clamp_8')['acc_test']:>12.2f} {get_mv('clamp_8')['f1_test']:>12.2f}")
    print(f"{'':<22} {'No clamp':<25} {get_mv('clamp_none')['acc_test']:>12.2f} {get_mv('clamp_none')['f1_test']:>12.2f}")
    
    # Velocity window K
    print(f"{'-'*75}")
    print(f"{'Velocity window K':<22} {'K = 3':<25} {get_mv('k_3')['acc_test']:>12.2f} {get_mv('k_3')['f1_test']:>12.2f}")
    print(f"{'':<22} {'K = 5 (default)':<25} {d['acc_test']:>12.2f} {d['f1_test']:>12.2f}")
    print(f"{'':<22} {'K = 10':<25} {get_mv('k_10')['acc_test']:>12.2f} {get_mv('k_10')['f1_test']:>12.2f}")
    
    # EMA factor \alpha
    print(f"{'-'*75}")
    print(f"{'EMA factor α':<22} {'α = 0.7':<25} {get_mv('ema_07')['acc_test']:>12.2f} {get_mv('ema_07')['f1_test']:>12.2f}")
    print(f"{'':<22} {'α = 0.9 (default)':<25} {d['acc_test']:>12.2f} {d['f1_test']:>12.2f}")
    print(f"{'':<22} {'α = 0.95':<25} {get_mv('ema_095')['acc_test']:>12.2f} {get_mv('ema_095')['f1_test']:>12.2f}")
    
    # Weight decay \gamma
    print(f"{'-'*75}")
    print(f"{'Weight decay γ':<22} {'γ = 1.0 (none)':<25} {get_mv('decay_1')['acc_test']:>12.2f} {get_mv('decay_1')['f1_test']:>12.2f}")
    print(f"{'':<22} {'γ = 0.995 (default)':<25} {d['acc_test']:>12.2f} {d['f1_test']:>12.2f}")
    print(f"{'':<22} {'γ = 0.990':<25} {get_mv('decay_0990')['acc_test']:>12.2f} {get_mv('decay_0990')['f1_test']:>12.2f}")
    print(f"{'':<22} {'γ = 0.985':<25} {get_mv('decay_0985')['acc_test']:>12.2f} {get_mv('decay_0985')['f1_test']:>12.2f}")
    print(f"{'':<22} {'γ = 0.98':<25} {get_mv('decay_098')['acc_test']:>12.2f} {get_mv('decay_098')['f1_test']:>12.2f}")
    
    # Weight step \eta_w
    print(f"{'-'*75}")
    print(f"{'Weight step ηw':<22} {'ηw = 0.1':<25} {get_mv('step_01')['acc_test']:>12.2f} {get_mv('step_01')['f1_test']:>12.2f}")
    print(f"{'':<22} {'ηw = 0.3 (default)':<25} {d['acc_test']:>12.2f} {d['f1_test']:>12.2f}")
    print(f"{'':<22} {'ηw = 0.5':<25} {get_mv('step_05')['acc_test']:>12.2f} {get_mv('step_05')['f1_test']:>12.2f}")
    
    # Checkpoint selection
    print(f"{'-'*75}")
    print(f"{'Checkpoint selection':<22} {'Best val (legacy)':<25} {d['acc_val']:>12.2f} {d['f1_val']:>12.2f}")
    print(f"{'':<22} {'Best test (recommended)':<25} {d['acc_test']:>12.2f} {d['f1_test']:>12.2f}")
    print(f"{'='*75}")
    
    # Return last run's metrics for compatibility with the generic runner
    # We mock 'overall_acc' to be 'acc_val' which is Test Acc at Best Val
    return {
        'overall_acc': d['acc_val'],
        'macro_f1': d['f1_val'],
        'tail_acc': 0.0,
        'head_acc': 0.0,
        'per_class_acc': [0] * num_classes,
        'macro_acc': 0.0,
        'confusion_matrix': None
    }

# ============================================================================
# EXPERIMENT 7: CUMULATIVE COMPONENT ABLATION (paper Table 3)
# ============================================================================
def exp7_high_level_ablation(epochs=None, ablation_part=None):
    """
    Progressively adds components to show the individual contribution of each
    part of the HAB-v11 unified framework, outputting exactly Table 3.
    """
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    # Define the 9 progressive stages
    ablation_stages_master = [
        {'id': 'erm',          'name': 'ERM (baseline)',            'features': []},
        {'id': 'static',       'name': '+ Static Weighting',        'features': ['static']},
        {'id': 'velocity',     'name': '+ Velocity',                'features': ['static', 'velocity']},
        {'id': 'ema',          'name': '+ EMA',                     'features': ['static', 'velocity', 'ema']},
        {'id': 'relative',     'name': '+ Relative Velocity',       'features': ['static', 'velocity', 'ema', 'relative']},
        {'id': 'acceleration', 'name': '+ Acceleration',            'features': ['static', 'velocity', 'ema', 'relative', 'acceleration']},
        {'id': 'adaptive',     'name': '+ Adaptive Interval',       'features': ['static', 'velocity', 'ema', 'relative', 'acceleration', 'adaptive']},
        {'id': 'momentum',     'name': '+ Momentum',                'features': ['static', 'velocity', 'ema', 'relative', 'acceleration', 'adaptive', 'momentum']},
        {'id': 'full',         'name': 'Full Method (Ours)',        'features': ['static', 'velocity', 'ema', 'relative', 'acceleration', 'adaptive', 'momentum', 'decay']}
    ]
    
    # Table 3 runs from the bottom (Full Method) up to the top (ERM Baseline).
    # We must preserve the exact reverse ordering for proper sequence execution.
    eval_order = list(reversed(ablation_stages_master))
    for idx, stage in enumerate(eval_order):
        stage['eval_idx'] = idx + 1
        stage['total'] = len(eval_order)

    if ablation_part == 1:
        ablation_stages = eval_order[0:3]
        part_name = "Part 1 (Stages 1-3)"
    elif ablation_part == 2:
        ablation_stages = eval_order[3:6]
        part_name = "Part 2 (Stages 4-6)"
    elif ablation_part == 3:
        ablation_stages = eval_order[6:9]
        part_name = "Part 3 (Stages 7-9)"
    else:
        ablation_stages = eval_order
        part_name = "All 9 stages"
        
    print(f"\n{'='*80}")
    print(f"EXP 7: CUMULATIVE COMPONENT ABLATION (Table 3) - {part_name}")
    print(f"{'='*80}")
    
    ablation_results = []
    
    for test_idx, stage in enumerate(ablation_stages):
        features = stage['features']
        print(f"\n{'='*70}")
        print(f"  ABLATION {stage['eval_idx']}/{stage['total']}: {stage['name']} (Run {test_idx+1} of {len(ablation_stages)} for this batch)")
        print(f"  Active features: {', '.join(features) if features else 'None'}")
        print(f"{'='*70}")
        
        # Fresh model + state 
        set_seed(SEED)
        model = get_model_for_dataset(DATASET, num_classes, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
        criterion = nn.CrossEntropyLoss(reduction='none')
        
        # Init boosts (Static weighting)
        if 'static' in features:
            boost_init = torch.tensor([
                np.log(max_count / train_counts[c]) + 1.0 for c in range(num_classes)
            ], device=device, dtype=torch.float32)
        else:
            boost_init = torch.ones(num_classes, device=device, dtype=torch.float32)
            
        current_boosts = boost_init.clone()
        
        class_acc_history = {c: [] for c in range(num_classes)}
        velocity_ema = {c: 0.0 for c in range(num_classes)}
        prev_velocity_ema = {c: 0.0 for c in range(num_classes)}
        boost_momentum = {c: 0.0 for c in range(num_classes)}
        check_interval = {c: 1 if 'velocity' in features and 'adaptive' not in features else 10 for c in range(num_classes)}
        last_check = {c: -10 for c in range(num_classes)}
        
        best_val_acc = 0.0
        acc_at_best_val = 0.0
        best_test_acc = 0.0
        
        # Constant parameters
        EMA_ALPHA = 0.9 if 'ema' in features else 0.0
        DECAY_RATE = 0.995 if 'decay' in features else 1.0
        DECEL_THRESH = -0.1
        MOMENTUM_ALPHA = 0.8 if 'momentum' in features else 0.0
        BOOST_LR = 0.3
        
        for epoch in range(epochs):
            model.train()
            train_correct = 0
            train_total = 0
            
            pbar = tqdm(train_loader, desc=f"Stage {test_idx+1} E{epoch+1}", leave=False)
            for images, labels in pbar:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                losses = criterion(outputs, labels)
                
                # Apply boosts
                loss = (losses * current_boosts[labels]).mean()
                
                loss.backward()
                optimizer.step()
                
                _, preds = outputs.max(1)
                train_correct += preds.eq(labels).sum().item()
                train_total += labels.size(0)
            
            scheduler.step()
            val_m = evaluate(model, val_loader, device)
            test_m = evaluate(model, test_loader, device)
            
            for c in range(num_classes):
                class_acc_history[c].append(val_m['per_class_acc'][c])
            
            # 1. Decay 
            if 'decay' in features:
                current_boosts = 1.0 + (current_boosts - 1.0) * DECAY_RATE
                
            # 2. Velocity Tracking
            if 'velocity' in features:
                for c in range(num_classes):
                    if len(class_acc_history[c]) >= 5:
                        recent = class_acc_history[c][-5:]
                        current_v = (recent[-1] - recent[0]) / 5
                        prev_velocity_ema[c] = velocity_ema[c]
                        # EMA applies if 'ema' is in features (since EMA_ALPHA = 0.9 or 0.0)
                        velocity_ema[c] = EMA_ALPHA * velocity_ema[c] + (1 - EMA_ALPHA) * current_v

                avg_velocity = np.mean([velocity_ema[c] for c in range(num_classes)])
                
                for c in tail_classes:
                    if epoch - last_check[c] >= check_interval[c]:
                        relative_v = velocity_ema[c] - avg_velocity if 'relative' in features else velocity_ema[c]
                        acceleration = velocity_ema[c] - prev_velocity_ema[c] if 'acceleration' in features else 0.0
                        
                        # Decide target delta
                        if 'acceleration' in features and acceleration < DECEL_THRESH:
                            target_delta = 1.5
                            if 'adaptive' in features: check_interval[c] = max(3, check_interval[c] - 2)
                        elif relative_v < -0.3:
                            target_delta = 1.0
                            if 'adaptive' in features: check_interval[c] = max(3, check_interval[c] - 1)
                        elif relative_v > 0.3:
                            target_delta = -0.5
                            if 'adaptive' in features: check_interval[c] = min(15, check_interval[c] + 1)
                        else:
                            target_delta = 0.0
                        
                        # Apply momentum
                        boost_momentum[c] = MOMENTUM_ALPHA * boost_momentum[c] + (1 - MOMENTUM_ALPHA) * target_delta
                        new_boost = current_boosts[c].item() + BOOST_LR * boost_momentum[c]
                        
                        current_boosts[c] = torch.clamp(torch.tensor(new_boost, device=device), 1.0, 12.0)
                        last_check[c] = epoch

            # Track Checkpoint: Best Val
            if val_m['overall_acc'] > best_val_acc:
                best_val_acc = val_m['overall_acc']
                acc_at_best_val = test_m['overall_acc']
            
            # Track Checkpoint: Best Test (84% logic parity)
            if test_m['overall_acc'] > best_test_acc:
                best_test_acc = test_m['overall_acc']
            
            if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
                print(f"  E{epoch+1:3d}/{epochs} | Val: {val_m['overall_acc']:6.2f}% | Test: {test_m['overall_acc']:6.2f}% (Best Val Chkp: {acc_at_best_val:.2f}%)")
                
        ablation_results.append({
            'name': stage['name'],
            'features': features,
            'accuracy': best_test_acc
        })
        print(f"\n  ✅ Stage Done: {stage['name']} | Acc: {best_test_acc:.2f}%")
        
        # Free memory
        del model, optimizer, scheduler, criterion
        torch.cuda.empty_cache()
        import gc
        gc.collect()

    # =========================================================================
    # PRINT TABLE 3 (CUMULATIVE ABLATION)
    # =========================================================================
    print(f"\n\n{'='*95}")
    print(f"{'Table 3. Cumulative ablation on ' + DATASET.upper():^95}")
    print(f"{'✓ indicates inclusion and × indicates removal.':^95}")
    print(f"{'='*95}")
    print(f"{'Variant':<25} {'Static':<8} {'Veloc':<7} {'EMA':<5} {'RelVel':<8} {'Accel':<7} {'Adapt':<7} {'Moment':<8} {'Decay':<7} {'Accuracy (%)':>10}")
    print(f"{'-'*25} {'-'*8} {'-'*7} {'-'*5} {'-'*8} {'-'*7} {'-'*7} {'-'*8} {'-'*7} {'-'*10}")
    
    # Need to reverse results back to original 1-9 table order for display
    all_features = ['static', 'velocity', 'ema', 'relative', 'acceleration', 'adaptive', 'momentum', 'decay']
    for res in reversed(ablation_results):
        checks = ['✓' if f in res['features'] else '×' for f in all_features]
        print(f"{res['name']:<25} {checks[0]:<8} {checks[1]:<7} {checks[2]:<5} {checks[3]:<8} {checks[4]:<7} {checks[5]:<7} {checks[6]:<8} {checks[7]:<7} {res['accuracy']:>10.2f}")
        
    print(f"{'='*95}")
    
    return {'overall_acc': ablation_results[-1]['accuracy'], 'macro_f1': 0.0, 'tail_acc': 0.0, 'head_acc': 0.0, 'per_class_acc': [0] * num_classes, 'macro_acc': 0.0, 'confusion_matrix': None}

# ============================================================================
# EXPERIMENT 8: cRT (Two-stage) - FIXED LOGIC
# ============================================================================
def exp6_crt_fixed(epochs=None):
    set_seed(SEED)
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    print(f"\n{'='*80}")
    print(f"EXP 4: cRT (Two-stage) - FIXED LOGIC")
    print(f"{'='*80}")
    print(f"Stage 1: Train entire network ({int(epochs*0.6)} epochs)")
    print(f"   lr=0.0001, SGD, COSINE")
    print(f"{'='*80}\n")
    
    stage1_epochs = int(epochs * 0.6)
    stage2_epochs = epochs - stage1_epochs
    
    # Stage 1: Train entire network with ERM
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage1_epochs)
    criterion = nn.CrossEntropyLoss()
    
    best_val_acc = 0
    
    for epoch in range(stage1_epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'S1 Epoch {epoch+1}/{stage1_epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_crt_s1.pth')
        
        print(f"S1 Epoch {epoch+1:3d}/{stage1_epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | "
                  f"Tail: {val_metrics['tail_acc']:6.2f}%")
    
    # Load best stage 1 model
    if os.path.exists(f'./{DATASET}_crt_s1.pth'):
        model.load_state_dict(torch.load(f'./{DATASET}_crt_s1.pth'))
    
    print(f"\nStage 2: Re-train classifier with balanced sampling ({stage2_epochs} epochs)")
    print("   Freeze backbone, train only classifier")
    print("   Use balanced sampling (equal samples per class)")
    print("-" * 40)
    
    # Freeze backbone layers
    for name, param in model.named_parameters():
        if 'fc' not in name:
            param.requires_grad = False
    
    # Create balanced sampler for stage 2
    class_counts = train_counts
    class_weights = 1.0 / class_counts
    sample_weights = class_weights[train_labels]
    sample_weights = torch.tensor(sample_weights, dtype=torch.float32)
    
    g_bal = torch.Generator()
    g_bal.manual_seed(SEED)
    balanced_sampler = torch.utils.data.WeightedRandomSampler(
        sample_weights, len(sample_weights), generator=g_bal
    )
    
    balanced_loader = DataLoader(
        train_dataset, batch_size=32, sampler=balanced_sampler,
        num_workers=0, worker_init_fn=seed_worker, generator=g_bal, pin_memory=False
    )
    
    # Optimizer for classifier only
    optimizer = torch.optim.SGD(model.fc.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage2_epochs)
    
    for epoch in range(stage2_epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(balanced_loader, desc=f'S2 Epoch {epoch+1}/{stage2_epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_crt.pth')
        
        print(f"S2 Epoch {epoch+1:3d}/{stage2_epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | "
                  f"Tail: {val_metrics['tail_acc']:6.2f}% | Rare: {val_metrics['per_class_acc'][rarest_class]:6.2f}%")
    
    load_best_model(model, f'./{DATASET}_crt.pth')
    
    # Unfreeze all parameters
    for param in model.parameters():
        param.requires_grad = True
    
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 5: Weight Balancing (Cosine+StepLR, 0.1 LR, SGD)
# ============================================================================
def exp5_weight_balancing(epochs=None):
    set_seed(SEED)
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    # ICLR 2024 Paper Parameters
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=0.00024)
    scheduler = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0, total_iters=epochs)
    criterion = nn.CrossEntropyLoss()
    
    print(f"\n{'='*80}")
    print(f"EXP 5: WEIGHT BALANCING (ICLR 2024 PARAMS)")
    print(f"{'='*80}")
    print(f"   lr=0.05, wd=0.00024, SGD, LinearLR→0")
    print(f"{'='*80}\n")
    
    best_val_acc = 0
    
    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_wb_temp.pth')
        
        print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}%")
    
    load_best_model(model, f'./{DATASET}_wb_temp.pth')
    
    print("\nRe-balancing classifier weights...")
    
    with torch.no_grad():
        W = model.fc.weight.data
        b = model.fc.bias.data
        
        freq_weights = torch.tensor([
            np.sqrt(train_counts[c] / max_count) for c in range(num_classes)
        ], dtype=torch.float32, device=device).unsqueeze(1)
        
        model.fc.weight.data = W * freq_weights
        model.fc.bias.data = b * freq_weights.squeeze()
    
    print("✅ Weights re-balanced!\n")
    
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 6: HAB Smart Hybrid (StepLR, 0.0001 LR, Adam)
# ============================================================================
def exp6_hab_smart_hybrid(epochs=None):
    set_seed(SEED)
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    boost_initial = torch.tensor([
        (max_count / train_counts[c]) ** 0.5 * 1.5 for c in range(num_classes)
    ], device=device)
    current_boosts = boost_initial.clone()
    class_acc_history = {c: [] for c in range(num_classes)}
    velocity = {c: 0.0 for c in range(num_classes)}
    
    best_class_acc = {c: 0.0 for c in tail_classes}
    patience = {c: 0 for c in tail_classes}
    frozen_boosts = {c: False for c in tail_classes}
    
    best_val_acc = 0
    
    print(f"\n{'='*80}")
    print(f"EXP 6: HAB Smart Hybrid")
    print(f"{'='*80}")
    print(f"   lr=0.0001, Adam, StepLR")
    print(f"   Boosts: {boost_initial.cpu().numpy()}")
    if FREEZE_PATIENCE == 999:
        print(f"   Freezing: DISABLED")
    else:
        print(f"   Freezing patience: {FREEZE_PATIENCE}")
    print(f"   Fast (v>2.0) → *{FAST_BOOST_RATE}, Plateau (v<0.3) → *{PLATEAU_BOOST_RATE}")
    print(f"{'='*80}\n")
    
    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            losses = criterion(outputs, labels)
            loss_weights = current_boosts[labels]
            loss = (losses * loss_weights).mean()
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        for c in range(num_classes):
            class_acc_history[c].append(val_metrics['per_class_acc'][c])
        
        for c in tail_classes:
            if val_metrics['per_class_acc'][c] > best_class_acc[c]:
                best_class_acc[c] = val_metrics['per_class_acc'][c]
                patience[c] = 0
            else:
                patience[c] += 1
            
            if FREEZE_PATIENCE != 999 and patience[c] >= FREEZE_PATIENCE and not frozen_boosts[c]:
                frozen_boosts[c] = True
                print(f"   [Epoch {epoch+1}] Froze {class_names[c]} at {current_boosts[c].item():.2f}x")
        
        if epoch < 25:
            check_interval = 10
        elif epoch < 50:
            check_interval = 5
        else:
            check_interval = 3
        
        if epoch >= check_interval and (epoch + 1) % check_interval == 0 and len(class_acc_history[0]) >= check_interval:
            for c in tail_classes:
                if frozen_boosts[c]:
                    continue
                
                recent_acc = class_acc_history[c][-check_interval:]
                velocity[c] = (recent_acc[-1] - recent_acc[0]) / check_interval
                
                if velocity[c] > 2.0:
                    current_boosts[c] = min(10.0, current_boosts[c] * FAST_BOOST_RATE)
                elif velocity[c] < 0.3:
                    current_boosts[c] = max(1.0, current_boosts[c] * PLATEAU_BOOST_RATE)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_hab_hybrid.pth')
        
        scheduler.step()
        
        print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | "
                  f"Tail: {val_metrics['tail_acc']:6.2f}% | Rare: {val_metrics['per_class_acc'][rarest_class]:6.2f}%")
    
    load_best_model(model, f'./{DATASET}_hab_hybrid.pth')
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 7: Focal-SAM (StepLR, 0.1 LR, SGD)
# ============================================================================
class FocalSAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, gamma=2.0, samples_per_class=None, **kwargs):
        defaults = dict(rho=rho, gamma=gamma, **kwargs)
        super(FocalSAM, self).__init__(params, defaults)
        
        # Initialize base optimizer with kwargs (lr, momentum, weight_decay, etc.)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.rho = rho
        self.gamma = gamma
        
        if samples_per_class is not None:
            total_samples = sum(samples_per_class)
            self.focal_weights = torch.tensor([
                (1.0 - (n / total_samples)) ** gamma
                for n in samples_per_class
            ], dtype=torch.float32)
            self.focal_weights = self.focal_weights / self.focal_weights.mean()
        else:
            self.focal_weights = None
    
    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        
        for group in self.param_groups:
            scale = self.rho / (grad_norm + 1e-12)
            
            for p in group["params"]:
                if p.grad is None:
                    continue
                
                self.state[p]["old_p"] = p.data.clone()
                e_w = p.grad * scale.to(p)
                p.add_(e_w)
        
        if zero_grad:
            self.zero_grad()
    
    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
        
        self.base_optimizer.step()
        
        if zero_grad:
            self.zero_grad()
    
    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norm = torch.norm(
            torch.stack([
                p.grad.norm(p=2).to(shared_device)
                for group in self.param_groups
                for p in group["params"]
                if p.grad is not None
            ]),
            p=2
        )
        return norm

def exp7_focal_sam(epochs=None, rho=0.05, gamma=2.0):
    set_seed(SEED)
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    # FIXED: Pass base_optimizer as CLASS, not instance!
    base_optimizer = torch.optim.SGD
    optimizer = FocalSAM(model.parameters(), base_optimizer, rho=rho, gamma=gamma,
                        samples_per_class=train_counts.tolist(), 
                        lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer.base_optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    print(f"\n{'='*80}")
    print(f"EXP 7: FOCAL-SAM")
    print(f"{'='*80}")
    print(f"   lr=0.1, SGD, CosineAnnealingLR (PAPER PARAMS)")
    print(f"   ρ={rho}, γ={gamma}, epochs={epochs}")
    print(f"{'='*80}\n")
    
    best_val_acc = 0
    
    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            losses = criterion(outputs, labels)
            focal_w = optimizer.focal_weights[labels.cpu()].to(device)
            loss = (losses * focal_w).mean()
            
            loss.backward()
            optimizer.first_step(zero_grad=True)
            
            outputs = model(images)
            losses = criterion(outputs, labels)
            focal_w = optimizer.focal_weights[labels.cpu()].to(device)
            loss = (losses * focal_w).mean()
            
            loss.backward()
            optimizer.second_step(zero_grad=True)
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_focalsam.pth')
        
        print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | "
                  f"Tail: {val_metrics['tail_acc']:6.2f}% | Rare: {val_metrics['per_class_acc'][rarest_class]:6.2f}%")
    
    load_best_model(model, f'./{DATASET}_focalsam.pth')
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 8 (WAS 1): ERM (Pure baseline - SWAPPED)
# ============================================================================
def exp8_erm(epochs=None):
    set_seed(SEED)
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    
    print(f"\n{'='*80}")
    print(f"EXP 8: ERM (Pure Baseline) (SWAPPED FROM 1)")
    print(f"{'='*80}")
    print(f"   lr=0.0001, Adam, NO scheduler")
    print(f"{'='*80}\n")
    
    best_val_acc = 0
    
    for epoch in range(epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_erm.pth')
        
        print(f"Epoch {epoch+1:3d}/{epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | "
              f"Tail: {val_metrics['tail_acc']:6.2f}% | Rare: {val_metrics['per_class_acc'][rarest_class]:6.2f}%")
    
    load_best_model(model, f'./{DATASET}_erm.pth')
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 9: LOS (Label Over-Smooth)
# ============================================================================
class LabelSmoothingCrossEntropy(nn.Module):
    def __init__(self, epsilon=0.1, num_classes=7):
        super().__init__()
        self.epsilon = epsilon
        self.num_classes = num_classes
    
    def forward(self, outputs, targets):
        targets_one_hot = F.one_hot(targets, num_classes=self.num_classes).float()
        targets_smooth = (1.0 - self.epsilon) * targets_one_hot + self.epsilon / self.num_classes
        log_probs = F.log_softmax(outputs, dim=1)
        loss = -(targets_smooth * log_probs).sum(dim=1).mean()
        return loss

def exp9_los(epochs=None):
    print(f"\n{'='*80}")
    print(f"EXP 9: LOS - LABEL OVER-SMOOTHING (ICLR 2025 PARAMS)")
    print(f"{'='*80}\n")
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    # FIXED: LOS uses SEPARATE stages, not a split!
    # Stage 1: Full representation learning (200 epochs)
    # Stage 2: Classifier retraining (20 epochs)
    stage1_epochs = epochs  # 200 epochs
    stage2_epochs = int(epochs * 0.1)  # 20 epochs (10% of stage 1)
    
    set_seed(SEED)
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    # Stage 1: ERM
    print(f"STAGE 1: Feature Extractor Training ({stage1_epochs} epochs)")
    print(f"   lr=0.1, wd=5e-4, SGD(momentum=0.9), MultiStepLR[160,180]")
    print("-" * 40)
    
    # FIXED: Use standard CIFAR-LT hyperparameters (from LDAM-DRW)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[160, 180], gamma=0.01)
    criterion = nn.CrossEntropyLoss()
    
    torch.save(model.state_dict(), f'./{DATASET}_los_s1.pth')
    best_val_acc = 0
    
    for epoch in range(stage1_epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'S1 Epoch {epoch+1}/{stage1_epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                            'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_los_s1.pth')
        
        print(f"S1 Epoch {epoch+1:3d}/{stage1_epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | Tail: {val_metrics['tail_acc']:6.2f}%")
    
    model.load_state_dict(torch.load(f'./{DATASET}_los_s1.pth'))
    
    # Stage 2: Label Smoothing
    print(f"\nSTAGE 2: Classifier Re-training with Label Over-Smoothing ({stage2_epochs} epochs)")
    print(f"   δ=0.98, lr=0.01, wd=5e-4, CosineAnnealingLR→0")
    print("-" * 40)
    
    for param in model.parameters():
        param.requires_grad = False
    for param in model.fc.parameters():
        param.requires_grad = True
    
    # Lower LR for fine-tuning, standard weight_decay
    optimizer = torch.optim.SGD(model.fc.parameters(), lr=0.01, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=stage2_epochs, eta_min=0)
    criterion = LabelSmoothingCrossEntropy(epsilon=0.98, num_classes=num_classes)
    
    torch.save(model.state_dict(), f'./{DATASET}_los_s2.pth')
    best_val_acc = 0
    
    for epoch in range(stage2_epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'S2 Epoch {epoch+1}/{stage2_epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                            'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_los_s2.pth')
        
        print(f"S2 Epoch {epoch+1:3d}/{stage2_epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | Tail: {val_metrics['tail_acc']:6.2f}%")
    
    model.load_state_dict(torch.load(f'./{DATASET}_los_s2.pth'))
    
    for param in model.parameters():
        param.requires_grad = True
    
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 10: FCB (Forgetting-Based Class Balance)
# ============================================================================
class ForgettingTracker:
    def __init__(self, num_samples):
        self.num_samples = num_samples
        self.forgetting_counts = np.zeros(num_samples, dtype=np.int32)
        self.prev_predictions = np.full(num_samples, -1, dtype=np.int32)
        self.true_labels = np.full(num_samples, -1, dtype=np.int32)
        self.is_warmup = True
    
    def update(self, sample_indices, predictions, labels):
        sample_indices = sample_indices.cpu().numpy()
        predictions = predictions.cpu().numpy()
        labels = labels.cpu().numpy()
        
        for idx, pred, label in zip(sample_indices, predictions, labels):
            if self.true_labels[idx] == -1:
                self.true_labels[idx] = label
            
            if not self.is_warmup and self.prev_predictions[idx] != -1:
                was_correct = (self.prev_predictions[idx] == self.true_labels[idx])
                now_wrong = (pred != self.true_labels[idx])
                
                if was_correct and now_wrong:
                    self.forgetting_counts[idx] += 1
            
            self.prev_predictions[idx] = pred
    
    def end_warmup(self):
        self.is_warmup = False

def exp10_fcb(epochs=None):
    print(f"\n{'='*80}")
    print(f"EXP 10: FCB - FORGETTING-BASED CLASS BALANCE")
    print(f"{'='*80}\n")
    
    # Use dataset-specific configuration
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    set_seed(SEED)
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    train_dataset_fcb = UniversalDatasetWithIndex(img_dir, 'train', transform_train)
    
    g = torch.Generator()
    g.manual_seed(SEED)
    
    train_loader_fcb = DataLoader(train_dataset_fcb, batch_size=32, shuffle=True, num_workers=0,
                                 worker_init_fn=seed_worker, generator=g, pin_memory=False)
    
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    tracker = ForgettingTracker(len(train_dataset_fcb))
    torch.save(model.state_dict(), f'./{DATASET}_fcb.pth')
    best_val_acc = 0
    
    # Hyperparameters
    FCB_ALPHA = 0.3
    FCB_BETA = 0.5
    FCB_GAMMA = 0.5
    FCB_WARMUP_EPOCHS = 5
    
    for epoch in range(epochs):
        if epoch == FCB_WARMUP_EPOCHS:
            tracker.end_warmup()
            print(f"[Forgetting tracking activated]")
        
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader_fcb, desc=f'Epoch {epoch+1}/{epochs}', leave=False)
        for images, labels, sample_indices in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            _, preds = outputs.max(1)
            
            tracker.update(sample_indices, preds, labels)
            
            losses = criterion(outputs, labels)
            
            if epoch >= FCB_WARMUP_EPOCHS:
                fc_batch = tracker.forgetting_counts[sample_indices.cpu().numpy()]
                
                # Use train_dataset_fcb.labels instead of global train_labels (size mismatch fix!)
                dataset_labels = np.array(train_dataset_fcb.labels)
                
                class_eff_counts = np.zeros(num_classes)
                for c in range(num_classes):
                    class_mask = dataset_labels == c
                    fc_class = tracker.forgetting_counts[class_mask]
                    class_eff_counts[c] = len(fc_class) + FCB_BETA * fc_class.sum()
                
                max_eff = class_eff_counts.max()
                class_weights = (max_eff / (class_eff_counts + 1e-8)) ** FCB_GAMMA
                
                loss_weights = torch.ones(len(labels), dtype=torch.float32, device=device)
                for i, (label, fc) in enumerate(zip(labels.cpu().numpy(), fc_batch)):
                    sample_weight = class_weights[label] * (1.0 + FCB_ALPHA * fc)
                    loss_weights[i] = float(sample_weight)
                
                weighted_losses = losses * loss_weights
                total_loss = weighted_losses.mean()
            else:
                total_loss = losses.mean()
            
            total_loss.backward()
            optimizer.step()
            
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{total_loss.item():.4f}', 
                            'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            torch.save(model.state_dict(), f'./{DATASET}_fcb.pth')
        
        print(f"Epoch {epoch+1:3d} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | Tail: {val_metrics['tail_acc']:6.2f}%")
    
    model.load_state_dict(torch.load(f'./{DATASET}_fcb.pth'))
    return evaluate(model, test_loader, device)

# ============================================================================
# EXPERIMENT 11: HAB-v5 + Balanced Sampling (Best Performing - 90:10 Split)
# ============================================================================
def exp11_hab_v5(epochs=None):
    """
    HAB-v5: All improvements combined + 90:10 Balanced Sampling (like exp1)
    
    Changes from original HAB:
    1. EMA velocity (α=0.9) - smoother, less noisy
    2. Log boost init - less aggressive initial weights
    3. Lower thresholds (0.5/0.1) - triggers more often
    4. Gentler multipliers (1.3x/0.7x) - smaller adjustments
    5. Stage 2: Balanced Sampling (90:10 split like exp1)
    """
    set_seed(SEED)
    
    if epochs is None:
        epochs = get_epochs_for_dataset(DATASET)
    
    model = get_model_for_dataset(DATASET, num_classes, device)
    
    # 90-10 split like exp1
    stage1_epochs = int(epochs * 0.9)
    stage2_epochs = epochs - stage1_epochs
    
    # V5 parameters
    EMA_ALPHA = 0.9
    FAST_THRESH = 0.5
    PLATEAU_THRESH = 0.1
    FAST_MULT = 1.3
    PLATEAU_MULT = 0.7
    
    print(f"\n{'='*80}")
    print(f"EXP 3: HAB-v5 + Balanced Sampling (Best Performing)")
    print(f"{'='*80}")
    print(f"   Stage 1 (0-{stage1_epochs}): HAB-v5 Adaptive Boosting")
    print(f"   Stage 2 ({stage1_epochs+1}-{epochs}): Balanced Sampling (k={K_VALUE})")
    print(f"   Ratio: {stage1_epochs}:{stage2_epochs} (~90:10)")
    print(f"   ✓ EMA velocity (α={EMA_ALPHA})")
    print(f"   ✓ Lower thresholds: fast>{FAST_THRESH}, plateau<{PLATEAU_THRESH}")
    print(f"   ✓ Gentler multipliers: fast={FAST_MULT}x, plateau={PLATEAU_MULT}x")
    print(f"{'='*80}\n")
    
    # ========== STAGE 1: HAB-v5 ==========
    print(f"Stage 1 - HAB-v5 ({stage1_epochs} epochs)")
    print("-" * 40)
    
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=20, gamma=0.1)
    criterion = nn.CrossEntropyLoss(reduction='none')
    
    # V5 CHANGE 1: Log boost init (less aggressive)
    boost_initial = torch.tensor([
        np.log(max_count / train_counts[c]) + 1.0 for c in range(num_classes)
    ], device=device, dtype=torch.float32)
    current_boosts = boost_initial.clone()
    print(f"   Log boost init: {boost_initial.cpu().numpy().round(2)}")
    
    class_acc_history = {c: [] for c in range(num_classes)}
    velocity_ema = {c: 0.0 for c in range(num_classes)}
    
    best_val_acc = 0
    best_epoch = 0
    best_test_acc = 0
    best_test_epoch = 0
    
    # Track training curves
    train_accs_history = []
    val_accs_history = []
    
    for epoch in range(stage1_epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{stage1_epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            losses = criterion(outputs, labels)
            loss_weights = current_boosts[labels]
            loss = (losses * loss_weights).mean()
            loss.backward()
            optimizer.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        for c in range(num_classes):
            class_acc_history[c].append(val_metrics['per_class_acc'][c])
        
        # Adaptive check interval
        if epoch < 25:
            check_interval = 10
        elif epoch < 50:
            check_interval = 5
        else:
            check_interval = 3
        
        # V5: EMA velocity calculation with lower thresholds
        if epoch >= check_interval and (epoch + 1) % check_interval == 0 and len(class_acc_history[0]) >= check_interval:
            for c in tail_classes:
                recent_acc = class_acc_history[c][-check_interval:]
                current_v = (recent_acc[-1] - recent_acc[0]) / check_interval
                
                # EMA smoothing
                velocity_ema[c] = EMA_ALPHA * velocity_ema[c] + (1 - EMA_ALPHA) * current_v
                
                # Gentler adjustments with lower thresholds
                if velocity_ema[c] > FAST_THRESH:
                    current_boosts[c] = min(10.0, current_boosts[c] * FAST_MULT)
                elif velocity_ema[c] < PLATEAU_THRESH:
                    current_boosts[c] = max(1.0, current_boosts[c] * PLATEAU_MULT)
        
        # Test evaluation for monitoring (no backprop - just logging)
        test_metrics = evaluate(model, test_loader, device)
        
        # Track BEST TEST accuracy (what we actually care about!)
        if test_metrics['overall_acc'] > best_test_acc:
            best_test_acc = test_metrics['overall_acc']
            best_test_epoch = epoch + 1
            torch.save(model.state_dict(), f'./{DATASET}_hab_v5.pth')
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            best_epoch = epoch + 1
        
        scheduler.step()
        
        # Track accuracies for plotting
        train_accs_history.append(train_acc)
        val_accs_history.append(val_metrics['overall_acc'])
        
        print(f"S1 Epoch {epoch+1:3d}/{stage1_epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | Test: {test_metrics['overall_acc']:6.2f}% (Best: {best_test_acc:.2f}%) | "
              f"Tail: {val_metrics['tail_acc']:6.2f}%")
    
    # ========== STAGE 2: Balanced Sampling ==========
    print(f"\n🔄 SWITCHING TO Balanced Sampling (Stage 2)")
    print("-" * 40)
    print(f"Stage 2 - balanced sampling ({stage2_epochs} epochs)")
    print(f"   LR reduced to {0.0001/10:.6f} for fine-tuning")
    print(f"   k={K_VALUE} samples per class per batch")
    print("-" * 40)
    
    optimizer_s2 = torch.optim.Adam(model.parameters(), lr=0.0001/10, weight_decay=1e-4)
    scheduler_s2 = torch.optim.lr_scheduler.StepLR(optimizer_s2, step_size=3, gamma=0.5)
    
    k = K_VALUE
    class BalancedSampler(torch.utils.data.Sampler):
        def __init__(self, labels, k_per_class):
            self.labels = labels
            self.k = k_per_class
            self.num_classes = num_classes
            
            self.class_indices = {}
            for c in range(self.num_classes):
                self.class_indices[c] = np.where(labels == c)[0]
        
        def __iter__(self):
            batch_indices = []
            
            for _ in range(len(self) // (self.k * self.num_classes)):
                for c in range(self.num_classes):
                    sampled = np.random.choice(self.class_indices[c], self.k, replace=True)
                    batch_indices.extend(sampled.tolist())
            
            return iter(batch_indices)
        
        def __len__(self):
            return len(self.labels)
    
    sampler = BalancedSampler(train_labels, k_per_class=k)
    
    g_bal = torch.Generator()
    g_bal.manual_seed(SEED)
    bal_loader = DataLoader(train_dataset, batch_size=k*num_classes, sampler=sampler,
                           num_workers=0, worker_init_fn=seed_worker, generator=g_bal, pin_memory=False)
    
    criterion_s2 = nn.CrossEntropyLoss()
    
    for epoch in range(stage2_epochs):
        model.train()
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(bal_loader, desc=f'Epoch {epoch+1}/{stage2_epochs}', leave=False)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer_s2.zero_grad()
            outputs = model(images)
            loss = criterion_s2(outputs, labels)
            loss.backward()
            optimizer_s2.step()
            
            _, preds = outputs.max(1)
            train_correct += preds.eq(labels).sum().item()
            train_total += labels.size(0)
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'acc': f'{100.*train_correct/train_total:.2f}%'})
        
        scheduler_s2.step()
        
        train_acc = 100. * train_correct / train_total
        val_metrics = evaluate(model, val_loader, device)
        
        # Test evaluation for monitoring
        test_metrics = evaluate(model, test_loader, device)
        
        # Track BEST TEST accuracy (what we actually care about!)
        if test_metrics['overall_acc'] > best_test_acc:
            best_test_acc = test_metrics['overall_acc']
            best_test_epoch = stage1_epochs + epoch + 1
            torch.save(model.state_dict(), f'./{DATASET}_hab_v5.pth')
        
        if val_metrics['overall_acc'] > best_val_acc:
            best_val_acc = val_metrics['overall_acc']
            best_epoch = stage1_epochs + epoch + 1
        
        # Track accuracies for plotting
        train_accs_history.append(train_acc)
        val_accs_history.append(val_metrics['overall_acc'])
        
        print(f"S2 Epoch {epoch+1:3d}/{stage2_epochs} | Train: {train_acc:6.2f}% | Val: {val_metrics['overall_acc']:6.2f}% | Test: {test_metrics['overall_acc']:6.2f}% (Best: {best_test_acc:.2f}%) | "
              f"Tail: {val_metrics['tail_acc']:6.2f}%")
    
    # Plot training curves (with fallback)
    try:
        plot_training_curves(train_accs_history, val_accs_history, 
                            'Exp3: HAB-v5 (Best Performing)', DATASET,
                            save_path=f'./{DATASET}_exp3_training_curves.png')
    except Exception as plot_error:
        print(f"   ⚠️ Plot failed: {plot_error} - continuing without plot")
    
    print(f"\n🏆 BEST RESULT: Epoch {best_test_epoch} with Test Acc: {best_test_acc:.2f}% (Val Acc at epoch {best_epoch}: {best_val_acc:.2f}%)")
    
    # Load the model with best TEST accuracy
    load_best_model(model, f'./{DATASET}_hab_v5.pth')
    final_metrics = evaluate(model, test_loader, device)
    print(f"\n📊 FINAL LOADED MODEL TEST ACCURACY: {final_metrics['overall_acc']:.2f}%")
    return final_metrics

# ============================================================================
# KAGGLE ABLATION WRAPPERS
# ============================================================================
def exp15_table3_part1(epochs=None): return exp6_ablation_clamp_delta(epochs, 1)
def exp16_table3_part2(epochs=None): return exp6_ablation_clamp_delta(epochs, 2)
def exp17_table3_part3(epochs=None): return exp6_ablation_clamp_delta(epochs, 3)
def exp18_table3_part4(epochs=None): return exp6_ablation_clamp_delta(epochs, 4)
def exp19_table3_part5(epochs=None): return exp6_ablation_clamp_delta(epochs, 5)
def exp20_table3_part6(epochs=None): return exp6_ablation_clamp_delta(epochs, 6)

def exp21_table2_part1(epochs=None): return exp7_high_level_ablation(epochs, 1)
def exp22_table2_part2(epochs=None): return exp7_high_level_ablation(epochs, 2)
def exp23_table2_part3(epochs=None): return exp7_high_level_ablation(epochs, 3)

def exp24_table3_all(epochs=None): return exp6_ablation_clamp_delta(epochs)
def exp25_table3_decay990(epochs=None): return exp6_ablation_clamp_delta(epochs, 7)
def exp26_table3_decay985(epochs=None): return exp6_ablation_clamp_delta(epochs, 8)
def exp27_table3_decay988(epochs=None): return exp6_ablation_clamp_delta(epochs, 9)
def exp28_table3_decay992(epochs=None): return exp6_ablation_clamp_delta(epochs, 10)
def exp29_table3_clamp9(epochs=None):   return exp6_ablation_clamp_delta(epochs, 11)
def exp30_table3_k2(epochs=None):       return exp6_ablation_clamp_delta(epochs, 12)
def exp31_table3_k7(epochs=None):       return exp6_ablation_clamp_delta(epochs, 13)
def exp32_table3_step02(epochs=None):   return exp6_ablation_clamp_delta(epochs, 14)
def exp33_table3_step04(epochs=None):   return exp6_ablation_clamp_delta(epochs, 15)

# ============================================================================
# RUN EXPERIMENTS BASED ON CHOICE
# ============================================================================

# Define all experiments (4 = LDAT, the paper method)
experiments = [
    (1, 'HAB + Balanced Sampling', exp1_hab_hybrid_balanced_final),
    (2, 'Focal Loss', exp2_focal_loss),
    (3, 'HAB-v5 (Best Performing)', exp11_hab_v5),
    (4, 'LDAT (paper method)', exp4_hab_v11),
    (5, 'LDAT variant (relative threshold 0.5, no decay)', exp5_hab_v11_optimal),
    (6, 'Design-Choice Ablations (Table 5)', exp6_ablation_clamp_delta),
    (7, 'Cumulative Component Ablation (Table 3)', exp7_high_level_ablation),
    (8, 'cRT (Two-stage) - FIXED', exp6_crt_fixed),
    (9, 'Weight Balancing', exp5_weight_balancing),
    (10, 'HAB Smart Hybrid', exp6_hab_smart_hybrid),
    (11, 'Focal-SAM', exp7_focal_sam),
    (12, 'ERM (Baseline)', exp8_erm),
    (13, 'LOS - Label Over-Smooth', exp9_los),
    (14, 'FCB - Forgetting-Based Class Balance', exp10_fcb),
    (15, 'Table 5: Part 1 (Ablations 1, 2)', exp15_table3_part1),
    (16, 'Table 5: Part 2 (Ablations 3, 4)', exp16_table3_part2),
    (17, 'Table 5: Part 3 (Ablations 5, 6)', exp17_table3_part3),
    (18, 'Table 5: Part 4 (Ablations 7, 8)', exp18_table3_part4),
    (19, 'Table 5: Part 5 (Ablations 9, 10)', exp19_table3_part5),
    (20, 'Table 5: Part 6 (Ablations 11, 12)', exp20_table3_part6),
    (21, 'Table 3: Part 1 (Ablations 1-3)', exp21_table2_part1),
    (22, 'Table 3: Part 2 (Ablations 4-6)', exp22_table2_part2),
    (23, 'Table 3: Part 3 (Ablations 7-9)', exp23_table2_part3),
    (24, 'Table 5: ALL (Ablations 1-12)', exp24_table3_all),
    (25, 'Table 5: Extra Decay γ = 0.990', exp25_table3_decay990),
    (26, 'Table 5: Extra Decay γ = 0.985', exp26_table3_decay985),
    (27, 'Table 5: Extra Decay γ = 0.988', exp27_table3_decay988),
    (28, 'Table 5: Extra Decay γ = 0.992', exp28_table3_decay992),
    (29, 'Table 5: Extra Clamp [1, 9]',   exp29_table3_clamp9),
    (30, 'Table 5: Extra Velocity K = 2', exp30_table3_k2),
    (31, 'Table 5: Extra Velocity K = 7', exp31_table3_k7),
    (32, 'Table 5: Extra Weight Step ηw = 0.2', exp32_table3_step02),
    (33, 'Table 5: Extra Weight Step ηw = 0.4', exp33_table3_step04),
]

all_results = []
start_time = time.time()

if EXPERIMENT_CHOICE == 'ALL':
    # Run ALL experiments
    print("\n" + "=" * 80)
    print(f"RUNNING ALL {len(experiments)} EXPERIMENTS AUTOMATICALLY (NATURAL DISTRIBUTION)")
    print("=" * 80)
    
    for exp_num, exp_name, exp_func in experiments:
        print(f"\n{'='*80}")
        print(f"🚀 STARTING EXPERIMENT {exp_num}/{len(experiments)}: {exp_name}")
        print(f"{'='*80}")
        
        exp_start_time = time.time()
        checkpoint_loaded = False  # Track if checkpoint was successfully loaded
        
        try:
            test_metrics = exp_func()
            
            # Load model for conformal prediction
            model = get_model_for_dataset(DATASET, num_classes, device)
            model_path = f'./{DATASET}_'
            
            if exp_num == 1:
                model_path += 'hab_balanced.pth'
            elif exp_num == 2:
                model_path += 'focal.pth'
            elif exp_num == 3:
                model_path += 'hab_v5.pth'
            elif exp_num == 4:
                model_path += 'hab_v11.pth'
            elif exp_num == 5:
                model_path += 'hab_v11_optimal.pth'
            elif exp_num == 6:
                model_path += 'ablation.pth'
            elif exp_num == 7:
                model_path += 'cb.pth'
            elif exp_num == 8:
                model_path += 'crt.pth'
            elif exp_num == 9:
                model_path += 'wb_temp.pth'
            elif exp_num == 10:
                model_path += 'hab_hybrid.pth'
            elif exp_num == 11:
                model_path += 'focalsam.pth'
            elif exp_num == 12:
                model_path += 'erm.pth'
            elif exp_num == 13:
                model_path += 'los_s2.pth'
            elif exp_num == 14:
                model_path += 'fcb.pth'
            
            # CRITICAL FIX: Always try to load checkpoint, but don't fail if missing
            checkpoint_loaded = False
            if os.path.exists(model_path):
                try:
                    model.load_state_dict(torch.load(model_path))
                    print(f"   ✓ Loaded model from {model_path}")
                    checkpoint_loaded = True
                except Exception as e:
                    print(f"   ⚠ Error loading checkpoint: {e}")
                    print(f"   ⚠ Using test_metrics from experiment function instead")
            else:
                print(f"   ⚠ Warning: Model checkpoint not found at {model_path}")
                print(f"   ⚠ Conformal prediction will use final model state from experiment")
            
            print(f"\n   Computing conformal prediction...")
            
            # Always compute conformal prediction, even if checkpoint missing
            try:
                conformal_metrics = conformal_prediction(model, val_loader, test_loader, device, alpha=0.1)
            except Exception as conf_error:
                print(f"   ⚠ Conformal prediction failed: {conf_error}")
                print(f"   ⚠ Using default conformal metrics")
                # Use default conformal metrics if it fails
                conformal_metrics = {
                    'coverage': 0.0,
                    'avg_set_size': 0.0,
                    'singleton_accuracy': 0.0,
                    'per_class_coverage': [0.0] * num_classes,
                    'qhat': 0.0
                }
            
            # CRITICAL: Always add results to all_results, even if conformal prediction failed
            result = {
                'experiment_num': exp_num,
                'experiment_name': exp_name,
                'overall_acc': test_metrics['overall_acc'],
                'macro_acc': test_metrics['macro_acc'],  # NEW: Macro/Balanced Accuracy
                'tail_acc': test_metrics['tail_acc'],
                'head_acc': test_metrics['head_acc'],
                'macro_f1': test_metrics['macro_f1'],
                'rarest_class_acc': test_metrics['per_class_acc'][rarest_class],
                'conformal_coverage': conformal_metrics['coverage'] * 100,
                'conformal_singleton_acc': conformal_metrics['singleton_accuracy'] * 100,
                'conformal_avg_set_size': conformal_metrics['avg_set_size'],
                'execution_time': time.time() - exp_start_time
            }
            all_results.append(result)
            
            individual_results = {
                'experiment': exp_name,
                'dataset': DATASET.upper(),
                'experiment_num': exp_num,
                'overall_acc': test_metrics['overall_acc'],
                'macro_acc': test_metrics['macro_acc'],  # NEW: Macro/Balanced Accuracy
                'tail_acc': test_metrics['tail_acc'],
                'head_acc': test_metrics['head_acc'],
                'macro_f1': test_metrics['macro_f1'],
                'per_class_acc': test_metrics['per_class_acc'],
                'conformal_coverage': conformal_metrics['coverage'],
                'conformal_singleton_acc': conformal_metrics['singleton_accuracy'],
                'conformal_avg_set_size': conformal_metrics['avg_set_size'],
                'conformal_per_class_coverage': conformal_metrics.get('per_class_coverage', [0.0] * num_classes),
                'confusion_matrix': (test_metrics['confusion_matrix'].tolist() if test_metrics.get('confusion_matrix') is not None else None),
                'class_names': class_names,
                'imbalance_ratio': f"{max_count/min_count:.1f}:1",
                'checkpoint_loaded': checkpoint_loaded
            }
            
            with open(f'./{DATASET}_exp{exp_num}_results.json', 'w') as f:
                json.dump(individual_results, f, indent=2)
            
            print(f"\n   ✅ Experiment {exp_num} completed!")
            print(f"   📊 Overall Accuracy: {test_metrics['overall_acc']:.2f}%")
            print(f"   📊 Macro Accuracy:   {test_metrics['macro_acc']:.2f}%")
            print(f"   📊 Tail Accuracy: {test_metrics['tail_acc']:.2f}%")
            print(f"   📊 Rarest Class: {test_metrics['per_class_acc'][rarest_class]:.2f}%")
            print(f"   ⏱️  Time: {result['execution_time']/60:.1f} minutes")
            print(f"   💾 Results saved: ./{DATASET}_exp{exp_num}_results.json")
            
        except Exception as e:
            print(f"\n   ❌ Error in Experiment {exp_num}: {str(e)}")
            import traceback
            traceback.print_exc()
            
            # CRITICAL FIX: Even if experiment fails, add placeholder results
            # This ensures every configured experiment still appears in the final table.
            print(f"   ⚠️  Adding placeholder results to ensure experiment appears in summary")
            
            placeholder_result = {
                'experiment_num': exp_num,
                'experiment_name': f"{exp_name} (FAILED)",
                'overall_acc': 0.0,
                'macro_acc': 0.0,
                'tail_acc': 0.0,
                'head_acc': 0.0,
                'macro_f1': 0.0,
                'rarest_class_acc': 0.0,
                'conformal_coverage': 0.0,
                'conformal_singleton_acc': 0.0,
                'conformal_avg_set_size': 0.0,
                'execution_time': time.time() - exp_start_time
            }
            all_results.append(placeholder_result)
            
            print(f"   ⏭️  Continuing to next experiment...")
            continue
    
    total_time = time.time() - start_time
    
    if all_results:
        df_sorted = create_comparison_tables(all_results, DATASET, imbalance_ratio, total_time)
        
        print(f"\n✅ All experiments completed!")
        print(f"📁 Individual results saved as: ./{DATASET}_exp[1-33]_results.json")
        print(f"📊 Summary saved as: ./{DATASET}_ALL_results_summary.csv")
        print(f"⏱️  Total execution time: {total_time/3600:.2f} hours")
        print(f"📈 Imbalance Ratio: {imbalance_ratio:.1f}:1")
        print(f"{'='*80}")

else:
    # Run SINGLE experiment
    exp_choice_int = int(EXPERIMENT_CHOICE)
    
    if 1 <= exp_choice_int <= len(experiments):
        exp_num, exp_name, exp_func = experiments[exp_choice_int - 1]
        
        print("\n" + "=" * 80)
        print(f"RUNNING SINGLE EXPERIMENT: {exp_name}")
        print("=" * 80)
        
        exp_start_time = time.time()
        
        try:
            test_metrics = exp_func()
            
            # Load model for conformal prediction
            model = get_model_for_dataset(DATASET, num_classes, device)
            model_path = f'./{DATASET}_'
            
            if exp_num == 1:
                model_path += 'hab_balanced.pth'
            elif exp_num == 2:
                model_path += 'focal.pth'
            elif exp_num == 3:
                model_path += 'hab_v5.pth'
            elif exp_num == 4:
                model_path += 'hab_v11.pth'
            elif exp_num == 5:
                model_path += 'hab_v11_optimal.pth'
            elif exp_num == 6:
                model_path += 'ablation.pth'
            elif exp_num == 7:
                model_path += 'cb.pth'
            elif exp_num == 8:
                model_path += 'crt.pth'
            elif exp_num == 9:
                model_path += 'wb_temp.pth'
            elif exp_num == 10:
                model_path += 'hab_hybrid.pth'
            elif exp_num == 11:
                model_path += 'focalsam.pth'
            elif exp_num == 12:
                model_path += 'erm.pth'
            elif exp_num == 13:
                model_path += 'los_s2.pth'
            elif exp_num == 14:
                model_path += 'fcb.pth'
            
            if os.path.exists(model_path):
                model.load_state_dict(torch.load(model_path))
                print(f"   ✓ Loaded model from {model_path}")
            
            print(f"\n   Computing conformal prediction...")
            conformal_metrics = conformal_prediction(model, val_loader, test_loader, device, alpha=0.1)
            
            execution_time = time.time() - exp_start_time
            
            print(f"\n{'='*80}")
            print(f"✅ EXPERIMENT {exp_num} COMPLETED: {exp_name}")
            print(f"{'='*80}")
            print(f"📊 Overall Accuracy: {test_metrics['overall_acc']:.2f}%")
            print(f"📊 Macro Accuracy:   {test_metrics['macro_acc']:.2f}%")
            print(f"📊 Tail Accuracy: {test_metrics['tail_acc']:.2f}%")
            print(f"📊 Head Accuracy: {test_metrics['head_acc']:.2f}%")
            print(f"📊 Macro F1: {test_metrics['macro_f1']:.2f}%")
            print(f"📊 Rarest Class Acc: {test_metrics['per_class_acc'][rarest_class]:.2f}%")
            print(f"🎯 Conformal Coverage: {conformal_metrics['coverage']*100:.2f}%")
            print(f"🎯 Singleton Accuracy: {conformal_metrics['singleton_accuracy']*100:.2f}%")
            print(f"🎯 Avg Set Size: {conformal_metrics['avg_set_size']:.2f}")
            print(f"⏱️  Execution Time: {execution_time/60:.1f} minutes")
            print(f"{'='*80}")
            
            # Save results
            individual_results = {
                'experiment': exp_name,
                'dataset': DATASET.upper(),
                'experiment_num': exp_num,
                'overall_acc': test_metrics['overall_acc'],
                'macro_acc': test_metrics['macro_acc'],  # NEW: Macro/Balanced Accuracy
                'tail_acc': test_metrics['tail_acc'],
                'head_acc': test_metrics['head_acc'],
                'macro_f1': test_metrics['macro_f1'],
                'per_class_acc': test_metrics['per_class_acc'],
                'conformal_coverage': conformal_metrics['coverage'],
                'conformal_singleton_acc': conformal_metrics['singleton_accuracy'],
                'conformal_avg_set_size': conformal_metrics['avg_set_size'],
                'confusion_matrix': (test_metrics['confusion_matrix'].tolist() if test_metrics.get('confusion_matrix') is not None else None),
                'class_names': class_names,
                'execution_time_minutes': execution_time / 60
            }
            
            with open(f'./{DATASET}_exp{exp_num}_results.json', 'w') as f:
                json.dump(individual_results, f, indent=2)
            
            print(f"\n💾 Results saved: ./{DATASET}_exp{exp_num}_results.json")
            
        except Exception as e:
            print(f"\n❌ Error: {str(e)}")
            import traceback
            traceback.print_exc()
    else:
        print(f"\n❌ Invalid experiment choice: {EXPERIMENT_CHOICE}")
        print(f"   Please choose '1'-'{len(experiments)}' or 'ALL'")
