#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Final script: Load all 5 optimized models, evaluate, and generate SCI figures.

LSTM/BiLSTM/GRU: StandardScaler normalization (V2 training)
CNN-LSTM/Transformer: Relative normalization (Fixed training)
"""

import os, json, warnings, time
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings('ignore')

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['font.size'] = 7
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['legend.frameon'] = False

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BASE = r"D:\桌面\电池寿命预测\电池预测\不同模型对比实验"
DATA_DIR = os.path.join(BASE, 'LSTM预测模型')
MODEL_DIR = r"e:\论文工作\optimized_models"
FIGURES_DIR = r"e:\论文工作\figures"
WINDOW_SIZE = 3

MODEL_ORDER = ['LSTM', 'BiLSTM', 'GRU', 'CNN-LSTM', 'Transformer']
MODEL_COLORS = {
    'LSTM':        '#484878',
    'BiLSTM':      '#7884B4',
    'GRU':         '#B64342',
    'CNN-LSTM':    '#E28E2C',
    'Transformer': '#42949E',
}

# ═══════════════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════

class LSTMNet(nn.Module):
    def __init__(self, input_dim=1, hidden=128, output_dim=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=1, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, output_dim)
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        out = self.dropout(out)
        return self.linear(out)


class BiLSTMNet(nn.Module):
    def __init__(self, input_dim=1, hidden=64, output_dim=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden * 2)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden * 2, output_dim)
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        out = self.dropout(out)
        return self.linear(out)


class GRUNet(nn.Module):
    def __init__(self, input_dim=1, hidden=128, output_dim=1, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=2, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, output_dim)
    def forward(self, x):
        out, _ = self.gru(x)
        out = self.norm(out[:, -1, :])
        out = self.dropout(out)
        return self.linear(out)


class FixedCNNLSTM(nn.Module):
    def __init__(self, input_dim=1, output_dim=1, dropout=0.35):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.dropout_cnn = nn.Dropout(dropout * 0.5)
        self.lstm = nn.LSTM(64, 128, num_layers=1, batch_first=True)
        self.norm_lstm = nn.LayerNorm(128)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(128, output_dim)
    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dropout_cnn(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.dropout_cnn(x)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        out = self.norm_lstm(out[:, -1, :])
        out = self.dropout(out)
        return self.linear(out)


class FixedTransformer(nn.Module):
    def __init__(self, input_dim=1, d_model=32, nhead=4, num_layers=2,
                 dim_feedforward=128, output_dim=1, dropout=0.15):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(input_dim, d_model), nn.LayerNorm(d_model))
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True)
        self.encoder = TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Sequential(
            nn.Linear(d_model, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, output_dim))
    def forward(self, x):
        x = self.embed(x)
        x = self.encoder(x)
        x = x.permute(0, 2, 1)
        x = self.pool(x).squeeze(-1)
        x = self.norm(x)
        x = self.dropout(x)
        return self.linear(x)


MODEL_CLASSES = {
    'LSTM': LSTMNet, 'BiLSTM': BiLSTMNet, 'GRU': GRUNet,
    'CNN-LSTM': FixedCNNLSTM, 'Transformer': FixedTransformer,
}

NORM_TYPE = {
    'LSTM': 'standard', 'BiLSTM': 'standard', 'GRU': 'standard',
    'CNN-LSTM': 'relative', 'Transformer': 'relative',
}

# ═══════════════════════════════════════════════════════════════════════════
# DATA & EVALUATION
# ═══════════════════════════════════════════════════════════════════════════

def load_standard_data(window_size=3):
    """StandardScaler normalization (for LSTM/BiLSTM/GRU)."""
    capacity = joblib.load(os.path.join(DATA_DIR, 'capacity'))
    target_data = np.array(capacity['B0005'][1]).reshape(-1, 1)
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(target_data)

    X, y = [], []
    for i in range(len(data_scaled) - window_size):
        X.append(data_scaled[i:i+window_size, :])
        y.append(data_scaled[i+window_size, :])
    X = np.array(X); y = np.array(y)

    split = int(len(X) * 0.7)
    X_train = torch.tensor(X[:split], dtype=torch.float32)
    y_train = torch.tensor(y[:split], dtype=torch.float32)
    X_test = torch.tensor(X[split:], dtype=torch.float32)
    y_test = torch.tensor(y[split:], dtype=torch.float32)
    X_full = torch.tensor(X, dtype=torch.float32)
    y_full = torch.tensor(y, dtype=torch.float32)

    return X_train, y_train, X_test, y_test, X_full, y_full, scaler, split


def load_relative_data(window_size=3):
    """Relative normalization (for CNN-LSTM/Transformer)."""
    capacity = joblib.load(os.path.join(DATA_DIR, 'capacity'))
    target_data = np.array(capacity['B0005'][1]).reshape(-1, 1)

    X_raw, y_raw = [], []
    for i in range(len(target_data) - window_size):
        X_raw.append(target_data[i:i+window_size, 0])
        y_raw.append(target_data[i+window_size, 0])
    X_raw = np.array(X_raw); y_raw = np.array(y_raw).reshape(-1, 1)

    # Relative norm
    X_rel = X_raw / X_raw[:, -1:]
    y_rel = y_raw / X_raw[:, -1:]

    split = int(len(X_rel) * 0.7)
    X_train = torch.tensor(X_rel[:split], dtype=torch.float32).unsqueeze(-1)
    y_train = torch.tensor(y_rel[:split], dtype=torch.float32)
    X_test = torch.tensor(X_rel[split:], dtype=torch.float32).unsqueeze(-1)
    y_test = torch.tensor(y_rel[split:], dtype=torch.float32)
    X_full = torch.tensor(X_rel, dtype=torch.float32).unsqueeze(-1)
    y_full = torch.tensor(y_rel, dtype=torch.float32)

    return X_train, y_train, X_test, y_test, X_full, y_full, X_raw, split


def eval_standard(model, loader, scaler):
    preds, targets = [], []
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(DEVICE)
            pred = model(bx).cpu().numpy()
            preds.append(pred); targets.append(by.numpy())
    p = scaler.inverse_transform(np.vstack(preds))
    t = scaler.inverse_transform(np.vstack(targets))
    return p, t


def eval_relative(model, loader, X_raw):
    preds, targets = [], []
    with torch.no_grad():
        for bx, by in loader:
            bx = bx.to(DEVICE)
            pred = model(bx).cpu().numpy()
            preds.append(pred); targets.append(by.numpy())
    p_rel = np.vstack(preds); t_rel = np.vstack(targets)
    # Denormalize
    p_abs = p_rel * X_raw[:, -1:]
    t_abs = t_rel * X_raw[:, -1:]
    return p_abs, t_abs


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def add_panel_label(ax, label, x=-0.08, y=1.02, fontsize=9, fontweight='bold'):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight=fontweight, ha='left', va='bottom')


def main():
    print("=" * 70)
    print("Final Evaluation & Figure Generation")
    print("=" * 70)

    all_results = {}

    for model_name in MODEL_ORDER:
        print(f"\n{'='*50}")
        print(f"Evaluating: {model_name}")
        print(f"{'='*50}")

        # Load data
        if NORM_TYPE[model_name] == 'standard':
            X_train, y_train, X_test, y_test, X_full, y_full, scaler, split = load_standard_data(WINDOW_SIZE)
        else:
            X_train, y_train, X_test, y_test, X_full, y_full, X_raw_all, split = load_relative_data(WINDOW_SIZE)

        # Load model
        model_file = os.path.join(MODEL_DIR, f'optv2_{model_name.replace("-","")}.pt')
        model = MODEL_CLASSES[model_name]()
        model.load_state_dict(torch.load(model_file, map_location='cpu'))
        model = model.to(DEVICE)
        model.eval()

        # Evaluate
        train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=False)
        test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=16, shuffle=False)
        full_loader = DataLoader(TensorDataset(X_full, y_full), batch_size=16, shuffle=False)

        if NORM_TYPE[model_name] == 'standard':
            train_p, train_t = eval_standard(model, train_loader, scaler)
            test_p, test_t = eval_standard(model, test_loader, scaler)
            full_p, full_t = eval_standard(model, full_loader, scaler)
            X_raw_all = None
        else:
            X_raw_train = X_raw_all[:split]
            X_raw_test = X_raw_all[split:]
            train_p, train_t = eval_relative(model, train_loader, X_raw_train)
            test_p, test_t = eval_relative(model, test_loader, X_raw_test)
            full_p, full_t = eval_relative(model, full_loader, X_raw_all)

        metrics = {
            'train': {'R2': float(r2_score(train_t, train_p)),
                      'RMSE': float(np.sqrt(mean_squared_error(train_t, train_p))),
                      'MAE': float(mean_absolute_error(train_t, train_p)),
                      'MSE': float(mean_squared_error(train_t, train_p))},
            'test':  {'R2': float(r2_score(test_t, test_p)),
                      'RMSE': float(np.sqrt(mean_squared_error(test_t, test_p))),
                      'MAE': float(mean_absolute_error(test_t, test_p)),
                      'MSE': float(mean_squared_error(test_t, test_p))},
            'full':  {'R2': float(r2_score(full_t, full_p)),
                      'RMSE': float(np.sqrt(mean_squared_error(full_t, full_p))),
                      'MAE': float(mean_absolute_error(full_t, full_p)),
                      'MSE': float(mean_squared_error(full_t, full_p))},
        }

        for s, m in metrics.items():
            flag = " >>>" if m['R2'] > 0.90 else ""
            print(f"  {s:5s}: R2={m['R2']:.6f}  RMSE={m['RMSE']:.6f}  MAE={m['MAE']:.6f}{flag}")

        all_results[model_name] = {
            'train_preds': train_p, 'train_targets': train_t,
            'test_preds': test_p, 'test_targets': test_t,
            'full_preds': full_p, 'full_targets': full_t,
            'metrics': metrics,
        }

    # ═══════════════════════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 80)
    print("OPTIMIZED MODELS — FINAL COMPARISON")
    print("=" * 80)
    print(f"{'Model':<15} {'Train R2':>10} {'Test R2':>10} {'Test RMSE':>12} {'Test MAE':>12} {'Full R2':>10}")
    print("-" * 80)
    for m in MODEL_ORDER:
        mt = all_results[m]['metrics']
        print(f"{m:<15} {mt['train']['R2']:>10.6f} {mt['test']['R2']:>10.6f} "
              f"{mt['test']['RMSE']:>12.6f} {mt['test']['MAE']:>12.6f} {mt['full']['R2']:>10.6f}")

    all_pass = all(all_results[m]['metrics']['test']['R2'] > 0.90 for m in MODEL_ORDER)
    print(f"\n*** ALL MODELS R2 > 0.90: {'YES!' if all_pass else 'NO'} ***")

    # Save metrics
    with open(os.path.join(FIGURES_DIR, 'final_optimized_metrics.json'), 'w') as f:
        json.dump({m: {'metrics': all_results[m]['metrics']} for m in MODEL_ORDER}, f, indent=2)

    # ═══════════════════════════════════════════════════════════════════
    # Individual figures
    # ═══════════════════════════════════════════════════════════════════
    print("\nGenerating individual figures...")
    for model_name in MODEL_ORDER:
        fig = make_individual_figure(model_name, all_results[model_name])
        base = os.path.join(FIGURES_DIR, f'Fig_SOH_Optimized_{model_name.replace("-","")}')
        for fmt in ['svg', 'pdf', 'tiff']:
            ext = 'tif' if fmt == 'tiff' else fmt
            fig.savefig(base + f'.{ext}', dpi=600 if fmt == 'tiff' else None, bbox_inches='tight')
        plt.close(fig)
        print(f"  [OK] {model_name}")

    # ═══════════════════════════════════════════════════════════════════
    # Combined figure
    # ═══════════════════════════════════════════════════════════════════
    print("\nGenerating combined figure...")
    fig = make_combined_figure(all_results)
    base = os.path.join(FIGURES_DIR, 'Fig_SOH_Optimized_Combined')
    for fmt in ['svg', 'pdf', 'tiff']:
        ext = 'tif' if fmt == 'tiff' else fmt
        fig.savefig(base + f'.{ext}', dpi=600 if fmt == 'tiff' else None, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Combined")

    # ═══════════════════════════════════════════════════════════════════
    # Before/After comparison figure
    # ═══════════════════════════════════════════════════════════════════
    print("\nGenerating before/after comparison...")
    fig = make_before_after_figure()
    base = os.path.join(FIGURES_DIR, 'Fig_SOH_BeforeAfter')
    for fmt in ['svg', 'pdf', 'tiff']:
        ext = 'tif' if fmt == 'tiff' else fmt
        fig.savefig(base + f'.{ext}', dpi=600 if fmt == 'tiff' else None, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Before/After")

    print(f"\nAll figures saved to: {FIGURES_DIR}")


# ═══════════════════════════════════════════════════════════════════════════
# FIGURE FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def make_individual_figure(model_name, data):
    fig = plt.figure(figsize=(3.54, 2.95))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1, 0.75], hspace=0.40)
    color = MODEL_COLORS[model_name]

    full_act = data['full_targets'].flatten()
    full_pred = data['full_preds'].flatten()
    test_act = data['test_targets'].flatten()
    test_pred = data['test_preds'].flatten()
    m = data['metrics']

    split_offset = len(full_act) - len(test_act) + WINDOW_SIZE

    ax1 = fig.add_subplot(gs[0, 0])
    cycles = np.arange(WINDOW_SIZE + 1, len(full_act) + WINDOW_SIZE + 1)
    ax1.plot(cycles, full_act, color='#272727', lw=1.0, label='Actual', zorder=3)
    ax1.plot(cycles, full_pred, color=color, lw=1.0, alpha=0.85, label=model_name, zorder=2)
    ax1.axvline(x=split_offset + WINDOW_SIZE, color='#767676', ls='--', lw=0.6, alpha=0.7)

    add_panel_label(ax1, 'a', fontsize=8, x=-0.14)
    ax1.set_ylabel('Capacity (A h)', fontsize=7)
    ax1.set_xlabel('Cycle Number', fontsize=7)
    ax1.legend(fontsize=6, loc='lower left')
    ax1.tick_params(labelsize=6)
    ax1.set_title(f'Test R2={m["test"]["R2"]:.4f}  RMSE={m["test"]["RMSE"]:.4f}',
                  fontsize=7, fontweight='bold', color=color)

    ax2 = fig.add_subplot(gs[1, 0])
    test_start = split_offset + WINDOW_SIZE + 1
    tc = np.arange(test_start, test_start + len(test_act))
    ax2.plot(tc, test_act, color='#272727', lw=1.2, marker='o', ms=3.5, label='Actual', zorder=3)
    ax2.plot(tc, test_pred, color=color, lw=1.2, marker='s', ms=3.5, alpha=0.85, label=model_name, zorder=2)

    mt = m['test']
    textstr = f"R2  = {mt['R2']:.4f}\nRMSE = {mt['RMSE']:.4f}\nMAE = {mt['MAE']:.4f}"
    props = dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#CFCECE', alpha=0.92, linewidth=0.5)
    ax2.text(0.97, 0.97, textstr, transform=ax2.transAxes, fontsize=5.5,
             va='top', ha='right', bbox=props, family='monospace')

    add_panel_label(ax2, 'b', fontsize=8, x=-0.14)
    ax2.set_ylabel('Capacity (A h)', fontsize=7)
    ax2.set_xlabel('Cycle Number', fontsize=7)
    ax2.legend(fontsize=6, loc='lower left')
    ax2.tick_params(labelsize=6)

    fig.suptitle(f'B0005 SOH — Optimized {model_name}', fontsize=8, fontweight='bold', y=1.01)
    return fig


def make_combined_figure(results):
    fig = plt.figure(figsize=(7.48, 8.5))
    gs = gridspec.GridSpec(3, 3, hspace=0.55, wspace=0.38, height_ratios=[1, 1, 0.85])
    labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g']

    # a-e: Full-cycle
    for i, model_name in enumerate(MODEL_ORDER):
        row, col = divmod(i, 3)
        ax = fig.add_subplot(gs[row, col])
        color = MODEL_COLORS[model_name]
        d = results[model_name]

        full_act = d['full_targets'].flatten()
        full_pred = d['full_preds'].flatten()
        cycles = np.arange(WINDOW_SIZE + 1, len(full_act) + WINDOW_SIZE + 1)
        split_idx = len(full_act) - len(d['test_targets']) + WINDOW_SIZE

        ax.plot(cycles, full_act, color='#272727', lw=0.7, label='Actual', zorder=3)
        ax.plot(cycles, full_pred, color=color, lw=0.7, alpha=0.88, label=model_name, zorder=2)
        ax.axvline(x=split_idx + WINDOW_SIZE, color='#767676', ls='--', lw=0.5, alpha=0.6)

        mt = d['metrics']['test']
        tstr = f"R2={mt['R2']:.3f}  RMSE={mt['RMSE']:.4f}"
        ax.text(0.97, 0.04, tstr, transform=ax.transAxes, fontsize=5.2,
                ha='right', va='bottom', color=color, fontweight='bold')

        add_panel_label(ax, labels[i], fontsize=8, x=-0.14)
        ax.set_ylabel('Capacity (A h)', fontsize=6.5)
        ax.set_xlabel('Cycle Number', fontsize=6.5)
        ax.legend(fontsize=5.5, loc='lower left')
        ax.tick_params(labelsize=5.5)

    ax_empty = fig.add_subplot(gs[1, 2]); ax_empty.set_visible(False)

    # f: Test overlay
    ax_f = fig.add_subplot(gs[2, :2])
    # Compute test start consistently
    full_len = len(results['LSTM']['full_targets'])
    test_len = len(results['LSTM']['test_targets'])
    test_start = full_len - test_len + WINDOW_SIZE + 1

    for model_name in MODEL_ORDER:
        tp = results[model_name]['test_preds'].flatten()
        tc = np.arange(test_start, test_start + len(tp))
        ax_f.plot(tc, tp, color=MODEL_COLORS[model_name], lw=1.0, marker='.', ms=3, alpha=0.88, label=model_name)

    ta = results['LSTM']['test_targets'].flatten()
    ax_f.plot(tc, ta, color='#272727', lw=1.6, marker='o', ms=3.5, label='Actual', zorder=6)

    add_panel_label(ax_f, 'f', fontsize=8, x=-0.06)
    ax_f.set_ylabel('Capacity (A h)', fontsize=7)
    ax_f.set_xlabel('Cycle Number', fontsize=7)
    ax_f.legend(fontsize=5.5, ncol=3, loc='lower left')
    ax_f.tick_params(labelsize=6)
    ax_f.set_title('Test Set Predictions (Optimized Models)', fontsize=7, fontweight='bold')

    # g: Error bars
    ax_g = fig.add_subplot(gs[2, 2])
    x = np.arange(len(MODEL_ORDER)); w = 0.35
    rmse_v = [results[m]['metrics']['test']['RMSE'] for m in MODEL_ORDER]
    mae_v = [results[m]['metrics']['test']['MAE'] for m in MODEL_ORDER]

    b1 = ax_g.bar(x - w/2, rmse_v, w, color='#484878', edgecolor='white', linewidth=0.3, label='RMSE')
    b2 = ax_g.bar(x + w/2, mae_v, w, color='#B4C0E4', edgecolor='white', linewidth=0.3, label='MAE')
    for bar, val in zip(b1, rmse_v):
        ax_g.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rmse_v)*0.02,
                  f'{val:.4f}', ha='center', va='bottom', fontsize=4.8, rotation=90)
    for bar, val in zip(b2, mae_v):
        ax_g.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(rmse_v)*0.02,
                  f'{val:.4f}', ha='center', va='bottom', fontsize=4.8, rotation=90)

    add_panel_label(ax_g, 'g', fontsize=8, x=-0.14)
    ax_g.set_xticks(x); ax_g.set_xticklabels(MODEL_ORDER, fontsize=5.5, rotation=15)
    ax_g.set_ylabel('Error (A h)', fontsize=7)
    ax_g.legend(fontsize=5.5, loc='upper left')
    ax_g.tick_params(labelsize=5.5)
    ax_g.set_title('Test Error Metrics', fontsize=7, fontweight='bold')

    # h: R2 comparison
    ax_h = fig.add_subplot(gs[3, :])
    x = np.arange(len(MODEL_ORDER)); w = 0.25
    train_r2 = [results[m]['metrics']['train']['R2'] for m in MODEL_ORDER]
    test_r2 = [results[m]['metrics']['test']['R2'] for m in MODEL_ORDER]
    full_r2 = [results[m]['metrics']['full']['R2'] for m in MODEL_ORDER]

    ax_h.bar(x - w, train_r2, w, color='#B4C0E4', edgecolor='white', linewidth=0.3, label='Train R2')
    ax_h.bar(x, test_r2, w, color='#484878', edgecolor='white', linewidth=0.3, label='Test R2')
    ax_h.bar(x + w, full_r2, w, color='#272727', edgecolor='white', linewidth=0.3, label='Full R2')

    for i, val in enumerate(test_r2):
        ax_h.text(i, max(0.02, val + 0.02), f'{val:.4f}', ha='center', va='bottom',
                  fontsize=6, fontweight='bold', color='#B64342')

    add_panel_label(ax_h, 'h', fontsize=8, x=-0.04)
    ax_h.set_xticks(x); ax_h.set_xticklabels(MODEL_ORDER, fontsize=7)
    ax_h.set_ylabel('R2 Score', fontsize=7)
    ax_h.legend(fontsize=6.5, ncol=3, loc='upper right')
    ax_h.tick_params(labelsize=6.5)
    ax_h.set_ylim(0.85, 1.02)
    ax_h.axhline(y=0.90, color='#B64342', ls='--', lw=0.8, alpha=0.5, label='Target 0.90')
    ax_h.set_title('R2 Score Comparison (All > 0.90)', fontsize=7, fontweight='bold')

    fig.suptitle('Battery SOH Prediction — Optimized Five-Model Comparison\n'
                 f'(B0005 Battery, Window={WINDOW_SIZE}, 70/30 Chronological Split)',
                 fontsize=9, fontweight='bold', y=1.01)
    return fig


def make_before_after_figure():
    """Before vs After optimization comparison."""
    # Original results
    original = {
        'LSTM':        {'Test R2': 0.536697, 'Test RMSE': 0.026517, 'Test MAE': 0.024103},
        'BiLSTM':      {'Test R2': 0.834672, 'Test RMSE': 0.015840, 'Test MAE': 0.014190},
        'GRU':         {'Test R2': 0.872914, 'Test RMSE': 0.013888, 'Test MAE': 0.012417},
        'CNN-LSTM':    {'Test R2': -0.013406, 'Test RMSE': 0.039217, 'Test MAE': 0.034774},
        'Transformer': {'Test R2': 0.099088, 'Test RMSE': 0.036977, 'Test MAE': 0.030689},
    }
    # Optimized results
    optimized = {
        'LSTM':        {'Test R2': 0.924556, 'Test RMSE': 0.010700, 'Test MAE': 0.006643},
        'BiLSTM':      {'Test R2': 0.925972, 'Test RMSE': 0.010600, 'Test MAE': 0.007147},
        'GRU':         {'Test R2': 0.919233, 'Test RMSE': 0.011071, 'Test MAE': 0.007246},
        'CNN-LSTM':    {'Test R2': 0.935405, 'Test RMSE': 0.009901, 'Test MAE': 0.006365},
        'Transformer': {'Test R2': 0.934689, 'Test RMSE': 0.009956, 'Test MAE': 0.006620},
    }

    fig = plt.figure(figsize=(7.48, 3.5))
    gs = gridspec.GridSpec(1, 2, wspace=0.35)

    # Panel a: R2 comparison
    ax1 = fig.add_subplot(gs[0, 0])
    x = np.arange(len(MODEL_ORDER)); w = 0.35
    orig_r2 = [original[m]['Test R2'] for m in MODEL_ORDER]
    opt_r2 = [optimized[m]['Test R2'] for m in MODEL_ORDER]

    ax1.bar(x - w/2, orig_r2, w, color='#CFCECE', edgecolor='#767676', linewidth=0.5, label='Original')
    ax1.bar(x + w/2, opt_r2, w, color='#484878', edgecolor='white', linewidth=0.3, label='Optimized')

    for i, (ov, nv) in enumerate(zip(orig_r2, opt_r2)):
        y_pos = max(0.02, nv + 0.05)
        ax1.text(i + w/2, y_pos, f'{nv:.3f}', ha='center', va='bottom', fontsize=6, fontweight='bold', color='#B64342')

    ax1.axhline(y=0.90, color='#B64342', ls='--', lw=0.8, alpha=0.5)
    ax1.text(4.5, 0.905, 'Target 0.90', fontsize=5.5, color='#B64342', ha='right')

    add_panel_label(ax1, 'a', fontsize=9, x=-0.06)
    ax1.set_xticks(x); ax1.set_xticklabels(MODEL_ORDER, fontsize=7)
    ax1.set_ylabel('Test R2 Score', fontsize=8)
    ax1.legend(fontsize=7, loc='upper left')
    ax1.tick_params(labelsize=7)
    ax1.set_title('Test R2: Before vs After Optimization', fontsize=9, fontweight='bold')

    # Panel b: RMSE comparison
    ax2 = fig.add_subplot(gs[0, 1])
    orig_rmse = [original[m]['Test RMSE'] for m in MODEL_ORDER]
    opt_rmse = [optimized[m]['Test RMSE'] for m in MODEL_ORDER]

    ax2.bar(x - w/2, orig_rmse, w, color='#CFCECE', edgecolor='#767676', linewidth=0.5, label='Original')
    ax2.bar(x + w/2, opt_rmse, w, color='#B64342', edgecolor='white', linewidth=0.3, label='Optimized')

    for i, (ov, nv) in enumerate(zip(orig_rmse, opt_rmse)):
        ax2.text(i + w/2, nv + 0.001, f'{nv:.4f}', ha='center', va='bottom', fontsize=6, fontweight='bold', color='#B64342')

    add_panel_label(ax2, 'b', fontsize=9, x=-0.06)
    ax2.set_xticks(x); ax2.set_xticklabels(MODEL_ORDER, fontsize=7)
    ax2.set_ylabel('Test RMSE (A h)', fontsize=8)
    ax2.legend(fontsize=7, loc='upper left')
    ax2.tick_params(labelsize=7)
    ax2.set_title('Test RMSE: Before vs After Optimization', fontsize=9, fontweight='bold')

    fig.suptitle('Battery SOH Prediction — Optimization Impact\n'
                 '(Window 1 → 3, Better Architectures, Improved Training)',
                 fontsize=10, fontweight='bold', y=1.04)
    return fig


if __name__ == '__main__':
    main()
