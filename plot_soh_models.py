#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Battery SOH Prediction — Five-Model Comparison Figure
SCI Journal Submission Standard (Nature/Energy-family style)

Models (exact notebook architectures):
  1. LSTM        — 2-layer ModuleList [32, 64], Linear(64→1)
  2. BiLSTM      — 2-layer bidirectional ModuleList [32, 64], Linear(128→1)
  3. GRU         — 2-layer ModuleList [32, 64], Linear(64→1)
  4. CNN-LSTM    — Conv1d(1→32→64) → 2-LSTM [64, 128], Linear(128→1)
  5. Transformer — Conv1d embed → 2-layer encoder (d=32, nhead=2, ff=128) → AvgPool → Linear(32→1)

Data: NASA Battery B0005, 70/30 chronological split, window=1
"""

import os, sys, warnings
import numpy as np
import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.utils.data import DataLoader, TensorDataset
import joblib

warnings.filterwarnings('ignore')

# ─── Matplotlib setup (Nature-figure mandatory) ─────────────────────────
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

# ═══════════════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS — exact replicas from notebooks
# ═══════════════════════════════════════════════════════════════════════════

class LSTMModel(nn.Module):
    """Exact replica from LSTM notebook."""
    def __init__(self, input_dim, hidden_layer_sizes, output_dim):
        super().__init__()
        self.num_layers = len(hidden_layer_sizes)
        self.lstm_layers = nn.ModuleList()
        self.lstm_layers.append(nn.LSTM(input_dim, hidden_layer_sizes[0], batch_first=True))
        for i in range(1, self.num_layers):
            self.lstm_layers.append(
                nn.LSTM(hidden_layer_sizes[i-1], hidden_layer_sizes[i], batch_first=True))
        self.linear = nn.Linear(hidden_layer_sizes[-1], output_dim)

    def forward(self, input_seq):
        lstm_out = input_seq
        for lstm in self.lstm_layers:
            lstm_out, _ = lstm(lstm_out)
        predict = self.linear(lstm_out[:, -1, :])
        return predict


class BiLSTMModel(nn.Module):
    """Exact replica from BiLSTM notebook."""
    def __init__(self, input_dim, hidden_layer_sizes, output_dim):
        super().__init__()
        self.num_layers = len(hidden_layer_sizes)
        self.bilstm_layers = nn.ModuleList()
        self.bilstm_layers.append(
            nn.LSTM(input_dim, hidden_layer_sizes[0], batch_first=True, bidirectional=True))
        for i in range(1, self.num_layers):
            self.bilstm_layers.append(
                nn.LSTM(hidden_layer_sizes[i-1] * 2, hidden_layer_sizes[i],
                        batch_first=True, bidirectional=True))
        self.linear = nn.Linear(hidden_layer_sizes[-1] * 2, output_dim)

    def forward(self, input_seq):
        bilstm_out = input_seq
        for bilstm in self.bilstm_layers:
            bilstm_out, _ = bilstm(bilstm_out)
        predict = self.linear(bilstm_out[:, -1, :])
        return predict


class GRUModel(nn.Module):
    """Exact replica from GRU notebook."""
    def __init__(self, input_dim, hidden_layer_sizes, output_dim):
        super().__init__()
        self.num_layers = len(hidden_layer_sizes)
        self.gru_layers = nn.ModuleList()
        self.gru_layers.append(nn.GRU(input_dim, hidden_layer_sizes[0], batch_first=True))
        for i in range(1, self.num_layers):
            self.gru_layers.append(
                nn.GRU(hidden_layer_sizes[i-1], hidden_layer_sizes[i], batch_first=True))
        self.linear = nn.Linear(hidden_layer_sizes[-1], output_dim)

    def forward(self, input_seq):
        gru_out = input_seq
        for gru in self.gru_layers:
            gru_out, _ = gru(gru_out)
        predict = self.linear(gru_out[:, -1, :])
        return predict


class CNNLSTMModel(nn.Module):
    """Exact replica from CNN-LSTM notebook."""
    def __init__(self, input_dim, conv_archs, hidden_layer_sizes, output_dim):
        super().__init__()
        self.conv_arch = conv_archs
        self.input_channels = input_dim
        self.cnn_features = self.make_layers()
        self.num_layers = len(hidden_layer_sizes)
        self.lstm_layers = nn.ModuleList()
        self.lstm_layers.append(
            nn.LSTM(conv_archs[-1][-1], hidden_layer_sizes[0], batch_first=True))
        for i in range(1, self.num_layers):
            self.lstm_layers.append(
                nn.LSTM(hidden_layer_sizes[i-1], hidden_layer_sizes[i], batch_first=True))
        self.linear = nn.Linear(hidden_layer_sizes[-1], output_dim)

    def make_layers(self):
        layers = []
        for (num_convs, out_channels) in self.conv_arch:
            for _ in range(num_convs):
                layers.append(nn.Conv1d(self.input_channels, out_channels,
                                       kernel_size=3, padding=1))
                layers.append(nn.ReLU(inplace=True))
                self.input_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, input_seq):
        input_seq = input_seq.permute(0, 2, 1)
        cnn_features = self.cnn_features(input_seq)
        lstm_out = cnn_features.permute(0, 2, 1)
        for lstm in self.lstm_layers:
            lstm_out, _ = lstm(lstm_out)
        predict = self.linear(lstm_out[:, -1, :])
        return predict


class TransformerModel(nn.Module):
    """Exact replica from Transformer notebook."""
    def __init__(self, input_dim, hidden_dim, num_layers, num_heads, output_dim, dropout_rate=0.5):
        super().__init__()
        self.unsampling = nn.Conv1d(input_dim, 32, 1)
        self.output_dim = output_dim
        self.hidden_dim = hidden_dim
        self.transformer = TransformerEncoder(
            TransformerEncoderLayer(32, num_heads, hidden_dim, dropout=dropout_rate, batch_first=True),
            num_layers
        )
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.linear = nn.Linear(32, output_dim)

    def forward(self, input_seq):
        batch_size = input_seq.size(0)
        unsampling = self.unsampling(input_seq.permute(0, 2, 1))
        transformer_output = self.transformer(unsampling.permute(0, 2, 1))
        output_avgpool = self.avgpool(transformer_output.transpose(1, 2))
        output_avgpool = output_avgpool.reshape(batch_size, -1)
        predict = self.linear(output_avgpool)
        return predict


# ═══════════════════════════════════════════════════════════════════════════
# PALETTE & STYLING
# ═══════════════════════════════════════════════════════════════════════════

MODEL_COLORS = {
    'LSTM':        '#484878',   # deep blue-purple
    'BiLSTM':      '#7884B4',   # mid blue
    'GRU':         '#B64342',   # strong red (hero — best performer)
    'CNN-LSTM':    '#E28E2C',   # orange
    'Transformer': '#42949E',   # teal
}

MODEL_ORDER = ['LSTM', 'BiLSTM', 'GRU', 'CNN-LSTM', 'Transformer']

# ═══════════════════════════════════════════════════════════════════════════
# PATHS
# ═══════════════════════════════════════════════════════════════════════════

BASE = r"D:\桌面\电池寿命预测\电池预测\不同模型对比实验"

MODEL_DIRS = {
    'LSTM':        os.path.join(BASE, 'LSTM预测模型'),
    'BiLSTM':      os.path.join(BASE, 'BiLSTM预测模型'),
    'GRU':         os.path.join(BASE, 'GRU预测模型'),
    'CNN-LSTM':    os.path.join(BASE, 'CNN-LSTM预测模型'),
    'Transformer': os.path.join(BASE, 'Transformer预测模型'),
}

MODEL_FILES = {
    'LSTM':        'best_model_lstm.pt',
    'BiLSTM':      'best_model_bilstm.pt',
    'GRU':         'best_model_gru.pt',
    'CNN-LSTM':    'best_model_cnn_lstm.pt',
    'Transformer': 'best_model_transformer.pt',
}

OUTPUT_DIR = r"e:\论文工作\figures"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

def load_model(model_name):
    """Load a trained model from its .pt file (full model saved)."""
    file_path = os.path.join(MODEL_DIRS[model_name], MODEL_FILES[model_name])
    model = torch.load(file_path, map_location='cpu', weights_only=False)
    model.eval()
    return model


def load_data(directory):
    """Load train/test tensors and scaler."""
    scaler = joblib.load(os.path.join(directory, 'scaler'))
    train_set = joblib.load(os.path.join(directory, 'train_set'))
    train_label = joblib.load(os.path.join(directory, 'train_label'))
    test_set = joblib.load(os.path.join(directory, 'test_set'))
    test_label = joblib.load(os.path.join(directory, 'test_label'))

    # Ensure float32 tensors
    for obj in [train_set, train_label, test_set, test_label]:
        if not isinstance(obj, torch.Tensor):
            obj = torch.tensor(obj, dtype=torch.float32)
        elif obj.dtype != torch.float32:
            obj = obj.float()

    return train_set.float(), train_label.float(), test_set.float(), test_label.float(), scaler


def run_inference(model, data_loader):
    """Run inference and collect predictions as numpy array."""
    preds = []
    with torch.no_grad():
        for batch_x, _ in data_loader:
            batch_pred = model(batch_x)
            preds.extend(batch_pred.numpy().flatten().tolist())
    return np.array(preds).reshape(-1, 1)


def compute_metrics(y_true, y_pred):
    """Compute R2, MSE, RMSE, MAE."""
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    yt = y_true.flatten()
    yp = y_pred.flatten()
    mse = mean_squared_error(yt, yp)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(yt, yp)
    r2 = r2_score(yt, yp)
    return {'R2': r2, 'MSE': mse, 'RMSE': rmse, 'MAE': mae}


def predict_full_sequence(model, directory, scaler):
    """Predict over the entire B0005 sequence."""
    capacity = joblib.load(os.path.join(directory, 'capacity'))
    target_data = capacity['B0005'][1]
    target_arr = np.array(target_data).reshape(-1, 1)
    target_scaled = scaler.transform(target_arr)

    # Sliding window (window=1)
    def data_window_maker(data, window_size=1):
        x_data, y_data = [], []
        for i in range(len(data) - window_size):
            x_data.append(data[i:i+window_size, :])
            y_data.append(data[i+window_size, :])
        return np.array(x_data), np.array(y_data)

    X, y = data_window_maker(target_scaled, 1)
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tensor, y_tensor), batch_size=50, shuffle=False)

    preds_scaled = run_inference(model, loader)
    preds = scaler.inverse_transform(preds_scaled)
    actuals = scaler.inverse_transform(y)
    return actuals, preds


def add_panel_label(ax, label, x=-0.08, y=1.02, fontsize=9, color='black', fontweight='bold'):
    """Place a Nature-style panel label."""
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight=fontweight, color=color, ha='left', va='bottom')


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("Battery SOH Prediction - Five Model Comparison")
    print("=" * 70)

    results = {}

    for model_name in MODEL_ORDER:
        print(f"\n{'='*50}")
        print(f"Processing: {model_name}")
        print(f"{'='*50}")

        directory = MODEL_DIRS[model_name]

        # Load model and data
        model = load_model(model_name)
        train_set, train_label, test_set, test_label, scaler = load_data(directory)

        # Data loaders
        train_loader = DataLoader(TensorDataset(train_set, train_label),
                                  batch_size=50, shuffle=False)
        test_loader = DataLoader(TensorDataset(test_set, test_label),
                                 batch_size=50, shuffle=False)

        # Inference
        train_preds_raw = run_inference(model, train_loader)
        test_preds_raw = run_inference(model, test_loader)

        # Inverse transform
        train_actuals = scaler.inverse_transform(train_label.float().numpy())
        train_preds = scaler.inverse_transform(train_preds_raw)
        test_actuals = scaler.inverse_transform(test_label.float().numpy())
        test_preds = scaler.inverse_transform(test_preds_raw)

        # Full sequence
        full_actuals, full_preds = predict_full_sequence(model, directory, scaler)

        # Metrics
        metrics = {}
        metrics['train'] = compute_metrics(train_actuals, train_preds)
        metrics['test'] = compute_metrics(test_actuals, test_preds)
        metrics['full'] = compute_metrics(full_actuals, full_preds)

        results[model_name] = {
            'train_actuals': train_actuals,
            'train_preds': train_preds,
            'test_actuals': test_actuals,
            'test_preds': test_preds,
            'full_actuals': full_actuals,
            'full_preds': full_preds,
            'metrics': metrics,
        }

        m = metrics
        print(f"  Train: R2={m['train']['R2']:.6f}  RMSE={m['train']['RMSE']:.6f}  MAE={m['train']['MAE']:.6f}")
        print(f"  Test:  R2={m['test']['R2']:.6f}  RMSE={m['test']['RMSE']:.6f}  MAE={m['test']['MAE']:.6f}")
        print(f"  Full:  R2={m['full']['R2']:.6f}  RMSE={m['full']['RMSE']:.6f}  MAE={m['full']['MAE']:.6f}")

    # ═══════════════════════════════════════════════════════════════════
    # FIGURES 1-5: Individual model figures (single-column: 90 x 75 mm)
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 50)
    print("Generating individual model figures...")
    print("=" * 50)

    for model_name in MODEL_ORDER:
        fig = make_individual_figure(model_name, results[model_name])
        base = os.path.join(OUTPUT_DIR, f'Fig_SOH_{model_name.replace("-","")}')
        for fmt in ['svg', 'pdf', 'tiff']:
            ext = 'tif' if fmt == 'tiff' else fmt
            path = base + f'.{ext}'
            dpi = 600 if fmt == 'tiff' else None
            fig.savefig(path, dpi=dpi, bbox_inches='tight')
        plt.close(fig)
        print(f"  [OK] {model_name}")

    # ═══════════════════════════════════════════════════════════════════
    # FIGURE 6: Combined multi-panel (full page: 190 x 240 mm)
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 50)
    print("Generating combined multi-panel figure...")
    print("=" * 50)

    fig = make_combined_figure(results)
    base = os.path.join(OUTPUT_DIR, 'Fig_SOH_Combined')
    for fmt in ['svg', 'pdf', 'tiff']:
        ext = 'tif' if fmt == 'tiff' else fmt
        path = base + f'.{ext}'
        dpi = 600 if fmt == 'tiff' else None
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Combined figure")

    # ═══════════════════════════════════════════════════════════════════
    # Save metrics summary
    # ═══════════════════════════════════════════════════════════════════
    metrics_path = os.path.join(OUTPUT_DIR, 'metrics_summary.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write("Battery SOH Prediction — Metrics Summary\n")
        f.write("=" * 65 + "\n")
        f.write(f"{'Model':<15} {'Dataset':<8} {'R²':>10} {'MSE':>14} {'RMSE':>10} {'MAE':>10}\n")
        f.write("-" * 65 + "\n")
        for model_name in MODEL_ORDER:
            m = results[model_name]['metrics']
            for ds in ['train', 'test', 'full']:
                f.write(f"{model_name:<15} {ds:<8} {m[ds]['R2']:>10.6f} "
                        f"{m[ds]['MSE']:>14.10f} {m[ds]['RMSE']:>10.6f} "
                        f"{m[ds]['MAE']:>10.6f}\n")
            f.write("\n")
    print(f"\n  [OK] Metrics saved to {metrics_path}")

    print("\n" + "=" * 70)
    print("All figures generated successfully!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 70)
    return results


# ═══════════════════════════════════════════════════════════════════════════
# INDIVIDUAL FIGURE
# ═══════════════════════════════════════════════════════════════════════════

def make_individual_figure(model_name, data):
    """Single-model figure: (a) full-cycle, (b) test-zoom with metrics."""
    fig = plt.figure(figsize=(3.54, 2.95))  # 90 x 75 mm
    gs = gridspec.GridSpec(2, 1, height_ratios=[1, 0.75], hspace=0.40)

    color = MODEL_COLORS[model_name]
    m = data['metrics']

    full_act = data['full_actuals'].flatten()
    full_pred = data['full_preds'].flatten()
    test_act = data['test_actuals'].flatten()
    test_pred = data['test_preds'].flatten()
    split_idx = int(len(full_act) * 0.7)

    # ── Panel a: Full-cycle ──
    ax1 = fig.add_subplot(gs[0, 0])
    cycles = np.arange(1, len(full_act) + 1)
    ax1.plot(cycles, full_act, color='#272727', lw=1.0, label='Actual', zorder=3)
    ax1.plot(cycles, full_pred, color=color, lw=1.0, alpha=0.85,
             label=f'{model_name}', zorder=2)
    ax1.axvline(x=split_idx, color='#767676', ls='--', lw=0.6, alpha=0.7)
    ax1.text(split_idx + 2, ax1.get_ylim()[1] * 0.98, 'Train | Test',
             fontsize=5.5, color='#767676', alpha=0.8)

    add_panel_label(ax1, 'a', fontsize=8, x=-0.14)
    ax1.set_ylabel('Capacity (A·h)', fontsize=7)
    ax1.set_xlabel('Cycle Number', fontsize=7)
    ax1.legend(fontsize=6, loc='lower left')
    ax1.tick_params(labelsize=6)

    # ── Panel b: Test-zoom ──
    ax2 = fig.add_subplot(gs[1, 0])
    test_cycles = np.arange(split_idx + 1, split_idx + 1 + len(test_act))
    ax2.plot(test_cycles, test_act, color='#272727', lw=1.2, marker='o', ms=3.5,
             label='Actual', zorder=3)
    ax2.plot(test_cycles, test_pred, color=color, lw=1.2, marker='s', ms=3.5,
             alpha=0.85, label=f'{model_name}', zorder=2)

    # Metrics box
    mt = m['test']
    textstr = (f"R² = {mt['R2']:.4f}\n"
               f"RMSE = {mt['RMSE']:.4f}\n"
               f"MAE = {mt['MAE']:.4f}")
    props = dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#CFCECE',
                 alpha=0.92, linewidth=0.5)
    ax2.text(0.97, 0.97, textstr, transform=ax2.transAxes, fontsize=5.5,
             va='top', ha='right', bbox=props, family='monospace')

    add_panel_label(ax2, 'b', fontsize=8, x=-0.14)
    ax2.set_ylabel('Capacity (A·h)', fontsize=7)
    ax2.set_xlabel('Cycle Number', fontsize=7)
    ax2.legend(fontsize=6, loc='lower left')
    ax2.tick_params(labelsize=6)

    fig.suptitle(f'B0005 SOH Prediction — {model_name}',
                 fontsize=8, fontweight='bold', y=1.01)
    return fig


# ═══════════════════════════════════════════════════════════════════════════
# COMBINED FIGURE
# ═══════════════════════════════════════════════════════════════════════════

def make_combined_figure(results):
    """Full-page Nature-style combined figure."""
    fig = plt.figure(figsize=(7.48, 9.45))  # 190 x 240 mm
    gs = gridspec.GridSpec(4, 3, hspace=0.50, wspace=0.38,
                           height_ratios=[1, 1, 1, 0.55])

    panel_labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']
    model_order = MODEL_ORDER

    # ── a-e: Full-cycle per model ──
    for i, model_name in enumerate(model_order):
        row = i // 3
        col = i % 3
        ax = fig.add_subplot(gs[row, col])

        color = MODEL_COLORS[model_name]
        full_act = results[model_name]['full_actuals'].flatten()
        full_pred = results[model_name]['full_preds'].flatten()
        cycles = np.arange(1, len(full_act) + 1)
        split_idx = int(len(full_act) * 0.7)

        ax.plot(cycles, full_act, color='#272727', lw=0.7, label='Actual', zorder=3)
        ax.plot(cycles, full_pred, color=color, lw=0.7, alpha=0.88,
                label=model_name, zorder=2)
        ax.axvline(x=split_idx, color='#767676', ls='--', lw=0.5, alpha=0.6)

        # Test metrics in corner
        mt = results[model_name]['metrics']['test']
        tstr = f"R²={mt['R2']:.3f}  RMSE={mt['RMSE']:.4f}"
        ax.text(0.97, 0.04, tstr, transform=ax.transAxes, fontsize=5.2,
                ha='right', va='bottom', color=color, fontweight='bold')

        add_panel_label(ax, panel_labels[i], fontsize=8, x=-0.14)
        ax.set_ylabel('Capacity (A·h)', fontsize=6.5)
        ax.set_xlabel('Cycle Number', fontsize=6.5)
        ax.legend(fontsize=5.5, loc='lower left')
        ax.tick_params(labelsize=5.5)

    # Hide empty subplot (row 1, col 2)
    ax_empty = fig.add_subplot(gs[1, 2])
    ax_empty.set_visible(False)

    # ── f: Test-set overlay (all 5 models) ──
    ax_f = fig.add_subplot(gs[2, :2])
    # Use first model to determine split
    split_idx = int(len(results['LSTM']['full_actuals']) * 0.7)

    for model_name in model_order:
        test_pred = results[model_name]['test_preds'].flatten()
        test_cycles_f = np.arange(split_idx + 1, split_idx + 1 + len(test_pred))
        ax_f.plot(test_cycles_f, test_pred, color=MODEL_COLORS[model_name],
                  lw=1.0, marker='.', ms=3, alpha=0.88, label=model_name)

    # Actual (drawn last to be on top)
    test_act_f = results['LSTM']['test_actuals'].flatten()
    ax_f.plot(test_cycles_f, test_act_f, color='#272727', lw=1.6, marker='o', ms=3.5,
              label='Actual', zorder=6)

    add_panel_label(ax_f, 'f', fontsize=8, x=-0.06)
    ax_f.set_ylabel('Capacity (A·h)', fontsize=7)
    ax_f.set_xlabel('Cycle Number', fontsize=7)
    ax_f.legend(fontsize=5.5, ncol=3, loc='lower left')
    ax_f.tick_params(labelsize=6)
    ax_f.set_title('Test Set Predictions — All Models', fontsize=7, fontweight='bold')

    # ── g: RMSE & MAE bar chart ──
    ax_g = fig.add_subplot(gs[2, 2])
    x = np.arange(len(model_order))
    width = 0.35

    rmse_vals = [results[m]['metrics']['test']['RMSE'] for m in model_order]
    mae_vals = [results[m]['metrics']['test']['MAE'] for m in model_order]

    b1 = ax_g.bar(x - width/2, rmse_vals, width, color='#484878',
                  edgecolor='white', linewidth=0.3, label='RMSE')
    b2 = ax_g.bar(x + width/2, mae_vals, width, color='#B4C0E4',
                  edgecolor='white', linewidth=0.3, label='MAE')

    # Annotate
    for bar, val in zip(b1, rmse_vals):
        h = bar.get_height()
        ax_g.text(bar.get_x() + bar.get_width()/2, h + max(rmse_vals)*0.02,
                  f'{val:.4f}', ha='center', va='bottom', fontsize=4.8, rotation=90)
    for bar, val in zip(b2, mae_vals):
        h = bar.get_height()
        ax_g.text(bar.get_x() + bar.get_width()/2, h + max(rmse_vals)*0.02,
                  f'{val:.4f}', ha='center', va='bottom', fontsize=4.8, rotation=90)

    add_panel_label(ax_g, 'g', fontsize=8, x=-0.14)
    ax_g.set_xticks(x)
    ax_g.set_xticklabels(model_order, fontsize=5.5, rotation=15)
    ax_g.set_ylabel('Error (A·h)', fontsize=7)
    ax_g.legend(fontsize=5.5, loc='upper left')
    ax_g.tick_params(labelsize=5.5)
    ax_g.set_title('Test Error', fontsize=7, fontweight='bold')

    # ── h: R² comparison (Train / Test / Full) ──
    ax_h = fig.add_subplot(gs[3, :])
    x = np.arange(len(model_order))
    width = 0.25

    train_r2 = [results[m]['metrics']['train']['R2'] for m in model_order]
    test_r2 = [results[m]['metrics']['test']['R2'] for m in model_order]
    full_r2 = [results[m]['metrics']['full']['R2'] for m in model_order]

    ax_h.bar(x - width, train_r2, width, color='#B4C0E4',
             edgecolor='white', linewidth=0.3, label='Train R²')
    ax_h.bar(x, test_r2, width, color='#484878',
             edgecolor='white', linewidth=0.3, label='Test R²')
    ax_h.bar(x + width, full_r2, width, color='#272727',
             edgecolor='white', linewidth=0.3, label='Full R²')

    # Annotate test R²
    for i, val in enumerate(test_r2):
        y_pos = max(0.02, val + 0.03)
        ax_h.text(i, y_pos, f'{val:.4f}', ha='center', va='bottom',
                  fontsize=6, fontweight='bold', color='#B64342')

    add_panel_label(ax_h, 'h', fontsize=8, x=-0.04)
    ax_h.set_xticks(x)
    ax_h.set_xticklabels(model_order, fontsize=7)
    ax_h.set_ylabel('R² Score', fontsize=7)
    ax_h.legend(fontsize=6.5, ncol=3, loc='upper right')
    ax_h.tick_params(labelsize=6.5)
    ax_h.set_ylim(0, 1.08)
    ax_h.axhline(y=0.9, color='#CFCECE', ls=':', lw=0.5, alpha=0.5)
    ax_h.set_title('R² Score Comparison', fontsize=7, fontweight='bold')

    fig.suptitle('Battery SOH Prediction — Five Deep Learning Model Comparison\n'
                 '(NASA Battery B0005, Window=1, 70/30 Chronological Split)',
                 fontsize=9, fontweight='bold', y=1.01)

    return fig


if __name__ == '__main__':
    main()
