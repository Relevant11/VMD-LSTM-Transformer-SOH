#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Generate combined figure WITHOUT bar charts — loads models and evaluates directly."""

import os, json, warnings, numpy as np
import joblib, torch, torch.nn as nn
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

DEVICE = torch.device('cpu')
BASE = r"D:\桌面\电池寿命预测\电池预测\不同模型对比实验"
DATA_DIR = os.path.join(BASE, 'LSTM预测模型')
MODEL_DIR = r"e:\论文工作\optimized_models"
FIGURES_DIR = r"e:\论文工作\figures"
WINDOW_SIZE = 3

MODEL_ORDER = ['LSTM', 'BiLSTM', 'GRU', 'CNN-LSTM', 'Transformer']
MODEL_COLORS = {
    'LSTM': '#484878', 'BiLSTM': '#7884B4', 'GRU': '#B64342',
    'CNN-LSTM': '#E28E2C', 'Transformer': '#42949E',
}

# ═══════════════════════════════════════════════════════════════════
# MODEL CLASSES (exact matches for saved .pt files)
# ═══════════════════════════════════════════════════════════════════

class LSTMNet(nn.Module):
    def __init__(self, input_dim=1, hidden=128, output_dim=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, 1, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, output_dim)
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        return self.linear(self.dropout(out))

class BiLSTMNet(nn.Module):
    def __init__(self, input_dim=1, hidden=64, output_dim=1, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, 2, batch_first=True,
                            bidirectional=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden * 2)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden * 2, output_dim)
    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        return self.linear(self.dropout(out))

class GRUNet(nn.Module):
    def __init__(self, input_dim=1, hidden=128, output_dim=1, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, 2, batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, output_dim)
    def forward(self, x):
        out, _ = self.gru(x)
        out = self.norm(out[:, -1, :])
        return self.linear(self.dropout(out))

class FixedCNNLSTM(nn.Module):
    def __init__(self, input_dim=1, output_dim=1, dropout=0.35):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.dropout_cnn = nn.Dropout(dropout * 0.5)
        self.lstm = nn.LSTM(64, 128, 1, batch_first=True)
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
        return self.linear(self.dropout(out))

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
        return self.linear(self.dropout(x))

MODEL_CLASSES = {
    'LSTM': LSTMNet, 'BiLSTM': BiLSTMNet, 'GRU': GRUNet,
    'CNN-LSTM': FixedCNNLSTM, 'Transformer': FixedTransformer,
}
NORM_TYPE = {
    'LSTM': 'standard', 'BiLSTM': 'standard', 'GRU': 'standard',
    'CNN-LSTM': 'relative', 'Transformer': 'relative',
}

# ═══════════════════════════════════════════════════════════════════
# DATA LOADING (both normalization types)
# ═══════════════════════════════════════════════════════════════════

def load_standard_data(ws=3):
    capacity = joblib.load(os.path.join(DATA_DIR, 'capacity'))
    td = np.array(capacity['B0005'][1]).reshape(-1, 1)
    scaler = StandardScaler()
    ds = scaler.fit_transform(td)
    X, y = [], []
    for i in range(len(ds) - ws):
        X.append(ds[i:i+ws, :]); y.append(ds[i+ws, :])
    X, y = np.array(X), np.array(y)
    sp = int(len(X) * 0.7)
    return (torch.tensor(X[:sp], dtype=torch.float32),
            torch.tensor(y[:sp], dtype=torch.float32),
            torch.tensor(X[sp:], dtype=torch.float32),
            torch.tensor(y[sp:], dtype=torch.float32),
            torch.tensor(X, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32), scaler, sp)

def load_relative_data(ws=3):
    capacity = joblib.load(os.path.join(DATA_DIR, 'capacity'))
    td = np.array(capacity['B0005'][1]).reshape(-1, 1)
    X_raw, y_raw = [], []
    for i in range(len(td) - ws):
        X_raw.append(td[i:i+ws, 0]); y_raw.append(td[i+ws, 0])
    X_raw, y_raw = np.array(X_raw), np.array(y_raw).reshape(-1, 1)
    X_rel = X_raw / X_raw[:, -1:]
    y_rel = y_raw / X_raw[:, -1:]
    sp = int(len(X_rel) * 0.7)
    return (torch.tensor(X_rel[:sp], dtype=torch.float32).unsqueeze(-1),
            torch.tensor(y_rel[:sp], dtype=torch.float32),
            torch.tensor(X_rel[sp:], dtype=torch.float32).unsqueeze(-1),
            torch.tensor(y_rel[sp:], dtype=torch.float32),
            torch.tensor(X_rel, dtype=torch.float32).unsqueeze(-1),
            torch.tensor(y_rel, dtype=torch.float32),
            X_raw, sp)

def eval_std(model, loader, scaler):
    preds, targets = [], []
    with torch.no_grad():
        for bx, by in loader:
            p = model(bx.to(DEVICE)).cpu().numpy()
            preds.append(p); targets.append(by.numpy())
    return (scaler.inverse_transform(np.vstack(preds)),
            scaler.inverse_transform(np.vstack(targets)))

def eval_rel(model, loader, X_raw):
    preds, targets = [], []
    with torch.no_grad():
        for bx, by in loader:
            p = model(bx.to(DEVICE)).cpu().numpy()
            preds.append(p); targets.append(by.numpy())
    p_rel, t_rel = np.vstack(preds), np.vstack(targets)
    return p_rel * X_raw[:, -1:], t_rel * X_raw[:, -1:]

# ═══════════════════════════════════════════════════════════════════
# PLOT HELPERS
# ═══════════════════════════════════════════════════════════════════

def add_panel_label(ax, label, x=-0.08, y=1.02, fs=9, fw='bold'):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fs, fontweight=fw, ha='left', va='bottom')

# ═══════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════

def main():
    print("Loading models and evaluating...")
    results = {}

    for model_name in MODEL_ORDER:
        # Load data
        if NORM_TYPE[model_name] == 'standard':
            Xtr, ytr, Xte, yte, Xfu, yfu, scaler, sp = load_standard_data(WINDOW_SIZE)
        else:
            Xtr, ytr, Xte, yte, Xfu, yfu, X_raw_all, sp = load_relative_data(WINDOW_SIZE)

        # Load model
        model_path = os.path.join(MODEL_DIR, f'optv2_{model_name.replace("-","")}.pt')
        model = MODEL_CLASSES[model_name]()
        model.load_state_dict(torch.load(model_path, map_location='cpu'))
        model.eval()

        # Evaluate
        tr_ld = DataLoader(TensorDataset(Xtr, ytr), batch_size=16)
        te_ld = DataLoader(TensorDataset(Xte, yte), batch_size=16)
        fu_ld = DataLoader(TensorDataset(Xfu, yfu), batch_size=16)

        if NORM_TYPE[model_name] == 'standard':
            train_p, train_t = eval_std(model, tr_ld, scaler)
            test_p, test_t = eval_std(model, te_ld, scaler)
            full_p, full_t = eval_std(model, fu_ld, scaler)
        else:
            X_raw_tr = X_raw_all[:sp]; X_raw_te = X_raw_all[sp:]
            train_p, train_t = eval_rel(model, tr_ld, X_raw_tr)
            test_p, test_t = eval_rel(model, te_ld, X_raw_te)
            full_p, full_t = eval_rel(model, fu_ld, X_raw_all)

        r2 = float(r2_score(test_t, test_p))
        rmse = float(np.sqrt(mean_squared_error(test_t, test_p)))
        mae = float(mean_absolute_error(test_t, test_p))
        print(f"  {model_name}: Test R2={r2:.4f}  RMSE={rmse:.4f}  MAE={mae:.4f}")

        results[model_name] = {
            'train_preds': train_p, 'train_targets': train_t,
            'test_preds': test_p, 'test_targets': test_t,
            'full_preds': full_p, 'full_targets': full_t,
            'metrics': {'test': {'R2': r2, 'RMSE': rmse, 'MAE': mae}},
        }

    print("\nGenerating combined figure (no bar charts)...")
    fig = make_combined_figure(results)
    base = os.path.join(FIGURES_DIR, 'Fig_SOH_Optimized_Combined_v2')
    for fmt in ['svg', 'pdf', 'tiff']:
        ext = 'tif' if fmt == 'tiff' else fmt
        fig.savefig(base + f'.{ext}', dpi=600 if fmt == 'tiff' else None, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Combined v2")

    print("\nGenerating individual figures...")
    for model_name in MODEL_ORDER:
        fig = make_individual_figure(model_name, results[model_name])
        b = os.path.join(FIGURES_DIR, f'Fig_SOH_Optimized_v2_{model_name.replace("-","")}')
        for fmt in ['svg', 'pdf', 'tiff']:
            ext = 'tif' if fmt == 'tiff' else fmt
            fig.savefig(b + f'.{ext}', dpi=600 if fmt == 'tiff' else None, bbox_inches='tight')
        plt.close(fig)
        print(f"  [OK] {model_name}")

    print("\nGenerating before/after figure...")
    fig2 = make_before_after_figure()
    base2 = os.path.join(FIGURES_DIR, 'Fig_SOH_BeforeAfter_v2')
    for fmt in ['svg', 'pdf', 'tiff']:
        ext = 'tif' if fmt == 'tiff' else fmt
        fig2.savefig(base2 + f'.{ext}', dpi=600 if fmt == 'tiff' else None, bbox_inches='tight')
    plt.close(fig2)
    print(f"  [OK] Before/After v2")

    print("\nDone. All figures in: " + FIGURES_DIR)


# ═══════════════════════════════════════════════════════════════════
# FIGURES
# ═══════════════════════════════════════════════════════════════════

def make_individual_figure(model_name, data):
    fig = plt.figure(figsize=(3.54, 2.95))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1, 0.75], hspace=0.40)
    color = MODEL_COLORS[model_name]

    fa = data['full_targets'].flatten()
    fp = data['full_preds'].flatten()
    ta = data['test_targets'].flatten()
    tp = data['test_preds'].flatten()

    split_offset = len(fa) - len(ta) + WINDOW_SIZE

    ax1 = fig.add_subplot(gs[0, 0])
    cyc = np.arange(WINDOW_SIZE + 1, len(fa) + WINDOW_SIZE + 1)
    ax1.plot(cyc, fa, color='#272727', lw=1.0, label='Actual', zorder=3)
    ax1.plot(cyc, fp, color=color, lw=1.0, alpha=0.85, label=model_name, zorder=2)
    ax1.axvline(x=split_offset + WINDOW_SIZE, color='#767676', ls='--', lw=0.6, alpha=0.7)

    add_panel_label(ax1, 'a', fs=8, x=-0.14)
    ax1.set_ylabel('Capacity (A h)', fontsize=7)
    ax1.set_xlabel('Cycle Number', fontsize=7)
    ax1.legend(fontsize=6, loc='lower left')
    ax1.tick_params(labelsize=6)

    ax2 = fig.add_subplot(gs[1, 0])
    ts = split_offset + WINDOW_SIZE + 1
    tc = np.arange(ts, ts + len(ta))
    ax2.plot(tc, ta, color='#272727', lw=1.2, marker='o', ms=3.5, label='Actual', zorder=3)
    ax2.plot(tc, tp, color=color, lw=1.2, marker='s', ms=3.5, alpha=0.85, label=model_name, zorder=2)

    mt = data['metrics']['test']
    tstr = f"R2  = {mt['R2']:.4f}\nRMSE = {mt['RMSE']:.4f}\nMAE = {mt['MAE']:.4f}"
    props = dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#CFCECE', alpha=0.92, linewidth=0.5)
    ax2.text(0.97, 0.97, tstr, transform=ax2.transAxes, fontsize=5.5,
             va='top', ha='right', bbox=props, family='monospace')

    add_panel_label(ax2, 'b', fs=8, x=-0.14)
    ax2.set_ylabel('Capacity (A h)', fontsize=7)
    ax2.set_xlabel('Cycle Number', fontsize=7)
    ax2.legend(fontsize=6, loc='lower left')
    ax2.tick_params(labelsize=6)

    fig.suptitle(f'B0005 SOH - Optimized {model_name}', fontsize=8, fontweight='bold', y=1.01)
    return fig


def make_combined_figure(results):
    fig = plt.figure(figsize=(7.48, 8.5))
    gs = gridspec.GridSpec(3, 3, hspace=0.55, wspace=0.38, height_ratios=[1, 1, 0.85])
    labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g']

    for i, mn in enumerate(MODEL_ORDER):
        row, col = divmod(i, 3)
        ax = fig.add_subplot(gs[row, col])
        c = MODEL_COLORS[mn]; d = results[mn]
        fa = d['full_targets'].flatten(); fp = d['full_preds'].flatten()
        cyc = np.arange(WINDOW_SIZE + 1, len(fa) + WINDOW_SIZE + 1)
        si = len(fa) - len(d['test_targets']) + WINDOW_SIZE

        ax.plot(cyc, fa, color='#272727', lw=0.7, label='Actual', zorder=3)
        ax.plot(cyc, fp, color=c, lw=0.7, alpha=0.88, label=mn, zorder=2)
        ax.axvline(x=si + WINDOW_SIZE, color='#767676', ls='--', lw=0.5, alpha=0.6)

        mt = d['metrics']['test']
        ax.text(0.97, 0.04, f"R2={mt['R2']:.3f}  RMSE={mt['RMSE']:.4f}",
                transform=ax.transAxes, fontsize=5.2, ha='right', va='bottom',
                color=c, fontweight='bold')

        add_panel_label(ax, labels[i], fs=8, x=-0.14)
        ax.set_ylabel('Capacity (A h)', fontsize=6.5)
        ax.set_xlabel('Cycle Number', fontsize=6.5)
        ax.legend(fontsize=5.5, loc='lower left')
        ax.tick_params(labelsize=5.5)

    ax_empty = fig.add_subplot(gs[1, 2]); ax_empty.set_visible(False)

    # f: Test overlay
    ax_f = fig.add_subplot(gs[2, :2])
    fl = len(results['LSTM']['full_targets'])
    tl = len(results['LSTM']['test_targets'])
    t0 = fl - tl + WINDOW_SIZE + 1

    for mn in MODEL_ORDER:
        tp = results[mn]['test_preds'].flatten()
        ax_f.plot(np.arange(t0, t0 + len(tp)), tp, color=MODEL_COLORS[mn],
                  lw=1.0, marker='.', ms=3, alpha=0.88, label=mn)

    ta = results['LSTM']['test_targets'].flatten()
    ax_f.plot(np.arange(t0, t0 + len(ta)), ta, color='#272727',
              lw=1.6, marker='o', ms=3.5, label='Actual', zorder=6)

    add_panel_label(ax_f, 'f', fs=8, x=-0.06)
    ax_f.set_ylabel('Capacity (A h)', fontsize=7)
    ax_f.set_xlabel('Cycle Number', fontsize=7)
    ax_f.legend(fontsize=5.5, ncol=3, loc='lower left')
    ax_f.tick_params(labelsize=6)
    ax_f.set_title('Test Set - All Models Overlay', fontsize=7, fontweight='bold')

    # g: Predicted vs Actual scatter
    ax_g = fig.add_subplot(gs[2, 2])
    all_t = np.concatenate([results[m]['test_targets'].flatten() for m in MODEL_ORDER])
    all_p = np.concatenate([results[m]['test_preds'].flatten() for m in MODEL_ORDER])
    lo = min(all_t.min(), all_p.min()) - 0.005
    hi = max(all_t.max(), all_p.max()) + 0.005
    ax_g.plot([lo, hi], [lo, hi], color='#767676', ls='--', lw=0.6, alpha=0.7, zorder=1)

    for mn in MODEL_ORDER:
        t = results[mn]['test_targets'].flatten()
        p = results[mn]['test_preds'].flatten()
        ax_g.scatter(t, p, c=MODEL_COLORS[mn], s=12, alpha=0.7,
                     edgecolors='white', linewidth=0.3, label=mn, zorder=2)

    add_panel_label(ax_g, 'g', fs=8, x=-0.14)
    ax_g.set_xlabel('Actual Capacity (A h)', fontsize=6.5)
    ax_g.set_ylabel('Predicted Capacity (A h)', fontsize=6.5)
    ax_g.legend(fontsize=4.8, loc='upper left')
    ax_g.tick_params(labelsize=5.5)
    ax_g.set_title('Predicted vs Actual (Test)', fontsize=7, fontweight='bold')
    ax_g.set_aspect('equal')

    fig.suptitle('Battery SOH Prediction - Optimized Five-Model Comparison\n'
                 f'(B0005 Battery, Window={WINDOW_SIZE}, 70/30 Chronological Split)',
                 fontsize=9, fontweight='bold', y=1.01)
    return fig


def make_before_after_figure():
    orig = {
        'LSTM': {'R2': 0.536697, 'RMSE': 0.026517},
        'BiLSTM': {'R2': 0.834672, 'RMSE': 0.015840},
        'GRU': {'R2': 0.872914, 'RMSE': 0.013888},
        'CNN-LSTM': {'R2': -0.013406, 'RMSE': 0.039217},
        'Transformer': {'R2': 0.099088, 'RMSE': 0.036977},
    }
    opt = {
        'LSTM': {'R2': 0.924556, 'RMSE': 0.010700},
        'BiLSTM': {'R2': 0.925972, 'RMSE': 0.010600},
        'GRU': {'R2': 0.919233, 'RMSE': 0.011071},
        'CNN-LSTM': {'R2': 0.935405, 'RMSE': 0.009901},
        'Transformer': {'R2': 0.934689, 'RMSE': 0.009956},
    }

    fig = plt.figure(figsize=(7.48, 3.5))
    gs = gridspec.GridSpec(1, 2, wspace=0.35)

    # R2 dumbbell
    ax1 = fig.add_subplot(gs[0, 0])
    for i, m in enumerate(MODEL_ORDER):
        ax1.plot([orig[m]['R2'], opt[m]['R2']], [i, i], color='#767676', lw=1.5, alpha=0.5, zorder=1)
        ax1.scatter(orig[m]['R2'], i, s=60, color='#CFCECE', edgecolors='#767676', linewidth=0.8, zorder=2)
        ax1.scatter(opt[m]['R2'], i, s=60, color=MODEL_COLORS[m], edgecolors='white', linewidth=0.5, zorder=3)
    ax1.axvline(x=0.90, color='#B64342', ls='--', lw=0.8, alpha=0.5)
    ax1.text(0.905, len(MODEL_ORDER) - 1.3, 'Target 0.90', fontsize=5.5, color='#B64342')

    from matplotlib.lines import Line2D
    ax1.legend(handles=[
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#CFCECE', markeredgecolor='#767676', markersize=7, label='Original'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#484878', markeredgecolor='white', markersize=7, label='Optimized'),
    ], fontsize=7, loc='lower right')

    add_panel_label(ax1, 'a', fs=9, x=-0.06)
    ax1.set_yticks(range(len(MODEL_ORDER)))
    ax1.set_yticklabels(MODEL_ORDER, fontsize=7)
    ax1.set_xlabel('Test R2 Score', fontsize=8)
    ax1.tick_params(labelsize=7)
    ax1.set_title('Test R2: Before vs After', fontsize=9, fontweight='bold')

    # RMSE dumbbell
    ax2 = fig.add_subplot(gs[0, 1])
    for i, m in enumerate(MODEL_ORDER):
        ax2.plot([orig[m]['RMSE'], opt[m]['RMSE']], [i, i], color='#767676', lw=1.5, alpha=0.5, zorder=1)
        ax2.scatter(orig[m]['RMSE'], i, s=60, color='#CFCECE', edgecolors='#767676', linewidth=0.8, zorder=2)
        ax2.scatter(opt[m]['RMSE'], i, s=60, color=MODEL_COLORS[m], edgecolors='white', linewidth=0.5, zorder=3)

    ax2.legend(handles=[
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#CFCECE', markeredgecolor='#767676', markersize=7, label='Original'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='#B64342', markeredgecolor='white', markersize=7, label='Optimized'),
    ], fontsize=7, loc='lower right')

    add_panel_label(ax2, 'b', fs=9, x=-0.06)
    ax2.set_yticks(range(len(MODEL_ORDER)))
    ax2.set_yticklabels(MODEL_ORDER, fontsize=7)
    ax2.set_xlabel('Test RMSE (A h)', fontsize=8)
    ax2.tick_params(labelsize=7)
    ax2.set_title('Test RMSE: Before vs After', fontsize=9, fontweight='bold')

    fig.suptitle('Battery SOH Prediction - Optimization Impact\n'
                 '(Window 1 to 3, Improved Architectures, Better Training)',
                 fontsize=10, fontweight='bold', y=1.04)
    return fig


if __name__ == '__main__':
    main()
