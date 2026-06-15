#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Plot optimized SOH prediction results.
Reads optimized_v2_results.npz + optimized_v2_metrics.json from FIGURES_DIR.
"""

import os, json, warnings
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec

warnings.filterwarnings('ignore')

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['font.size'] = 7
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['legend.frameon'] = False

FIGURES_DIR = r"e:\论文工作\figures"
MODEL_ORDER = ['LSTM', 'BiLSTM', 'GRU', 'CNN-LSTM', 'Transformer']
MODEL_COLORS = {
    'LSTM':        '#484878',
    'BiLSTM':      '#7884B4',
    'GRU':         '#B64342',
    'CNN-LSTM':    '#E28E2C',
    'Transformer': '#42949E',
}


def add_panel_label(ax, label, x=-0.08, y=1.02, fontsize=9, fontweight='bold'):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=fontsize,
            fontweight=fontweight, ha='left', va='bottom')


def main():
    # Load metrics
    with open(os.path.join(FIGURES_DIR, 'optimized_v2_metrics.json'), 'r') as f:
        metrics_json = json.load(f)

    # Load numpy results
    data = np.load(os.path.join(FIGURES_DIR, 'optimized_v2_results.npz'), allow_pickle=True)
    results = {}
    for model_name in MODEL_ORDER:
        results[model_name] = {
            'train_preds': data[f'{model_name}_train_preds'],
            'train_targets': data[f'{model_name}_train_targets'],
            'test_preds': data[f'{model_name}_test_preds'],
            'test_targets': data[f'{model_name}_test_targets'],
            'full_preds': data[f'{model_name}_full_preds'],
            'full_targets': data[f'{model_name}_full_targets'],
            'metrics': metrics_json[model_name]['metrics'],
            'split_idx': int(data[f'{model_name}_split_idx']),
            'window_size': int(data[f'{model_name}_window_size']),
        }

    ws = results['LSTM']['window_size']
    split_idx = results['LSTM']['split_idx']

    print("=" * 60)
    print("Generating optimized model figures...")
    print("=" * 60)

    # ═══════════════════════════════════════════════════════════════════
    # Individual figures
    # ═══════════════════════════════════════════════════════════════════
    for model_name in MODEL_ORDER:
        fig = make_individual_figure(model_name, results[model_name], ws, split_idx)
        base = os.path.join(FIGURES_DIR, f'Fig_SOH_Opt_{model_name.replace("-","")}')
        for fmt in ['svg', 'pdf', 'tiff']:
            ext = 'tif' if fmt == 'tiff' else fmt
            fig.savefig(base + f'.{ext}', dpi=600 if fmt == 'tiff' else None, bbox_inches='tight')
        plt.close(fig)
        print(f"  [OK] {model_name}")

    # ═══════════════════════════════════════════════════════════════════
    # Combined figure
    # ═══════════════════════════════════════════════════════════════════
    fig = make_combined_figure(results, ws, split_idx)
    base = os.path.join(FIGURES_DIR, 'Fig_SOH_Opt_Combined')
    for fmt in ['svg', 'pdf', 'tiff']:
        ext = 'tif' if fmt == 'tiff' else fmt
        fig.savefig(base + f'.{ext}', dpi=600 if fmt == 'tiff' else None, bbox_inches='tight')
    plt.close(fig)
    print(f"  [OK] Combined")

    print(f"\nAll figures saved to {FIGURES_DIR}")


def make_individual_figure(model_name, data, window_size, split_idx):
    """Single model figure: full-cycle + test zoom."""
    fig = plt.figure(figsize=(3.54, 2.95))
    gs = gridspec.GridSpec(2, 1, height_ratios=[1, 0.75], hspace=0.40)
    color = MODEL_COLORS[model_name]

    full_act = data['full_targets'].flatten()
    full_pred = data['full_preds'].flatten()
    test_act = data['test_targets'].flatten()
    test_pred = data['test_preds'].flatten()
    m = data['metrics']

    # Panel a: Full-cycle
    ax1 = fig.add_subplot(gs[0, 0])
    cycles = np.arange(window_size + 1, len(full_act) + window_size + 1)
    ax1.plot(cycles, full_act, color='#272727', lw=1.0, label='Actual', zorder=3)
    ax1.plot(cycles, full_pred, color=color, lw=1.0, alpha=0.85, label=model_name, zorder=2)
    ax1.axvline(x=split_idx + window_size, color='#767676', ls='--', lw=0.6, alpha=0.7)

    add_panel_label(ax1, 'a', fontsize=8, x=-0.14)
    ax1.set_ylabel('Capacity (A h)', fontsize=7)
    ax1.set_xlabel('Cycle Number', fontsize=7)
    ax1.legend(fontsize=6, loc='lower left')
    ax1.tick_params(labelsize=6)
    ax1.set_title(f'{model_name} ({data["metrics"]["test"]["R2"]:.4f} test R2)',
                  fontsize=7, fontweight='bold', color=color)

    # Panel b: Test zoom
    ax2 = fig.add_subplot(gs[1, 0])
    test_start = split_idx + window_size + 1
    test_cycles = np.arange(test_start, test_start + len(test_act))
    ax2.plot(test_cycles, test_act, color='#272727', lw=1.2, marker='o', ms=3.5, label='Actual', zorder=3)
    ax2.plot(test_cycles, test_pred, color=color, lw=1.2, marker='s', ms=3.5, alpha=0.85, label=model_name, zorder=2)

    mt = m['test']
    textstr = f"R2  = {mt['R2']:.4f}\nRMSE = {mt['RMSE']:.4f}\nMAE = {mt['MAE']:.4f}"
    props = dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='#CFCECE', alpha=0.92, linewidth=0.5)
    ax2.text(0.97, 0.97, textstr, transform=ax2.transAxes, fontsize=5.5, va='top', ha='right', bbox=props, family='monospace')

    add_panel_label(ax2, 'b', fontsize=8, x=-0.14)
    ax2.set_ylabel('Capacity (A h)', fontsize=7)
    ax2.set_xlabel('Cycle Number', fontsize=7)
    ax2.legend(fontsize=6, loc='lower left')
    ax2.tick_params(labelsize=6)

    fig.suptitle(f'B0005 SOH Prediction — Optimized {model_name}',
                 fontsize=8, fontweight='bold', y=1.01)
    return fig


def make_combined_figure(results, window_size, split_idx):
    """Full-page Nature-style combined figure."""
    fig = plt.figure(figsize=(7.48, 9.45))
    gs = gridspec.GridSpec(4, 3, hspace=0.50, wspace=0.38, height_ratios=[1, 1, 1, 0.55])

    labels = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h']

    # a-e: Full-cycle per model
    for i, model_name in enumerate(MODEL_ORDER):
        row, col = divmod(i, 3)
        ax = fig.add_subplot(gs[row, col])
        color = MODEL_COLORS[model_name]

        full_act = results[model_name]['full_targets'].flatten()
        full_pred = results[model_name]['full_preds'].flatten()
        cycles = np.arange(window_size + 1, len(full_act) + window_size + 1)
        div = split_idx + window_size

        ax.plot(cycles, full_act, color='#272727', lw=0.7, label='Actual', zorder=3)
        ax.plot(cycles, full_pred, color=color, lw=0.7, alpha=0.88, label=model_name, zorder=2)
        ax.axvline(x=div, color='#767676', ls='--', lw=0.5, alpha=0.6)

        mt = results[model_name]['metrics']['test']
        tstr = f"R2={mt['R2']:.3f}  RMSE={mt['RMSE']:.4f}"
        ax.text(0.97, 0.04, tstr, transform=ax.transAxes, fontsize=5.2,
                ha='right', va='bottom', color=color, fontweight='bold')

        add_panel_label(ax, labels[i], fontsize=8, x=-0.14)
        ax.set_ylabel('Capacity (A h)', fontsize=6.5)
        ax.set_xlabel('Cycle Number', fontsize=6.5)
        ax.legend(fontsize=5.5, loc='lower left')
        ax.tick_params(labelsize=5.5)

    # Hide empty
    ax_empty = fig.add_subplot(gs[1, 2])
    ax_empty.set_visible(False)

    # f: Test-set overlay
    ax_f = fig.add_subplot(gs[2, :2])
    test_start = split_idx + window_size + 1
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

    # g: RMSE & MAE bars
    ax_g = fig.add_subplot(gs[2, 2])
    x = np.arange(len(MODEL_ORDER))
    w = 0.35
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
    ax_g.set_xticks(x)
    ax_g.set_xticklabels(MODEL_ORDER, fontsize=5.5, rotation=15)
    ax_g.set_ylabel('Error (A h)', fontsize=7)
    ax_g.legend(fontsize=5.5, loc='upper left')
    ax_g.tick_params(labelsize=5.5)
    ax_g.set_title('Test Error', fontsize=7, fontweight='bold')

    # h: R2 bars
    ax_h = fig.add_subplot(gs[3, :])
    x = np.arange(len(MODEL_ORDER))
    w = 0.25
    train_r2 = [results[m]['metrics']['train']['R2'] for m in MODEL_ORDER]
    test_r2 = [results[m]['metrics']['test']['R2'] for m in MODEL_ORDER]
    full_r2 = [results[m]['metrics']['full']['R2'] for m in MODEL_ORDER]

    ax_h.bar(x - w, train_r2, w, color='#B4C0E4', edgecolor='white', linewidth=0.3, label='Train R2')
    ax_h.bar(x, test_r2, w, color='#484878', edgecolor='white', linewidth=0.3, label='Test R2')
    ax_h.bar(x + w, full_r2, w, color='#272727', edgecolor='white', linewidth=0.3, label='Full R2')

    for i, val in enumerate(test_r2):
        ax_h.text(i, max(0.02, val + 0.03), f'{val:.4f}', ha='center', va='bottom',
                  fontsize=6, fontweight='bold', color='#B64342')

    add_panel_label(ax_h, 'h', fontsize=8, x=-0.04)
    ax_h.set_xticks(x)
    ax_h.set_xticklabels(MODEL_ORDER, fontsize=7)
    ax_h.set_ylabel('R2 Score', fontsize=7)
    ax_h.legend(fontsize=6.5, ncol=3, loc='upper right')
    ax_h.tick_params(labelsize=6.5)
    ax_h.set_ylim(0, 1.08)
    ax_h.axhline(y=0.90, color='#B64342', ls=':', lw=0.8, alpha=0.6, label='Target 0.90')
    ax_h.set_title('R2 Score Comparison (Optimized Models)', fontsize=7, fontweight='bold')

    fig.suptitle('Battery SOH Prediction — Optimized Five-Model Comparison\n'
                 f'(B0005 Battery, Window={window_size}, 70/30 Split)',
                 fontsize=9, fontweight='bold', y=1.01)
    return fig


if __name__ == '__main__':
    main()
