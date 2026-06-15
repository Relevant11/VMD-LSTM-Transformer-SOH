"""
Regenerate 6 All_Batteries_Comparison figures from CSV data
with PPT-friendly styling — larger fonts, cleaner colors,
no grid lines, thicker strokes, presentation-optimized.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt
from pathlib import Path

# ═══════════════════════════════════════════════════════════
# PPT-FRIENDLY RCPARAMS — non-negotiable
# ═══════════════════════════════════════════════════════════
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial', 'DejaVu Sans', 'Helvetica', 'sans-serif']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['axes.unicode_minus'] = False  # prevent minus-sign glyph issues

plt.rcParams.update({
    'font.size':           14,
    'axes.titlesize':      18,
    'axes.labelsize':      16,
    'xtick.labelsize':     13,
    'ytick.labelsize':     13,
    'legend.fontsize':     13,
    'figure.dpi':          150,
    'savefig.dpi':         150,
    'axes.spines.top':     False,
    'axes.spines.right':   False,
    'axes.linewidth':      1.3,
    'xtick.major.width':   1.1,
    'ytick.major.width':   1.1,
    'xtick.major.size':    6,
    'ytick.major.size':    6,
    'lines.markeredgewidth': 0.8,
})

# ═══════════════════════════════════════════════════════════
# PPT COLOR PALETTE — professional, projection-friendly
# ═══════════════════════════════════════════════════════════
BATTERY_COLORS = {
    'B0005': '#2E75B6',   # PPT Blue
    'B0006': '#E15554',   # Coral Red
    'B0007': '#EC9714',   # Warm Amber
    'B0018': '#8E5FB5',   # Soft Purple
}

MARKER_STYLES = {
    'B0005': 'o',   # circle
    'B0006': 's',   # square
    'B0007': '^',   # triangle-up
    'B0018': 'D',   # diamond
}

# ═══════════════════════════════════════════════════════════
# HI METADATA
# ═══════════════════════════════════════════════════════════
HI_META = {
    'HI01': {'name': 'HI01: 等压升充电时间',            'ylabel': '等压升充电时间 (s)'},
    'HI06': {'name': 'HI06: 放电电压曲线面积',          'ylabel': '放电电压曲线面积 (V·s)'},
    'HI10': {'name': 'HI10: 欧姆内阻',                  'ylabel': '欧姆内阻 (Ω)'},
    'HI12': {'name': 'HI12: 放电到2.7V的时间',          'ylabel': '放电到2.7V的时间 (s)'},
    'HI14': {'name': 'HI14: 容量增量峰值',              'ylabel': '容量增量峰值 (Ah)'},
    'HI15': {'name': 'HI15: 放电最大温升速率',          'ylabel': '放电最大温升速率 (°C/s)'},
}

BATTERIES = ['B0005', 'B0006', 'B0007', 'B0018']

SRC_DIR = Path('E:/论文工作/Selected_HIs')
DST_DIR = Path('E:/论文工作/Selected_HIs_PPT')


def find_hi_csv(src_dir, hi_name):
    """Locate the CSV file and its parent folder for a given HI."""
    for folder in sorted(src_dir.iterdir()):
        if not folder.is_dir():
            continue
        if hi_name in folder.name:
            csv_files = sorted(folder.glob(f'{hi_name}_values.csv'))
            if csv_files:
                return csv_files[0], folder.name
    raise FileNotFoundError(f"No CSV found for {hi_name} in {src_dir}")


def load_hi_data(csv_path):
    """Load CSV and extract cleaned HI + SOH for all four batteries."""
    df = pd.read_csv(csv_path)
    # Remove BOM from column name if present
    df.columns = [c.strip().replace('﻿', '') for c in df.columns]

    data = {}
    for battery in BATTERIES:
        soh_col = f'{battery}_SOH'
        hi_cleaned_col = None
        for col in df.columns:
            if battery in col and col.endswith('_cleaned'):
                hi_cleaned_col = col
                break

        if hi_cleaned_col is None:
            raise KeyError(f"Cleaned HI column for {battery} not found in {csv_path}")

        mask = df[soh_col].notna() & df[hi_cleaned_col].notna()
        data[battery] = {
            'cycle':      df.loc[mask, 'Cycle'].values,
            'soh':        df.loc[mask, soh_col].values,
            'hi_cleaned': df.loc[mask, hi_cleaned_col].values,
        }
    return data


def pearson_r(x, y):
    """Compute Pearson correlation, returning NaN on failure."""
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan
    r, _ = stats.pearsonr(x[mask], y[mask])
    return r


def build_figure(data, pearson_dict, hi_name, hi_meta, out_path):
    """Create the two-panel PPT figure and save to out_path."""

    fig = plt.figure(figsize=(14, 5.5), facecolor='white')

    # GridSpec: left line chart wider than right bar chart
    gs = fig.add_gridspec(
        1, 2, width_ratios=[1.35, 1], wspace=0.30,
        left=0.08, right=0.97, top=0.84, bottom=0.17,
    )

    # ── LEFT PANEL: Line chart ──
    ax1 = fig.add_subplot(gs[0, 0])

    for battery in BATTERIES:
        d = data[battery]
        color = BATTERY_COLORS[battery]
        marker = MARKER_STYLES[battery]
        n_pts = len(d['cycle'])

        # marker every ~10-12 points so lines aren't cluttered
        markevery = max(1, n_pts // 14)

        ax1.plot(
            d['cycle'], d['hi_cleaned'],
            linewidth=3.0,
            color=color,
            alpha=0.92,
            marker=marker,
            markersize=8,
            markevery=markevery,
            markerfacecolor=color,
            markeredgecolor='white',
            markeredgewidth=0.7,
            label=battery,
            zorder=3,
        )

    ax1.set_xlabel('Cycle Number', fontweight='bold', fontsize=16, color='#2C3E50')
    ax1.set_ylabel(hi_meta['ylabel'], fontweight='bold', fontsize=16, color='#2C3E50')
    ax1.set_title(hi_meta['name'], fontweight='bold', fontsize=19,
                  color='#1A252F', pad=12)

    # Tidy axes
    ax1.tick_params(labelsize=12, colors='#444444')
    ax1.set_facecolor('white')
    ax1.grid(False)
    # Faint horizontal reference lines only
    ax1.yaxis.set_major_locator(plt.MaxNLocator(6))
    for spine_name in ['top', 'right']:
        ax1.spines[spine_name].set_visible(False)

    legend = ax1.legend(
        loc='upper left',
        frameon=True,
        fancybox=True,
        framealpha=0.92,
        edgecolor='#DDDDDD',
        facecolor='white',
        fontsize=12,
        ncol=2,
        handlelength=1.8,
        handletextpad=0.6,
    )

    # ── RIGHT PANEL: Bar chart ──
    ax2 = fig.add_subplot(gs[0, 1])

    r_vals = [abs(pearson_dict.get(b, np.nan)) for b in BATTERIES]
    bar_colors = [BATTERY_COLORS[b] for b in BATTERIES]

    bars = ax2.bar(
        BATTERIES, r_vals,
        color=bar_colors,
        width=0.52,
        edgecolor='white',
        linewidth=1.5,
        alpha=0.93,
        zorder=3,
    )

    # Value labels above bars
    ymax = max(r_vals)
    for bar, val in zip(bars, r_vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + ymax * 0.006,
            f'{val:.4f}',
            ha='center',
            va='bottom',
            fontsize=14,
            fontweight='bold',
            color='#2C3E50',
        )

    # y-axis: pad top for labels
    ax2.set_ylim(0, ymax * 1.10 if ymax > 0 else 1.05)
    ax2.set_ylabel('|Pearson r|', fontweight='bold', fontsize=16, color='#2C3E50')
    ax2.set_title(f'|r| with SOH — {hi_name}', fontweight='bold', fontsize=19,
                  color='#1A252F', pad=12)

    ax2.tick_params(labelsize=12, colors='#444444')
    ax2.set_facecolor('white')
    ax2.grid(False)
    for spine_name in ['top', 'right']:
        ax2.spines[spine_name].set_visible(False)

    # Soft horizontal guide lines on bar chart
    ax2.yaxis.set_major_locator(plt.MaxNLocator(5))
    for ytick_val in ax2.get_yticks():
        ax2.axhline(y=ytick_val, color='#E8E8E8', linewidth=0.6, zorder=0)

    # ── SAVE ──
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_path,
        format='svg',
        bbox_inches='tight',
        facecolor='white',
        edgecolor='none',
        pad_inches=0.3,
    )
    plt.close(fig)
    return out_path


# ═══════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════
def main():
    print('=' * 64)
    print('  Regenerating 6 HI figures → PPT-friendly style')
    print('=' * 64)

    DST_DIR.mkdir(parents=True, exist_ok=True)

    for hi_name in list(HI_META.keys()):
        meta = HI_META[hi_name]
        print(f'\n▸ {hi_name}  ({meta["name"]})')

        # Locate CSV
        csv_path, folder_name = find_hi_csv(SRC_DIR, hi_name)
        print(f'  CSV:  {csv_path}')

        # Load
        data = load_hi_data(csv_path)

        # Compute Pearson r
        pearson = {}
        for battery in BATTERIES:
            r = pearson_r(data[battery]['hi_cleaned'], data[battery]['soh'])
            pearson[battery] = r
            print(f'  {battery}:  r = {r:+.4f}')

        # Build & save
        out_path = DST_DIR / folder_name / f'{hi_name}_All_Batteries_Comparison.svg'
        build_figure(data, pearson, hi_name, meta, out_path)

    print(f'\n{"=" * 64}')
    print(f'  ✓  All 6 figures saved to:\n     {DST_DIR.resolve()}')
    print(f'{"=" * 64}')


if __name__ == '__main__':
    main()
