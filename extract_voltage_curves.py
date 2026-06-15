#!/usr/bin/env python3
"""
NASA Battery Dataset — Voltage Curves (Nature-figure standard)
Scientific preprocessing: OCV trim + B0006 window extension + DOD% normalization.
"""

import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.ticker import MultipleLocator
import os, warnings
warnings.filterwarnings('ignore')

DATA_DIR   = 'e:/论文工作/NASA_Battery_Dataset'
OUTPUT_DIR = 'e:/论文工作/Voltage_Curves'
BATTERIES  = ['B0005', 'B0006', 'B0007', 'B0018']
DPI        = 600
CYCLE_STEP = 25

# ── Nature-figure PALETTE ──────────────────────────────────
BLUE_MAIN   = '#0F4D92'
BLUE_LIGHT  = '#8AB0DE'
RED_STRONG  = '#B64342'
TEAL        = '#42949E'
GOLD        = '#D4A030'
GREY_BG     = '#CFCECE'
GREY_DARK   = '#4D4D4D'

# Charge aging: blue gradient
CHG_GRAD = ['#0F4D92', '#2765A5', '#437DB9', '#6496CC', '#8AB0DE', '#B2CAEB', '#D3E2F4', '#EAF2FA']
# Discharge aging: teal→gold gradient
DIS_GRAD = ['#1A6B6B', '#2E8B8B', '#4DA8A8', '#78C0C0', '#A3D8D8', '#C8E8E0', '#E8F4EC', '#F5F0E0']


# ═══════════════════════════════════════════════════════════
# Publication style (nature-figure API)
# ═══════════════════════════════════════════════════════════
def apply_pub_style(font_size=8, axes_lw=0.8):
    rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'svg.fonttype': 'none',
        'font.size': font_size,
        'axes.titlesize': font_size + 2,
        'axes.labelsize': font_size + 1,
        'legend.fontsize': font_size - 1.5,
        'xtick.labelsize': font_size - 1,
        'ytick.labelsize': font_size - 1,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.linewidth': axes_lw,
        'legend.frameon': False,
        'figure.dpi': 150,
        'savefig.dpi': DPI,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.06,
        'xtick.direction': 'out',
        'ytick.direction': 'out',
        'xtick.major.size': 3,
        'ytick.major.size': 3,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
    })


def add_label(ax, s, x=-0.08, y=1.02, fs=10):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=fs, fontweight='bold', va='bottom')


def savefigs(fig, stem):
    fig.savefig(f'{stem}.svg', bbox_inches='tight')
    fig.savefig(f'{stem}.png', dpi=DPI, bbox_inches='tight')
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
# Data loading — with scientific preprocessing
# ═══════════════════════════════════════════════════════════
def load_battery(filepath):
    """
    Load raw cycles. Three preprocessing steps:
    1. OCV trim: remove pre-load dead time (|I|<0.5A at start)
    2. Window extension: if discharge fills recording window,
       append recovery voltage from next cycle's first OCV point
    3. Keep post-discharge recovery tail (natural voltage rebound)
    """
    mat = sio.loadmat(filepath, simplify_cells=False)
    key = [k for k in mat.keys() if not k.startswith('__')][0]
    cycles_raw = mat[key]['cycle'][0, 0]

    # Full index of all cycle types
    all_idx = []
    for i in range(cycles_raw.shape[1]):
        ct = str(cycles_raw[0, i]['type'][0]).strip() if cycles_raw[0, i]['type'].size > 0 else ''
        all_idx.append((i, ct))

    chg, dis = [], []
    for pos, (ci, ct) in enumerate(all_idx):
        if ct not in ('charge', 'discharge'):
            continue
        d = cycles_raw[0, ci]['data'][0, 0]
        t  = np.array(d['Time']).flatten().astype(np.float64)
        v  = np.array(d['Voltage_measured']).flatten().astype(np.float64)
        cur = np.array(d['Current_measured']).flatten().astype(np.float64)

        if len(t) == 0:
            (chg if ct == 'charge' else dis).append({'time': t, 'voltage': v, 'current': cur})
            continue

        # Normalize time
        t = t - t[0]

        # ── Step 1: Trim OCV pre-load ──
        load_on = np.where(np.abs(cur) > 0.5)[0]
        if len(load_on) > 0:
            start = load_on[0]
            if start > 0:
                t, v, cur = t[start:] - t[start], v[start:], cur[start:]

        # ── Step 2: Extend recording window for truncated discharges ──
        if ct == 'discharge' and len(cur) > 0 and np.abs(cur[-1]) > 0.5:
            # Discharge still active at end → borrow recovery from next cycle
            for nxt in range(pos + 1, len(all_idx)):
                nct = all_idx[nxt][1]
                if nct in ('charge', 'discharge'):
                    try:
                        nc = cycles_raw[0, all_idx[nxt][0]]['data'][0, 0]
                        if 'Voltage_measured' in nc.dtype.names:
                            nv = np.array(nc['Voltage_measured']).flatten().astype(np.float64)
                            if len(nv) > 0 and not np.isnan(nv[0]):
                                t = np.append(t, t[-1] + 30.0)
                                v = np.append(v, nv[0])
                                cur = np.append(cur, 0.0)
                    except:
                        pass
                    break

        (chg if ct == 'charge' else dis).append({'time': t, 'voltage': v, 'current': cur})
    return chg, dis


def soh_from_discharge(d):
    """SOH = discharge capacity / 2.0 Ah."""
    v, t, cur = d['voltage'], d['time'], d['current']
    cutoff = np.where(v < 2.7)[0]
    end = cutoff[0] + 1 if len(cutoff) else len(v)
    return -np.trapz(cur[:end], t[:end]) / 7200.0


def dod_pct(d):
    """Depth of Discharge (%) for a discharge curve."""
    q = np.insert(np.cumsum(np.abs(d['current'][:-1]) * np.diff(d['time'])) / 3600.0, 0, 0.0)
    return q / q[-1] * 100.0 if q[-1] > 0 else q * 0


def soc_pct(ch):
    """State of Charge (%) for a charge curve."""
    q = np.insert(np.cumsum(np.abs(ch['current'][:-1]) * np.diff(ch['time'])) / 3600.0, 0, 0.0)
    return q / q[-1] * 100.0 if q[-1] > 0 else q * 0


# ═══════════════════════════════════════════════════════════
# Single-battery plots (V vs Time, grey bg + aging gradient)
# ═══════════════════════════════════════════════════════════
def plot_single_charge(chg, dis, bname, save_dir):
    n = len(chg)
    pick = list(range(0, n, CYCLE_STEP))
    if pick[-1] != n - 1:
        pick.append(n - 1)
    pick = sorted(set(pick))

    soh = []
    for i in range(n):
        soh.append(soh_from_discharge(dis[i]) if i < len(dis) else np.nan)

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    # Grey background: all cycles
    for ci in range(0, n, 3):
        ax.plot(chg[ci]['time'] / 60, chg[ci]['voltage'],
                color=GREY_BG, lw=0.2, alpha=0.50, zorder=0)

    # Aging gradient: selected cycles
    for pi, ci in enumerate(pick):
        frac = pi / max(1, len(pick) - 1)
        color = CHG_GRAD[int(frac * (len(CHG_GRAD) - 1))]
        lw = 0.9 + 1.1 * frac
        ax.plot(chg[ci]['time'] / 60, chg[ci]['voltage'], color=color, lw=lw, alpha=0.92,
                label=f'#{ci+1}  SOH={soh[ci]:.3f}' if not np.isnan(soh[ci]) else f'#{ci+1}',
                zorder=2 + pi)

    ax.set_xlabel('Time (min)'); ax.set_ylabel('Voltage (V)')
    ax.set_title(f'{bname}  —  Charge Voltage Profile', fontweight='bold', color=BLUE_MAIN)
    ax.set_xlim(left=-2, right=chg[-1]['time'][-1] / 60 + 8)
    ax.set_ylim(3.45, 4.35)
    ax.xaxis.set_major_locator(MultipleLocator(30))
    ax.yaxis.set_major_locator(MultipleLocator(0.2))
    ax.legend(fontsize=6, loc='lower right', ncol=3, handlelength=1.2, handletextpad=0.4)

    plt.tight_layout(pad=0.8)
    savefigs(fig, os.path.join(save_dir, f'{bname}_Charge_Curve'))


def plot_single_discharge(chg, dis, bname, save_dir):
    n = len(dis)
    pick = list(range(0, n, CYCLE_STEP))
    if pick[-1] != n - 1:
        pick.append(n - 1)
    pick = sorted(set(pick))

    soh = [soh_from_discharge(d) for d in dis]

    fig, ax = plt.subplots(figsize=(5.5, 4.0))

    for di in range(0, n, 3):
        ax.plot(dis[di]['time'] / 60, dis[di]['voltage'],
                color=GREY_BG, lw=0.2, alpha=0.50, zorder=0)

    for pi, ci in enumerate(pick):
        frac = pi / max(1, len(pick) - 1)
        color = DIS_GRAD[int(frac * (len(DIS_GRAD) - 1))]
        lw = 0.9 + 1.1 * frac
        ax.plot(dis[ci]['time'] / 60, dis[ci]['voltage'], color=color, lw=lw, alpha=0.92,
                label=f'#{ci+1}  SOH={soh[ci]:.3f}', zorder=2 + pi)

    ax.set_xlabel('Time (min)'); ax.set_ylabel('Voltage (V)')
    ax.set_title(f'{bname}  —  Discharge Voltage Profile', fontweight='bold', color=TEAL)
    ax.set_xlim(left=-2, right=dis[-1]['time'][-1] / 60 + 5)
    ax.set_ylim(2.35, 4.30)
    ax.xaxis.set_major_locator(MultipleLocator(15))
    ax.yaxis.set_major_locator(MultipleLocator(0.3))
    ax.legend(fontsize=6, loc='lower left', ncol=3, handlelength=1.2, handletextpad=0.4)

    plt.tight_layout(pad=0.8)
    savefigs(fig, os.path.join(save_dir, f'{bname}_Discharge_Curve'))


# ═══════════════════════════════════════════════════════════
# 4×2 Combined figure — V vs DOD%/SOC% normalized
# ═══════════════════════════════════════════════════════════
def plot_combined(all_chg, all_dis):
    """Quantitative grid: 4 batteries × (charge SOC% | discharge DOD%)."""
    fig, axes = plt.subplots(4, 2, figsize=(7.2, 10.0))
    bat_names = list(all_chg.keys())
    stages = ['Fresh', 'Early', 'Mid', 'Late', 'End']

    for b, bname in enumerate(bat_names):
        chg_list, dis_list = all_chg[bname], all_dis[bname]

        # ── Charge: V vs SOC% ──
        ax = axes[b, 0]
        n = len(chg_list)
        picks = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        for i, ci in enumerate(picks):
            ci = min(ci, n - 1)
            soc = soc_pct(chg_list[ci])
            ax.plot(soc, chg_list[ci]['voltage'],
                    color=CHG_GRAD[int(i / 4 * 7)], lw=0.9 + 0.55 * i,
                    label=f'{stages[i]} (C{ci+1})')
        ax.set_xlabel('State of Charge (%)'); ax.set_ylabel('Voltage (V)')
        ax.set_xlim(0, 100); ax.set_ylim(3.45, 4.35)
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.yaxis.set_major_locator(MultipleLocator(0.2))
        ax.legend(fontsize=5.5, loc='lower right', ncol=2, handlelength=1.0, handletextpad=0.4)
        add_label(ax, f'({chr(97+2*b)})', x=-0.10, fs=9)
        ax.set_title(f'{bname}  —  Charge', fontweight='bold', loc='left', fontsize=9, color=BLUE_MAIN)

        # ── Discharge: V vs DOD% ──
        ax = axes[b, 1]
        n = len(dis_list)
        for i, ci in enumerate(picks):
            ci = min(ci, n - 1)
            dod = dod_pct(dis_list[ci])
            ax.plot(dod, dis_list[ci]['voltage'],
                    color=DIS_GRAD[int(i / 4 * 7)], lw=0.9 + 0.55 * i,
                    label=f'{stages[i]} (C{ci+1})')
        ax.set_xlabel('Depth of Discharge (%)'); ax.set_ylabel('Voltage (V)')
        ax.set_xlim(0, 100); ax.set_ylim(2.35, 4.30)
        ax.xaxis.set_major_locator(MultipleLocator(25))
        ax.yaxis.set_major_locator(MultipleLocator(0.3))
        ax.legend(fontsize=5.5, loc='lower left', ncol=2, handlelength=1.0, handletextpad=0.4)
        add_label(ax, f'({chr(97+2*b+1)})', x=-0.10, fs=9)
        ax.set_title(f'{bname}  —  Discharge', fontweight='bold', loc='left', fontsize=9, color=TEAL)

    fig.suptitle('Li-ion Battery Aging  ·  V vs SOC / DOD',
                 fontsize=11, fontweight='bold', x=0.50, y=1.004)
    plt.tight_layout(pad=1.2)
    savefigs(fig, os.path.join(OUTPUT_DIR, 'Fig_Voltage_Curves_Combined'))


# ═══════════════════════════════════════════════════════════
# First-vs-Last comparison — V vs Time, recovery visible
# ═══════════════════════════════════════════════════════════
def plot_first_last(all_chg, all_dis):
    """2×4: first vs last cycle. V vs Time preserves recovery tails."""
    fig, axes = plt.subplots(2, 4, figsize=(10, 5.2))
    bat_names = list(all_chg.keys())

    for b, bname in enumerate(bat_names):
        chg_list, dis_list = all_chg[bname], all_dis[bname]

        ax = axes[0, b]
        ax.plot(chg_list[0]['time'] / 60, chg_list[0]['voltage'],
                BLUE_MAIN, lw=1.5, label='Cycle 1')
        ax.plot(chg_list[-1]['time'] / 60, chg_list[-1]['voltage'],
                RED_STRONG, lw=1.5, label=f'Cycle {len(chg_list)}')
        ax.set_xlabel('Time (min)'); ax.set_ylabel('Voltage (V)')
        ax.set_title(f'{bname}  —  Charge', fontweight='bold', fontsize=9, color=BLUE_MAIN)
        ax.legend(fontsize=6.5, loc='lower right', handlelength=1.2)
        ax.set_xlim(left=0); ax.set_ylim(3.45, 4.35)

        ax = axes[1, b]
        ax.plot(dis_list[0]['time'] / 60, dis_list[0]['voltage'],
                TEAL, lw=1.5, label='Cycle 1')
        ax.plot(dis_list[-1]['time'] / 60, dis_list[-1]['voltage'],
                GOLD, lw=1.5, label=f'Cycle {len(dis_list)}')
        ax.set_xlabel('Time (min)'); ax.set_ylabel('Voltage (V)')
        ax.set_title(f'{bname}  —  Discharge', fontweight='bold', fontsize=9, color=TEAL)
        ax.legend(fontsize=6.5, loc='lower left', handlelength=1.2)
        ax.set_xlim(left=0); ax.set_ylim(2.35, 4.30)

    fig.suptitle('Aging Shift  ·  First vs Last Cycle', fontsize=11, fontweight='bold', x=0.50, y=1.01)
    plt.tight_layout(pad=1.0)
    savefigs(fig, os.path.join(OUTPUT_DIR, 'Fig_First_vs_Last_Comparison'))


# ═══════════════════════════════════════════════════════════
def main():
    apply_pub_style()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_chg, all_dis = {}, {}
    for bname in BATTERIES:
        print(f'Processing {bname}...')
        chg, dis = load_battery(os.path.join(DATA_DIR, f'{bname}.mat'))
        n = min(len(chg), len(dis))
        chg, dis = chg[:n], dis[:n]
        d0 = dis[0]
        has_rec = len(d0['voltage']) > 2 and d0['voltage'][-1] > d0['voltage'][-3]
        dur = d0['time'][-1] / 60
        rec = 'YES' if has_rec else 'NO'
        print(f'  Pairs: {n}  |  1st dis: dur={dur:.1f}min  recovery={rec}')
        all_chg[bname], all_dis[bname] = chg, dis

        bat_dir = os.path.join(OUTPUT_DIR, bname)
        os.makedirs(bat_dir, exist_ok=True)
        plot_single_charge(chg, dis, bname, bat_dir)
        plot_single_discharge(chg, dis, bname, bat_dir)

    print('Combined figures...')
    plot_combined(all_chg, all_dis)
    plot_first_last(all_chg, all_dis)
    print(f'Done — {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
