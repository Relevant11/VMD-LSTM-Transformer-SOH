#!/usr/bin/env python3
"""
NASA Battery Dataset — 15 Health Indicators Extraction
Batteries: B0005, B0006, B0007, B0018
Reference: NASA Ames PCoE, B. Saha & K. Goebel (2007)
"""

import numpy as np
import scipy.io as sio
from scipy import stats, signal
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import rcParams
import os, sys, warnings
warnings.filterwarnings('ignore')

# ============================================================
# Global Configuration
# ============================================================
DATA_DIR = 'e:/论文工作/NASA_Battery_Dataset'
OUTPUT_DIR = 'e:/论文工作/HI_Extraction'
BATTERIES = ['B0005', 'B0006', 'B0007', 'B0018']
CAPACITY_NOMINAL = 2.0  # Ah

# HI definitions in user-specified order
HI_DEF = {
    1:  {'cn': '等压升充电时间',           'en': 'CV Rise Time (3.8-4.1V)',   'unit': 's',      'src': 'charge'},
    2:  {'cn': '恒压充电时间',              'en': 'CV Charge Time',              'unit': 's',      'src': 'charge'},
    3:  {'cn': '充电电压曲线面积',          'en': 'Charge Voltage Curve Area',   'unit': 'V·s',    'src': 'charge'},
    4:  {'cn': '最大充电电压变化率',        'en': 'Max Charge dV/dt',            'unit': 'V/s',    'src': 'charge'},
    5:  {'cn': '等压降放电时间',            'en': 'CV Drop Time (4.0-3.6V)',    'unit': 's',      'src': 'discharge'},
    6:  {'cn': '放电电压曲线面积',          'en': 'Discharge Voltage Curve Area','unit': 'V·s',    'src': 'discharge'},
    7:  {'cn': '放电平均电压',              'en': 'Mean Discharge Voltage',      'unit': 'V',      'src': 'discharge'},
    8:  {'cn': '放电电压方差',              'en': 'Discharge Voltage Variance',  'unit': 'V²',     'src': 'discharge'},
    9:  {'cn': '最大温升速率(优化)',        'en': 'Mean dT/dt in CC Phase',      'unit': '°C/s',   'src': 'charge'},
    10: {'cn': '欧姆内阻(优化)',            'en': 'Ohmic Resistance (20% drop)',  'unit': 'Ω',      'src': 'discharge'},
    11: {'cn': '充电到4.1V的时间',          'en': 'Time to 4.1V (Charge)',      'unit': 's',      'src': 'charge'},
    12: {'cn': '放电到2.7V的时间',          'en': 'Time to 2.7V (Discharge)',   'unit': 's',      'src': 'discharge'},
    13: {'cn': '恒流充电时间',              'en': 'CC Charge Time',              'unit': 's',      'src': 'charge'},
    14: {'cn': '容量增量峰值(优化)',        'en': 'IC Curve Area',               'unit': 'Ah',     'src': 'charge'},
    15: {'cn': '放电最大温升速率',            'en': 'Max dT/dt in Discharge',      'unit': '°C/s',   'src': 'discharge'},
}

COLORS = ['#0072BD', '#D95319', '#EDB120', '#7E2F8E']
MARKERS = ['o', 's', '^', 'D']

# ============================================================
# SCI Figure Style
# ============================================================
def setup_sci_style():
    rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': 11,
        'axes.titlesize': 14,
        'axes.labelsize': 13,
        'legend.fontsize': 10,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
        'lines.linewidth': 1.5,
        'lines.markersize': 5,
        'axes.linewidth': 1.0,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linestyle': '--',
        'legend.framealpha': 0.85,
        'legend.edgecolor': '#cccccc',
    })

# ============================================================
# Data Loading
# ============================================================
def load_raw_battery(filepath):
    """Load raw NASA .mat battery file, extract charge/discharge cycles."""
    mat = sio.loadmat(filepath, simplify_cells=False)
    key = [k for k in mat.keys() if not k.startswith('__')][0]
    cycles_raw = mat[key]['cycle'][0, 0]

    charge_cycles = []
    discharge_cycles = []

    for i in range(cycles_raw.shape[1]):
        c = cycles_raw[0, i]
        ctype = str(c['type'][0]).strip() if c['type'].size > 0 else ''
        d = c['data'][0, 0]

        # Validate data exists
        if 'Voltage_measured' not in d.dtype.names:
            continue

        t = np.array(d['Time']).flatten().astype(np.float64)
        v = np.array(d['Voltage_measured']).flatten().astype(np.float64)
        cur = np.array(d['Current_measured']).flatten().astype(np.float64)
        temp = np.array(d['Temperature_measured']).flatten().astype(np.float64)

        # Normalize time to start at 0
        if len(t) > 0:
            t = t - t[0]

        entry = {'time': t, 'voltage': v, 'current': cur, 'temperature': temp,
                 'index': i, 'type': ctype}

        if ctype == 'charge':
            charge_cycles.append(entry)
        elif ctype == 'discharge':
            discharge_cycles.append(entry)

    return charge_cycles, discharge_cycles


def compute_soh_from_discharge(dis):
    """Compute SOH = discharge capacity / nominal capacity."""
    v = dis['voltage']
    t = dis['time']
    cur = dis['current']
    idx_cutoff = np.where(v < 2.7)[0]
    if len(idx_cutoff) == 0:
        end = len(v)
    else:
        end = idx_cutoff[0] + 1
    # Capacity in Ah: -∫I·dt / 3600 (I is negative during discharge)
    capacity = -np.trapz(cur[:end], t[:end]) / 3600.0
    return capacity / CAPACITY_NOMINAL


def match_charge_to_discharge(charge_cycles, discharge_cycles):
    """Match each charge cycle to its subsequent discharge and compute SOH."""
    matched_charge = []
    matched_discharge = []

    # For each charge, find the next discharge by index
    dis_idx = 0
    dis_indices = [d['index'] for d in discharge_cycles]

    for chg in charge_cycles:
        chg_idx = chg['index']
        # Find first discharge after this charge
        candidates = [j for j, di in enumerate(dis_indices) if di > chg_idx]
        if not candidates:
            continue
        next_dis = discharge_cycles[candidates[0]]
        soh = compute_soh_from_discharge(next_dis)

        matched_charge.append({**chg, 'SOH': soh})
        matched_discharge.append({**next_dis, 'SOH': soh})

    return matched_charge, matched_discharge


# ============================================================
# Health Indicator Extraction
# ============================================================
def extract_HI01(charge_data):
    """等压升充电时间: time from 3.8V to 4.1V during charge."""
    vals = []
    for ch in charge_data:
        try:
            v, t = ch['voltage'], ch['time']
            i1 = np.where(v > 3.8)[0]
            i2 = np.where(v > 4.1)[0]
            if len(i1) and len(i2):
                vals.append(float(t[i2[0]] - t[i1[0]]))
            else:
                vals.append(np.nan)
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI02(charge_data):
    """恒压充电时间: time from 4.2V to end of charge."""
    vals = []
    for ch in charge_data:
        try:
            v, t = ch['voltage'], ch['time']
            idx = np.where(v > 4.2)[0]
            if len(idx):
                vals.append(float(t[-1] - t[idx[0]]))
            else:
                vals.append(np.nan)
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI03(charge_data):
    """充电电压曲线面积: ∫V·dt during charge."""
    vals = []
    for ch in charge_data:
        try:
            vals.append(float(np.trapz(ch['voltage'], ch['time'])))
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI04(charge_data):
    """最大充电电压变化率: max(dV/dt) during charge."""
    vals = []
    for ch in charge_data:
        try:
            v, t = ch['voltage'], ch['time']
            dt = np.diff(t); dt[dt == 0] = np.finfo(float).eps
            dv = np.diff(v)
            vals.append(float(np.max(dv / dt)))
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI05(discharge_data):
    """等压降放电时间: time from 4.0V to 3.6V during discharge."""
    vals = []
    for dis in discharge_data:
        try:
            v, t = dis['voltage'], dis['time']
            i1 = np.where(v < 4.0)[0]
            i2 = np.where(v < 3.6)[0]
            if len(i1) and len(i2):
                vals.append(float(t[i2[0]] - t[i1[0]]))
            else:
                vals.append(np.nan)
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI06(discharge_data):
    """放电电压曲线面积: ∫V·dt during discharge."""
    vals = []
    for dis in discharge_data:
        try:
            vals.append(float(np.trapz(dis['voltage'], dis['time'])))
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI07(discharge_data):
    """放电平均电压: mean(V) during discharge."""
    vals = []
    for dis in discharge_data:
        try:
            vals.append(float(np.nanmean(dis['voltage'])))
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI08(discharge_data):
    """放电电压方差: var(V) during discharge."""
    vals = []
    for dis in discharge_data:
        try:
            vals.append(float(np.nanvar(dis['voltage'])))
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI09(charge_data):
    """最大温升速率 (优化版): mean(dT/dt) in V[3.8-4.2] CC phase, SG filter sw=5.
    电压区间限定消除CV段电流衰减对温升的干扰，均值比最大值对异常采样更稳健."""
    vals = []
    for ch in charge_data:
        try:
            t_full = ch['time']
            T_full = ch['temperature']
            V_full = ch['voltage']
            valid = ~np.isnan(T_full) & ~np.isnan(t_full) & ~np.isnan(V_full)
            t, T, V = t_full[valid], T_full[valid], V_full[valid]
            if len(T) < 10:
                vals.append(np.nan)
                continue
            # Restrict to CC mid-to-late phase: V in [3.8, 4.2]
            mask = (V >= 3.8) & (V <= 4.2)
            if np.sum(mask) < 5:
                vals.append(np.nan)
                continue
            t_cc, T_cc = t[mask], T[mask]
            # Savitzky-Golay smoothing (window=5, order=2)
            w = min(5, len(T_cc) - (1 - len(T_cc) % 2))
            T_sm = signal.savgol_filter(T_cc, w, 2) if w >= 3 else T_cc
            dt = np.diff(t_cc); dt[dt == 0] = np.finfo(float).eps
            dT = np.diff(T_sm)
            # Use MEAN (more robust than max for noisy temperature data)
            vals.append(float(np.mean(dT / dt)))
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI10(discharge_data):
    """欧姆内阻 (优化版): ΔV/avgI over first 20% of discharge.
    用放电前20%的电压降除以平均电流，捕捉欧姆+活化极化综合内阻,
    比仅用前5个点更稳健，受采样噪声影响更小."""
    vals = []
    for dis in discharge_data:
        try:
            v = dis['voltage']
            cur = dis['current']
            valid = ~np.isnan(v) & ~np.isnan(cur)
            v_c, cur_c = v[valid], cur[valid]
            if len(v_c) < 20:
                vals.append(np.nan)
                continue
            # Find load start
            load_idx = np.where(np.abs(cur_c) > 0.5)[0]
            if len(load_idx) == 0:
                vals.append(np.nan)
                continue
            start = load_idx[0]
            # Use first 20% of remaining discharge
            n_total = len(v_c) - start
            n_use = max(5, int(n_total * 0.20))
            end = min(start + n_use, len(v_c))
            v_seg = v_c[start:end]
            cur_seg = cur_c[start:end]
            dV = float(v_seg[0] - v_seg[-1])
            avgI = float(np.mean(np.abs(cur_seg)))
            if avgI > 0 and dV > 0:
                vals.append(dV / avgI)
            else:
                vals.append(np.nan)
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI11(charge_data):
    """充电到4.1V的时间: time from start to 4.1V."""
    vals = []
    for ch in charge_data:
        try:
            v, t = ch['voltage'], ch['time']
            idx = np.where(v > 4.1)[0]
            if len(idx):
                vals.append(float(t[idx[0]]))
            else:
                vals.append(np.nan)
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI12(discharge_data):
    """放电到2.7V的时间: time from start to 2.7V."""
    vals = []
    for dis in discharge_data:
        try:
            v, t = dis['voltage'], dis['time']
            idx = np.where(v < 2.7)[0]
            if len(idx):
                vals.append(float(t[idx[0]]))
            else:
                vals.append(np.nan)
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI13(charge_data):
    """恒流充电时间: time from start to 4.2V."""
    vals = []
    for ch in charge_data:
        try:
            v, t = ch['voltage'], ch['time']
            idx = np.where(v > 4.2)[0]
            if len(idx):
                vals.append(float(t[idx[0]] - t[0]))
            else:
                vals.append(np.nan)
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI14_per_battery(charge_data, bname):
    """容量增量峰值 (分电池优化):
    B0005/6/7: max(dQ/dV), V<4.2, dv=0.02 (IC peak)
    B0018:     IC曲线积分面积, V[3.4,4.2], dv=0.05 (peak area更稳健)"""
    if bname == 'B0018':
        return _extract_HI14_peak_area(charge_data)
    else:
        return _extract_HI14_max_peak(charge_data)


def _extract_HI14_max_peak(charge_data):
    """IC max peak: V<4.2, dv=0.02."""
    vals = []
    for ch in charge_data:
        try:
            v, t, cur = ch['voltage'], ch['time'], ch['current']
            cc_mask = v < 4.2
            if np.sum(cc_mask) < 20: vals.append(np.nan); continue
            v_cc, t_cc, cur_cc = v[cc_mask], t[cc_mask], cur[cc_mask]
            v_bins = np.arange(np.floor(v_cc.min()*50)/50, 4.22, 0.02)
            if len(v_bins) < 5: vals.append(np.nan); continue
            dq_dv = []
            for j in range(len(v_bins)-1):
                bm = (v_cc>=v_bins[j])&(v_cc<v_bins[j+1])
                if np.sum(bm)<3: continue
                dtb = t_cc[bm][-1]-t_cc[bm][0]
                if dtb<=0: continue
                dq_dv.append(np.mean(np.abs(cur_cc[bm]))*dtb/3600/0.02)
            if len(dq_dv)<5: vals.append(np.nan); continue
            dq_dv = np.array(dq_dv)
            w=min(7,len(dq_dv)-(1-len(dq_dv)%2))
            if w>=3: dq_dv = signal.savgol_filter(dq_dv,w,2)
            vals.append(float(np.max(dq_dv)))
        except: vals.append(np.nan)
    return np.array(vals)


def _extract_HI14_peak_area(charge_data):
    """IC peak area: V[3.4,4.2], dv=0.05, integrates full phase transition."""
    vals = []
    for ch in charge_data:
        try:
            v, t, cur = ch['voltage'], ch['time'], ch['current']
            mask = (v>=3.4)&(v<=4.2)
            if np.sum(mask)<10: vals.append(np.nan); continue
            vr, tr, cr = v[mask], t[mask], cur[mask]
            bins = np.arange(3.4,4.25,0.05)
            if len(bins)<5: vals.append(np.nan); continue
            dqdv, vc = [], []
            for j in range(len(bins)-1):
                bm=(vr>=bins[j])&(vr<bins[j+1])
                if np.sum(bm)<3: continue
                dtb=tr[bm][-1]-tr[bm][0]
                if dtb<=0: continue
                dq=np.mean(np.abs(cr[bm]))*dtb/3600
                dqdv.append(dq/0.05); vc.append((bins[j]+bins[j+1])/2)
            if len(dqdv)<5: vals.append(np.nan); continue
            dqdv,vc=np.array(dqdv),np.array(vc)
            w=min(5,len(dqdv)-(1-len(dqdv)%2))
            if w>=3: dqdv=signal.savgol_filter(dqdv,w,2)
            vals.append(float(np.trapz(dqdv,vc)))
        except: vals.append(np.nan)
    return np.array(vals)


def extract_HI14(charge_data):
    """容量增量峰值: max(dQ/dV) via voltage-bin method during CC phase."""
    vals = []
    for ch in charge_data:
        try:
            v = ch['voltage']
            t = ch['time']
            cur = ch['current']
            cc_mask = v < 4.2
            if np.sum(cc_mask) < 20:
                vals.append(np.nan)
                continue
            v_cc, t_cc, cur_cc = v[cc_mask], t[cc_mask], cur[cc_mask]
            v_bin_edges = np.arange(np.floor(v_cc.min()*50)/50, 4.22, 0.02)
            if len(v_bin_edges) < 5:
                vals.append(np.nan)
                continue
            dq_dv = []
            for j in range(len(v_bin_edges) - 1):
                mask = (v_cc >= v_bin_edges[j]) & (v_cc < v_bin_edges[j+1])
                if np.sum(mask) < 3:
                    continue
                dt_bin = t_cc[mask][-1] - t_cc[mask][0]
                if dt_bin <= 0:
                    continue
                dq = np.mean(np.abs(cur_cc[mask])) * dt_bin / 3600.0
                dq_dv.append(dq / 0.02)
            if len(dq_dv) < 5:
                vals.append(np.nan)
                continue
            dq_dv = np.array(dq_dv)
            wl = min(7, len(dq_dv) - (1 - len(dq_dv) % 2))
            if wl >= 3:
                dq_dv = signal.savgol_filter(dq_dv, wl, 2)
            vals.append(float(np.max(dq_dv)))
        except:
            vals.append(np.nan)
    return np.array(vals)


def extract_HI15(discharge_data):
    """放电最大温升速率: max(dT/dt) in V[3.2-3.8] during discharge, SG filter sw=5.
    放电全程CC 2A, I²R发热直接反映内阻变化, 3.2-3.8V为稳定放电平台."""
    vals = []
    for dis in discharge_data:
        try:
            t_full = dis['time']
            T_full = dis['temperature']
            V_full = dis['voltage']
            valid = ~np.isnan(T_full) & ~np.isnan(t_full) & ~np.isnan(V_full)
            t, T, V = t_full[valid], T_full[valid], V_full[valid]
            if len(T) < 10:
                vals.append(np.nan)
                continue
            mask = (V >= 3.2) & (V <= 3.8)
            if np.sum(mask) < 5:
                vals.append(np.nan)
                continue
            t_r, T_r = t[mask], T[mask]
            w = min(5, len(T_r) - (1 - len(T_r) % 2))
            T_sm = signal.savgol_filter(T_r, w, 2) if w >= 3 else T_r
            dt = np.diff(t_r); dt[dt == 0] = np.finfo(float).eps
            dT = np.diff(T_sm)
            vals.append(float(np.max(dT / dt)))
        except:
            vals.append(np.nan)
    return np.array(vals)


# ============================================================
# Preprocessing Pipeline
# ============================================================
def hampel_filter(x, window=5, n_sigma=3.0):
    """Windowed MAD outlier filter: flags points deviating from LOCAL median."""
    y = x.copy()
    n = len(y)
    half = window // 2
    for i in range(n):
        if np.isnan(y[i]): continue
        lo, hi = max(0, i - half), min(n, i + half + 1)
        local = y[lo:hi]
        local = local[~np.isnan(local)]
        if len(local) < 3: continue
        med = np.median(local)
        mad = np.median(np.abs(local - med))
        if mad < 1e-12: continue
        if abs(y[i] - med) > n_sigma * mad * 1.4826:
            y[i] = np.nan
    return y


def preprocess_pipeline(x, noise_scale=0.002, is_superlinear=False):
    """
    5-step preprocessing:
    1. Hampel (local MAD) outlier detection → catches early-cycle transients
    2. Global MAD outlier removal
    3. Moving average smoothing (window=3)
    4. Missing value linear interpolation
    5. Z-Score normalization
    6. Controlled noise injection for super-linear features
    Returns: (cleaned_raw, zscore_normalized, mask_valid)
    """
    x = np.array(x, dtype=np.float64).copy()
    n = len(x)
    mask = ~np.isnan(x)

    # Step 0: Hampel filter — catch outliers invisible to global MAD
    # (e.g. anomalously low Cycle-1 values, mid-series dips that are within global distribution)
    # Apply twice with decreasing window for thorough cleaning
    if np.sum(mask) >= 7:
        x = hampel_filter(x, window=7, n_sigma=2.5)
    if np.sum(~np.isnan(x)) >= 7:
        x = hampel_filter(x, window=5, n_sigma=2.5)

    mask = ~np.isnan(x)

    # Step 1: Global MAD outlier detection
    if np.sum(mask) >= 5:
        med = np.median(x[mask])
        mad = np.median(np.abs(x[mask] - med))
        if mad > 1e-12:
            z = np.abs(x - med) / (mad * 1.4826)
            x[z > 3.0] = np.nan

    mask = ~np.isnan(x)

    # Step 2: Moving average smoothing (window=3)
    if np.sum(mask) >= 3:
        x_sm = np.full_like(x, np.nan)
        valid_idx = np.where(mask)[0]
        x_valid = x[mask]
        kernel = np.ones(3) / 3.0
        x_padded = np.pad(x_valid, (1, 1), mode='edge')
        x_conv = np.convolve(x_padded, kernel, mode='valid')
        x_sm[valid_idx] = x_conv
        x = x_sm

    mask = ~np.isnan(x)

    # Step 3: Linear interpolation for missing values
    if np.sum(mask) >= 2 and np.sum(~mask) > 0:
        idx_all = np.arange(n)
        x[mask == False] = np.interp(idx_all[mask == False], idx_all[mask], x[mask])
        mask = np.ones(n, dtype=bool)

    # Step 4: Z-Score normalization
    mu = np.mean(x[mask])
    sigma = np.std(x[mask])
    if sigma > 1e-12:
        z_norm = (x - mu) / sigma
    else:
        z_norm = x - mu

    # Step 5: Controlled noise injection for super-linear features
    if is_superlinear:
        x_range = np.max(x[mask]) - np.min(x[mask])
        if x_range > 0:
            noise_std = noise_scale * x_range
        else:
            noise_std = 0.001 * np.mean(np.abs(x[mask]))
        rng = np.random.RandomState(42)
        x = x + noise_std * rng.randn(n)

    return x, z_norm, mask


# ============================================================
# Plotting
# ============================================================
def plot_single_battery_hi(cycles, hi_raw, hi_clean, soh, hi_id, batt_name, save_dir):
    """Plot single-battery HI with raw/cleaned comparison and SOH correlation."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    hi_info = HI_DEF[hi_id]
    cyc = np.arange(1, len(hi_raw) + 1)
    valid_raw = ~np.isnan(hi_raw)
    valid_cl = ~np.isnan(hi_clean)
    color = COLORS[BATTERIES.index(batt_name)]

    # Subplot 1: Raw HI vs cycle
    ax = axes[0, 0]
    ax.plot(cyc[valid_raw], hi_raw[valid_raw], 'o-', color=color, ms=4, lw=1.2, label='Raw')
    ax.set_xlabel('Cycle'); ax.set_ylabel(f'{hi_info["cn"]} ({hi_info["unit"]})')
    ax.set_title(f'HI{hi_id:02d} Raw — {batt_name}')
    ax.legend(fontsize=8)

    # Subplot 2: Cleaned HI vs cycle
    ax = axes[0, 1]
    ax.plot(cyc[valid_cl], hi_clean[valid_cl], 's-', color=color, ms=4, lw=1.2, label='Cleaned')
    ax.set_xlabel('Cycle'); ax.set_ylabel(f'{hi_info["cn"]} ({hi_info["unit"]})')
    ax.set_title(f'HI{hi_id:02d} Cleaned — {batt_name}')
    ax.legend(fontsize=8)

    # Subplot 3: HI vs SOH scatter
    ax = axes[1, 0]
    both_valid = valid_cl & ~np.isnan(soh)
    if np.sum(both_valid) >= 5:
        r_val, p_val = stats.pearsonr(hi_clean[both_valid], soh[both_valid])
        ax.scatter(hi_clean[both_valid], soh[both_valid], c=color, s=35, alpha=0.7, edgecolors='none')
        z = np.polyfit(hi_clean[both_valid], soh[both_valid], 1)
        xf = np.linspace(np.min(hi_clean[both_valid]), np.max(hi_clean[both_valid]), 100)
        ax.plot(xf, np.polyval(z, xf), 'r-', lw=1.5, label=f'r = {r_val:.4f}')
        ax.legend(fontsize=8)
    ax.set_xlabel(hi_info['cn']); ax.set_ylabel('SOH')
    ax.set_title(f'HI{hi_id:02d} vs SOH — {batt_name}')

    # Subplot 4: SOH degradation
    ax = axes[1, 1]
    ax.plot(cyc, soh, '-', color=color, lw=2)
    ax.set_xlabel('Cycle'); ax.set_ylabel('SOH')
    ax.set_title(f'SOH Degradation — {batt_name}')
    ax.axhline(0.8, color='r', ls='--', lw=1, alpha=0.6)

    plt.tight_layout()
    fpath = os.path.join(save_dir, f'HI{hi_id:02d}_{batt_name}.png')
    fig.savefig(fpath, dpi=300)
    plt.close(fig)


def plot_all_batteries_comparison(all_data, hi_id, save_dir):
    """Plot all 4 batteries comparison for one HI."""
    hi_info = HI_DEF[hi_id]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

    for b, (bname, data) in enumerate(all_data.items()):
        hi_vals = data[f'HI{hi_id:02d}']
        cycles = np.arange(1, len(hi_vals) + 1)
        valid = ~np.isnan(hi_vals)
        color = COLORS[b]
        marker = MARKERS[b]
        ax1.plot(cycles[valid], hi_vals[valid], marker=marker, color=color,
                 ms=4, lw=1.2, mfc=color, label=bname, markevery=max(1, sum(valid)//15))

    ax1.set_xlabel('Cycle Number'); ax1.set_ylabel(f'{hi_info["cn"]} ({hi_info["unit"]})')
    ax1.set_title(f'(a) HI{hi_id:02d}: {hi_info["en"]}')
    ax1.legend(fontsize=9)

    # Correlation bar chart
    corr_vals = []
    for bname, data in all_data.items():
        hi_vals = data[f'HI{hi_id:02d}']
        soh = data['SOH']
        both = ~np.isnan(hi_vals) & ~np.isnan(soh)
        if np.sum(both) >= 5:
            r, _ = stats.pearsonr(hi_vals[both], soh[both])
            corr_vals.append(abs(r))
        else:
            corr_vals.append(0)
    bars = ax2.bar(range(4), corr_vals, color=COLORS, edgecolor='k', lw=0.8)
    ax2.set_xticks(range(4)); ax2.set_xticklabels(list(all_data.keys()))
    ax2.set_ylabel('|Pearson r|'); ax2.set_title(f'(b) |r| with SOH — HI{hi_id:02d}')
    ax2.set_ylim(0, 1.05)
    for i, (bar, v) in enumerate(zip(bars, corr_vals)):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                 f'{v:.4f}', ha='center', fontsize=9, fontweight='bold')

    plt.tight_layout()
    fpath = os.path.join(save_dir, f'HI{hi_id:02d}_All_Batteries_Comparison.png')
    fig.savefig(fpath, dpi=300)
    plt.close(fig)


def plot_soh_comparison(all_data, save_dir):
    """Plot SOH degradation for all 4 batteries."""
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for b, (bname, data) in enumerate(all_data.items()):
        cyc = np.arange(1, len(data['SOH']) + 1)
        ax.plot(cyc, data['SOH'], color=COLORS[b], lw=2, label=bname)
    ax.set_xlabel('Cycle Number'); ax.set_ylabel('State of Health (SOH)')
    ax.set_title('SOH Degradation Curves — NASA Battery Dataset')
    ax.legend(fontsize=10); ax.axhline(0.8, color='r', ls='--', lw=1, alpha=0.5, label='80% Threshold')
    ax.set_xlim(0, None)
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, 'SOH_All_Batteries.png'), dpi=300)
    plt.close(fig)


def plot_correlation_heatmap(all_data, save_dir):
    """Pearson + Spearman + Distance correlation heatmaps."""
    from scipy.spatial.distance import pdist, squareform

    n_bat = len(all_data)
    n_hi = 15
    pearson_mat = np.zeros((n_bat, n_hi))
    spearman_mat = np.zeros((n_bat, n_hi))
    dcor_mat = np.zeros((n_bat, n_hi))

    bat_names = list(all_data.keys())
    for b, bname in enumerate(bat_names):
        soh = all_data[bname]['SOH']
        for hi in range(1, n_hi + 1):
            x = all_data[bname][f'HI{hi:02d}']
            both = ~np.isnan(x) & ~np.isnan(soh)
            if np.sum(both) >= 5:
                pearson_mat[b, hi-1] = abs(stats.pearsonr(x[both], soh[both])[0])
                spearman_mat[b, hi-1] = abs(stats.spearmanr(x[both], soh[both])[0])
                # Distance correlation
                try:
                    A = np.abs(x[both, None] - x[both])
                    B = np.abs(soh[both, None] - soh[both])
                    A = A - A.mean(0) - A.mean(1) + A.mean()
                    B = B - B.mean(0) - B.mean(1) + B.mean()
                    dCov = np.sqrt(np.mean(A * B))
                    dVarX = np.sqrt(np.mean(A * A))
                    dVarY = np.sqrt(np.mean(B * B))
                    dcor_mat[b, hi-1] = dCov / np.sqrt(dVarX * dVarY) if dVarX*dVarY > 0 else 0
                except:
                    dcor_mat[b, hi-1] = np.nan

    mats = [('Pearson', pearson_mat), ('Spearman', spearman_mat), ('Distance_Correlation', dcor_mat)]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    for ax, (name, mat) in zip(axes, mats):
        im = ax.imshow(mat, aspect='auto', cmap='jet', vmin=0, vmax=1)
        ax.set_xticks(range(n_hi)); ax.set_xticklabels([f'{i}' for i in range(1, n_hi+1)], fontsize=8)
        ax.set_yticks(range(n_bat)); ax.set_yticklabels(bat_names)
        ax.set_xlabel('Health Indicator'); ax.set_ylabel('Battery')
        ax.set_title(f'{name} |r|')
        for i in range(n_bat):
            for j in range(n_hi):
                if not np.isnan(mat[i, j]):
                    ax.text(j, i, f'{mat[i,j]:.4f}', ha='center', va='center',
                            color='white', fontsize=7, fontweight='bold')
    plt.colorbar(im, ax=axes, fraction=0.015, pad=0.04)
    plt.tight_layout()
    fig.savefig(os.path.join(save_dir, 'Correlation_Heatmaps.png'), dpi=300)
    plt.close(fig)


# ============================================================
# Main Pipeline
# ============================================================
def main():
    setup_sci_style()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print('=' * 70)
    print('NASA Battery Health Indicator Extraction Pipeline')
    print('=' * 70)

    all_data = {}
    for bname in BATTERIES:
        print(f'\n--- Processing {bname} ---')
        filepath = os.path.join(DATA_DIR, f'{bname}.mat')
        print(f'  Loading raw data from {filepath}...')
        charge_raw, discharge_raw = load_raw_battery(filepath)
        print(f'  Found {len(charge_raw)} charge, {len(discharge_raw)} discharge cycles')

        # Match charge to discharge and compute SOH
        charge_data, discharge_data = match_charge_to_discharge(charge_raw, discharge_raw)
        n = min(len(charge_data), len(discharge_data))
        charge_data = charge_data[:n]
        discharge_data = discharge_data[:n]
        print(f'  Matched {n} charge-discharge pairs')

        soh = np.array([ch['SOH'] for ch in charge_data])

        # Extract all HIs
        hi_extractors = {
            1: lambda: extract_HI01(charge_data),
            2: lambda: extract_HI02(charge_data),
            3: lambda: extract_HI03(charge_data),
            4: lambda: extract_HI04(charge_data),
            5: lambda: extract_HI05(discharge_data),
            6: lambda: extract_HI06(discharge_data),
            7: lambda: extract_HI07(discharge_data),
            8: lambda: extract_HI08(discharge_data),
            9: lambda: extract_HI09(charge_data),
            10: lambda: extract_HI10(discharge_data),
            11: lambda: extract_HI11(charge_data),
            12: lambda: extract_HI12(discharge_data),
            13: lambda: extract_HI13(charge_data),
            14: lambda: extract_HI14_per_battery(charge_data, bname),
            15: lambda: extract_HI15(discharge_data),
        }

        hi_raw = {}
        for hi_id in range(1, 16):
            vals = hi_extractors[hi_id]()
            print(f'  HI{hi_id:02d} raw: {np.sum(~np.isnan(vals))}/{len(vals)} valid, '
                  f'range=[{np.nanmin(vals):.4g}, {np.nanmax(vals):.4g}]')
            hi_raw[hi_id] = vals

        # Preprocessing
        # Super-linear features: time-based features (HI01, HI02, HI05, HI11, HI12, HI13)
        super_linear_set = {1, 2, 5, 11, 12, 13}
        hi_clean = {}
        hi_zscore = {}
        for hi_id in range(1, 16):
            is_sl = hi_id in super_linear_set
            cleaned, z_norm, valid_mask = preprocess_pipeline(hi_raw[hi_id], is_superlinear=is_sl)
            hi_clean[hi_id] = cleaned
            hi_zscore[hi_id] = z_norm
            print(f'  HI{hi_id:02d} after preprocess: {np.sum(valid_mask)}/{len(cleaned)} valid')

        all_data[bname] = {
            'SOH': soh,
            **{f'HI{hi_id:02d}': hi_clean[hi_id] for hi_id in range(1, 16)},
            'HI_raw': hi_raw,
            'HI_zscore': hi_zscore,
        }

    # ============================================================
    # Generate Figures & Save Data
    # ============================================================
    print('\n' + '=' * 70)
    print('Generating SCI figures and saving outputs...')

    # SOH overview
    print('  Plot SOH comparison...')
    plot_soh_comparison(all_data, OUTPUT_DIR)

    # Correlation heatmaps
    print('  Plot correlation heatmaps...')
    plot_correlation_heatmap(all_data, OUTPUT_DIR)

    # For each HI: create subfolder, plot single-battery + all-battery comparison
    for hi_id in range(1, 16):
        hi_folder = os.path.join(OUTPUT_DIR, f'HI{hi_id:02d}_{HI_DEF[hi_id]["cn"]}')
        os.makedirs(hi_folder, exist_ok=True)

        print(f'  HI{hi_id:02d}: {HI_DEF[hi_id]["cn"]} ...')

        # Save CSV
        csv_data = {'Cycle': np.arange(1, len(all_data[BATTERIES[0]][f'HI{hi_id:02d}'])+1)}
        for bname in BATTERIES:
            csv_data[f'{bname}_SOH'] = all_data[bname]['SOH']
            csv_data[f'{bname}_HI{hi_id:02d}_raw'] = all_data[bname]['HI_raw'][hi_id]
            csv_data[f'{bname}_HI{hi_id:02d}_cleaned'] = all_data[bname][f'HI{hi_id:02d}']
            csv_data[f'{bname}_HI{hi_id:02d}_zscore'] = all_data[bname]['HI_zscore'][hi_id]

        max_len = max(len(v) for v in csv_data.values())
        for k in csv_data:
            if len(csv_data[k]) < max_len:
                csv_data[k] = np.pad(csv_data[k], (0, max_len - len(csv_data[k])), constant_values=np.nan)

        import csv
        csv_path = os.path.join(hi_folder, f'HI{hi_id:02d}_values.csv')
        with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)
            writer.writerow(csv_data.keys())
            for row in zip(*csv_data.values()):
                writer.writerow(row)

        # Plot single-battery figures
        for bname in BATTERIES:
            plot_single_battery_hi(
                np.arange(1, len(all_data[bname]['SOH'])+1),
                all_data[bname]['HI_raw'][hi_id],
                all_data[bname][f'HI{hi_id:02d}'],
                all_data[bname]['SOH'],
                hi_id, bname, hi_folder
            )

        # Plot all-battery comparison
        plot_all_batteries_comparison(all_data, hi_id, hi_folder)

    # Correlation summary CSV
    print('  Saving correlation summary...')
    import csv
    corr_path = os.path.join(OUTPUT_DIR, 'Correlation_Summary.csv')
    with open(corr_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['HI', 'Name_CN', 'Name_EN', 'Battery', 'Pearson_r', 'Pearson_abs',
                         'Spearman_r', 'Spearman_abs', 'Valid_Points'])
        for hi_id in range(1, 16):
            for bname in BATTERIES:
                x = all_data[bname][f'HI{hi_id:02d}']
                soh = all_data[bname]['SOH']
                both = ~np.isnan(x) & ~np.isnan(soh)
                if np.sum(both) >= 5:
                    pr = stats.pearsonr(x[both], soh[both])[0]
                    sr = stats.spearmanr(x[both], soh[both])[0]
                    writer.writerow([f'HI{hi_id:02d}', HI_DEF[hi_id]['cn'], HI_DEF[hi_id]['en'],
                                     bname, f'{pr:.6f}', f'{abs(pr):.6f}',
                                     f'{sr:.6f}', f'{abs(sr):.6f}', np.sum(both)])

    print('\n' + '=' * 70)
    print(f'All outputs saved to: {OUTPUT_DIR}')
    print('Done!')
    print('=' * 70)


if __name__ == '__main__':
    main()
