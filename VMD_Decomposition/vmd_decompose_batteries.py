#!/usr/bin/env python3
"""
VMD (Variational Mode Decomposition) — 四电池 SOH 序列分解
============================================================
Batteries: B0005, B0006, B0007, B0018
K values: 3, 4, 5
Output: IMF分量图 + 重构对比图，子文件夹分类保存

Reference: Dragomiretskiy & Zosso (2014) IEEE TSP
"""

import numpy as np
import scipy.io as sio
from vmdpy import VMD
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os, sys, warnings
warnings.filterwarnings('ignore')

# ============================================================
# Configuration
# ============================================================
DATA_DIR = 'e:/论文工作/NASA_Battery_Dataset'
OUTPUT_ROOT = 'e:/论文工作/VMD_Decomposition'
BATTERIES = ['B0005', 'B0006', 'B0007', 'B0018']
CAPACITY_NOMINAL = 2.0  # Ah

# VMD parameters
K_VALUES = [3, 4, 5]   # 三种模态数
ALPHA = 2000           # 惩罚因子 (bandwidth constraint)
TAU = 0.0              # 噪声容忍度 (0 = 无松弛)
TOL = 1e-7             # 收敛容限
DC = 0                 # 不保留直流分量 (VMD 会自行提取趋势)
INIT = 1               # 按中心频率初始化 (更稳定)

# Style
BATTERY_COLORS = {
    'B0005': '#0072BD',  # 蓝
    'B0006': '#D95319',  # 橙红
    'B0007': '#EDB120',  # 金
    'B0018': '#7E2F8E',  # 紫
}

# IMF line styles for each K
IMF_COLORS = {
    3: ['#E64B35', '#4DBBD5', '#00A087'],                   # 3 IMFs
    4: ['#E64B35', '#4DBBD5', '#00A087', '#F39B7F'],        # 4 IMFs
    5: ['#E64B35', '#4DBBD5', '#00A087', '#F39B7F', '#3C5488'],  # 5 IMFs
}


def setup_sci_style():
    """SCI 论文绘图风格."""
    rcParams.update({
        'font.family': 'serif',
        'font.serif': ['Times New Roman'],
        'font.size': 10,
        'axes.titlesize': 13,
        'axes.labelsize': 11,
        'legend.fontsize': 9,
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.08,
        'lines.linewidth': 1.3,
        'axes.linewidth': 0.9,
        'axes.grid': True,
        'grid.alpha': 0.20,
        'grid.linestyle': '--',
        'legend.framealpha': 0.80,
        'legend.edgecolor': '#cccccc',
    })


# ============================================================
# Capacity Sequence Extraction
# ============================================================
def extract_capacity_sequence(filepath):
    """
    从 NASA .mat 文件提取每个放电循环的实际放电容量 (Ah) 序列.
    返回: capacities (1D np.array), cycle_numbers (1D np.array)
    """
    mat = sio.loadmat(filepath, simplify_cells=False)
    key = [k for k in mat.keys() if not k.startswith('__')][0]
    cycles_raw = mat[key]['cycle'][0, 0]

    capacities = []
    cycle_nums = []

    for i in range(cycles_raw.shape[1]):
        c = cycles_raw[0, i]
        ctype = str(c['type'][0]).strip() if c['type'].size > 0 else ''

        if ctype != 'discharge':
            continue

        d = c['data'][0, 0]
        if 'Voltage_measured' not in d.dtype.names:
            continue

        v = np.array(d['Voltage_measured']).flatten().astype(np.float64)
        t = np.array(d['Time']).flatten().astype(np.float64)
        cur = np.array(d['Current_measured']).flatten().astype(np.float64)

        # 截断至 V < 2.7V
        idx_cutoff = np.where(v < 2.7)[0]
        end = idx_cutoff[0] + 1 if len(idx_cutoff) > 0 else len(v)

        # 容量: -∫I·dt / 3600 (I 在放电时为负)
        capacity = -np.trapz(cur[:end], t[:end]) / 3600.0
        capacities.append(capacity)
        cycle_nums.append(i + 1)  # 1-indexed cycle number

    return np.array(capacities), np.array(cycle_nums)


# ============================================================
# VMD Decomposition
# ============================================================
def run_vmd_decomposition(signal, K, alpha=2000, tau=0.0, tol=1e-7, dc=0, init=1):
    """
    对一维信号执行 VMD 分解.

    参数:
        signal: 1D numpy array (容量/SOH 序列)
        K: 模态数
        alpha: 带宽约束惩罚因子
        tau: 噪声容忍度
        tol: 收敛容限
        dc: 是否保留直流分量
        init: 初始化方法 (1=按中心频率)

    返回:
        u: K × N 模态矩阵 (每行是一个 IMF)
        u_hat: K × N 频域模态
        omega: K 个中心频率
    """
    # 确保信号长度 ≥ 2*K (VMD 要求)
    N = len(signal)
    if N < 2 * K:
        # 填充或报错
        raise ValueError(f"Signal length ({N}) too short for K={K} (need ≥ {2*K})")

    # vmdpy 期望输入是 1D array
    alpha_use = alpha

    # vmdpy.VMD 签名: VMD(signal, alpha, tau, K, DC, init, tol)
    u, u_hat, omega = VMD(signal, alpha_use, tau, K, DC, init, tol)
    # omega is (iterations × K) matrix; take last row (converged)
    omega = np.asarray(omega, dtype=np.float64)
    if omega.ndim == 2 and omega.shape[0] > 1:
        omega = omega[-1, :]  # last iteration = converged
    else:
        omega = omega.flatten()

    return u, u_hat, omega


# ============================================================
# Plotting Functions
# ============================================================
def get_central_frequency_text(omega, fs=1.0):
    """将 VMD 输出的归一化角频率转换为实际频率文本."""
    freqs = np.asarray(omega).flatten() * fs / (2 * np.pi)
    return [f'{f:.4f}' for f in freqs]


def plot_vmd_full(battery_name, cycles, capacity, u_all, K, omega,
                  save_dir, alpha=2000):
    """
    完整的 VMD 分解图 —— 原始信号 + 各 IMF + 重构 + 残差.
    3 列布局: 原始容量退化 + IMFs(左), IMFs 单独放大(右)
    """
    # Sort IMFs by center frequency (low → high)
    omega_flat = np.asarray(omega, dtype=np.float64).flatten()
    sort_idx = np.argsort(omega_flat)
    u_sorted = u_all[sort_idx, :]
    omega_sorted = omega_flat[sort_idx]
    freq_labels = get_central_frequency_text(omega_sorted)

    # Reconstruction
    reconstructed = np.sum(u_sorted, axis=0)
    residual = capacity - reconstructed

    color = BATTERY_COLORS[battery_name]
    imf_colors = IMF_COLORS[K]

    # ========================
    # Figure 1: Original + All IMFs + Reconstruction (纵向堆叠)
    # ========================
    n_rows = 1 + K + 1  # original + K IMFs + reconstruction
    fig, axes = plt.subplots(n_rows, 1, figsize=(14, 1.8 * n_rows),
                             sharex=True, gridspec_kw={'hspace': 0.35})

    # Row 1: Original capacity degradation
    ax = axes[0]
    ax.plot(cycles, capacity, '-', color=color, lw=2.0, label=f'{battery_name} Capacity')
    ax.set_ylabel('Capacity (Ah)', fontweight='bold')
    ax.set_title(f'{battery_name} — VMD Decomposition (K={K})  |  Original Capacity Sequence',
                 fontweight='bold', fontsize=12, color='#2C2C2C')
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.25, ls='--')

    # Rows 2 to K+1: Each IMF
    for k in range(K):
        ax = axes[1 + k]
        ax.plot(cycles, u_sorted[k], '-', color=imf_colors[k], lw=1.1)
        ax.set_ylabel(f'IMF {k+1}', fontweight='bold', color=imf_colors[k])
        ax.text(0.99, 0.92, f'$f_{{{k+1}}}$ = {freq_labels[k]} Hz',
                transform=ax.transAxes, ha='right', va='top',
                fontsize=8, style='italic', color='#555555')
        ax.grid(True, alpha=0.25, ls='--')

    # Last row: Reconstruction + Original overlay
    ax = axes[-1]
    ax.plot(cycles, capacity, '-', color=color, lw=1.8, alpha=0.55, label='Original')
    ax.plot(cycles, reconstructed, '--', color='#DC0000', lw=1.5, label='Reconstructed')
    ax.fill_between(cycles, capacity, reconstructed, alpha=0.15, color='#DC0000')
    ax.set_xlabel('Cycle Number', fontweight='bold')
    ax.set_ylabel('Capacity (Ah)', fontweight='bold')
    ax.set_title(f'Reconstruction (Σ IMF 1–{K})  |  RMSE = {np.sqrt(np.mean(residual**2)):.5f} Ah',
                 fontweight='bold', fontsize=11)
    ax.legend(loc='upper right', fontsize=8)
    ax.grid(True, alpha=0.25, ls='--')

    plt.tight_layout()
    fpath = os.path.join(save_dir, f'VMD_{battery_name}_K{K}_Full.png')
    fig.savefig(fpath, dpi=300)
    plt.close(fig)

    # ========================
    # Figure 2: IMFs only (每个 IMF 单独子图, 2×ceil(K/2))
    # ========================
    n_cols = 2
    n_rows_imf = int(np.ceil(K / 2))
    fig2, axes2 = plt.subplots(n_rows_imf, n_cols, figsize=(14, 2.8 * n_rows_imf))
    axes2 = axes2.flatten() if K > 2 else [axes2] if K == 1 else axes2

    for k in range(K):
        ax = axes2[k]
        ax.plot(cycles, u_sorted[k], '-', color=imf_colors[k], lw=1.3)
        ax.set_ylabel('Amplitude (Ah)', fontsize=10)
        ax.set_title(f'IMF {k+1}  |  $f_{{{k+1}}}$ = {freq_labels[k]} Hz',
                     fontweight='bold', fontsize=11, color=imf_colors[k])
        ax.grid(True, alpha=0.25, ls='--')
        ax.set_xlabel('Cycle Number')

    # Hide unused subplots
    for k in range(K, len(axes2)):
        axes2[k].set_visible(False)

    fig2.suptitle(f'{battery_name} — VMD Intrinsic Mode Functions (K={K}, α={alpha})',
                  fontweight='bold', fontsize=13, y=1.01)
    plt.tight_layout()
    fpath2 = os.path.join(save_dir, f'VMD_{battery_name}_K{K}_IMFs.png')
    fig2.savefig(fpath2, dpi=300)
    plt.close(fig2)

    # ========================
    # Figure 3: 频谱对比 —— 原始FFT + 各IMF中心频率标注
    # ========================
    fig3, ax3 = plt.subplots(figsize=(10, 4))
    # FFT of original signal
    N = len(capacity)
    fft = np.abs(np.fft.rfft(capacity - np.mean(capacity)))
    freqs_fft = np.fft.rfftfreq(N, d=1.0)
    ax3.plot(freqs_fft, fft, '-', color='#888888', lw=1.2, alpha=0.7, label='|FFT| of Capacity')

    # Mark IMF center frequencies
    for k in range(K):
        fc = omega_sorted[k] / (2 * np.pi)
        ax3.axvline(fc, color=imf_colors[k], lw=2.0, ls='--', alpha=0.8,
                    label=f'IMF {k+1}: $f_c$={fc:.4f} Hz')
    ax3.set_xlabel('Normalized Frequency (Hz)')
    ax3.set_ylabel('Magnitude')
    ax3.set_title(f'{battery_name} — Frequency Spectrum & VMD Center Frequencies (K={K})',
                  fontweight='bold')
    ax3.legend(fontsize=8, loc='upper right')
    ax3.set_xlim(0, 0.5)
    ax3.grid(True, alpha=0.25, ls='--')
    plt.tight_layout()
    fpath3 = os.path.join(save_dir, f'VMD_{battery_name}_K{K}_Spectrum.png')
    fig3.savefig(fpath3, dpi=300)
    plt.close(fig3)

    return (reconstructed, residual, omega_sorted, freq_labels)


def plot_battery_k_comparison(battery_name, cycles, capacity, results, save_dir):
    """
    同一电池不同 K 值的对比图:
      - Row 1: 各K下的重构叠加
      - Row 2: 各K下的残差
      - Row 3: 各K下的 IMF-1 (趋势分量) 对比
    """
    color = BATTERY_COLORS[battery_name]
    n_K = len(K_VALUES)

    fig, axes = plt.subplots(3, n_K, figsize=(4.5 * n_K, 10),
                             gridspec_kw={'hspace': 0.35, 'wspace': 0.30})

    for j, K in enumerate(K_VALUES):
        u, _, omega = results[K]
        omega_flat = np.asarray(omega, dtype=np.float64).flatten()
        sort_idx = np.argsort(omega_flat)
        u_sorted = u[sort_idx, :]
        reconstructed = np.sum(u_sorted, axis=0)
        residual = capacity - reconstructed

        # Row 1: Reconstruction overlay
        ax = axes[0, j]
        ax.plot(cycles, capacity, '-', color=color, lw=1.8, alpha=0.5, label='Original')
        ax.plot(cycles, reconstructed, '--', color='#DC0000', lw=1.3, label='Reconstructed')
        ax.set_title(f'K = {K}  |  RMSE = {np.sqrt(np.mean(residual**2)):.5f}', fontweight='bold')
        ax.set_ylabel('Capacity (Ah)')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.25, ls='--')

        # Row 2: Residual
        ax = axes[1, j]
        ax.plot(cycles, residual, '-', color='#555555', lw=1.0)
        ax.axhline(0, color='#DC0000', lw=0.8, ls='--', alpha=0.5)
        ax.fill_between(cycles, residual, 0, alpha=0.15, color='#DC0000')
        ax.set_ylabel('Residual (Ah)')
        ax.set_xlabel('Cycle Number')
        ax.set_title(f'Residual (K={K})', fontweight='bold')
        ax.grid(True, alpha=0.25, ls='--')

        # Row 3: IMF-1 (lowest frequency / trend)
        ax = axes[2, j]
        ax.plot(cycles, capacity, '-', color=color, lw=1.8, alpha=0.35, label='Original')
        ax.plot(cycles, u_sorted[0], '-', color=IMF_COLORS[K][0], lw=1.8, label='IMF-1 (Trend)')
        ax.set_ylabel('Capacity (Ah)')
        ax.set_xlabel('Cycle Number')
        ax.set_title(f'Trend Component IMF-1 (K={K})', fontweight='bold')
        ax.legend(fontsize=7)
        ax.grid(True, alpha=0.25, ls='--')

    fig.suptitle(f'{battery_name} — VMD Decomposition Across K = 3, 4, 5',
                 fontweight='bold', fontsize=14, y=1.01)
    plt.tight_layout()
    fpath = os.path.join(save_dir, f'VMD_{battery_name}_K_Comparison.png')
    fig.savefig(fpath, dpi=300)
    plt.close(fig)


def plot_all_batteries_imf1_comparison(all_data, all_results, K, save_dir):
    """
    四个电池在相同 K 下的 IMF-1 (趋势分量) 对比.
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    axes = axes.flatten()

    for b, bname in enumerate(BATTERIES):
        ax = axes[b]
        cycles = all_data[bname]['cycles']
        capacity = all_data[bname]['capacity']

        u, _, omega = all_results[bname][K]
        omega_flat = np.asarray(omega, dtype=np.float64).flatten()
        sort_idx = np.argsort(omega_flat)
        u_sorted = u[sort_idx, :]
        imf1 = u_sorted[0]  # lowest frequency = trend
        color = BATTERY_COLORS[bname]

        ax.plot(cycles, capacity, '-', color=color, lw=1.8, alpha=0.45, label='Original')
        ax.plot(cycles, imf1, '-', color=IMF_COLORS[K][0], lw=2.0, label='IMF-1 (Trend)')
        ax.set_xlabel('Cycle Number')
        ax.set_ylabel('Capacity (Ah)')
        ax.set_title(f'{bname}  |  K={K}', fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25, ls='--')

    fig.suptitle(f'VMD Trend Component (IMF-1) Comparison — K = {K}',
                 fontweight='bold', fontsize=13, y=1.01)
    plt.tight_layout()
    fpath = os.path.join(save_dir, f'VMD_All_Batteries_IMF1_Trend_K{K}.png')
    fig.savefig(fpath, dpi=300)
    plt.close(fig)


def plot_center_frequencies(all_results, save_dir):
    """
    绘制各电池在各 K 下的 VMD 中心频率柱状图.
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    bar_width = 0.25
    x_pos = np.arange(len(K_VALUES))

    for b, bname in enumerate(BATTERIES):
        ax = axes[b]
        color = BATTERY_COLORS[bname]

        for ki, K in enumerate(K_VALUES):
            _, _, omega = all_results[bname][K]
            freq = omega / (2 * np.pi)  # 转换为 Hz
            freq_sorted = np.sort(freq)

            # 每个 K 一组柱子
            offsets = np.linspace(-bar_width * 0.8, bar_width * 0.8, K)
            for k in range(K):
                ax.bar(x_pos[ki] + offsets[k], freq_sorted[k], bar_width * 0.8 / K,
                       color=IMF_COLORS[K][k], alpha=0.85, edgecolor='white', lw=0.5,
                       label=f'IMF {k+1}' if ki == 0 else '')

        ax.set_xticks(x_pos)
        ax.set_xticklabels([f'K={K}' for K in K_VALUES])
        ax.set_ylabel('Center Frequency (Hz)')
        ax.set_title(f'{bname}', fontweight='bold', color=color)
        ax.grid(True, alpha=0.25, ls='--', axis='y')

    # 统一图例
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=5, fontsize=9, frameon=True)

    fig.suptitle('VMD Center Frequencies — All Batteries × K Values',
                 fontweight='bold', fontsize=13, y=1.01)
    plt.tight_layout(rect=[0, 0.06, 1, 0.97])
    fpath = os.path.join(save_dir, 'VMD_Center_Frequencies_Summary.png')
    fig.savefig(fpath, dpi=300)
    plt.close(fig)


# ============================================================
# Save Decomposed Data as CSV
# ============================================================
def save_csv_data(battery_name, cycles, capacity, u_sorted, omega_sorted, K, save_dir):
    """Save VMD decomposition results to CSV."""
    import csv

    n = len(cycles)
    data = {
        'Cycle': cycles,
        'Original_Capacity_Ah': capacity,
    }
    for k in range(K):
        data[f'IMF{k+1}'] = u_sorted[k]

    reconstructed = np.sum(u_sorted, axis=0)
    data['Reconstructed_Ah'] = reconstructed
    data['Residual_Ah'] = capacity - reconstructed

    max_len = max(len(v) for v in data.values())
    for k in data:
        if len(data[k]) < max_len:
            data[k] = np.pad(data[k], (0, max_len - len(data[k])),
                            constant_values=np.nan)

    csv_path = os.path.join(save_dir, f'VMD_{battery_name}_K{K}_Data.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(data.keys())
        for row in zip(*data.values()):
            writer.writerow(row)

    # Also save center frequencies summary
    freq_csv = os.path.join(save_dir, f'VMD_{battery_name}_K{K}_CenterFreq.csv')
    with open(freq_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['IMF', 'Center_Frequency_Hz', 'Center_Frequency_rad'])
        for k in range(K):
            writer.writerow([f'IMF{k+1}', f'{omega_sorted[k] / (2*np.pi):.6f}',
                            f'{omega_sorted[k]:.6f}'])


# ============================================================
# Main Pipeline
# ============================================================
def main():
    setup_sci_style()
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    print('=' * 70)
    print('VMD Decomposition — NASA Battery Capacity Sequences')
    print(f'K values: {K_VALUES}')
    print(f'Batteries: {BATTERIES}')
    print('=' * 70)

    # ===== Step 1: Extract capacity sequences =====
    all_data = {}
    for bname in BATTERIES:
        filepath = os.path.join(DATA_DIR, f'{bname}.mat')
        print(f'\n--- {bname} ---')
        print(f'  Loading: {filepath}')
        capacities, cycles = extract_capacity_sequence(filepath)
        print(f'  Extracted {len(capacities)} discharge cycles')
        print(f'  Capacity range: [{np.min(capacities):.4f}, {np.max(capacities):.4f}] Ah')
        print(f'  Final capacity (cycle {cycles[-1]}): {capacities[-1]:.4f} Ah')
        all_data[bname] = {'cycles': cycles, 'capacity': capacities}

    # ===== Step 2: VMD decomposition for each battery × K =====
    all_results = {b: {} for b in BATTERIES}

    for bname in BATTERIES:
        print(f'\n{"="*70}')
        print(f'  VMD Decomposition: {bname}')
        print(f'{"="*70}')

        cycles = all_data[bname]['cycles']
        capacity = all_data[bname]['capacity']

        for K in K_VALUES:
            print(f'\n  --- K = {K} ---')
            # Create subfolder: K{K}/{bname}/
            save_dir = os.path.join(OUTPUT_ROOT, f'K{K}', bname)
            os.makedirs(save_dir, exist_ok=True)

            # Run VMD
            u, u_hat, omega = run_vmd_decomposition(capacity, K=K, alpha=ALPHA)
            all_results[bname][K] = (u, u_hat, omega)

            # Sort IMFs by frequency
            omega_flat2 = np.asarray(omega, dtype=np.float64).flatten()
            sort_idx2 = np.argsort(omega_flat2)
            omega_sorted = omega_flat2[sort_idx2]
            freq_labels = get_central_frequency_text(omega_sorted)

            print(f'    Center frequencies (Hz): {freq_labels}')
            u_sorted2 = u[sort_idx2, :]
            reconstructed = np.sum(u_sorted2, axis=0)
            rmse = np.sqrt(np.mean((capacity - reconstructed) ** 2))
            print(f'    Reconstruction RMSE: {rmse:.6f} Ah')
            print(f'    IMF frequency separation: OK' if len(set(freq_labels)) == K else '    ⚠ Possible mode mixing')

            # Plot
            u_sorted = u[sort_idx2, :]
            omega_plot = np.asarray(omega, dtype=np.float64).flatten()
            plot_vmd_full(bname, cycles, capacity, u, K, omega_plot, save_dir, alpha=ALPHA)

            # Save CSV
            save_csv_data(bname, cycles, capacity, u_sorted, omega_sorted, K, save_dir)

            print(f'    Figures saved to: {save_dir}')

    # ===== Step 3: Cross-comparison figures =====
    print(f'\n{"="*70}')
    print('  Generating cross-comparison figures...')
    print(f'{"="*70}')

    # 3a: Per-battery K-comparison
    for bname in BATTERIES:
        save_dir = os.path.join(OUTPUT_ROOT, f'{bname}_K_Comparison')
        os.makedirs(save_dir, exist_ok=True)
        cycles = all_data[bname]['cycles']
        capacity = all_data[bname]['capacity']
        plot_battery_k_comparison(bname, cycles, capacity, all_results[bname], save_dir)
        print(f'  K-comparison for {bname} saved to: {save_dir}')

    # 3b: All-battery IMF-1 comparison for each K
    for K in K_VALUES:
        save_dir = os.path.join(OUTPUT_ROOT, f'K{K}')
        plot_all_batteries_imf1_comparison(all_data, all_results, K, save_dir)
    print(f'  All-battery IMF-1 comparisons saved to K3/K4/K5 folders')

    # 3c: Center frequency summary
    summary_dir = os.path.join(OUTPUT_ROOT, 'Summary')
    os.makedirs(summary_dir, exist_ok=True)
    plot_center_frequencies(all_results, summary_dir)
    print(f'  Center frequency summary saved to: {summary_dir}')

    # ===== Step 4: Master summary CSV =====
    print(f'\n  Saving master summary...')
    import csv
    summary_csv = os.path.join(OUTPUT_ROOT, 'VMD_Decomposition_Summary.csv')
    with open(summary_csv, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        writer.writerow(['Battery', 'K', 'IMF', 'Center_Freq_Hz', 'Center_Freq_rad',
                         'IMF_Mean_Ah', 'IMF_Std_Ah', 'Reconstruction_RMSE_Ah'])
        for bname in BATTERIES:
            capacity = all_data[bname]['capacity']
            for K in K_VALUES:
                u, _, omega = all_results[bname][K]
                omega_flat3 = np.asarray(omega, dtype=np.float64).flatten()
                sort_idx = np.argsort(omega_flat3)
                u_sorted = u[sort_idx, :]
                omega_sorted = omega_flat3[sort_idx]
                recon = np.sum(u_sorted, axis=0)
                rmse = np.sqrt(np.mean((capacity - recon)**2))
                for k in range(K):
                    writer.writerow([
                        bname, K, f'IMF{k+1}',
                        f'{omega_sorted[k]/(2*np.pi):.6f}',
                        f'{omega_sorted[k]:.6f}',
                        f'{np.mean(u_sorted[k]):.6f}',
                        f'{np.std(u_sorted[k]):.6f}',
                        f'{rmse:.6f}' if k == 0 else ''
                    ])

    print(f'  Master summary saved to: {summary_csv}')

    # ===== Final Report =====
    print(f'\n{"="*70}')
    print('[Done] VMD Decomposition Complete!')
    print(f'{"="*70}')
    print(f'\nOutput structure:')
    print(f'  {OUTPUT_ROOT}/')
    print(f'    ├── K3/  (VMD K=3 plots & data for all 4 batteries)')
    print(f'    │   ├── B0005/')
    print(f'    │   ├── B0006/')
    print(f'    │   ├── B0007/')
    print(f'    │   └── B0018/')
    print(f'    ├── K4/  (VMD K=4 plots & data for all 4 batteries)')
    print(f'    │   └── ...')
    print(f'    ├── K5/  (VMD K=5 plots & data for all 4 batteries)')
    print(f'    │   └── ...')
    print(f'    ├── B0005_K_Comparison/ (K=3,4,5 对比)')
    print(f'    ├── B0006_K_Comparison/')
    print(f'    ├── B0007_K_Comparison/')
    print(f'    ├── B0018_K_Comparison/')
    print(f'    ├── Summary/ (中心频率总览)')
    print(f'    └── VMD_Decomposition_Summary.csv')
    print(f'\nPlots per battery×K:')
    print(f'  1. Full decomposition (original + IMFs + reconstruction)')
    print(f'  2. IMFs only (2×ceil(K/2) panels)')
    print(f'  3. Frequency spectrum with center frequency markers')
    print(f'  + CSV data files')
    print(f'\nCross-comparison plots:')
    print(f'  - Per-battery K=3,4,5 comparison')
    print(f'  - All-battery IMF-1 trend comparison')
    print(f'  - Center frequency bar chart')
    print(f'{"="*70}')


if __name__ == '__main__':
    main()
