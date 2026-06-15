"""
Compute Kendall's tau for 6 selected HIs × 4 batteries from cleaned data,
then create a formatted PPT-ready table with Pearson, Spearman, and Kendall.
"""
import os
import csv
import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr
from collections import defaultdict

# ---- Config ----
BASE_DIR = r'E:\论文工作\Selected_HIs'
SELECTED_HIS = ['HI01', 'HI06', 'HI10', 'HI12', 'HI14', 'HI15']
BATTERIES = ['B0005', 'B0006', 'B0007', 'B0018']

HI_NAMES = {
    'HI01': '等压升充电时间',
    'HI06': '放电电压曲线面积',
    'HI10': '欧姆内阻(优化)',
    'HI12': '放电到2.7V的时间',
    'HI14': '容量增量峰值',
    'HI15': '放电最大温升速率',
}
HI_DIMS = {
    'HI01': '充电时间',
    'HI06': '放电能量',
    'HI10': '阻抗',
    'HI12': '放电容量',
    'HI15': '温度',
    'HI14': '电化学',
}

# Load existing Pearson+Spearman from Correlation_Summary.csv
existing = {}
with open(r'E:\论文工作\HI_Extraction\Correlation_Summary.csv', 'r', encoding='utf-8-sig') as f:
    reader = csv.DictReader(f)
    for row in reader:
        hi = row['HI']
        bat = row['Battery']
        key = (hi, bat)
        existing[key] = {
            'pearson': float(row['Pearson_r']),
            'spearman': float(row['Spearman_r']),
        }

# Compute Kendall from cleaned data
folder_map = {}
for d in os.listdir(BASE_DIR):
    dpath = os.path.join(BASE_DIR, d)
    if os.path.isdir(dpath):
        hi_id = d.split('_')[0]
        folder_map[hi_id] = dpath

results = {}

for hi_id in SELECTED_HIS:
    folder = folder_map[hi_id]
    csv_path = os.path.join(folder, f'{hi_id}_values.csv')
    if not os.path.exists(csv_path):
        print(f'WARNING: {csv_path} not found')
        continue

    # Read CSV
    with open(csv_path, 'r', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    for bat in BATTERIES:
        soh_col = f'{bat}_SOH'
        cleaned_col = f'{bat}_{hi_id}_cleaned'

        soh_vals = []
        hi_vals = []

        for row in rows:
            s = row.get(soh_col, '').strip()
            h = row.get(cleaned_col, '').strip()
            if s == '' or s == 'nan' or h == '' or h == 'nan':
                continue
            soh_vals.append(float(s))
            hi_vals.append(float(h))

        soh_arr = np.array(soh_vals)
        hi_arr = np.array(hi_vals)

        if len(soh_arr) < 5:
            print(f'WARNING: {hi_id} {bat}: only {len(soh_arr)} valid points')
            continue

        # Kendall's tau
        tau, k_pval = kendalltau(soh_arr, hi_arr)

        # Also recompute Pearson and Spearman to verify against existing
        r, p_pval = pearsonr(soh_arr, hi_arr)
        rho, s_pval = spearmanr(soh_arr, hi_arr)

        key = (hi_id, bat)
        results[key] = {
            'pearson': r,
            'spearman': rho,
            'kendall': tau,
            'n_points': len(soh_arr),
        }

        # Compare with existing
        e = existing.get(key, {})
        if e:
            r_diff = abs(r - e['pearson'])
            rho_diff = abs(rho - e['spearman'])
            if r_diff > 0.001 or rho_diff > 0.001:
                print(f'  NOTE {hi_id} {bat}: recomputed Pearson diff={r_diff:.6f}, Spearman diff={rho_diff:.6f}')

# ---- Build formatted table ----
print()
print("=" * 110)
print("TABLE: 6 Selected HIs × 4 Batteries — Pearson / Spearman / Kendall Correlations with SOH")
print("=" * 110)
print()

# Header
header = f"{'HI':<8} {'维度':<10} {'电池':<8} {'Pearson r':>10} {'Spearman ρ':>10} {'Kendall τ':>10} {'|r|均值':>10} {'数据点':>8}"
print(header)
print("-" * 110)

# Sort by HI order
for hi_id in SELECTED_HIS:
    hi_name = HI_NAMES[hi_id]
    hi_dim = HI_DIMS[hi_id]
    first = True
    for bat in BATTERIES:
        key = (hi_id, bat)
        if key not in results:
            continue
        r = results[key]
        p = r['pearson']
        s = r['spearman']
        k = r['kendall']
        # Average of absolute values
        avg_abs = (abs(p) + abs(s) + abs(k)) / 3.0
        n = r['n_points']

        print(f"{hi_id:<8} {hi_dim:<10} {bat:<8} {p:>10.4f} {s:>10.4f} {k:>10.4f} {avg_abs:>10.4f} {n:>8}")

    # Print mean across batteries for this HI
    ps = [results[(hi_id, b)]['pearson'] for b in BATTERIES if (hi_id, b) in results]
    ss = [results[(hi_id, b)]['spearman'] for b in BATTERIES if (hi_id, b) in results]
    ks = [results[(hi_id, b)]['kendall'] for b in BATTERIES if (hi_id, b) in results]
    if ps:
        mean_p = np.mean(np.abs(ps))
        mean_s = np.mean(np.abs(ss))
        mean_k = np.mean(np.abs(ks))
        print(f"{'':>8} {'':>10} {'均值':<8} {mean_p:>10.4f} {mean_s:>10.4f} {mean_k:>10.4f} {(mean_p+mean_s+mean_k)/3:>10.4f}")
    print()

# ---- Save to CSV for PPT import ----
output_csv = r'E:\论文工作\Selected_HIs\Correlation_Table_6HI.csv'
with open(output_csv, 'w', newline='', encoding='utf-8-sig') as f:
    writer = csv.writer(f)
    writer.writerow(['健康因子', '维度', '电池', 'Pearson r', 'Spearman ρ', 'Kendall τ', '均值|r|', '数据点'])
    for hi_id in SELECTED_HIS:
        hi_name = HI_NAMES[hi_id]
        hi_dim = HI_DIMS[hi_id]
        for bat in BATTERIES:
            key = (hi_id, bat)
            if key not in results:
                continue
            r = results[key]
            writer.writerow([hi_name, hi_dim, bat, f"{r['pearson']:.4f}",
                           f"{r['spearman']:.4f}", f"{r['kendall']:.4f}",
                           f"{(abs(r['pearson'])+abs(r['spearman'])+abs(r['kendall']))/3:.4f}",
                           r['n_points']])
        # Mean row
        ps = [results[(hi_id, b)]['pearson'] for b in BATTERIES if (hi_id, b) in results]
        ss = [results[(hi_id, b)]['spearman'] for b in BATTERIES if (hi_id, b) in results]
        ks = [results[(hi_id, b)]['kendall'] for b in BATTERIES if (hi_id, b) in results]
        if ps:
            writer.writerow([f'{hi_name} 均值', hi_dim, 'Avg',
                           f"{np.mean(np.abs(ps)):.4f}",
                           f"{np.mean(np.abs(ss)):.4f}",
                           f"{np.mean(np.abs(ks)):.4f}",
                           f"{(np.mean(np.abs(ps))+np.mean(np.abs(ss))+np.mean(np.abs(ks)))/3:.4f}", ''])

print(f"\nCSV saved to: {output_csv}")
print("Done!")
