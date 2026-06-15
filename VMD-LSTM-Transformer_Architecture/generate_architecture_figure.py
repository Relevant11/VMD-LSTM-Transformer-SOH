"""
SCI论文级别 VMD-LSTM-Transformer 模型框架图
==========================================
生成符合期刊投稿标准的高分辨率模型架构图
- 600 DPI, 矢量格式元素
- 色盲友好配色 + 灰度兼容
- 中英文双版本
- 可直接用于SCI论文投稿

作者: 胡一鸣
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Arc, Polygon
import matplotlib.patheffects as pe
import numpy as np

# ================== 配色方案 (Colorblind-friendly + Grayscale-safe) ==================
# 参考: Wong, B. (2011) Nature Methods 及 ggsci NPG palette
C = {
    'vmd':       '#3C5488',  # 深蓝 - VMD
    'imf':       '#7A9CC6',  # 浅蓝 - IMF通道
    'lstm':      '#E64B35',  # 红色 - LSTM
    'lstm_light':'#F4A582',  # 浅红
    'trans':     '#4DBBD5',  # 青色 - Transformer
    'trans_light':'#92C5DE', # 浅青
    'fusion':    '#00A087',  # 绿色 - Fusion
    'head':      '#F39B7F',  # 橙色 - MLP
    'output':    '#DC0000',  # 深红 - Output
    'arrow':     '#555555',  # 灰色 - 箭头
    'text':      '#2C2C2C',  # 深灰 - 文字
    'bg_white':  '#FFFFFF',
    'bg_light':  '#F7F9FC',
    'border':    '#CCCCCC',
    'grid':      '#E8E8E8',
}

def hex_to_rgb(hex_color):
    """Convert hex to 0-1 RGB tuple"""
    h = hex_color.lstrip('#')
    return tuple(int(h[i:i+2], 16) / 255.0 for i in (0, 2, 4))

def draw_rounded_box(ax, x, y, w, h, color, alpha=1.0, ec=None, lw=1.5, zorder=2):
    """Draw a rounded rectangle box"""
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.08",
        facecolor=color, edgecolor=ec if ec else C['border'],
        linewidth=lw, alpha=alpha, zorder=zorder
    )
    ax.add_patch(box)

def draw_arrow(ax, x1, y1, x2, y2, color=C['arrow'], lw=2.0, zorder=3, style='->'):
    """Draw an arrow"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                               connectionstyle="arc3,rad=0"), zorder=zorder)

def draw_curved_arrow(ax, x1, y1, x2, y2, rad=0.2, color=C['arrow'], lw=1.8, zorder=3):
    """Draw a curved arrow"""
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw,
                               connectionstyle=f"arc3,rad={rad}"), zorder=zorder)

def add_text(ax, x, y, text, size=10, color=C['text'], weight='normal',
             ha='center', va='center', style='normal', zorder=5):
    """Add text with consistent styling"""
    ax.text(x, y, text, fontsize=size, color=color, fontweight=weight,
            ha=ha, va=va, fontstyle=style, fontfamily='sans-serif',
            zorder=zorder)

def add_math_text(ax, x, y, text, size=10, color=C['text'], zorder=5):
    """Add mathematical notation text"""
    ax.text(x, y, text, fontsize=size, color=color, fontweight='normal',
            ha='center', va='center', fontfamily='serif', fontstyle='italic',
            zorder=zorder)


def create_figure(lang='en', dpi=600):
    """
    Generate the architecture diagram.

    Parameters:
        lang: 'en' for English, 'cn' for Chinese
        dpi: output resolution
    """
    # Set font based on language
    if lang == 'cn':
        matplotlib.rcParams['font.family'] = 'Microsoft YaHei'
        matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans SC']
    else:
        matplotlib.rcParams['font.family'] = 'sans-serif'
        matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

    # Figure dimensions (inches) - wide format for horizontal flow
    fig_width = 18
    fig_height = 9
    fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height), dpi=dpi)
    ax.set_xlim(0, 18)
    ax.set_ylim(0, 9)
    ax.set_aspect('equal')
    ax.axis('off')

    # Background
    fig.patch.set_facecolor(C['bg_white'])
    ax.set_facecolor(C['bg_white'])

    # ===== Title =====
    if lang == 'en':
        title = 'Architecture of the Proposed VMD-LSTM-Transformer Model'
    else:
        title = 'VMD-LSTM-Transformer 模型整体架构'
    ax.text(9, 8.7, title, fontsize=16, fontweight='bold', color=C['text'],
            ha='center', va='center', fontfamily='sans-serif')

    # Subtle separator line under title
    ax.plot([3, 15], [8.45, 8.45], color=C['border'], lw=0.8, zorder=1)

    # ===== Layout Coordinates (modular blocks) =====
    # Main flow: Input → VMD → Multi-Channel → LSTM → Transformer → Fusion → Output
    # Vertical center line ~ y=4.5

    y_center = 5.0  # Main flow center

    # ============================================================
    # ---- Block 0: Input Data ----
    # ============================================================
    bx0, by0, bw0, bh0 = 0.3, y_center - 0.9, 1.6, 1.8
    draw_rounded_box(ax, bx0, by0, bw0, bh0, '#F0F4F8', ec=C['vmd'], lw=2.0)

    if lang == 'en':
        add_text(ax, bx0 + bw0/2, by0 + bh0 - 0.35, 'Battery Capacity', 9,
                 C['vmd'], 'bold')
        add_text(ax, bx0 + bw0/2, by0 + bh0 - 0.7, 'Degradation', 9,
                 C['vmd'], 'bold')
        add_text(ax, bx0 + bw0/2, by0 + bh0 - 1.05, 'Sequence', 9,
                 C['vmd'], 'bold')
        add_text(ax, bx0 + bw0/2, by0 + 0.35, r'$\mathbf{X} \in \mathbb{R}^{T}$', 9,
                 C['text'])
        add_text(ax, bx0 + bw0/2, by0 + 0.1, 'NASA PCoE Dataset', 7, C['arrow'])
    else:
        add_text(ax, bx0 + bw0/2, by0 + bh0 - 0.35, '电池容量', 9, C['vmd'], 'bold')
        add_text(ax, bx0 + bw0/2, by0 + bh0 - 0.7, '退化序列', 9, C['vmd'], 'bold')
        add_text(ax, bx0 + bw0/2, by0 + 0.35, r'$\mathbf{X} \in \mathbb{R}^{T}$', 9, C['text'])
        add_text(ax, bx0 + bw0/2, by0 + 0.1, 'NASA PCoE 数据集', 7, C['arrow'])

    # Arrow: Input → VMD
    draw_arrow(ax, bx0 + bw0, y_center, bx0 + bw0 + 0.6, y_center, C['vmd'], 2.5)

    # ============================================================
    # ---- Block 1: VMD Decomposition ----
    # ============================================================
    # Slightly taller block to accommodate header + IMFs + params without overlap
    bx1, by1, bw1, bh1 = 2.3, y_center - 1.3, 2.2, 2.8
    draw_rounded_box(ax, bx1, by1, bw1, bh1, hex_to_rgb(C['vmd']), alpha=0.12, ec=C['vmd'], lw=2.5)

    # VMD header bar
    draw_rounded_box(ax, bx1 + 0.1, by1 + bh1 - 0.55, bw1 - 0.2, 0.45,
                     C['vmd'], alpha=0.9)
    if lang == 'en':
        add_text(ax, bx1 + bw1/2, by1 + bh1 - 0.32, 'VMD Decomposition', 9.5,
                 C['bg_white'], 'bold')
    else:
        add_text(ax, bx1 + bw1/2, by1 + bh1 - 0.32, 'VMD 变分模态分解', 9.5,
                 C['bg_white'], 'bold')

    # IMF outputs inside VMD block (stacked upward from bottom)
    imf_y_start = by1 + 0.25
    imf_h = 0.30
    imf_colors = ['#1A3C6E', '#2E5A9E', '#4B7FCC', '#7AA3E0', '#A8C8F0']
    for i in range(5):
        imf_y = imf_y_start + (4-i) * (imf_h + 0.10)
        draw_rounded_box(ax, bx1 + 0.3, imf_y, bw1 - 0.6, imf_h,
                         imf_colors[i], alpha=0.7, lw=0.5)
        add_text(ax, bx1 + 0.6, imf_y + imf_h/2, f'IMF {i+1}', 6.5,
                 C['bg_white'], 'bold', ha='left')

    # VMD parameters — placed BELOW IMF components, comfortably inside block border
    if lang == 'en':
        add_text(ax, bx1 + bw1/2, by1 + 0.10, 'K = 5 modes, α = 2000', 7.5, C['vmd'])
    else:
        add_text(ax, bx1 + bw1/2, by1 + 0.10, 'K = 5 模态, α = 2000', 7.5, C['vmd'])

    # Arrow: VMD → Multi-channel
    draw_arrow(ax, bx1 + bw1, y_center, bx1 + bw1 + 0.5, y_center, C['vmd'], 2.5)

    # ============================================================
    # ---- Block 2: Multi-Channel Input ----
    # ============================================================
    bx2, by2, bw2, bh2 = 4.9, y_center - 0.6, 1.4, 1.2
    draw_rounded_box(ax, bx2, by2, bw2, bh2, hex_to_rgb(C['imf']), alpha=0.15, ec=C['imf'], lw=2.0)

    # Small channel strips
    for i in range(5):
        cy = by2 + 0.15 + i * 0.18
        draw_rounded_box(ax, bx2 + 0.2, cy, bw2 - 0.4, 0.14, imf_colors[i], alpha=0.6, lw=0)
    if lang == 'en':
        add_text(ax, bx2 + bw2/2, by2 - 0.02, 'Multi-Channel', 7.5, C['vmd'], 'bold')
        add_text(ax, bx2 + bw2/2, by2 + bh2 + 0.15, 'Input', 7.5, C['vmd'], 'bold')
        add_text(ax, bx2 + bw2/2, by2 + bh2 + 0.45, r'$\mathbb{R}^{W \times K}$', 8, C['text'])
    else:
        add_text(ax, bx2 + bw2/2, by2 - 0.02, '多通道', 7.5, C['vmd'], 'bold')
        add_text(ax, bx2 + bw2/2, by2 + bh2 + 0.15, '输入', 7.5, C['vmd'], 'bold')
        add_text(ax, bx2 + bw2/2, by2 + bh2 + 0.45, r'$\mathbb{R}^{W \times K}$', 8, C['text'])

    # Arrow: Multi → LSTM
    draw_arrow(ax, bx2 + bw2, y_center, bx2 + bw2 + 0.5, y_center, C['lstm'], 2.5)

    # ============================================================
    # ---- Block 3: LSTM Encoder ----
    # ============================================================
    bx3, by3, bw3, bh3 = 6.8, y_center - 1.3, 2.2, 2.6
    draw_rounded_box(ax, bx3, by3, bw3, bh3, hex_to_rgb(C['lstm']), alpha=0.10, ec=C['lstm'], lw=2.5)

    # LSTM header
    draw_rounded_box(ax, bx3 + 0.1, by3 + bh3 - 0.55, bw3 - 0.2, 0.45,
                     C['lstm'], alpha=0.9)
    if lang == 'en':
        add_text(ax, bx3 + bw3/2, by3 + bh3 - 0.32, 'Bi-LSTM Encoder', 9.5,
                 C['bg_white'], 'bold')
    else:
        add_text(ax, bx3 + bw3/2, by3 + bh3 - 0.32, '双向 LSTM 编码器', 9.5,
                 C['bg_white'], 'bold')

    # LSTM cell visualization (simplified)
    lstm_y = by3 + 0.3
    lstm_h = 1.2
    draw_rounded_box(ax, bx3 + 0.25, lstm_y, bw3 - 0.5, lstm_h,
                     C['bg_white'], ec=C['lstm_light'], lw=1.2)

    # LSTM params — placed in the gap between the module header bar and the white cell
    if lang == 'en':
        add_text(ax, bx3 + bw3/2, lstm_y + lstm_h + 0.22, 'h=32, layers=1, bidirectional', 7, C['lstm'])
    else:
        add_text(ax, bx3 + bw3/2, lstm_y + lstm_h + 0.22, 'h=32, 1层, 双向', 7, C['lstm'])

    # LSTM internal gates — stacked downward within the white cell, clear of borders
    gate_names_en = ['Forget', 'Input', 'Cell', 'Output']
    gate_names_cn = ['遗忘门', '输入门', '细胞状态', '输出门']
    gate_names = gate_names_en if lang == 'en' else gate_names_cn
    for gi, gn in enumerate(gate_names):
        gx = bx3 + 0.30 + gi * 0.41
        gy = lstm_y + lstm_h - 0.25 - gi * 0.25
        draw_rounded_box(ax, gx, gy, 0.35, 0.18, C['lstm_light'], alpha=0.6, lw=0)
        add_text(ax, gx + 0.175, gy + 0.09, gn, 5.5, C['bg_white'], 'bold')

    # Arrow: LSTM → Transformer
    draw_arrow(ax, bx3 + bw3, y_center, bx3 + bw3 + 0.5, y_center, C['trans'], 2.5)

    # ============================================================
    # ---- Block 4: Transformer Encoder ----
    # ============================================================
    # Taller block to accommodate all internal elements without overlap
    bx4, by4, bw4, bh4 = 9.4, y_center - 1.5, 2.4, 3.0
    draw_rounded_box(ax, bx4, by4, bw4, bh4, hex_to_rgb(C['trans']), alpha=0.10, ec=C['trans'], lw=2.5)

    # Transformer header
    draw_rounded_box(ax, bx4 + 0.1, by4 + bh4 - 0.55, bw4 - 0.2, 0.45,
                     C['trans'], alpha=0.9)
    if lang == 'en':
        add_text(ax, bx4 + bw4/2, by4 + bh4 - 0.32, 'Transformer Encoder', 9.5,
                 C['bg_white'], 'bold')
    else:
        add_text(ax, bx4 + bw4/2, by4 + bh4 - 0.32, 'Transformer 编码器', 9.5,
                 C['bg_white'], 'bold')

    # Multi-head attention visualization
    attn_y = by4 + 0.20

    # Attention heads (4 blocks)
    for hi in range(4):
        hx = bx4 + 0.25 + hi * 0.5
        hy = attn_y + 0.35
        draw_rounded_box(ax, hx, hy, 0.4, 0.7, C['trans_light'], alpha=0.5, lw=0)
        add_text(ax, hx + 0.2, hy + 0.35, f'Head\n{hi+1}', 5.5, C['bg_white'], 'bold')
        # Small attention dots
        for di in range(3):
            ax.scatter(hx + 0.2, hy + 0.1 + di * 0.1, s=3, color=C['bg_white'], zorder=6)

    # Q, K, V labels (just above the heads)
    if lang == 'en':
        add_text(ax, bx4 + 0.7, attn_y + 0.15, 'Q', 7, C['trans'], 'bold')
        add_text(ax, bx4 + bw4/2, attn_y + 0.15, 'K', 7, C['trans'], 'bold')
        add_text(ax, bx4 + bw4 - 0.7, attn_y + 0.15, 'V', 7, C['trans'], 'bold')
    else:
        add_text(ax, bx4 + 0.7, attn_y + 0.15, 'Q', 7, C['trans'], 'bold')
        add_text(ax, bx4 + bw4/2, attn_y + 0.15, 'K', 7, C['trans'], 'bold')
        add_text(ax, bx4 + bw4 - 0.7, attn_y + 0.15, 'V', 7, C['trans'], 'bold')

    # "Multi-Head Self-Attention" label — placed above heads, below Q/K/V
    if lang == 'en':
        add_text(ax, bx4 + bw4/2, attn_y + 1.20, 'Multi-Head Self-Attention', 7.5, C['trans'])
    else:
        add_text(ax, bx4 + bw4/2, attn_y + 1.20, '多头自注意力机制', 7.5, C['trans'])

    # Norm + FFN
    draw_rounded_box(ax, bx4 + 0.25, attn_y + 1.45, bw4 - 0.5, 0.4,
                     C['bg_white'], ec=C['trans_light'], lw=1, alpha=0.8)
    if lang == 'en':
        add_text(ax, bx4 + bw4/2, attn_y + 1.65, 'Add & Norm → FFN → Add & Norm', 6.5, C['trans'])
    else:
        add_text(ax, bx4 + bw4/2, attn_y + 1.65, 'Add&Norm → FFN → Add&Norm', 6.5, C['trans'])

    # Transformer params (placed below FFN, clear of the bottom border)
    if lang == 'en':
        add_text(ax, bx4 + bw4/2, attn_y + 2.0, '4 heads, d=32, 1 layer', 7, C['trans'])
    else:
        add_text(ax, bx4 + bw4/2, attn_y + 2.0, '4头注意力, d=32, 1层', 7, C['trans'])

    # Arrow from Transformer to Fusion (main horizontal flow)
    draw_arrow(ax, bx4 + bw4, y_center, bx4 + bw4 + 0.55, y_center, C['trans'], 2.5)

    # ============================================================
    # ---- Block 5: Feature Fusion ----
    # ============================================================
    bx5, by5, bw5, bh5 = 12.1, y_center - 0.6, 1.6, 1.2
    draw_rounded_box(ax, bx5, by5, bw5, bh5, hex_to_rgb(C['fusion']), alpha=0.15, ec=C['fusion'], lw=2.5)

    if lang == 'en':
        add_text(ax, bx5 + bw5/2, by5 + bh5/2 + 0.15, 'Feature', 9.5, C['fusion'], 'bold')
        add_text(ax, bx5 + bw5/2, by5 + bh5/2 - 0.2, 'Fusion', 9.5, C['fusion'], 'bold')
        add_text(ax, bx5 + bw5/2, by5 + bh5/2 - 0.6,
                 r'$\alpha \cdot H_{lstm} + (1-\alpha) \cdot H_{trans}$', 7, C['text'])
        add_text(ax, bx5 + bw5/2, by5 + bh5/2 + 0.5, 'Learnable α', 7, C['fusion'])
    else:
        add_text(ax, bx5 + bw5/2, by5 + bh5/2 + 0.15, '特征', 9.5, C['fusion'], 'bold')
        add_text(ax, bx5 + bw5/2, by5 + bh5/2 - 0.2, '融合', 9.5, C['fusion'], 'bold')
        add_text(ax, bx5 + bw5/2, by5 + bh5/2 - 0.6,
                 r'$\alpha \cdot H_{lstm} + (1-\alpha) \cdot H_{trans}$', 7, C['text'])
        add_text(ax, bx5 + bw5/2, by5 + bh5/2 + 0.5, '可学习 α', 7, C['fusion'])

    # Curved arrow from Transformer to Fusion
    draw_curved_arrow(ax, bx4 + bw4, y_center - 0.3, bx5 + 0.1, y_center - 0.3, rad=0.15, color=C['trans'], lw=2.0)

    # Arrow: Fusion → Pooling
    draw_arrow(ax, bx5 + bw5, y_center, bx5 + bw5 + 0.35, y_center, C['fusion'], 2.2)

    # ============================================================
    # ---- Block 6: Global Pooling + MLP ----
    # ============================================================
    bx6, by6, bw6, bh6 = 13.95, y_center - 1.0, 1.8, 2.0
    draw_rounded_box(ax, bx6, by6, bw6, bh6, hex_to_rgb(C['head']), alpha=0.12, ec=C['head'], lw=2.5)

    # Pooling
    draw_rounded_box(ax, bx6 + 0.2, by6 + bh6 - 0.7, bw6 - 0.4, 0.4,
                     hex_to_rgb(C['head']), alpha=0.15, ec=C['head'], lw=1.2)
    if lang == 'en':
        add_text(ax, bx6 + bw6/2, by6 + bh6 - 0.5, 'Global AvgPool1D', 7.5, C['head'], 'bold')
    else:
        add_text(ax, bx6 + bw6/2, by6 + bh6 - 0.5, '全局平均池化', 7.5, C['head'], 'bold')

    # MLP layers
    mlp_y_start = by6 + 0.15
    for mi, (my, label) in enumerate([(0.7, 'Linear(32→16)'), (1.1, 'GELU+Dropout'),
                                       (0.25, 'Linear(16→1)')]):
        draw_rounded_box(ax, bx6 + 0.25, mlp_y_start + my, bw6 - 0.5, 0.28,
                         C['head'], alpha=0.3 if mi < 2 else 0.7, lw=0)
        add_text(ax, bx6 + bw6/2, mlp_y_start + my + 0.14, label, 6,
                 C['bg_white'] if mi==2 else C['text'], 'bold' if mi==2 else 'normal')

    if lang == 'en':
        add_text(ax, bx6 + bw6/2, mlp_y_start, 'MLP Head', 7.5, C['head'], 'bold')
    else:
        add_text(ax, bx6 + bw6/2, mlp_y_start, 'MLP 预测头', 7.5, C['head'], 'bold')

    # Arrow: MLP → Output
    draw_arrow(ax, bx6 + bw6, y_center, bx6 + bw6 + 0.45, y_center, C['output'], 2.5)

    # ============================================================
    # ---- Block 7: Output ----
    # ============================================================
    bx7, by7, bw7, bh7 = 16.1, y_center - 0.65, 1.5, 1.3
    # Glow effect
    for glow in [3, 2, 1]:
        draw_rounded_box(ax, bx7 - glow*0.02, by7 - glow*0.02, bw7 + glow*0.04, bh7 + glow*0.04,
                         C['output'], alpha=0.06 - glow*0.015, lw=0)
    draw_rounded_box(ax, bx7, by7, bw7, bh7, C['output'], alpha=0.85)

    if lang == 'en':
        add_text(ax, bx7 + bw7/2, by7 + bh7/2 + 0.15, 'SOH / RUL', 11, C['bg_white'], 'bold')
        add_text(ax, bx7 + bw7/2, by7 + bh7/2 - 0.3, 'Prediction', 9, C['bg_white'])
    else:
        add_text(ax, bx7 + bw7/2, by7 + bh7/2 + 0.15, 'SOH / RUL', 11, C['bg_white'], 'bold')
        add_text(ax, bx7 + bw7/2, by7 + bh7/2 - 0.3, '预测输出', 9, C['bg_white'])

    # ============================================================
    # Bottom area: MSE loss formula + color legend
    # (Training Objective box REMOVED)
    # ============================================================
    bottom_y = 1.4

    # MSE formula
    if lang == 'en':
        add_text(ax, 4.0, bottom_y + 0.20,
                 r'$\mathcal{L}_{MSE} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$', 11, C['text'])
    else:
        add_text(ax, 4.0, bottom_y + 0.20,
                 r'$\mathcal{L}_{MSE} = \frac{1}{N}\sum_{i=1}^{N}(y_i - \hat{y}_i)^2$', 11, C['text'])

    # Color Legend
    legend_y = bottom_y - 0.65
    legend_items = [
        (C['vmd'], 'VMD'),
        (C['lstm'], 'Bi-LSTM'),
        (C['trans'], 'Transformer'),
        (C['fusion'], 'Fusion'),
        (C['head'], 'MLP Head'),
        (C['output'], 'Output'),
    ]
    for i, (color, label) in enumerate(legend_items):
        lx = 2.5 + i * 2.5
        rect = mpatches.Rectangle((lx, legend_y), 0.25, 0.18, linewidth=0.8,
                                   edgecolor=color, facecolor=color, alpha=0.7)
        ax.add_patch(rect)
        add_text(ax, lx + 0.5, legend_y + 0.09, label, 7.5, C['text'], ha='left')

    # ============================================================
    # Component Labels (top of each block)
    # ============================================================
    label_offset = 0.4
    component_labels = [
        (bx0 + bw0/2, by0 + bh0 + label_offset, '(a) Input', C['vmd']),
        (bx1 + bw1/2, by1 + bh1 + label_offset, '(b) Signal Decomposition', C['vmd']),
        (bx2 + bw2/2, by2 + bh2 + label_offset + 0.5, '', C['text']),
        (bx3 + bw3/2, by3 + bh3 + label_offset, '(c) Temporal Modeling', C['lstm']),
        (bx4 + bw4/2, by4 + bh4 + label_offset, '(d) Global Attention', C['trans']),
        (bx5 + bw5/2, by5 + bh5 + label_offset, '(e) Fusion', C['fusion']),
        (bx6 + bw6/2, by6 + bh6 + label_offset, '(f) Prediction', C['head']),
        (bx7 + bw7/2, by7 + bh7 + label_offset, '(g) Output', C['output']),
    ]
    for lx, ly, label, color in component_labels:
        if label:
            add_text(ax, lx, ly, label, 7, color)

    # ============================================================
    # Data flow dimension annotations
    # ============================================================
    dim_y = y_center - 1.8
    dim_labels = [
        (bx2 + bw2/2, dim_y, r'$(B, W, K)$', C['imf']),
        (bx3 + bw3/2, dim_y, r'$(B, W, 2H)$', C['lstm']),
        (bx4 + bw4/2, dim_y, r'$(B, W, H)$', C['trans']),
        (bx6 + bw6/2, dim_y, r'$(B, H)$', C['head']),
    ]
    for dx, dy, dlabel, dcolor in dim_labels:
        add_text(ax, dx, dy, dlabel, 7.5, dcolor)

    # ===== Save =====
    suffix = 'en' if lang == 'en' else 'cn'
    output_path = f'e:/论文工作/VMD-LSTM-Transformer_Architecture/VMD-LSTM-Transformer_Architecture_{suffix}_v5.png'
    fig.savefig(output_path, dpi=dpi, bbox_inches='tight', facecolor='white',
                edgecolor='none', pad_inches=0.3)
    # Also save PDF for vector format (better for SCI)
    pdf_path = f'e:/论文工作/VMD-LSTM-Transformer_Architecture/VMD-LSTM-Transformer_Architecture_{suffix}_v5.pdf'
    fig.savefig(pdf_path, dpi=dpi, bbox_inches='tight', facecolor='white',
                edgecolor='none', pad_inches=0.3)

    plt.close(fig)
    return output_path, pdf_path


# ================== Generate Both Versions ==================
if __name__ == '__main__':
    print("Generating English version...")
    en_png, en_pdf = create_figure(lang='en', dpi=600)
    print(f"  PNG: {en_png}")
    print(f"  PDF: {en_pdf}")

    print("Generating Chinese version...")
    cn_png, cn_pdf = create_figure(lang='cn', dpi=600)
    print(f"  PNG: {cn_png}")
    print(f"  PDF: {cn_pdf}")

    print("\nDone! All figures generated at 600 DPI.")
    print("Use PDF format for LaTeX/SCI submission (vector graphics).")
    print("Use PNG format for Word/PowerPoint.")
