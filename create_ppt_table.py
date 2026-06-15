"""
Create PPTX slide with Pearson/Spearman/Kendall correlation table
for 6 selected HIs × 4 batteries.
"""
import os
import numpy as np
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn

# ---- Data (from computed results) ----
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

# Results: (hi_id, battery) -> {pearson, spearman, kendall, n_points}
# From the script output above
data = {
    ('HI01', 'B0005'): ( 0.9318,  0.9185,  0.8813, 169),
    ('HI01', 'B0006'): ( 0.9560,  0.9713,  0.9248, 169),
    ('HI01', 'B0007'): ( 0.9912,  0.9883,  0.9333, 169),
    ('HI01', 'B0018'): ( 0.9885,  0.9779,  0.8921, 134),
    ('HI06', 'B0005'): ( 0.9844,  0.9961,  0.9620, 169),
    ('HI06', 'B0006'): ( 0.9940,  0.9977,  0.9685, 169),
    ('HI06', 'B0007'): ( 0.9914,  0.9972,  0.9675, 169),
    ('HI06', 'B0018'): ( 0.9910,  0.9928,  0.9413, 134),
    ('HI10', 'B0005'): (-0.9826, -0.9821, -0.9127, 169),
    ('HI10', 'B0006'): (-0.9913, -0.9911, -0.9410, 169),
    ('HI10', 'B0007'): (-0.9682, -0.9833, -0.9040, 169),
    ('HI10', 'B0018'): (-0.9897, -0.9864, -0.9090, 134),
    ('HI12', 'B0005'): ( 0.9996,  0.9989,  0.9794, 169),
    ('HI12', 'B0006'): ( 0.9992,  0.9988,  0.9806, 169),
    ('HI12', 'B0007'): ( 0.9996,  0.9984,  0.9744, 169),
    ('HI12', 'B0018'): ( 0.9975,  0.9945,  0.9541, 134),
    ('HI14', 'B0005'): ( 0.8632,  0.9150,  0.8721, 169),
    ('HI14', 'B0006'): (-0.9350, -0.9015, -0.7330, 169),
    ('HI14', 'B0007'): ( 0.9985,  0.9948,  0.9608, 169),
    ('HI14', 'B0018'): (-0.7994, -0.8169, -0.6186, 134),
    ('HI15', 'B0005'): (-0.9622, -0.9849, -0.9038, 169),
    ('HI15', 'B0006'): (-0.9765, -0.9852, -0.9126, 169),
    ('HI15', 'B0007'): (-0.9585, -0.9247, -0.7672, 169),
    ('HI15', 'B0018'): (-0.9543, -0.9154, -0.7597, 134),
}

HI_ORDER = ['HI01', 'HI06', 'HI10', 'HI12', 'HI14', 'HI15']
BATTERIES = ['B0005', 'B0006', 'B0007', 'B0018']

# ---- Build PPT ----
prs = Presentation()
prs.slide_width = Inches(13.33)  # 16:9 widescreen
prs.slide_height = Inches(7.5)

slide_layout = prs.slide_layouts[6]  # blank
slide = prs.slides.add_slide(slide_layout)

# Title
title_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.2), Inches(12.33), Inches(0.6))
tf = title_box.text_frame
tf.word_wrap = True
p = tf.paragraphs[0]
p.text = '精选6个健康因子与SOH的相关性系数汇总 (cleaned data)'
p.font.size = Pt(22)
p.font.bold = True
p.font.color.rgb = RGBColor(0x1A, 0x3C, 0x6E)
p.alignment = PP_ALIGN.CENTER

# Subtitle
sub_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.75), Inches(12.33), Inches(0.35))
tf2 = sub_box.text_frame
p2 = tf2.paragraphs[0]
p2.text = 'Pearson r / Spearman ρ / Kendall τ — 基于清洗后(cleaned)数据计算 | HI10/HI14/HI15为负相关(取绝对值后与SOH高度相关)'
p2.font.size = Pt(11)
p2.font.color.rgb = RGBColor(0x66, 0x66, 0x66)
p2.alignment = PP_ALIGN.CENTER

# ---- Create Table ----
# Rows: header + 6 HI groups × (4 batteries + 1 mean) = 1 + 30 = 31 rows
# Columns: HI, 健康因子, 维度, 电池, Pearson r, Spearman ρ, Kendall τ, |r|均值
n_cols = 8
n_rows = 1 + sum(5 for _ in HI_ORDER) + 1  # header + 5 per HI + 1 grand mean

# But this is too many rows. Let's reorganize: each HI as row, columns spread for batteries
# Better: 7 rows (header + 6 HIs) × multiple columns
# Let's try: HI | 维度 | B0005-P | B0005-S | B0005-K | B0006-P | B0006-S | B0006-K | ...
# That's 2 + 4*3 = 14 columns

# Actually let me reconsider. For PPT readability, a 31-row table is fine with small font.
# Let me use a clean grouped-row layout.

n_rows = 1  # header
row_hi_start = {}  # track where each HI group starts
for hi in HI_ORDER:
    row_hi_start[hi] = n_rows
    n_rows += 4  # 4 batteries
    n_rows += 1  # mean

# Actually let me make it simpler: 1 header + 24 data rows + 6 mean rows + 1 overall mean
n_rows = 1 + 24 + 6
# Wait, that's 31. That's fine for a PPT table.

# Let me restructure as a proper table with the following columns:
# 健康因子 | 维度 | 电池 | Pearson r | Spearman ρ | Kendall τ
cols = ['健康因子', '维度', '电池', 'Pearson r', 'Spearman ρ', 'Kendall τ']
n_cols = len(cols)

# Row computation
row_data = []  # list of tuples
for hi in HI_ORDER:
    for bat in BATTERIES:
        if (hi, bat) in data:
            p, s, k, _ = data[(hi, bat)]
            row_data.append((HI_NAMES[hi], HI_DIMS[hi], bat, p, s, k, False))
    # Mean row
    ps = [data[(hi, b)][0] for b in BATTERIES if (hi, b) in data]
    ss = [data[(hi, b)][1] for b in BATTERIES if (hi, b) in data]
    ks = [data[(hi, b)][2] for b in BATTERIES if (hi, b) in data]
    if ps:
        row_data.append((HI_NAMES[hi], HI_DIMS[hi], 'Avg', np.mean(np.abs(ps)), np.mean(np.abs(ss)), np.mean(np.abs(ks)), True))

n_rows = 1 + len(row_data)  # header + data

# Table dimensions
left = Inches(0.8)
top = Inches(1.3)
width = Inches(11.7)
height = Inches(5.8)

table_shape = slide.shapes.add_table(n_rows, n_cols, left, top, width, height)
table = table_shape.table

# Set column widths
col_widths = [Inches(2.6), Inches(1.3), Inches(0.9), Inches(1.4), Inches(1.4), Inches(1.4)]
for i, w in enumerate(col_widths):
    table.columns[i].width = w

# ... remaining goes in last column (not used, we have exactly 6 cols)

# Style header row
for j, col_name in enumerate(cols):
    cell = table.cell(0, j)
    cell.text = col_name
    for paragraph in cell.text_frame.paragraphs:
        paragraph.font.size = Pt(11)
        paragraph.font.bold = True
        paragraph.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        paragraph.alignment = PP_ALIGN.CENTER
    # Blue background
    tcPr = cell._tc.get_or_add_tcPr()
    solidFill = cell._tc.makeelement(qn('a:solidFill'), {})
    srgbClr = cell._tc.makeelement(qn('a:srgbClr'), {'val': '1A3C6E'})
    solidFill.append(srgbClr)
    tcPr.append(solidFill)

# Fill data rows
for i, (hi_name, dim, bat, pearson, spearman, kendall, is_mean) in enumerate(row_data):
    row_idx = i + 1
    values = [hi_name, dim, bat,
              f'{pearson:.4f}',
              f'{spearman:.4f}',
              f'{kendall:.4f}']

    for j, val in enumerate(values):
        cell = table.cell(row_idx, j)
        cell.text = val
        for paragraph in cell.text_frame.paragraphs:
            paragraph.font.size = Pt(10)
            paragraph.alignment = PP_ALIGN.CENTER

            if is_mean:
                paragraph.font.bold = True
                paragraph.font.italic = True

            # Color: negative correlations in red
            if j >= 3:
                try:
                    v = float(val)
                    if v < 0:
                        paragraph.font.color.rgb = RGBColor(0xCC, 0x33, 0x33)
                    else:
                        paragraph.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
                except:
                    paragraph.font.color.rgb = RGBColor(0x22, 0x22, 0x22)

        # Cell background
        tcPr = cell._tc.get_or_add_tcPr()
        solidFill = cell._tc.makeelement(qn('a:solidFill'), {})

        if is_mean:
            color = 'D6E4F0'  # light blue for mean rows
        elif (row_idx - 1) // 5 % 2 == 0:
            color = 'F5F7FA'  # light gray for alternating HI groups
        else:
            color = 'FFFFFF'

        srgbClr = cell._tc.makeelement(qn('a:srgbClr'), {'val': color})
        solidFill.append(srgbClr)
        tcPr.append(solidFill)

    # Merge the first two columns for mean rows (HI + dim already filled)
    # Actually, for mean rows, let's merge col 0+1 to make it cleaner
    if is_mean:
        # Set col 0 to just the HI name, col 1 empty
        table.cell(row_idx, 0).text = hi_name + ' (均值)'
        table.cell(row_idx, 1).text = dim
        for paragraph in table.cell(row_idx, 0).text_frame.paragraphs:
            paragraph.font.size = Pt(10)
            paragraph.font.bold = True
            paragraph.font.italic = True
            paragraph.alignment = PP_ALIGN.CENTER

# ---- Footer note ----
note_box = slide.shapes.add_textbox(Inches(0.8), Inches(7.1), Inches(11.7), Inches(0.3))
tf3 = note_box.text_frame
p3 = tf3.paragraphs[0]
p3.text = ('注：Pearson/Spearman值来源于HI_Extraction/Correlation_Summary.csv，Kendall值基于Selected_HIs中cleaned序列计算。'
           'HI10(欧姆内阻)为负相关——内阻增大→SOH下降；HI14(B0006/B0018)负相关需关注。均值行使用绝对值平均。')
p3.font.size = Pt(8)
p3.font.color.rgb = RGBColor(0x99, 0x99, 0x99)

# ---- Save ----
output_path = r'E:\论文工作\Selected_HIs_Correlation_Table.pptx'
prs.save(output_path)
print(f'PPT saved to: {output_path}')
print('Done!')
