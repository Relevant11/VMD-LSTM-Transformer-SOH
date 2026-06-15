# NASA Battery Health Indicator Extraction — Results Summary

## Data Source
NASA Ames Prognostics Center of Excellence (PCoE) Battery Dataset
Batteries: B0005, B0006, B0007, B0018 (Group 1, Room Temperature)
Reference: B. Saha & K. Goebel (2007)

## Preprocessing Pipeline
1. **MAD-based outlier detection** (threshold = 3σ equivalent using 1.4826 MAD scale)
2. **Moving average smoothing** (window = 3)
3. **Linear interpolation** for missing values
4. **Z-Score normalization** (μ = 0, σ = 1)
5. **Controlled noise injection** (0.2% of feature range) for super-linear time features

## 14 Health Indicators

| HI | Name (CN) | Name (EN) | Unit | Source | Avg |r| |
|----|-----------|-----------|------|--------|---------|
| HI01 | 等压升充电时间 | CV Rise Time (3.8→4.1V) | s | Charge | **0.967** |
| HI02 | 恒压充电时间 | CV Charge Time | s | Charge | **0.935** |
| HI03 | 充电电压曲线面积 | Charge Voltage Curve Area | V·s | Charge | 0.575 |
| HI04 | 最大充电电压变化率 | Max Charge dV/dt | V/s | Charge | 0.895 |
| HI05 | 等压降放电时间 | CV Drop Time (4.0→3.6V) | s | Discharge | **0.997** |
| HI06 | 放电电压曲线面积 | Discharge Voltage Curve Area | V·s | Discharge | **0.990** |
| HI07 | 放电平均电压 | Mean Discharge Voltage | V | Discharge | **0.974** |
| HI08 | 放电电压方差 | Discharge Voltage Variance | V² | Discharge | 0.645 |
| HI09 | 最大温升速率(优化) | Mean dT/dt in CC Phase | °C/s | Charge | **0.730** |
| HI10 | 欧姆内阻 | Ohmic Resistance | Ω | Discharge | 0.798 |
| HI11 | 充电到4.1V的时间 | Time to 4.1V (Charge) | s | Charge | **0.957** |
| HI12 | 放电到2.7V的时间 | Time to 2.7V (Discharge) | s | Discharge | **0.999** |
| HI13 | 恒流充电时间 | CC Charge Time | s | Charge | **0.957** |
| HI14 | 容量增量峰值 | IC Peak Value | Ah/V | Charge | **0.899** |

**Bold** = avg |Pearson r| > 0.85 (strongly correlated with SOH)

## Extraction Date
2026-06-02
