# NASA Ames PCoE Battery Dataset — B0005, B0006, B0007, B0018

## 数据来源

**NASA Ames Prognostics Center of Excellence (PCoE)**  
数据集原始发布: B. Saha & K. Goebel (2007)  
官方下载地址: https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip  
NASA 数据仓库页面: https://www.nasa.gov/content/prognostics-center-of-excellence-data-set-repository

## 电池信息

| 属性 | 详情 |
|------|------|
| **电池编号** | B0005, B0006, B0007, B0018 |
| **分组** | Group 1（室温） |
| **充电模式** | CC (1.5A) 恒流充至 4.2V，然后 CV 恒压充至电流降至 20mA |
| **放电模式** | CC (2A) 恒流放至截止电压 |
| **放电截止电压** | B0005: 2.7V, B0006: 2.5V, B0007: 2.2V, B0018: 2.5V |
| **阻抗测试** | EIS 扫频 0.1Hz – 5kHz |
| **寿命终止标准** | 容量衰减 30%（从 2Ahr 降至 1.4Ahr） |
| **数据格式** | MATLAB `.mat` 文件 |

## 典型用途

- B0005, B0006, B0007: 通常用于**训练**预测模型
- B0018: 通常用于**测试**预测模型
- 常用于电池 SOH（健康状态）估计、RUL（剩余使用寿命）预测等任务

## 文件结构

每个 `.mat` 文件包含该电池的充放电循环数据，包括:
- 电压 (Voltage)
- 电流 (Current)
- 温度 (Temperature)
- 容量 (Capacity)
- 充放电循环次数
- EIS 阻抗谱数据

## 引用

如果使用此数据集，请引用:
> B. Saha and K. Goebel (2007). "Battery Data Set", NASA Ames Prognostics Data Repository, NASA Ames Research Center, Moffett Field, CA.

## 下载日期

2026-06-02
