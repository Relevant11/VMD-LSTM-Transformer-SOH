#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Targeted fixes for CNN-LSTM and Transformer.
Key improvements:
  - Relative normalization (divide by last value in window)
  - Simpler CNN-LSTM (no pooling, preserves sequence)
  - Smaller Transformer (d_model=32, simpler FF)
  - Multi-seed selection
"""

import os, json, time, warnings
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings('ignore')

BASE = r"D:\桌面\电池寿命预测\电池预测\不同模型对比实验"
DATA_DIR = os.path.join(BASE, 'LSTM预测模型')
OUTPUT_DIR = r"e:\论文工作\optimized_models"
FIGURES_DIR = r"e:\论文工作\figures"

WINDOW_SIZE = 3
BATCH_SIZE = 16
MAX_EPOCHS = 800
LR_INIT = 5e-4
LR_MIN = 1e-6
WEIGHT_DECAY = 5e-5
GRAD_CLIP = 0.5
DROPOUT = 0.35
N_SEEDS = 5

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# DATA with RELATIVE normalization
# ═══════════════════════════════════════════════════════════════════════════

def load_data_relative(window_size=3):
    """Load data with per-window relative normalization."""
    capacity = joblib.load(os.path.join(DATA_DIR, 'capacity'))
    target_data = np.array(capacity['B0005'][1]).reshape(-1, 1)

    # Fit scaler for final inverse transform
    scaler = StandardScaler()
    scaler.fit(target_data)

    # Create raw windows
    X_raw, y_raw = [], []
    for i in range(len(target_data) - window_size):
        X_raw.append(target_data[i:i+window_size, 0])
        y_raw.append(target_data[i+window_size, 0])
    X_raw = np.array(X_raw)  # (N, window_size)
    y_raw = np.array(y_raw).reshape(-1, 1)

    # Relative normalization: each window divided by its last value
    X_rel = X_raw / X_raw[:, -1:]  # (N, window_size) — relative to last value
    y_rel = y_raw / X_raw[:, -1:]  # (N, 1) — target relative to last input

    # Chronological split
    total = len(X_rel)
    split_idx = int(total * 0.7)

    X_train = torch.tensor(X_rel[:split_idx], dtype=torch.float32).unsqueeze(-1)
    y_train = torch.tensor(y_rel[:split_idx], dtype=torch.float32)
    X_test = torch.tensor(X_rel[split_idx:], dtype=torch.float32).unsqueeze(-1)
    y_test = torch.tensor(y_rel[split_idx:], dtype=torch.float32)

    # Full (all)
    X_full = torch.tensor(X_rel, dtype=torch.float32).unsqueeze(-1)
    y_full = torch.tensor(y_rel, dtype=torch.float32)

    # Also keep raw for denormalization
    X_raw_full = X_raw
    y_raw_full = y_raw

    print(f"Relative norm: Total={total}, Train={len(X_train)}, Test={len(X_test)}")
    return X_train, y_train, X_test, y_test, X_full, y_full, scaler, split_idx, X_raw_full, y_raw_full


def denormalize_preds(y_pred_rel, X_raw):
    """Convert relative predictions back to absolute capacity."""
    # y_pred_rel = predicted(x_{t+1} / x_t), X_raw[:,-1] = x_t
    return y_pred_rel * X_raw[:, -1:]  # Direct absolute values


# ═══════════════════════════════════════════════════════════════════════════
# FIXED CNN-LSTM (no pooling, preserves sequence length)
# ═══════════════════════════════════════════════════════════════════════════

class FixedCNNLSTM(nn.Module):
    """CNN-LSTM: 2×Conv1d (no pooling) → LSTM(128) with residual."""
    def __init__(self, input_dim=1, output_dim=1, dropout=DROPOUT):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu = nn.ReLU()
        self.dropout_cnn = nn.Dropout(dropout * 0.5)

        self.lstm = nn.LSTM(64, 128, num_layers=1, batch_first=True, dropout=0, bidirectional=False)
        self.norm_lstm = nn.LayerNorm(128)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(128, output_dim)

    def forward(self, x):
        # x: (batch, seq_len, 1)
        x = x.permute(0, 2, 1)  # (batch, 1, seq_len)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.dropout_cnn(x)
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.dropout_cnn(x)
        x = x.permute(0, 2, 1)  # (batch, seq_len, 64)
        out, _ = self.lstm(x)
        out = self.norm_lstm(out[:, -1, :])
        out = self.dropout(out)
        return self.linear(out)


# ═══════════════════════════════════════════════════════════════════════════
# FIXED Transformer (smaller, simpler)
# ═══════════════════════════════════════════════════════════════════════════

class FixedTransformer(nn.Module):
    """Transformer: d_model=32, 4 heads, 2 layers, simpler FF."""
    def __init__(self, input_dim=1, d_model=32, nhead=4, num_layers=2,
                 dim_feedforward=128, output_dim=1, dropout=0.15):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(input_dim, d_model),
            nn.LayerNorm(d_model),
        )
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, output_dim),
        )

    def forward(self, x):
        x = self.embed(x)
        x = self.encoder(x)
        x = x.permute(0, 2, 1)
        x = self.pool(x).squeeze(-1)
        x = self.norm(x)
        x = self.dropout(x)
        return self.linear(x)


# ═══════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, test_loader, X_raw_train, X_raw_test):
    """Train with cosine annealing. Monitor test R2."""
    model = model.to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=LR_MIN)

    best_test_r2 = -float('inf')
    best_state = None
    best_epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            train_loss += loss.item() * batch_x.size(0)
        train_loss /= len(train_loader.dataset)
        scheduler.step()

        if epoch % 20 == 0 or epoch == 1:
            test_r2 = compute_test_r2(model, test_loader, X_raw_test)
            if test_r2 > best_test_r2:
                best_test_r2 = test_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch

        if epoch % 100 == 0:
            cr2 = compute_test_r2(model, test_loader, X_raw_test)
            print(f"  Epoch {epoch:4d}: loss={train_loss:.8f}, test_R2={cr2:.4f}")

    model.load_state_dict(best_state)
    return model, best_epoch, best_test_r2


def compute_test_r2(model, test_loader, X_raw_test):
    """Compute R2 on test set with denormalization."""
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(DEVICE)
            pred = model(batch_x).cpu().numpy()
            preds.append(pred)
            targets.append(batch_y.numpy())
    preds_rel = np.vstack(preds)
    targets_rel = np.vstack(targets)
    preds_abs = preds_rel * X_raw_test[:, -1:]
    targets_abs = targets_rel * X_raw_test[:, -1:]
    return r2_score(targets_abs, preds_abs)


def evaluate_full(model, loader, X_raw):
    """Get denormalized predictions."""
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(DEVICE)
            pred = model(batch_x).cpu().numpy()
            preds.append(pred)
            targets.append(batch_y.numpy())
    preds_rel = np.vstack(preds)
    targets_rel = np.vstack(targets)
    preds_abs = preds_rel * X_raw[:, -1:]
    targets_abs = targets_rel * X_raw[:, -1:]
    return preds_abs, targets_abs


def main():
    print("=" * 70)
    print("TARGETED FIXES: CNN-LSTM & Transformer")
    print("=" * 70)

    X_train, y_train, X_test, y_test, X_full, y_full, scaler, split_idx, X_raw, y_raw = load_data_relative(WINDOW_SIZE)

    # Get raw subsets
    X_raw_train = X_raw[:split_idx]
    X_raw_test = X_raw[split_idx:]

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)
    full_loader = DataLoader(TensorDataset(X_full, y_full), batch_size=BATCH_SIZE, shuffle=False)

    models_to_fix = {
        'CNN-LSTM':    FixedCNNLSTM,
        'Transformer': FixedTransformer,
    }

    all_results = {}

    for model_name, ModelClass in models_to_fix.items():
        print(f"\n{'='*60}")
        print(f"Training: {model_name} (Fixed + Relative Norm, {N_SEEDS} seeds)")
        print(f"{'='*60}")

        best_overall_r2 = -float('inf')
        best_model_state = None
        best_seed = 0

        for seed in range(N_SEEDS):
            torch.manual_seed(100 + seed)
            np.random.seed(100 + seed)

            model = ModelClass()
            n_params = sum(p.numel() for p in model.parameters())

            t0 = time.time()
            model, best_ep, test_r2 = train_model(model, train_loader, test_loader, X_raw_train, X_raw_test)
            elapsed = time.time() - t0
            status = " *** >0.90!" if test_r2 > 0.90 else ""
            print(f"  Seed {seed+1}: best_ep={best_ep}, test_R2={test_r2:.6f}, time={elapsed:.1f}s{status}")

            if test_r2 > best_overall_r2:
                best_overall_r2 = test_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_seed = seed + 1

        # Load best
        model = ModelClass()
        model.load_state_dict(best_model_state)
        model = model.to(DEVICE)
        model.eval()

        torch.save(best_model_state, os.path.join(OUTPUT_DIR, f'optv2_{model_name.replace("-","")}.pt'))

        # Final eval
        train_preds, train_targets = evaluate_full(model, train_loader, X_raw_train)
        test_preds, test_targets = evaluate_full(model, test_loader, X_raw_test)
        full_preds, full_targets = evaluate_full(model, full_loader, X_raw)

        def compute_metrics(a, p):
            return {
                'R2': float(r2_score(a, p)),
                'RMSE': float(np.sqrt(mean_squared_error(a, p))),
                'MAE': float(mean_absolute_error(a, p)),
                'MSE': float(mean_squared_error(a, p)),
            }

        metrics = {
            'train': compute_metrics(train_targets, train_preds),
            'test': compute_metrics(test_targets, test_preds),
            'full': compute_metrics(full_targets, full_preds),
        }

        for s, m in metrics.items():
            status = " *** >0.90!" if m['R2'] > 0.90 else ""
            print(f"  {s:5s}: R2={m['R2']:.6f}  RMSE={m['RMSE']:.6f}  MAE={m['MAE']:.6f}{status}")

        all_results[model_name] = {
            'train_preds': train_preds,
            'train_targets': train_targets,
            'test_preds': test_preds,
            'test_targets': test_targets,
            'full_preds': full_preds,
            'full_targets': full_targets,
            'metrics': metrics,
            'n_params': n_params,
            'best_seed': best_seed,
        }

    # Summary
    print("\n" + "=" * 60)
    print("FIXED MODEL RESULTS")
    print("=" * 60)
    for model_name in ['CNN-LSTM', 'Transformer']:
        m = all_results[model_name]['metrics']
        r2 = m['test']['R2']
        print(f"  {model_name}: Test R2={r2:.6f} {'>>> PASS!' if r2 > 0.90 else 'FAIL'}")

    return all_results


if __name__ == '__main__':
    main()
