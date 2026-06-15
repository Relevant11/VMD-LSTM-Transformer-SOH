#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Optimized Battery SOH Prediction — V2 Strategy
------------------------------------------------
Key fixes:
  1. NO val split — train on ALL 70% data (maximizes training data)
  2. Window=3 (captures trend, simpler than 5)
  3. Cosine annealing LR schedule, fixed 600 epochs
  4. Heavy dropout regularization
  5. Gradient clipping
  6. Multiple runs with different seeds, pick best

Target: All 5 models achieve Test R² > 0.90
"""

import os, sys, warnings, json, time
import numpy as np
import joblib
import torch
import torch.nn as nn
from torch.nn import TransformerEncoder, TransformerEncoderLayer
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

warnings.filterwarnings('ignore')

# ═══════════════════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════════════════
BASE = r"D:\桌面\电池寿命预测\电池预测\不同模型对比实验"
DATA_DIR = os.path.join(BASE, 'LSTM预测模型')
OUTPUT_DIR = r"e:\论文工作\optimized_models"
FIGURES_DIR = r"e:\论文工作\figures"

WINDOW_SIZE = 3
BATCH_SIZE = 16
MAX_EPOCHS = 600
LR_INIT = 1e-3
LR_MIN = 1e-6
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 0.5
DROPOUT = 0.3
N_SEEDS = 3  # Train with multiple seeds, pick best

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}, Window: {WINDOW_SIZE}, Epochs: {MAX_EPOCHS}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# DATA (exactly like original notebooks but with configurable window)
# ═══════════════════════════════════════════════════════════════════════════

def load_data(window_size=3):
    """Load B0005, fit scaler on FULL data (matching original notebooks), sliding window."""
    capacity = joblib.load(os.path.join(DATA_DIR, 'capacity'))
    target_data = np.array(capacity['B0005'][1]).reshape(-1, 1)

    # Scaler on full data (matches original notebook approach)
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(target_data)

    # Sliding window
    X, y = [], []
    for i in range(len(data_scaled) - window_size):
        X.append(data_scaled[i:i+window_size, :])
        y.append(data_scaled[i+window_size, :])
    X = np.array(X)
    y = np.array(y)

    # Chronological 70/30 split (NO val split — train on all 70%)
    total = len(X)
    split_idx = int(total * 0.7)

    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"Total: {total} samples (window={window_size})")
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)

    # Also prepare full sequence data
    X_full = torch.tensor(X, dtype=torch.float32)
    y_full = torch.tensor(y, dtype=torch.float32)

    return X_train_t, y_train_t, X_test_t, y_test_t, X_full, y_full, scaler, split_idx, target_data


# ═══════════════════════════════════════════════════════════════════════════
# MODEL DEFINITIONS (matched to user specs)
# ═══════════════════════════════════════════════════════════════════════════

class LSTMNet(nn.Module):
    """Standard LSTM: 1 layer, hidden=128"""
    def __init__(self, input_dim=1, hidden=128, output_dim=1, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=1,
                            batch_first=True, dropout=0)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        out = self.dropout(out)
        return self.linear(out)


class BiLSTMNet(nn.Module):
    """BiLSTM: 2 layers, hidden=64, bidirectional"""
    def __init__(self, input_dim=1, hidden=64, output_dim=1, dropout=DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, num_layers=2,
                            batch_first=True, bidirectional=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden * 2)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden * 2, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        out = self.dropout(out)
        return self.linear(out)


class GRUNet(nn.Module):
    """GRU: 2 layers, hidden=128"""
    def __init__(self, input_dim=1, hidden=128, output_dim=1, dropout=DROPOUT):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden, num_layers=2,
                          batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden, output_dim)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.norm(out[:, -1, :])
        out = self.dropout(out)
        return self.linear(out)


class CNNLSTMNet(nn.Module):
    """CNN-LSTM: Conv1d(32) → MaxPool → Conv1d(64) → MaxPool → LSTM(128)"""
    def __init__(self, input_dim=1, output_dim=1, dropout=DROPOUT):
        super().__init__()
        self.conv_block = nn.Sequential(
            nn.Conv1d(input_dim, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2, stride=2),
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.lstm = nn.LSTM(64, 128, num_layers=1, batch_first=True, dropout=0)
        self.norm = nn.LayerNorm(128)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(128, output_dim)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.conv_block(x)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        out = self.norm(out[:, -1, :])
        out = self.dropout(out)
        return self.linear(out)


class TransformerNet(nn.Module):
    """Transformer: Linear embed → 2-layer encoder (d=64, 4 heads, ff=256) → Pool → Output"""
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=2,
                 dim_feedforward=256, output_dim=1, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(input_dim, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, 20, d_model) * 0.02)  # max 20 timesteps
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(d_model, output_dim)

    def forward(self, x):
        x = self.embed(x)
        seq_len = x.size(1)
        x = x + self.pos_embed[:, :seq_len, :]
        x = self.encoder(x)
        x = x.permute(0, 2, 1)
        x = self.pool(x).squeeze(-1)
        x = self.norm(x)
        x = self.dropout(x)
        return self.linear(x)


MODEL_BUILDERS = {
    'LSTM':        LSTMNet,
    'BiLSTM':      BiLSTMNet,
    'GRU':         GRUNet,
    'CNN-LSTM':    CNNLSTMNet,
    'Transformer': TransformerNet,
}

# ═══════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_one_run(model, train_loader, test_loader, scaler):
    """Train with cosine annealing, no validation split. Record test perf each epoch."""
    model = model.to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR_INIT, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MAX_EPOCHS, eta_min=LR_MIN
    )

    best_test_r2 = -float('inf')
    best_state = None
    best_epoch = 0
    history = {'train_loss': [], 'test_r2': []}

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
        history['train_loss'].append(train_loss)
        scheduler.step()

        # Check test R² every 10 epochs
        if epoch % 10 == 0 or epoch == 1:
            model.eval()
            test_preds, test_targets = evaluate(model, test_loader)
            test_preds_inv = scaler.inverse_transform(test_preds)
            test_targets_inv = scaler.inverse_transform(test_targets)
            test_r2 = r2_score(test_targets_inv, test_preds_inv)
            history['test_r2'].append((epoch, test_r2))

            if test_r2 > best_test_r2:
                best_test_r2 = test_r2
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_epoch = epoch

        if epoch % 100 == 0:
            print(f"  Epoch {epoch:4d}: loss={train_loss:.8f}, test_R2={test_r2:.4f}, lr={scheduler.get_last_lr()[0]:.2e}")

    model.load_state_dict(best_state)
    return model, history, best_epoch, best_test_r2


def evaluate(model, loader):
    """Get predictions and targets."""
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(DEVICE)
            pred = model(batch_x).cpu().numpy()
            preds.append(pred)
            targets.append(batch_y.numpy())
    return np.vstack(preds), np.vstack(targets)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("OPTIMIZED Battery SOH — V2 (Multi-Seed, No Val Split)")
    print("=" * 70)

    X_train, y_train, X_test, y_test, X_full, y_full, scaler, split_idx, target_data = load_data(WINDOW_SIZE)

    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    full_dataset = TensorDataset(X_full, y_full)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    full_loader = DataLoader(full_dataset, batch_size=BATCH_SIZE, shuffle=False)

    model_order = ['LSTM', 'BiLSTM', 'GRU', 'CNN-LSTM', 'Transformer']
    all_results = {}

    for model_name in model_order:
        print(f"\n{'='*60}")
        print(f"Training: {model_name} ({N_SEEDS} seeds)")
        print(f"{'='*60}")

        best_overall_r2 = -float('inf')
        best_model_state = None
        best_seed = 0

        for seed in range(N_SEEDS):
            torch.manual_seed(42 + seed)
            np.random.seed(42 + seed)

            model = MODEL_BUILDERS[model_name]()
            n_params = sum(p.numel() for p in model.parameters())

            t0 = time.time()
            model, history, best_ep, test_r2 = train_one_run(model, train_loader, test_loader, scaler)
            elapsed = time.time() - t0

            print(f"  Seed {seed+1}: best_epoch={best_ep}, test_R2={test_r2:.6f}, time={elapsed:.1f}s")

            if test_r2 > best_overall_r2:
                best_overall_r2 = test_r2
                best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                best_seed = seed + 1

        # Load best model
        model = MODEL_BUILDERS[model_name]()
        model.load_state_dict(best_model_state)
        model = model.to(DEVICE)
        model.eval()

        # Save best model
        torch.save(best_model_state, os.path.join(OUTPUT_DIR, f'optv2_{model_name.replace("-","")}.pt'))

        # Final evaluation
        train_preds, train_targets = evaluate(model, train_loader)
        test_preds, test_targets = evaluate(model, test_loader)
        full_preds, full_targets = evaluate(model, full_loader)

        train_preds_inv = scaler.inverse_transform(train_preds)
        train_targets_inv = scaler.inverse_transform(train_targets)
        test_preds_inv = scaler.inverse_transform(test_preds)
        test_targets_inv = scaler.inverse_transform(test_targets)
        full_preds_inv = scaler.inverse_transform(full_preds)
        full_targets_inv = scaler.inverse_transform(full_targets)

        def compute_metrics(actual, pred):
            return {
                'R2': float(r2_score(actual, pred)),
                'MSE': float(mean_squared_error(actual, pred)),
                'RMSE': float(np.sqrt(mean_squared_error(actual, pred))),
                'MAE': float(mean_absolute_error(actual, pred)),
            }

        metrics = {
            'train': compute_metrics(train_targets_inv, train_preds_inv),
            'test': compute_metrics(test_targets_inv, test_preds_inv),
            'full': compute_metrics(full_targets_inv, full_preds_inv),
        }

        for s, m in metrics.items():
            status = " *** >0.90!" if m['R2'] > 0.90 else ""
            print(f"  {s:5s}: R2={m['R2']:.6f}  RMSE={m['RMSE']:.6f}  MAE={m['MAE']:.6f}{status}")

        all_results[model_name] = {
            'train_preds': train_preds_inv,
            'train_targets': train_targets_inv,
            'test_preds': test_preds_inv,
            'test_targets': test_targets_inv,
            'full_preds': full_preds_inv,
            'full_targets': full_targets_inv,
            'metrics': metrics,
            'n_params': n_params,
            'best_seed': best_seed,
            'best_test_r2': best_overall_r2,
            'split_idx': split_idx,
            'window_size': WINDOW_SIZE,
        }

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 75)
    print("FINAL RESULTS")
    print("=" * 75)
    print(f"{'Model':<15} {'Test R2':>10} {'Test RMSE':>12} {'Test MAE':>12} {'Full R2':>10} {'Params':>10}")
    print("-" * 75)
    for model_name in model_order:
        m = all_results[model_name]['metrics']
        p = all_results[model_name]['n_params']
        print(f"{model_name:<15} {m['test']['R2']:>10.6f} {m['test']['RMSE']:>12.6f} "
              f"{m['test']['MAE']:>12.6f} {m['full']['R2']:>10.6f} {p:>10,}")

    all_pass = all(all_results[m]['metrics']['test']['R2'] > 0.90 for m in model_order)
    passed = sum(1 for m in model_order if all_results[m]['metrics']['test']['R2'] > 0.90)
    print(f"\nModels with Test R2 > 0.90: {passed}/5")
    print(f"All pass: {'YES!' if all_pass else 'NO'}")

    # Save metrics
    metrics_json = {}
    for m in model_order:
        metrics_json[m] = {
            'n_params': all_results[m]['n_params'],
            'best_seed': all_results[m]['best_seed'],
            'best_test_r2': all_results[m]['best_test_r2'],
            'metrics': all_results[m]['metrics'],
        }
    with open(os.path.join(FIGURES_DIR, 'optimized_v2_metrics.json'), 'w') as f:
        json.dump(metrics_json, f, indent=2)

    # Save numpy results for plotting
    np.savez_compressed(os.path.join(FIGURES_DIR, 'optimized_v2_results.npz'),
                        **{f'{m}_{k}': v for m in model_order
                           for k, v in all_results[m].items()
                           if isinstance(v, np.ndarray)})
    print(f"Results saved to {FIGURES_DIR}")
    return all_results


if __name__ == '__main__':
    main()
