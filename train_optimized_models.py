#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Optimized Battery SOH Prediction Models
------------------------------------------------
Improvements over original:
  1. Window size: 1 → 5 (captures degradation trend)
  2. Model architectures matched to user specifications
  3. Validation split (80/20 of train) + Early Stopping
  4. AdamW optimizer + ReduceLROnPlateau + Gradient Clipping
  5. Proper train/val/test monitoring

Target: All 5 models achieve Test R2 > 0.90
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
DATA_DIR = os.path.join(BASE, 'LSTM预测模型')  # All use same data
OUTPUT_DIR = r"e:\论文工作\optimized_models"
FIGURES_DIR = r"e:\论文工作\figures"

WINDOW_SIZE = 5
BATCH_SIZE = 32
MAX_EPOCHS = 800
EARLY_STOP_PATIENCE = 80
LR = 1e-3
WEIGHT_DECAY = 1e-5
GRAD_CLIP = 1.0
TRAIN_RATIO = 0.7
VAL_RATIO = 0.2  # of training portion → 80/20

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
print(f"Window size: {WINDOW_SIZE}")
print(f"Max epochs: {MAX_EPOCHS}")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(FIGURES_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════
# DATA PREPARATION
# ═══════════════════════════════════════════════════════════════════════════

def load_and_prepare_data(window_size=5):
    """Load B0005 data, create sliding windows, split train/val/test."""
    capacity = joblib.load(os.path.join(DATA_DIR, 'capacity'))
    target_data = np.array(capacity['B0005'][1]).reshape(-1, 1)

    # StandardScaler
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(target_data)

    # Sliding window
    X, y = [], []
    for i in range(len(data_scaled) - window_size):
        X.append(data_scaled[i:i+window_size, :])
        y.append(data_scaled[i+window_size, :])
    X = np.array(X)
    y = np.array(y)

    # Chronological split: 70% train, 30% test
    total = len(X)
    train_end = int(total * TRAIN_RATIO)

    X_train_val, X_test = X[:train_end], X[train_end:]
    y_train_val, y_test = y[:train_end], y[train_end:]

    # Further split train/val: 80/20 of training portion
    val_start = int(len(X_train_val) * (1 - VAL_RATIO))
    X_train, X_val = X_train_val[:val_start], X_train_val[val_start:]
    y_train, y_val = y_train_val[:val_start], y_train_val[val_start:]

    print(f"Total samples: {total} (window={window_size})")
    print(f"  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_val_t = torch.tensor(X_val, dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.float32)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32)

    return (X_train_t, y_train_t, X_val_t, y_val_t, X_test_t, y_test_t,
            scaler, train_end, len(X_train) + len(X_val))


# ═══════════════════════════════════════════════════════════════════════════
# OPTIMIZED MODEL DEFINITIONS
# ═══════════════════════════════════════════════════════════════════════════

class OptimizedLSTM(nn.Module):
    """LSTM: 1 layer, hidden=128, dropout=0.2"""
    def __init__(self, input_dim=1, hidden_size=128, output_dim=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size, num_layers=1,
                            batch_first=True, dropout=0)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.linear(out)


class OptimizedBiLSTM(nn.Module):
    """BiLSTM: 2 layers, hidden=64, bidirectional (eff=128 each direction), dropout=0.2"""
    def __init__(self, input_dim=1, hidden_size=64, output_dim=1, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_size, num_layers=2,
                            batch_first=True, bidirectional=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size * 2, output_dim)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.linear(out)


class OptimizedGRU(nn.Module):
    """GRU: 2 layers, hidden=128, dropout=0.2"""
    def __init__(self, input_dim=1, hidden_size=128, output_dim=1, dropout=0.2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_size, num_layers=2,
                          batch_first=True, dropout=dropout)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(hidden_size, output_dim)

    def forward(self, x):
        out, _ = self.gru(x)
        out = self.dropout(out[:, -1, :])
        return self.linear(out)


class OptimizedCNNLSTM(nn.Module):
    """CNN-LSTM: Conv1d→ReLU→MaxPool→Conv1d→ReLU→MaxPool → LSTM(128) → Linear"""
    def __init__(self, input_dim=1, output_dim=1, dropout=0.2):
        super().__init__()
        self.conv1 = nn.Conv1d(input_dim, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)
        self.relu = nn.ReLU()
        self.lstm = nn.LSTM(64, 128, num_layers=1, batch_first=True, dropout=0)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(128, output_dim)

    def forward(self, x):
        # x: (batch, seq_len, features)
        x = x.permute(0, 2, 1)  # (batch, features, seq_len)
        x = self.relu(self.conv1(x))
        x = self.pool(x)  # halves seq_len
        x = self.relu(self.conv2(x))
        x = self.pool(x)  # halves again
        x = x.permute(0, 2, 1)  # (batch, seq_len, features)
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.linear(out)


class OptimizedTransformer(nn.Module):
    """Transformer: Conv1d embed → 2-layer encoder (d=64, nhead=4, ff=256) → Pool → Linear"""
    def __init__(self, input_dim=1, d_model=64, nhead=4, num_layers=2,
                 dim_feedforward=256, output_dim=1, dropout=0.1):
        super().__init__()
        self.embed = nn.Linear(input_dim, d_model)
        encoder_layer = TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward,
            dropout=dropout, batch_first=True
        )
        self.encoder = TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(d_model, output_dim)

    def forward(self, x):
        x = self.embed(x)  # (batch, seq_len, d_model)
        x = self.encoder(x)
        x = x.permute(0, 2, 1)  # (batch, d_model, seq_len)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.linear(x)


MODEL_BUILDERS = {
    'LSTM':        lambda: OptimizedLSTM(),
    'BiLSTM':      lambda: OptimizedBiLSTM(),
    'GRU':         lambda: OptimizedGRU(),
    'CNN-LSTM':    lambda: OptimizedCNNLSTM(),
    'Transformer': lambda: OptimizedTransformer(),
}

# ═══════════════════════════════════════════════════════════════════════════
# TRAINING
# ═══════════════════════════════════════════════════════════════════════════

def train_model(model, train_loader, val_loader, model_name):
    """Train with early stopping and LR scheduling."""
    model = model.to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=25, min_lr=1e-6
    )

    best_val_loss = float('inf')
    best_epoch = 0
    patience_counter = 0
    history = {'train_loss': [], 'val_loss': [], 'lr': []}

    for epoch in range(1, MAX_EPOCHS + 1):
        # Training
        model.train()
        train_loss = 0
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

        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(DEVICE), batch_y.to(DEVICE)
                pred = model(batch_x)
                val_loss += criterion(pred, batch_y).item() * batch_x.size(0)
        val_loss /= len(val_loader.dataset)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['lr'].append(optimizer.param_groups[0]['lr'])

        scheduler.step(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            # Save best model state
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"  Early stopping at epoch {epoch} (best: {best_epoch})")
            break

        if epoch % 100 == 0:
            print(f"  Epoch {epoch:4d}: train_loss={train_loss:.8f}, val_loss={val_loss:.8f}, lr={optimizer.param_groups[0]['lr']:.2e}")

    # Restore best model
    model.load_state_dict(best_state)
    return model, history, best_epoch


def evaluate(model, loader):
    """Return predictions and targets (both on CPU numpy)."""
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
# FULL SEQUENCE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def predict_full_sequence(model, scaler, window_size, capacity_data):
    """Generate prediction for the entire sequence (excluding first window_size points)."""
    data = np.array(capacity_data).reshape(-1, 1)
    data_scaled = scaler.transform(data)

    X_full = []
    for i in range(len(data_scaled) - window_size):
        X_full.append(data_scaled[i:i+window_size, :])
    X_full = np.array(X_full)

    X_tensor = torch.tensor(X_full, dtype=torch.float32).to(DEVICE)
    loader = DataLoader(TensorDataset(X_tensor, X_tensor[:, 0, :]),
                        batch_size=BATCH_SIZE, shuffle=False)

    preds_scaled, _ = evaluate(model, loader)
    preds = scaler.inverse_transform(preds_scaled)
    # Actual values (y is the next value after the window)
    actuals = scaler.inverse_transform(data_scaled[window_size:])
    return actuals, preds


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("OPTIMIZED Battery SOH Prediction Training")
    print("=" * 70)

    # Load data once
    (X_train, y_train, X_val, y_val, X_test, y_test,
     scaler, test_start_idx, total_train_val) = load_and_prepare_data(WINDOW_SIZE)

    train_dataset = TensorDataset(X_train, y_train)
    val_dataset = TensorDataset(X_val, y_val)
    test_dataset = TensorDataset(X_test, y_test)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    all_results = {}
    model_order = ['LSTM', 'BiLSTM', 'GRU', 'CNN-LSTM', 'Transformer']

    for model_name in model_order:
        print(f"\n{'='*60}")
        print(f"Training: {model_name} (Optimized)")
        print(f"{'='*60}")

        # Set seed for reproducibility
        torch.manual_seed(42)
        np.random.seed(42)

        model = MODEL_BUILDERS[model_name]()
        n_params = sum(p.numel() for p in model.parameters())
        print(f"  Parameters: {n_params:,}")

        # Train
        t0 = time.time()
        model, history, best_epoch = train_model(model, train_loader, val_loader, model_name)
        train_time = time.time() - t0
        print(f"  Training time: {train_time:.1f}s, Best epoch: {best_epoch}")

        # Save model
        torch.save(model.state_dict(),
                   os.path.join(OUTPUT_DIR, f'optimized_{model_name.replace("-","")}.pt'))

        # Evaluate on all splits
        model = model.to(DEVICE)
        train_preds, train_targets = evaluate(model, train_loader)
        val_preds, val_targets = evaluate(model, val_loader)
        test_preds, test_targets = evaluate(model, test_loader)

        # Inverse transform
        train_preds_inv = scaler.inverse_transform(train_preds)
        train_targets_inv = scaler.inverse_transform(train_targets)
        val_preds_inv = scaler.inverse_transform(val_preds)
        val_targets_inv = scaler.inverse_transform(val_targets)
        test_preds_inv = scaler.inverse_transform(test_preds)
        test_targets_inv = scaler.inverse_transform(test_targets)

        # Full sequence
        capacity = joblib.load(os.path.join(DATA_DIR, 'capacity'))
        full_actuals, full_preds = predict_full_sequence(
            model, scaler, WINDOW_SIZE, capacity['B0005'][1]
        )

        # Metrics
        def compute_metrics(actual, pred):
            return {
                'R2': r2_score(actual, pred),
                'MSE': mean_squared_error(actual, pred),
                'RMSE': np.sqrt(mean_squared_error(actual, pred)),
                'MAE': mean_absolute_error(actual, pred),
            }

        metrics = {
            'train': compute_metrics(train_targets_inv, train_preds_inv),
            'val': compute_metrics(val_targets_inv, val_preds_inv),
            'test': compute_metrics(test_targets_inv, test_preds_inv),
            'full': compute_metrics(full_actuals, full_preds),
        }

        for split_name, split_metrics in metrics.items():
            r2_str = f"R2={split_metrics['R2']:.6f}"
            marker = " ***" if split_metrics['R2'] > 0.90 else ""
            print(f"  {split_name:5s}: {r2_str}  RMSE={split_metrics['RMSE']:.6f}  MAE={split_metrics['MAE']:.6f}{marker}")

        all_results[model_name] = {
            'train_preds': train_preds_inv,
            'train_targets': train_targets_inv,
            'val_preds': val_preds_inv,
            'val_targets': val_targets_inv,
            'test_preds': test_preds_inv,
            'test_targets': test_targets_inv,
            'full_actuals': full_actuals,
            'full_preds': full_preds,
            'metrics': metrics,
            'history': history,
            'n_params': n_params,
            'best_epoch': best_epoch,
        }

    # ═══════════════════════════════════════════════════════════════════
    # SUMMARY
    # ═══════════════════════════════════════════════════════════════════
    print("\n" + "=" * 70)
    print("FINAL COMPARISON (Test Set)")
    print("=" * 70)
    print(f"{'Model':<15} {'Test R2':>10} {'Test RMSE':>12} {'Test MAE':>12} {'Full R2':>10} {'Params':>10}")
    print("-" * 70)
    for model_name in model_order:
        m = all_results[model_name]['metrics']
        p = all_results[model_name]['n_params']
        print(f"{model_name:<15} {m['test']['R2']:>10.6f} {m['test']['RMSE']:>12.6f} "
              f"{m['test']['MAE']:>12.6f} {m['full']['R2']:>10.6f} {p:>10,}")

    # Check if all > 0.90
    all_pass = all(all_results[m]['metrics']['test']['R2'] > 0.90 for m in model_order)
    print(f"\nAll models R2 > 0.90: {'YES!' if all_pass else 'NO - need further tuning'}")

    # Save results
    results_file = os.path.join(FIGURES_DIR, 'optimized_results.npz')
    np.savez_compressed(results_file,
                        **{f'{m}_{k}': v for m in model_order
                           for k, v in all_results[m].items()
                           if isinstance(v, np.ndarray)})

    # Save metrics JSON
    metrics_json = {}
    for m in model_order:
        metrics_json[m] = {
            'n_params': all_results[m]['n_params'],
            'best_epoch': all_results[m]['best_epoch'],
            'metrics': {k: {kk: float(vv) for kk, vv in v.items()}
                       for k, v in all_results[m]['metrics'].items()},
        }
    with open(os.path.join(FIGURES_DIR, 'optimized_metrics.json'), 'w') as f:
        json.dump(metrics_json, f, indent=2)

    print(f"\nResults saved to {FIGURES_DIR}")
    return all_results


if __name__ == '__main__':
    main()
