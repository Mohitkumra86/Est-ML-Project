"""PyTorch LSTMResidualModel, masked sequence generator, scaler fitting, ablation, and training."""

import json
import os
import pickle
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset


class LSTMResidualModel(nn.Module):
    """Compact regularized single-layer LSTM with dense projection for AQI/residual forecasting."""

    def __init__(
        self,
        input_dim: int = 15,
        hidden_dim: int = 32,
        num_layers: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_dim, 16)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(16, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_out = out[:, -1, :]
        drop = self.dropout(last_out)
        h = self.relu(self.fc1(drop))
        return self.fc2(h)


def create_sequences(
    X: np.ndarray,
    y: np.ndarray,
    dates: Sequence,
    L: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding-window sequences of length L while excluding missing target labels."""
    X_seq, y_seq, seq_dates = [], [], []
    y_flat = np.asarray(y).ravel()
    for i in range(len(X) - L + 1):
        target = y_flat[i + L - 1]
        if np.isnan(target):
            continue
        X_seq.append(X[i : i + L])
        y_seq.append(target)
        seq_dates.append(dates[i + L - 1])
    return (
        np.array(X_seq, dtype=np.float32),
        np.array(y_seq, dtype=np.float32),
        np.array(seq_dates),
    )


def fit_and_save_scalers(
    df_train: pd.DataFrame,
    features: List[str],
    target_col: str = "ARIMA_Resid",
    save_path: Optional[str] = None,
) -> Tuple[StandardScaler, StandardScaler, np.ndarray]:
    """Fit StandardScalers strictly on training features and observed training targets."""
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_scaler.fit(df_train[features].values)
    valid_mask = df_train[target_col].notna().values
    y_scaler.fit(df_train.loc[valid_mask, target_col].values.reshape(-1, 1))

    if save_path is not None:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        with open(save_path, "wb") as f:
            pickle.dump(
                {"x_scaler": x_scaler, "y_scaler": y_scaler, "feature_names": features},
                f,
            )
    return x_scaler, y_scaler, valid_mask


def scale_target_preserving_nans(
    df: pd.DataFrame,
    y_scaler: StandardScaler,
    target_col: str = "ARIMA_Resid",
) -> np.ndarray:
    """Transform observed targets while keeping missing target positions as NaN."""
    valid_mask = df[target_col].notna().values
    y_scaled = np.full(len(df), np.nan)
    y_scaled[valid_mask] = y_scaler.transform(
        df.loc[valid_mask, target_col].values.reshape(-1, 1)
    ).ravel()
    return y_scaled


def ablation_sequence_length(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    features: List[str],
    x_scaler: StandardScaler,
    y_scaler: StandardScaler,
    candidate_lengths: Sequence[int] = (7, 14, 30),
    epochs: int = 34,
    seed: int = 42,
) -> Tuple[int, List[Dict[str, object]], List[Dict[str, object]]]:
    """Evaluate candidate lookback windows on a strict common-date validation intersection."""
    preds_by_L: Dict[int, pd.DataFrame] = {}
    full_results: List[Dict[str, object]] = []
    actual_val_map = dict(zip(pd.to_datetime(df_val["Date"]), df_val["ARIMA_Resid"]))

    X_tr_sc = x_scaler.transform(df_train[features].values)
    y_tr_sc = scale_target_preserving_nans(df_train, y_scaler, target_col="ARIMA_Resid")
    X_v_sc = x_scaler.transform(df_val[features].values)
    y_v_sc = y_scaler.transform(df_val["ARIMA_Resid"].values.reshape(-1, 1)).ravel()

    for L in candidate_lengths:
        torch.manual_seed(seed)
        np.random.seed(seed)

        X_tr_sq, y_tr_sq, _ = create_sequences(X_tr_sc, y_tr_sc, df_train["Date"].values, L)
        X_v_sq, y_v_sq, v_dt = create_sequences(X_v_sc, y_v_sc, df_val["Date"].values, L)

        tr_ds = TensorDataset(torch.from_numpy(X_tr_sq), torch.from_numpy(y_tr_sq).unsqueeze(1))
        val_ds = TensorDataset(torch.from_numpy(X_v_sq), torch.from_numpy(y_v_sq).unsqueeze(1))

        tr_loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=32, shuffle=False)

        m_l = LSTMResidualModel(input_dim=len(features), hidden_dim=32, dropout=0.2)
        opt = torch.optim.Adam(m_l.parameters(), lr=0.005, weight_decay=1e-4)
        crit = nn.HuberLoss(delta=1.0)

        best_vl = float("inf")
        best_w = None
        for _ in range(1, epochs + 1):
            m_l.train()
            for bx, by in tr_loader:
                opt.zero_grad()
                crit(m_l(bx), by).backward()
                opt.step()
            m_l.eval()
            v_loss = sum(crit(m_l(bx), by).item() * len(bx) for bx, by in val_loader) / len(X_v_sq)
            if v_loss < best_vl:
                best_vl = v_loss
                best_w = {k: v.clone() for k, v in m_l.state_dict().items()}

        m_l.load_state_dict(best_w)
        m_l.eval()
        with torch.no_grad():
            preds_unscaled = y_scaler.inverse_transform(m_l(torch.from_numpy(X_v_sq)).numpy()).ravel()

        v_dt_pd = pd.to_datetime(v_dt)
        preds_by_L[L] = pd.DataFrame({"Date": v_dt_pd, "Pred": preds_unscaled})

        actual_aligned = np.array([actual_val_map[d] for d in v_dt_pd])
        full_results.append({
            "L": L,
            "MAE": round(float(mean_absolute_error(actual_aligned, preds_unscaled)), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(actual_aligned, preds_unscaled))), 3),
            "R2": round(float(r2_score(actual_aligned, preds_unscaled)), 4),
            "N": len(X_v_sq),
        })

    common_dates = sorted(set.intersection(*(set(preds_by_L[L]["Date"]) for L in candidate_lengths)))
    actual_common = np.array([actual_val_map[d] for d in common_dates])

    common_results: List[Dict[str, object]] = []
    for L in candidate_lengths:
        preds_c = preds_by_L[L].set_index("Date").loc[common_dates, "Pred"].values
        common_results.append({
            "L": L,
            "MAE": round(float(mean_absolute_error(actual_common, preds_c)), 3),
            "RMSE": round(float(np.sqrt(mean_squared_error(actual_common, preds_c))), 3),
            "R2": round(float(r2_score(actual_common, preds_c)), 4),
            "N": len(common_dates),
        })

    best_L = min(common_results, key=lambda r: r["RMSE"])["L"]
    return int(best_L), full_results, common_results


def train_lstm_model(
    X_tr_seq: np.ndarray,
    y_tr_seq: np.ndarray,
    X_v_seq: np.ndarray,
    y_v_seq: np.ndarray,
    input_dim: int = 15,
    hidden_dim: int = 32,
    dropout: float = 0.2,
    lr: float = 0.005,
    weight_decay: float = 1e-4,
    max_epochs: int = 100,
    patience: int = 12,
    lr_patience: int = 5,
    use_huber: bool = True,
    grad_clip: Optional[float] = 1.0,
    seed: int = 42,
    model_path: Optional[str] = None,
    history_path: Optional[str] = None,
) -> Tuple[LSTMResidualModel, Dict[str, List[float]], int, float]:
    """Train LSTMResidualModel with ReduceLROnPlateau, EarlyStopping, and strict (N, 1) targets."""
    y_tr_tensor = torch.from_numpy(y_tr_seq).unsqueeze(1)
    y_v_tensor = torch.from_numpy(y_v_seq).unsqueeze(1)
    assert y_tr_tensor.ndim == 2 and y_tr_tensor.shape[1] == 1
    assert y_v_tensor.ndim == 2 and y_v_tensor.shape[1] == 1

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_seq), y_tr_tensor),
        batch_size=32,
        shuffle=True,
    )

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = LSTMResidualModel(input_dim=input_dim, hidden_dim=hidden_dim, dropout=dropout)
    criterion = nn.HuberLoss(delta=1.0) if use_huber else nn.SmoothL1Loss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=lr_patience
    )

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "lr": []}
    best_val_loss = float("inf")
    best_weights = None
    patience_counter = 0
    best_epoch = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        batch_losses = []
        for bx, by in train_loader:
            optimizer.zero_grad()
            pred = model(bx)
            assert pred.shape == by.shape, f"Shape mismatch: {pred.shape} vs {by.shape}"
            loss = criterion(pred, by)
            loss.backward()
            if grad_clip is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            batch_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            v_pred = model(torch.from_numpy(X_v_seq))
            assert v_pred.shape == y_v_tensor.shape
            v_loss = float(criterion(v_pred, y_v_tensor).item())

        history["train_loss"].append(float(np.mean(batch_losses)))
        history["val_loss"].append(v_loss)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))
        scheduler.step(v_loss)

        if v_loss < best_val_loss:
            best_val_loss = v_loss
            best_weights = {k: v.clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

    model.load_state_dict(best_weights)

    seq_len = int(X_tr_seq.shape[1])
    if model_path is not None:
        os.makedirs(os.path.dirname(model_path), exist_ok=True)
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "model_config": {
                    "input_dim": input_dim,
                    "hidden_dim": hidden_dim,
                    "num_layers": 1,
                    "dropout": dropout,
                    "sequence_length": seq_len,
                },
                "best_epoch": best_epoch,
                "best_val_loss": best_val_loss,
            },
            model_path,
        )

    if history_path is not None:
        os.makedirs(os.path.dirname(history_path), exist_ok=True)
        with open(history_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "train_loss": history["train_loss"],
                    "val_loss": history["val_loss"],
                    "lr": history["lr"],
                    "best_epoch": best_epoch,
                    "best_val_loss": best_val_loss,
                    "sequence_length": seq_len,
                },
                f,
                indent=2,
            )

    return model, history, best_epoch, best_val_loss


def predict_lstm(
    model: LSTMResidualModel,
    X_seq: np.ndarray,
    y_scaler: StandardScaler,
) -> np.ndarray:
    """Generate inverse-transformed 1D predictions in original AQI/residual units."""
    model.eval()
    with torch.no_grad():
        scaled_preds = model(torch.from_numpy(X_seq)).numpy()
    return y_scaler.inverse_transform(scaled_preds).ravel()
