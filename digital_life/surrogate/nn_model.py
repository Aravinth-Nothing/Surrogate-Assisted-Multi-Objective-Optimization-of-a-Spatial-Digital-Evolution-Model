import os
import time
import math
import random
from typing import Tuple, Dict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
class HeteroskedasticMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(64, 1)
        self.s_head = nn.Linear(64, 1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(x)
        mu = self.mu_head(h).squeeze(-1)
        s = self.s_head(h).squeeze(-1)
        return mu, s


def gaussian_nll_loss(y: torch.Tensor, mu: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    # s is log variance
    sigma2 = torch.exp(s) + 1e-6
    loss = 0.5 * (torch.log(2 * math.pi * sigma2) + ((y - mu) ** 2) / sigma2)
    return loss.mean()


def train_single(model: nn.Module, X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
                 batch_size: int = 512, epochs: int = 200, lr: float = 1e-3, weight_decay: float = 1e-5,
                 patience: int = 10, device: str = 'cpu', out_path: str = None) -> Dict:
    device = torch.device(device)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    Xtr = torch.from_numpy(X_train.astype('float32'))
    ytr = torch.from_numpy(y_train.astype('float32'))
    Xv = torch.from_numpy(X_val.astype('float32'))
    yv = torch.from_numpy(y_val.astype('float32'))

    train_loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=batch_size, shuffle=True)

    best_loss = float('inf')
    best_epoch = -1
    best_state = None
    epochs_no_improve = 0
    start_time = time.time()

    # Prepare containers for diagnostics
    train_epoch_losses = []
    val_epoch_losses = []
    batch_losses_all = []  # full sequence of batch losses (across epochs)
    val_preds_per_epoch = []  # list of np arrays of mu predictions on val set per epoch

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            mu, s = model(xb)
            loss = gaussian_nll_loss(yb, mu, s)
            loss.backward()
            optimizer.step()
            l = loss.item()
            train_losses.append(l)
            batch_losses_all.append(l)

        model.eval()
        with torch.no_grad():
            mu_v, s_v = model(Xv.to(device))
            val_loss = gaussian_nll_loss(yv.to(device), mu_v, s_v).item()

        # record per-epoch diagnostics
        train_epoch_losses.append(float(np.mean(train_losses)) if len(train_losses) else float('nan'))
        val_epoch_losses.append(float(val_loss))
        # store the raw mu predictions (cpu numpy) for ensemble disagreement analysis
        try:
            val_preds_per_epoch.append(mu_v.cpu().numpy().copy())
        except Exception:
            val_preds_per_epoch.append(np.array([]))

        scheduler.step(val_loss)

        if val_loss < best_loss - 1e-6:
            best_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= patience:
            break

    total_time = time.time() - start_time
    if best_state is not None and out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        torch.save(best_state, out_path)

    # Return original stats plus diagnostics (backwards-compatible: extra keys added)
    res = {'best_val_nll': best_loss, 'best_epoch': best_epoch, 'train_time': total_time}
    # attach optional curve information
    res['train_curve'] = train_epoch_losses
    res['val_curve'] = val_epoch_losses
    res['batch_losses'] = batch_losses_all
    res['val_preds_per_epoch'] = val_preds_per_epoch
    return res


def predict_model_state_dict(state_dict, X: np.ndarray, device: str = 'cpu'):
    # helper to load state dict into a model of appropriate size and run prediction
    input_dim = X.shape[1]
    model = HeteroskedasticMLP(input_dim)
    model.load_state_dict(state_dict)
    model.eval()
    device = torch.device(device)
    model.to(device)
    with torch.no_grad():
        xb = torch.from_numpy(X.astype('float32')).to(device)
        mu, s = model(xb)
        mu = mu.cpu().numpy()
        sigma2 = np.exp(s.cpu().numpy()) + 1e-6
    return mu, sigma2
