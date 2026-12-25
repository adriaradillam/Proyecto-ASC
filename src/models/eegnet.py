"""
EEGNet: Compact Convolutional Neural Network for Raw Scalp EEG.
Applications of Soft Computing (ASC), Representation 2.

Faithfully implements EEGNet (Lawhern et al., 2018) adapted for binary seizure
prediction with strict leak-free course standards:
  - Dummy flatten-dim trace runs in eval() + torch.no_grad() (never corrupts BatchNorm stats).
  - Single raw logit output trained with BCEWithLogitsLoss(pos_weight=...).
  - Per-channel z-score normalization fitted EXCLUSIVELY on X_train inside fit().
  - Explicit held-out seizure validation set passed from LOSO harness (no random shuffling split).
  - Records train/val loss and train/val AUC each epoch; early stopping on validation loss.
  - Safe checkpoint saving/loading with weights_only=True.

Reference:
    Lawhern, V. J., et al. (2018). EEGNet: a compact convolutional neural network
    for EEG-based brain-computer interfaces. J Neural Eng, 15(5), 056013.
    DOI: 10.1088/1741-2552/aace8c
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.classical import set_seed

logger = logging.getLogger(__name__)


class MaxNormConstraint:
    """Applies L2 max-norm weight constraint after each optimizer step (Lawhern et al., 2018)."""

    def __init__(self, max_norm: float = 1.0, dim: int = 0):
        self.max_norm = max_norm
        self.dim = dim

    def __call__(self, module: nn.Module) -> None:
        if hasattr(module, 'weight') and module.weight is not None:
            with torch.no_grad():
                w = module.weight.data
                norms = w.norm(2, dim=self.dim, keepdim=True).clamp(min=1e-8)
                desired = torch.clamp(norms, max=self.max_norm)
                w.mul_(desired / norms)


class EEGNet(nn.Module):
    """
    Compact EEGNet outputting raw logits for binary classification (n_classes=1).
    Input:  (batch, 1, n_channels, n_samples)
    Output: (batch, n_classes) raw logits
    """

    def __init__(
        self,
        n_channels: int = 18,
        n_samples: int = 1280,
        F1: int = 8,
        D: int = 2,
        dropout_rate: float = 0.5,
        n_classes: int = 1,
    ):
        super().__init__()
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.F1 = F1
        self.D = D
        self.F2 = F1 * D
        self.dropout_rate = dropout_rate
        self.n_classes = n_classes

        # Block 1: Temporal convolution (fs/2 = 64 samples = 0.5 s @ 128 Hz) + spatial depthwise
        self.block1_temporal = nn.Sequential(
            nn.Conv2d(1, F1, kernel_size=(1, 64), padding=(0, 32), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.block1_depthwise = nn.Sequential(
            nn.Conv2d(F1, self.F2, kernel_size=(n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(self.F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout_rate),
        )

        # Block 2: Separable temporal convolution
        self.block2 = nn.Sequential(
            nn.Conv2d(self.F2, self.F2, kernel_size=(1, 16), padding=(0, 8), groups=self.F2, bias=False),
            nn.Conv2d(self.F2, self.F2, kernel_size=(1, 1), bias=False),
            nn.BatchNorm2d(self.F2),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 8)),
            nn.Dropout(dropout_rate),
        )

        self._flatten_dim = self._compute_flatten_dim()
        self.classifier = nn.Linear(self._flatten_dim, n_classes)

        self._max_norm_dw = MaxNormConstraint(max_norm=1.0, dim=0)
        self._max_norm_cls = MaxNormConstraint(max_norm=0.25, dim=0)

    def _compute_flatten_dim(self) -> int:
        """Trace a dummy tensor in eval() + no_grad() so BatchNorm running stats stay untouched."""
        was_training = self.training
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 1, self.n_channels, self.n_samples)
            x = self.block1_temporal(dummy)
            x = self.block1_depthwise(x)
            x = self.block2(x)
            dim = int(x.numel())
        self.train(was_training)
        return dim

    def apply_max_norm(self) -> None:
        self._max_norm_dw(self.block1_depthwise[0])
        self._max_norm_cls(self.classifier)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.block1_temporal(x)
        x = self.block1_depthwise(x)
        x = self.block2(x)
        x = x.flatten(start_dim=1)
        return self.classifier(x)


class EEGNetTrainer:
    """
    Training wrapper for EEGNet with train-only per-channel z-score scaling,
    BCEWithLogitsLoss(pos_weight), Adam(weight_decay), CosineAnnealingLR,
    and early stopping on validation loss.
    """

    def __init__(
        self,
        n_channels: int = 18,
        n_samples: int = 1280,
        n_epochs: int = 60,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 64,
        dropout_rate: float = 0.5,
        patience: int = 15,
        device: Optional[str] = None,
        random_state: int = 42,
    ):
        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_epochs = n_epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.dropout_rate = dropout_rate
        self.patience = patience
        self.random_state = random_state

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model: Optional[EEGNet] = None
        self._ch_mean: Optional[np.ndarray] = None
        self._ch_std: Optional[np.ndarray] = None
        self.best_epoch: int = 0
        self.best_val_loss: float = float('inf')
        self.history: Dict[str, List[float]] = {
            'train_loss': [], 'val_loss': [], 'train_auc': [], 'val_auc': [], 'lr': []
        }

    def count_parameters(self) -> int:
        if self.model is None:
            return 0
        return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def _fit_transform_scaler(self, X_train: np.ndarray) -> np.ndarray:
        # Compute mean and std per channel across training windows and time samples ONLY
        self._ch_mean = X_train.mean(axis=(0, 2), keepdims=True).astype(np.float32)
        self._ch_std = (X_train.std(axis=(0, 2), keepdims=True) + 1e-8).astype(np.float32)
        return ((X_train - self._ch_mean) / self._ch_std).astype(np.float32)

    def _transform_scaler(self, X: np.ndarray) -> np.ndarray:
        assert self._ch_mean is not None and self._ch_std is not None
        return ((X - self._ch_mean) / self._ch_std).astype(np.float32)

    def _eval_loader(self, loader: DataLoader, criterion: nn.Module) -> Tuple[float, float]:
        assert self.model is not None
        self.model.eval()
        total_loss = 0.0
        n_seen = 0
        probs_list: List[np.ndarray] = []
        targets_list: List[np.ndarray] = []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                logits = self.model(xb)
                loss = criterion(logits, yb)
                total_loss += loss.item() * xb.size(0)
                n_seen += xb.size(0)
                probs_list.append(torch.sigmoid(logits).squeeze(1).cpu().numpy())
                targets_list.append(yb.squeeze(1).cpu().numpy())

        avg_loss = total_loss / max(n_seen, 1)
        y_true = np.concatenate(targets_list)
        y_prob = np.concatenate(probs_list)
        try:
            auc_val = float(roc_auc_score(y_true, y_prob))
        except ValueError:
            auc_val = 0.5
        return avg_loss, auc_val

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
    ) -> 'EEGNetTrainer':
        set_seed(self.random_state)

        if X_val is None or y_val is None:
            logger.warning(
                "EEGNetTrainer.fit called without explicit X_val/y_val; "
                "using deterministic last-20% per-class block split (prefer passing fold val set)."
            )
            pos_idx = np.where(y_train == 1)[0]
            neg_idx = np.where(y_train == 0)[0]
            p_cut = max(1, int(len(pos_idx) * 0.8))
            n_cut = max(1, int(len(neg_idx) * 0.8))
            val_idx = np.concatenate([pos_idx[p_cut:], neg_idx[n_cut:]])
            tr_idx = np.concatenate([pos_idx[:p_cut], neg_idx[:n_cut]])
            X_val, y_val = X_train[val_idx], y_train[val_idx]
            X_train, y_train = X_train[tr_idx], y_train[tr_idx]

        # Strict train-only per-channel standardization
        X_tr_n = self._fit_transform_scaler(X_train)
        X_va_n = self._transform_scaler(X_val)

        gen = torch.Generator().manual_seed(self.random_state)
        train_ds = TensorDataset(
            torch.tensor(X_tr_n, dtype=torch.float32).unsqueeze(1),
            torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
        )
        val_ds = TensorDataset(
            torch.tensor(X_va_n, dtype=torch.float32).unsqueeze(1),
            torch.tensor(y_val, dtype=torch.float32).unsqueeze(1),
        )

        train_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=True,
            drop_last=False, generator=gen, num_workers=0
        )
        train_eval_loader = DataLoader(
            train_ds, batch_size=self.batch_size, shuffle=False, drop_last=False, num_workers=0
        )
        val_loader = DataLoader(
            val_ds, batch_size=self.batch_size, shuffle=False, drop_last=False, num_workers=0
        )

        self.model = EEGNet(
            n_channels=self.n_channels,
            n_samples=self.n_samples,
            dropout_rate=self.dropout_rate,
            n_classes=1,
        ).to(self.device)

        n_pos = int(np.sum(y_train == 1))
        n_neg = int(len(y_train) - n_pos)
        pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        optimizer = torch.optim.Adam(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.n_epochs, eta_min=1e-5
        )

        self.history = {
            'train_loss': [], 'val_loss': [], 'train_auc': [], 'val_auc': [], 'lr': []
        }
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        best_state: Optional[Dict[str, torch.Tensor]] = None
        patience_counter = 0

        for epoch in range(1, self.n_epochs + 1):
            self.model.train()
            epoch_lr = float(optimizer.param_groups[0]['lr'])
            tr_loss_sum = 0.0
            n_seen = 0
            for xb, yb in train_loader:
                if xb.size(0) < 2:
                    continue
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                self.model.apply_max_norm()
                tr_loss_sum += loss.item() * xb.size(0)
                n_seen += xb.size(0)

            train_loss = tr_loss_sum / max(n_seen, 1)
            scheduler.step()

            _, train_auc = self._eval_loader(train_eval_loader, criterion)
            val_loss, val_auc = self._eval_loader(val_loader, criterion)

            self.history['train_loss'].append(float(train_loss))
            self.history['val_loss'].append(float(val_loss))
            self.history['train_auc'].append(float(train_auc))
            self.history['val_auc'].append(float(val_auc))
            self.history['lr'].append(epoch_lr)

            if val_loss < self.best_val_loss - 1e-4:
                self.best_val_loss = float(val_loss)
                self.best_epoch = epoch
                patience_counter = 0
                best_state = {
                    k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()
                }
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)
            self.model.to(self.device)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None or self._ch_mean is None:
            raise RuntimeError("EEGNetTrainer: call fit() before predict_proba().")
        X_n = self._transform_scaler(X)
        ds = TensorDataset(torch.tensor(X_n, dtype=torch.float32).unsqueeze(1))
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=False, num_workers=0)
        self.model.eval()
        probs_list: List[np.ndarray] = []
        with torch.no_grad():
            for (xb,) in loader:
                xb = xb.to(self.device)
                p1 = torch.sigmoid(self.model(xb)).squeeze(1).cpu().numpy()
                probs_list.append(p1)
        p1_all = np.concatenate(probs_list)
        return np.column_stack([1.0 - p1_all, p1_all])

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def get_learning_curves(self) -> Dict[str, List[float]]:
        return self.history

    def save_checkpoint(self, path: Path, metadata: Optional[Dict[str, Any]] = None) -> None:
        if self.model is None or self._ch_mean is None or self._ch_std is None:
            raise RuntimeError("Cannot save checkpoint before fit().")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'model_state_dict': {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            'ch_mean': self._ch_mean.tolist(),
            'ch_std': self._ch_std.tolist(),
            'n_channels': self.n_channels,
            'n_samples': self.n_samples,
            'dropout_rate': self.dropout_rate,
            'best_epoch': self.best_epoch,
            'best_val_loss': self.best_val_loss,
            'random_state': self.random_state,
            'metadata': metadata or {},
        }
        torch.save(payload, path)

    def load_checkpoint(self, path: Path, map_location: Optional[torch.device] = None) -> Dict[str, Any]:
        loc = map_location or self.device
        ckpt = torch.load(path, map_location=loc, weights_only=True)
        self.n_channels = int(ckpt['n_channels'])
        self.n_samples = int(ckpt['n_samples'])
        self.dropout_rate = float(ckpt['dropout_rate'])
        self._ch_mean = np.array(ckpt['ch_mean'], dtype=np.float32)
        self._ch_std = np.array(ckpt['ch_std'], dtype=np.float32)
        self.model = EEGNet(
            n_channels=self.n_channels,
            n_samples=self.n_samples,
            dropout_rate=self.dropout_rate,
            n_classes=1,
        ).to(loc)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        self.best_epoch = int(ckpt['best_epoch'])
        self.best_val_loss = float(ckpt['best_val_loss'])
        return ckpt

    def get_params(self) -> Dict[str, Any]:
        return {
            'model': 'EEGNet',
            'n_channels': self.n_channels,
            'n_samples': self.n_samples,
            'n_epochs': self.n_epochs,
            'lr': self.lr,
            'weight_decay': self.weight_decay,
            'batch_size': self.batch_size,
            'dropout_rate': self.dropout_rate,
            'patience': self.patience,
            'device': str(self.device),
            'n_params': self.count_parameters(),
        }
