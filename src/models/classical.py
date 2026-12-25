"""
Classical Non-Linear Models & PyTorch MLP for EEG Seizure Prediction.
Applications of Soft Computing (ASC).

Contains:
1. RandomForestSeizurePredictor — sklearn Pipeline(StandardScaler -> RandomForest).
2. SVMSeizurePredictor          — sklearn Pipeline(StandardScaler -> SVC RBF + Platt scaling).
3. PyTorchMLPSeizurePredictor   — PyTorch nn.Sequential (Linear -> BN -> ReLU -> Dropout x2 -> raw logit)
                                  trained with BCEWithLogitsLoss(pos_weight), Adam(weight_decay),
                                  CosineAnnealingLR, train-only StandardScaler, and early stopping
                                  on leak-free held-out validation loss.

References:
- Breiman (2001), Random Forests, Machine Learning (DOI: 10.1023/A:1010933404324)
- Chang & Lin (2011), LIBSVM, ACM TIST (DOI: 10.1145/1961189.1961199)
- Segal et al. (2025), Front Neurosci (DOI: 10.3389/fnins.2025.1526963)
"""

import logging
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    """Comprehensive reproducibility seeding matching ASC course conventions."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------
# Random Forest
# ---------------------------------------------------------------------------

class RandomForestSeizurePredictor:
    """Random Forest ensemble with balanced class weights and train-only scaling."""

    def __init__(
        self,
        n_estimators: int = 300,
        max_depth: Optional[int] = None,
        min_samples_leaf: int = 2,
        random_state: int = 42
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.random_state = random_state

        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', RandomForestClassifier(
                n_estimators=self.n_estimators,
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                class_weight='balanced',
                n_jobs=-1,
                random_state=self.random_state
            ))
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'RandomForestSeizurePredictor':
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    @property
    def feature_importances_(self) -> np.ndarray:
        return self.model.named_steps['clf'].feature_importances_

    def get_params(self) -> Dict[str, Any]:
        return {
            'model': 'RandomForest',
            'n_estimators': self.n_estimators,
            'max_depth': self.max_depth,
            'min_samples_leaf': self.min_samples_leaf,
            'random_state': self.random_state,
        }


# ---------------------------------------------------------------------------
# Support Vector Machine (RBF)
# ---------------------------------------------------------------------------

class SVMSeizurePredictor:
    """RBF-kernel SVM with balanced class weights and Platt-calibrated probabilities."""

    def __init__(
        self,
        C: float = 1.0,
        gamma: str = 'scale',
        random_state: int = 42
    ):
        self.C = C
        self.gamma = gamma
        self.random_state = random_state

        self.model = Pipeline([
            ('scaler', StandardScaler()),
            ('clf', SVC(
                C=self.C,
                kernel='rbf',
                gamma=self.gamma,
                class_weight='balanced',
                probability=True,
                random_state=self.random_state
            ))
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SVMSeizurePredictor':
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)

    def get_params(self) -> Dict[str, Any]:
        return {
            'model': 'SVM_RBF',
            'C': self.C,
            'gamma': self.gamma,
            'random_state': self.random_state,
        }


# ---------------------------------------------------------------------------
# PyTorch Multilayer Perceptron (aligned with ASC P3, P4 & CIFAR-10 standards)
# ---------------------------------------------------------------------------

def build_mlp(
    in_features: int,
    hidden_dims: Tuple[int, ...] = (128, 64),
    dropout_rate: float = 0.4,
) -> nn.Module:
    """Model factory outputting 1 raw logit (no Sigmoid; paired with BCEWithLogitsLoss)."""
    layers: List[nn.Module] = []
    prev = in_features
    for h in hidden_dims:
        layers.extend([
            nn.Linear(prev, h),
            nn.BatchNorm1d(h),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
        ])
        prev = h
    layers.append(nn.Linear(prev, 1))
    return nn.Sequential(*layers)


class PyTorchMLPSeizurePredictor:
    """
    PyTorch MLP classifier for biomarker representations.
    - Fits StandardScaler strictly on X_train only.
    - Uses BCEWithLogitsLoss with pos_weight computed on X_train.
    - Uses Adam + L2 weight_decay + CosineAnnealingLR (stepped once per epoch).
    - Records train/val loss and train/val AUC per epoch for learning curves.
    - Early stops on validation loss and clones best state_dict to CPU.
    """

    def __init__(
        self,
        hidden_dims: Tuple[int, ...] = (128, 64),
        dropout_rate: float = 0.4,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        n_epochs: int = 80,
        patience: int = 15,
        device: Optional[str] = None,
        random_state: int = 42,
    ):
        self.hidden_dims = hidden_dims
        self.dropout_rate = dropout_rate
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.patience = patience
        self.random_state = random_state

        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.scaler: Optional[StandardScaler] = None
        self.model: Optional[nn.Module] = None
        self.in_features: Optional[int] = None
        self.best_epoch: int = 0
        self.best_val_loss: float = float('inf')
        self.history: Dict[str, List[float]] = {
            'train_loss': [], 'val_loss': [], 'train_auc': [], 'val_auc': [], 'lr': []
        }

    def count_parameters(self) -> int:
        if self.model is None:
            return 0
        return int(sum(p.numel() for p in self.model.parameters() if p.requires_grad))

    def _eval_loader(
        self, loader: DataLoader, criterion: nn.Module
    ) -> Tuple[float, float]:
        assert self.model is not None
        self.model.eval()
        total_loss = 0.0
        n_seen = 0
        all_probs: List[np.ndarray] = []
        all_targets: List[np.ndarray] = []
        with torch.no_grad():
            for xb, yb in loader:
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                logits = self.model(xb)
                loss = criterion(logits, yb)
                total_loss += loss.item() * xb.size(0)
                n_seen += xb.size(0)
                probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
                all_probs.append(probs)
                all_targets.append(yb.squeeze(1).cpu().numpy())

        avg_loss = total_loss / max(n_seen, 1)
        y_true = np.concatenate(all_targets)
        y_prob = np.concatenate(all_probs)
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
    ) -> 'PyTorchMLPSeizurePredictor':
        set_seed(self.random_state)

        # Deterministic chronological tail fallback if called standalone without X_val
        if X_val is None or y_val is None:
            logger.warning(
                "PyTorchMLPSeizurePredictor.fit called without explicit X_val/y_val; "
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

        # Fit scaler strictly on training split only
        self.scaler = StandardScaler()
        X_tr_s = self.scaler.fit_transform(X_train).astype(np.float32)
        X_va_s = self.scaler.transform(X_val).astype(np.float32)
        self.in_features = X_tr_s.shape[1]

        gen = torch.Generator().manual_seed(self.random_state)
        train_ds = TensorDataset(
            torch.tensor(X_tr_s, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32).unsqueeze(1),
        )
        val_ds = TensorDataset(
            torch.tensor(X_va_s, dtype=torch.float32),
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

        self.model = build_mlp(
            in_features=self.in_features,
            hidden_dims=self.hidden_dims,
            dropout_rate=self.dropout_rate,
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
                    continue  # BatchNorm1d requires >= 2 samples in train mode
                xb = xb.to(self.device)
                yb = yb.to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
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
        if self.model is None or self.scaler is None:
            raise RuntimeError("Call fit() before predict_proba().")
        X_s = self.scaler.transform(X).astype(np.float32)
        ds = TensorDataset(torch.tensor(X_s, dtype=torch.float32))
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
        if self.model is None or self.scaler is None:
            raise RuntimeError("Cannot save checkpoint before fit().")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            'model_state_dict': {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            'scaler_mean': self.scaler.mean_.tolist(),
            'scaler_scale': self.scaler.scale_.tolist(),
            'in_features': self.in_features,
            'hidden_dims': list(self.hidden_dims),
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
        self.in_features = int(ckpt['in_features'])
        self.hidden_dims = tuple(ckpt['hidden_dims'])
        self.dropout_rate = float(ckpt['dropout_rate'])
        self.model = build_mlp(self.in_features, self.hidden_dims, self.dropout_rate).to(loc)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.model.eval()
        scaler = StandardScaler()
        scaler.mean_ = np.array(ckpt['scaler_mean'], dtype=np.float64)
        scaler.scale_ = np.array(ckpt['scaler_scale'], dtype=np.float64)
        scaler.var_ = scaler.scale_ ** 2
        scaler.n_features_in_ = len(scaler.mean_)
        self.scaler = scaler
        self.best_epoch = int(ckpt['best_epoch'])
        self.best_val_loss = float(ckpt['best_val_loss'])
        return ckpt

    def get_params(self) -> Dict[str, Any]:
        return {
            'model': 'PyTorchMLP',
            'hidden_dims': list(self.hidden_dims),
            'dropout_rate': self.dropout_rate,
            'lr': self.lr,
            'weight_decay': self.weight_decay,
            'batch_size': self.batch_size,
            'n_epochs': self.n_epochs,
            'patience': self.patience,
            'random_state': self.random_state,
            'device': str(self.device),
            'n_params': self.count_parameters(),
        }


# Backwards-compatible alias
MLPSeizurePredictor = PyTorchMLPSeizurePredictor
