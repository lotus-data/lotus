"""Early-exit head: a small MLP on a decoder layer's last-token hidden state, its training and its file format."""

from __future__ import annotations

import io
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn

HEAD_FILE_SCHEMA = "lotus.early_exit.head.v1"
Arch = tuple[int, int]


@dataclass(frozen=True)
class HeadConfig:
    """Architecture grid and training settings of an early-exit head."""

    layer1: tuple[int, ...] = (16, 32, 64, 128)
    layer2: tuple[int, ...] = (32, 64, 128, 256)
    select_folds: int = 4
    cv_folds: int = 5
    epochs: int = 100
    lr: float = 1e-3
    patience: int = 10
    train_val_split: float = 0.8
    min_val_auc: float = 0.55
    class_balanced: bool = True
    seed: int = 42
    #: "oof" scores every row with a cross-fit head that did not train on it and deploys a head refit
    #: on all rows; "final" deploys the head fit on the training split and scores every row with it,
    #: certifying on the validation split only.
    head_scores: str = "oof"

    def __post_init__(self) -> None:
        if self.head_scores not in ("oof", "final"):
            raise ValueError(f"head_scores {self.head_scores!r} not in ('oof', 'final')")
        object.__setattr__(self, "layer1", tuple(int(v) for v in self.layer1))
        object.__setattr__(self, "layer2", tuple(int(v) for v in self.layer2))
        for widths in (self.layer1, self.layer2):
            if not widths or any(v <= 0 for v in widths) or list(widths) != sorted(set(widths)):
                raise ValueError("head grid widths must be unique positive ascending integers")
        if self.select_folds < 2 or self.cv_folds < 2:
            raise ValueError("select_folds and cv_folds must be >= 2")
        if not 0.0 < self.train_val_split < 1.0:
            raise ValueError("train_val_split must lie in (0, 1)")

    def architectures(self) -> tuple[Arch, ...]:
        """Candidate grid in search order; the order is also the tie break."""
        return tuple((w1, w2) for w1 in self.layer1 for w2 in self.layer2)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready mapping; ``HeadConfig(**d)`` rebuilds the config."""
        return {**asdict(self), "layer1": list(self.layer1), "layer2": list(self.layer2)}


class EarlyExitHead(nn.Module):
    """``H -> l1 -> ReLU -> l2 -> ReLU -> 1`` on standardized inputs."""

    feat_mean: torch.Tensor
    feat_std: torch.Tensor

    def __init__(self, input_dim: int, arch: Arch) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.arch = (int(arch[0]), int(arch[1]))
        self.net = nn.Sequential(
            nn.Linear(self.input_dim, self.arch[0]),
            nn.ReLU(),
            nn.Linear(self.arch[0], self.arch[1]),
            nn.ReLU(),
            nn.Linear(self.arch[1], 1),
        )
        self.register_buffer("feat_mean", torch.zeros(self.input_dim))
        self.register_buffer("feat_std", torch.ones(self.input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Logit per row, shape ``(n,)``."""
        return self.net((x - self.feat_mean) / self.feat_std).squeeze(-1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Probability per row that the oracle answers positive: sigmoid of the logit."""
        return torch.sigmoid(self.forward(x))


@dataclass
class SavedHead:
    """A head with the metadata its file carries."""

    head: EarlyExitHead
    config: HeadConfig
    val_auc: float
    passed: bool

    def to_bytes(self) -> bytes:
        """The head file: tensors and plain values only, so it loads with ``weights_only=True``."""
        payload = {
            "schema": HEAD_FILE_SCHEMA,
            "config": self.config.to_dict(),
            "arch": list(self.head.arch),
            "input_dim": self.head.input_dim,
            "state_dict": {k: v.detach().cpu() for k, v in self.head.state_dict().items()},
            "val_auc": float(self.val_auc),
            "passed": bool(self.passed),
        }
        buffer = io.BytesIO()
        torch.save(payload, buffer)
        return buffer.getvalue()

    def save(self, path: str | Path) -> None:
        Path(path).write_bytes(self.to_bytes())


@dataclass
class TrainedHead(SavedHead):
    """Result of ``train_head``: the deployed head and one certification score per training row."""

    #: Probability per row, shape ``(n,)``; 0.5 everywhere when the head did not pass the AUC gate.
    scores: torch.Tensor
    #: False for a row the scoring head trained on, or that shares a group with one
    #: (``head_scores="final"`` only).
    held_out: torch.Tensor


def head_from_bytes(data: bytes) -> SavedHead:
    """Read a head file produced by ``SavedHead.to_bytes``; the head comes back on the CPU."""
    try:
        payload = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        if payload["schema"] != HEAD_FILE_SCHEMA:
            raise ValueError(f"unexpected schema {payload['schema']!r}")
        head = EarlyExitHead(payload["input_dim"], payload["arch"])
        head.load_state_dict(payload["state_dict"])
        return SavedHead(head, HeadConfig(**payload["config"]), float(payload["val_auc"]), bool(payload["passed"]))
    except Exception as error:
        raise ValueError(f"not an early-exit head file ({type(error).__name__})") from error


def load_head(path: str | Path) -> SavedHead:
    """Read a head file written by ``SavedHead.save``."""
    return head_from_bytes(Path(path).read_bytes())


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Mann-Whitney AUC with rank-averaged ties; 0.5 when only one class is present."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=float)
    n_pos = int((labels == 1).sum())
    n_neg = int((labels == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    cumulative = np.cumsum(counts)
    ranks = ((cumulative - counts + cumulative + 1) / 2.0)[inverse]
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _stratified_split(
    labels: np.ndarray, val_fraction: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Stratified ``(train_idx, val_idx)`` with at least one row of each present class in validation."""
    idx_pos = rng.permutation(np.where(labels == 1)[0])
    idx_neg = rng.permutation(np.where(labels == 0)[0])
    n_val_pos = max(1, int(round(len(idx_pos) * val_fraction))) if len(idx_pos) else 0
    n_val_neg = max(1, int(round(len(idx_neg) * val_fraction))) if len(idx_neg) else 0
    val = np.concatenate([idx_pos[:n_val_pos], idx_neg[:n_val_neg]])
    train = np.concatenate([idx_pos[n_val_pos:], idx_neg[n_val_neg:]])
    return train, val


def _stratified_folds(labels: np.ndarray, k: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Hold-out index arrays of ``k`` folds, dealt round-robin per class; empty folds are dropped."""
    folds: list[list[int]] = [[] for _ in range(k)]
    for cls in (0, 1):
        for i, j in enumerate(rng.permutation(np.where(labels == cls)[0])):
            folds[i % k].append(int(j))
    return [np.array(sorted(fold), dtype=int) for fold in folds if fold]


def _splits(
    labels: np.ndarray, groups: np.ndarray | None, k: int, rng: np.random.Generator, diagonal: bool = False
) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(train_idx, hold_idx)`` of up to ``k`` folds per grouping; every row is held out once.

    Without ``groups`` the folds are over rows, stratified by label. With ``groups`` ``[n, g]`` the
    values of each column are dealt into ``k`` folds, and a row is held out with the rows that share
    its fold in every column. Its fit uses the rows that share its fold in none, so no value of a
    held-out row appears in the fit. ``diagonal`` keeps the hold-outs with one fold number in every
    column: at most ``k`` fits, which hold out only part of the rows when ``g > 1``.
    """
    if groups is None:
        all_idx = np.arange(len(labels))
        return [(np.setdiff1d(all_idx, hold), hold) for hold in _stratified_folds(labels, k, rng)]
    folds = np.empty_like(groups)
    for column in range(groups.shape[1]):
        values, inverse = np.unique(groups[:, column], return_inverse=True)
        folds[:, column] = (rng.permutation(len(values)) % k)[inverse]
    cells = np.unique(folds, axis=0)
    same = (cells == cells[:, :1]).all(axis=1)
    if diagonal and same.any():
        cells = cells[same]
    return [(np.where((folds != cell).all(axis=1))[0], np.where((folds == cell).all(axis=1))[0]) for cell in cells]


def _fit(
    feats: torch.Tensor,
    y: torch.Tensor,
    train_idx: np.ndarray,
    val_idx: np.ndarray | None,
    arch: Arch,
    cfg: HeadConfig,
    max_epochs: int,
) -> tuple[EarlyExitHead, int]:
    """Full-batch Adam fit of a fresh head on ``train_idx``, standardized on those rows.

    With ``val_idx`` the fit stops once the validation loss has not improved for ``cfg.patience``
    epochs and the best state is restored. Returns the head and its zero-based best epoch.
    """
    x, target = feats[train_idx], y[train_idx]
    head = EarlyExitHead(int(feats.shape[1]), arch).to(feats.device)
    with torch.no_grad():
        head.feat_mean.copy_(x.mean(dim=0))
        head.feat_std.copy_(x.std(dim=0, unbiased=False) + 1e-6)
    weight = None
    if cfg.class_balanced:
        # n_neg / n_pos, floored at 1 so the positive class is never down-weighted.
        n_pos, n_neg = int((target == 1).sum()), int((target == 0).sum())
        weight = torch.tensor([max(1.0, n_neg / max(1, n_pos))], device=feats.device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    optimizer = torch.optim.Adam(head.parameters(), lr=cfg.lr)

    best_loss, best_state, best_epoch = float("inf"), None, -1
    for epoch in range(max_epochs):
        optimizer.zero_grad()
        loss_fn(head(x), target).backward()
        optimizer.step()
        if val_idx is not None:
            with torch.no_grad():
                val_loss = loss_fn(head(feats[val_idx]), y[val_idx]).item()
            if val_loss < best_loss - 1e-5:
                best_loss, best_epoch = val_loss, epoch
                best_state = {k: v.detach().clone() for k, v in head.state_dict().items()}
            elif epoch - best_epoch >= cfg.patience:
                break
    if best_state is None:
        return head, max_epochs - 1
    head.load_state_dict(best_state)
    return head, best_epoch


@torch.no_grad()
def _logits(head: EarlyExitHead, feats: torch.Tensor) -> np.ndarray:
    return head(feats).cpu().numpy()


def _select_architecture(
    feats: torch.Tensor, y: torch.Tensor, labels: np.ndarray, groups: np.ndarray | None, cfg: HeadConfig
) -> Arch:
    """The grid architecture with the best mean hold-out accuracy over ``cfg.select_folds`` folds."""
    rng = np.random.default_rng(cfg.seed + 1_000_003)
    splits = [split for split in _splits(labels, groups, cfg.select_folds, rng, diagonal=True) if len(split[0])]
    best_arch, best_accuracy = cfg.architectures()[0], -1.0
    for cand_idx, arch in enumerate(cfg.architectures()):
        accuracies = []
        for fold_idx, (train_idx, hold_idx) in enumerate(splits):
            torch.manual_seed(cfg.seed + cand_idx * cfg.select_folds + fold_idx)
            head, _ = _fit(feats, y, train_idx, hold_idx, arch, cfg, cfg.epochs)
            accuracies.append(float(((_logits(head, feats[hold_idx]) > 0) == (labels[hold_idx] == 1)).mean()))
        if float(np.mean(accuracies)) > best_accuracy:
            best_arch, best_accuracy = arch, float(np.mean(accuracies))
    return best_arch


def _result(head: EarlyExitHead, cfg: HeadConfig, val_auc: float, passed: bool, logits: np.ndarray) -> TrainedHead:
    """A ``TrainedHead`` whose scores are the sigmoid of ``logits``, or 0.5 when the gate is closed."""
    values = torch.from_numpy(logits).float() if passed else torch.zeros(len(logits))
    return TrainedHead(
        head, cfg, float(val_auc), passed, torch.sigmoid(values), torch.ones(len(logits), dtype=torch.bool)
    )


def train_head(
    features: torch.Tensor,
    labels: torch.Tensor,
    cfg: HeadConfig = HeadConfig(),
    groups: Sequence[Sequence[int]] | None = None,
) -> TrainedHead:
    """Train one head on ``features`` ``[n, H]`` and 0/1 ``labels`` ``[n]``, on the features' device.

    Steps: architecture search, an epoch budget from an early-stopped fit on a held-out split,
    cross-fit scores for every row, the AUC gate, and the deployed head.

    ``groups`` holds one list of ``n`` ids per grouping. Rows that share an id are never split
    between a fit and the rows it scores, so a score says how the head does on an id it has not
    seen. A join's pairs are grouped by their left row and by their right row.
    """
    if features.ndim != 2 or labels.ndim != 1 or features.shape[0] != labels.shape[0]:
        raise ValueError("features must be [n, H] and labels [n]")
    feats = features.float()
    y = labels.to(feats.device).float()
    n = int(feats.shape[0])
    labels_np = y.cpu().numpy().astype(int)
    group_ids: np.ndarray | None = None
    if groups:
        if any(len(ids) != n for ids in groups):
            raise ValueError("each grouping in groups must have one id per row")
        # A grouping with one id cannot be held out.
        columns = [np.unique(np.asarray(ids), return_inverse=True)[1].reshape(n) for ids in groups]
        columns = [column for column in columns if column.max() > 0]
        group_ids = np.stack(columns, axis=1) if columns else None
    first_arch = cfg.architectures()[0]
    if n < 8 or labels_np.min() == labels_np.max():
        return _result(EarlyExitHead(int(feats.shape[1]), first_arch).to(feats.device), cfg, 0.5, False, np.zeros(n))

    arch = _select_architecture(feats, y, labels_np, group_ids, cfg)

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    val_fraction = max(0.05, min(0.9, 1.0 - cfg.train_val_split))
    if group_ids is None:
        pre_train, pre_val = _stratified_split(labels_np, val_fraction, rng)
    else:
        pre_train, pre_val = _splits(labels_np, group_ids, max(2, round(1.0 / val_fraction)), rng, diagonal=True)[0]
    if len(pre_train) < 4 or len(np.unique(labels_np[pre_train])) < 2:
        return _result(EarlyExitHead(int(feats.shape[1]), arch).to(feats.device), cfg, 0.5, False, np.zeros(n))
    pre_head, best_epoch = _fit(feats, y, pre_train, pre_val, arch, cfg, cfg.epochs)
    epochs = max(1, best_epoch + 1)

    if cfg.head_scores == "final":
        logits = _logits(pre_head, feats)
        val_auc = roc_auc(labels_np[pre_val], logits[pre_val])
        passed = bool(len(np.unique(labels_np[pre_val])) == 2 and val_auc >= cfg.min_val_auc)
        result = _result(pre_head, cfg, val_auc, passed, logits)
        result.held_out[:] = False
        result.held_out[pre_val] = True
        return result

    all_idx = np.arange(n)
    oof = np.full(n, np.nan)
    for train_idx, hold_idx in _splits(labels_np, group_ids, cfg.cv_folds, rng):
        if len(np.unique(labels_np[train_idx])) < 2:
            continue
        fold_head, _ = _fit(feats, y, train_idx, None, arch, cfg, epochs)
        oof[hold_idx] = _logits(fold_head, feats[hold_idx])
    complete = bool(np.isfinite(oof).all())
    if complete:
        val_auc = roc_auc(labels_np, oof)
    else:
        val_auc = roc_auc(labels_np[pre_val], _logits(pre_head, feats[pre_val]))
    deployed, _ = _fit(feats, y, all_idx, None, arch, cfg, epochs)
    return _result(deployed, cfg, val_auc, complete and val_auc >= cfg.min_val_auc, oof)
