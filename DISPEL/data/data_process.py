from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch


@dataclass
class SplitBundle:
    train_mask: torch.Tensor
    val_mask: torch.Tensor
    test_mask: torch.Tensor
    edge_label_index: Optional[torch.Tensor] = None
    edge_label: Optional[torch.Tensor] = None


def unify_feature_dimension(
    x: torch.Tensor,
    uni_dim: int,
    center: bool = True,
    standardize: bool = True,
) -> torch.Tensor:
    if x is None:
        raise ValueError("Cannot unify feature dimensions when x is None.")
    if x.dim() == 1:
        x = x.unsqueeze(-1)
    x = x.float()
    num_nodes, original_dim = x.shape
    if num_nodes == 0 or original_dim == 0:
        return torch.zeros((num_nodes, uni_dim), dtype=torch.float, device=x.device)
    if center:
        x = x - x.mean(dim=0, keepdim=True)
    if original_dim == uni_dim:
        return torch.nan_to_num(x)
    if original_dim > uni_dim:
        try:
            u, s, _ = torch.linalg.svd(x, full_matrices=False)
            k = min(u.size(1), uni_dim)
            out = u[:, :k] * s[:k]
        except RuntimeError:
            out = x[:, :uni_dim]
    else:
        out = x
    if out.size(1) < uni_dim:
        pad = torch.zeros((num_nodes, uni_dim - out.size(1)), dtype=out.dtype, device=out.device)
        out = torch.cat([out, pad], dim=1)
    out = out[:, :uni_dim]

    if standardize:
        mean = out.mean(dim=0, keepdim=True)
        std = out.std(dim=0, keepdim=True, unbiased=False)
        out = (out - mean) / std.clamp_min(1e-6)
    return torch.nan_to_num(out)


def class_few_shot_splits(labels: torch.Tensor, k_shot: int, num_val: float, num_splits: int):
    labels = labels.reshape(-1).cpu()
    valid = labels >= 0
    all_indices = torch.where(valid)[0]
    unique_labels = torch.unique(labels[valid])
    total = labels.numel()
    train_masks, val_masks, test_masks = [], [], []

    for _ in range(num_splits):
        train_idx = []
        remaining = []
        for cls in unique_labels.tolist():
            cls_idx = torch.where(labels == cls)[0]
            perm = cls_idx[torch.randperm(cls_idx.numel())]
            if perm.numel() < k_shot:
                raise ValueError(f"Class {cls} has {perm.numel()} samples, fewer than k_shot={k_shot}.")
            train_idx.append(perm[:k_shot])
            remaining.append(perm[k_shot:])
        train_idx = torch.cat(train_idx) if train_idx else torch.empty(0, dtype=torch.long)
        remaining = torch.cat(remaining) if remaining else all_indices
        remaining = remaining[torch.randperm(remaining.numel())]
        val_size = int(remaining.numel() * num_val)
        val_idx = remaining[:val_size]
        test_idx = remaining[val_size:]

        train_mask = torch.zeros(total, dtype=torch.bool)
        val_mask = torch.zeros(total, dtype=torch.bool)
        test_mask = torch.zeros(total, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        train_masks.append(train_mask)
        val_masks.append(val_mask)
        test_masks.append(test_mask)

    return torch.stack(train_masks, dim=1), torch.stack(val_masks, dim=1), torch.stack(test_masks, dim=1)


def link_k_shot_split(edge_label: torch.Tensor, k_shot: int, num_splits: int, num_val: float = 0.1, num_way: int = 10):
    edge_label = edge_label.reshape(-1).cpu()
    relations = torch.unique(edge_label)
    num_edges = edge_label.numel()
    train_masks, val_masks, test_masks = [], [], []

    for _ in range(num_splits):
        if relations.numel() > num_way:
            selected = relations[torch.randperm(relations.numel())[:num_way]]
        else:
            selected = relations
        train_idx, val_idx, test_idx = [], [], []
        for rel in selected.tolist():
            rel_idx = torch.where(edge_label == rel)[0]
            if rel_idx.numel() < k_shot + 1:
                continue
            rel_idx = rel_idx[torch.randperm(rel_idx.numel())]
            train_idx.append(rel_idx[:k_shot])
            rem = rel_idx[k_shot:]
            val_size = int(rem.numel() * num_val)
            val_idx.append(rem[:val_size])
            test_idx.append(rem[val_size:])

        train_idx = torch.cat(train_idx) if train_idx else torch.empty(0, dtype=torch.long)
        val_idx = torch.cat(val_idx) if val_idx else torch.empty(0, dtype=torch.long)
        test_idx = torch.cat(test_idx) if test_idx else torch.empty(0, dtype=torch.long)
        train_mask = torch.zeros(num_edges, dtype=torch.bool)
        val_mask = torch.zeros(num_edges, dtype=torch.bool)
        test_mask = torch.zeros(num_edges, dtype=torch.bool)
        train_mask[train_idx] = True
        val_mask[val_idx] = True
        test_mask[test_idx] = True
        train_masks.append(train_mask)
        val_masks.append(val_mask)
        test_masks.append(test_mask)

    return torch.stack(train_masks, dim=1), torch.stack(val_masks, dim=1), torch.stack(test_masks, dim=1)


def accuracy(pred: torch.Tensor, target: torch.Tensor) -> float:
    pred_label = pred.argmax(dim=-1)
    return float((pred_label == target.reshape(-1)).float().mean().item())


def safe_auc_score(scores: torch.Tensor, target: torch.Tensor) -> float:
    try:
        from sklearn.metrics import roc_auc_score
        y = target.detach().cpu().numpy()
        s = scores.detach().cpu().numpy()
        if s.ndim == 2 and s.shape[1] == 2:
            s = s[:, 1]
        elif s.ndim == 2:
            s = s.max(axis=1)
        return float(roc_auc_score(y, s))
    except Exception:
        return float("nan")


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
