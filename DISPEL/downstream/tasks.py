import torch
import torch.nn.functional as F

from data.data_process import accuracy, safe_auc_score


def metric_from_logits(logits: torch.Tensor, target: torch.Tensor, metric: str) -> float:
    if target.numel() == 0:
        return float("nan")
    if metric == "auc":
        probs = torch.softmax(logits, dim=-1) if logits.size(-1) > 1 else torch.sigmoid(logits)
        return safe_auc_score(probs, target)
    return accuracy(logits, target)


def cross_entropy_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(logits, target.reshape(-1).long())


def mask_to_index(mask: torch.Tensor, trial: int) -> torch.Tensor:
    if mask.dim() == 1:
        return torch.where(mask)[0]
    return torch.where(mask[:, trial])[0]
