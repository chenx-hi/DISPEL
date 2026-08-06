import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    def __init__(self, temperature: float = 0.2):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_anchor: torch.Tensor, z_pos: torch.Tensor) -> torch.Tensor:
        z_anchor = F.normalize(z_anchor, dim=-1)
        z_pos = F.normalize(z_pos, dim=-1)
        logits = z_anchor @ z_pos.t() / self.temperature
        labels = torch.arange(z_anchor.size(0), device=z_anchor.device)
        return F.cross_entropy(logits, labels)


def bernoulli_tokenizer_loss(
    x: torch.Tensor,
    recon: torch.Tensor,
    probs: torch.Tensor,
    hard_tokens: torch.Tensor,
    tokens_st: torch.Tensor = None,
    recon_weight: float = 1.0,
    commitment_weight: float = 0.25,
    balance_weight: float = 0.5,
    sparsity_weight: float = 0.0,
    target_bit_usage: float = 0.25,
    target_sparsity: float = 0.25,
):
    recon_loss = F.mse_loss(recon, x)
    commitment_loss = F.mse_loss(probs, hard_tokens.detach())
    # tokens_st has hard Top-k values in the forward pass and soft gradients
    # in the backward pass, so this balances actual bit use across the batch.
    balance_source = probs if tokens_st is None else tokens_st
    bit_usage = balance_source.mean(dim=0)
    balance_loss = (bit_usage - target_bit_usage).pow(2).mean()
    # Top-k already enforces per-node sparsity exactly. Keep the diagnostic for
    # logs/backward-compatible callers, but it should be zero up to rounding.
    sparsity_loss = (hard_tokens.float().mean(dim=1) - target_sparsity).pow(2).mean()
    total = (
        recon_weight * recon_loss
        + commitment_weight * commitment_loss
        + balance_weight * balance_loss
        + sparsity_weight * sparsity_loss
    )
    return {
        "loss": total,
        "recon": recon_loss.detach(),
        "commitment": commitment_loss.detach(),
        "balance": balance_loss.detach(),
        "sparsity": sparsity_loss.detach(),
    }


class DatasetPrototypeManager(nn.Module):
    """Optional dataset/domain prototype extension point.

    Labels must be node_dataset_id or graph_dataset_id. node_graph_id is a
    graph identity and is intentionally not accepted here.
    """

    def __init__(self, num_datasets: int, dim: int, momentum: float = 0.99, temperature: float = 0.2):
        super().__init__()
        self.num_datasets = num_datasets
        self.momentum = momentum
        self.temperature = temperature
        self.register_buffer("prototypes", torch.zeros(num_datasets, dim))
        self.register_buffer("initialized", torch.zeros(num_datasets, dtype=torch.bool))

    @torch.no_grad()
    def update_dataset_prototypes(self, z: torch.Tensor, node_dataset_id: torch.Tensor) -> None:
        for dataset_id in torch.unique(node_dataset_id).tolist():
            mask = node_dataset_id == dataset_id
            if not torch.any(mask):
                continue
            new_proto = z[mask].mean(dim=0)
            if not self.initialized[dataset_id]:
                self.prototypes[dataset_id].copy_(new_proto)
                self.initialized[dataset_id] = True
            else:
                self.prototypes[dataset_id].mul_(self.momentum).add_(new_proto, alpha=1 - self.momentum)

    def dataset_prototype_loss(self, z: torch.Tensor, node_dataset_id: torch.Tensor) -> torch.Tensor:
        if not torch.any(self.initialized):
            return z.new_zeros(())
        logits = F.normalize(z, dim=-1) @ F.normalize(self.prototypes, dim=-1).t()
        logits = logits / self.temperature
        return F.cross_entropy(logits, node_dataset_id.long())


def update_dataset_prototypes(manager: DatasetPrototypeManager, z: torch.Tensor, node_dataset_id: torch.Tensor) -> None:
    manager.update_dataset_prototypes(z, node_dataset_id)


def dataset_prototype_loss(manager: DatasetPrototypeManager, z: torch.Tensor, node_dataset_id: torch.Tensor) -> torch.Tensor:
    return manager.dataset_prototype_loss(z, node_dataset_id)
