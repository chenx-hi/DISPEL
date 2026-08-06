from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForwardMLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        layers: int = 2,
        dropout: float = 0.35,
        norm: str = "layer",
    ):
        super().__init__()
        if layers <= 1:
            self.net = nn.Linear(in_dim, out_dim)
            return
        modules = []
        last_dim = in_dim
        for _ in range(layers - 1):
            modules.append(nn.Linear(last_dim, hidden_dim))
            # if norm == "layer":
            #     modules.append(nn.LayerNorm(hidden_dim))
            # elif norm == "batch":
            #     modules.append(nn.BatchNorm1d(hidden_dim))
            modules.append(nn.ReLU())
            modules.append(nn.Dropout(dropout))
            last_dim = hidden_dim
        modules.append(nn.Linear(last_dim, out_dim))
        modules.append(nn.LayerNorm(out_dim))
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EgoContrastModel(nn.Module):
    """Graph-free MLP encoder plus one-hop ego readout."""

    def __init__(
        self,
        token_dim: int,
        hidden_dim: int,
        out_dim: int,
        encoder_layers: int,
        projection_dim: int,
        projection_layers: int,
        dropout: float = 0.35,
    ):
        super().__init__()
        self.encoder = FeedForwardMLP(token_dim, hidden_dim, out_dim, encoder_layers, dropout)
        self.projection_head = FeedForwardMLP(2 * out_dim, hidden_dim, projection_dim, projection_layers, dropout)
        self.out_dim = out_dim

    def encode_nodes(self, q: torch.Tensor) -> torch.Tensor:
        return self.encoder(q.float())

    def encode_ego(
        self,
        node_ids: torch.Tensor,
        q_all: torch.Tensor,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        project: bool = True,
    ) -> torch.Tensor:
        """Read out only the requested batch of 1-hop egos from CSR.

        This is intentionally batch-local. It gathers the batch centers and
        their first-hop neighbors, runs the MLP on that induced node-id set,
        and averages neighbor vectors back to anchors.
        """
        node_ids = node_ids.long()
        batch_size = node_ids.numel()
        starts = indptr[node_ids]
        ends = indptr[node_ids + 1]
        deg = ends - starts

        if indices.numel() == 0 or deg.sum().item() == 0:
            h_center = self.encode_nodes(q_all[node_ids].float())
            neighbor_mean = h_center.new_zeros((batch_size, self.out_dim))
            readout = torch.cat([h_center, neighbor_mean], dim=-1)
            return self.projection_head(readout) if project else readout

        neighbor_chunks = [indices[starts[i]: ends[i]] for i in range(batch_size) if deg[i] > 0]
        flat_neighbors = torch.cat(neighbor_chunks, dim=0) if neighbor_chunks else node_ids.new_empty(0)
        requested = torch.cat([node_ids, flat_neighbors], dim=0)
        unique_nodes, inverse = torch.unique(requested, sorted=True, return_inverse=True)
        h_unique = self.encode_nodes(q_all[unique_nodes].float())
        h_center = h_unique[inverse[:batch_size]]
        h_neighbors = h_unique[inverse[batch_size:]]

        neighbor_mean = torch.segment_reduce(h_neighbors, "mean", lengths=deg, axis=0)
        neighbor_mean = torch.where(deg.unsqueeze(-1) > 0, neighbor_mean, torch.zeros_like(neighbor_mean))

        readout = torch.cat([h_center, neighbor_mean], dim=-1)
        return self.projection_head(readout) if project else readout

    def encode_all_nodes(self, q_all: torch.Tensor, batch_size: int = 65536) -> torch.Tensor:
        outs = []
        for start in range(0, q_all.size(0), batch_size):
            outs.append(self.encode_nodes(q_all[start:start + batch_size].float()))
        return torch.cat(outs, dim=0)

    def freeze_backbone(self) -> None:
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def unfreeze_backbone(self) -> None:
        for param in self.parameters():
            param.requires_grad_(True)


def _normalized_adjacency_from_csr(
    indptr: torch.Tensor,
    indices: torch.Tensor,
    num_nodes: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build sparse ``D^-1/2 (A + I) D^-1/2`` from an unweighted CSR graph."""
    device = indices.device
    row_counts = indptr[1:] - indptr[:-1]
    rows = torch.repeat_interleave(torch.arange(num_nodes, device=device), row_counts)

    # Replace any existing diagonal entries with exactly one self-loop.
    non_self = rows != indices
    loops = torch.arange(num_nodes, device=device)
    rows = torch.cat([rows[non_self], loops])
    cols = torch.cat([indices[non_self], loops])

    adjacency = torch.sparse_coo_tensor(
        torch.stack([rows, cols]),
        torch.ones(rows.numel(), dtype=dtype, device=device),
        (num_nodes, num_nodes),
        device=device,
    ).coalesce()
    rows, cols = adjacency.indices()
    values = adjacency.values()
    degree = torch.zeros(num_nodes, dtype=dtype, device=device)
    degree.scatter_add_(0, rows, values)
    inv_sqrt_degree = degree.clamp(min=1).rsqrt()
    normalized_values = values * inv_sqrt_degree[rows] * inv_sqrt_degree[cols]
    return torch.sparse_coo_tensor(
        adjacency.indices(),
        normalized_values,
        adjacency.size(),
        device=device,
    ).coalesce()


def normalized_csr_propagation(h: torch.Tensor, indptr: torch.Tensor, indices: torch.Tensor, steps: int, alpha: float) -> torch.Tensor:
    """Propagate with sparse SpMM over the normalized adjacency of ``A + I``."""
    if steps <= 0 or h.size(0) == 0:
        return h
    normalized_adj = _normalized_adjacency_from_csr(indptr, indices, h.size(0), h.dtype)
    cur = h
    accum = torch.zeros_like(h)
    for _ in range(steps):
        cur = torch.sparse.mm(normalized_adj, cur)
        accum = accum + cur
    return alpha * h + (1.0 - alpha) * accum / steps


def ego_readout_from_h(
    h: torch.Tensor,
    indptr: torch.Tensor,
    indices: torch.Tensor,
    node_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if node_ids is None:
        node_ids = torch.arange(h.size(0), device=h.device)
    node_ids = node_ids.long()
    centers = h[node_ids]
    means = []
    for node in node_ids.tolist():
        neigh = indices[indptr[node]: indptr[node + 1]]
        if neigh.numel() == 0:
            means.append(torch.zeros_like(h[node]))
        else:
            means.append(h[neigh].mean(dim=0))
    return torch.cat([centers, torch.stack(means, dim=0)], dim=-1)


def pool_by_graph(node_repr: torch.Tensor, node_graph_id: torch.Tensor, num_graphs: int) -> torch.Tensor:
    pooled = node_repr.new_zeros((num_graphs, node_repr.size(-1)))
    graph_ids = node_graph_id.long()
    for graph_id in range(num_graphs):
        mask = graph_ids == graph_id
        if torch.any(mask):
            pooled[graph_id] = node_repr[mask].mean(dim=0)
    return pooled


def mean_max_pool_by_graph(node_repr: torch.Tensor, node_graph_id: torch.Tensor, num_graphs: int) -> torch.Tensor:
    pooled_mean = node_repr.new_zeros((num_graphs, node_repr.size(-1)))
    pooled_max = node_repr.new_zeros((num_graphs, node_repr.size(-1)))
    graph_ids = node_graph_id.long()
    for graph_id in range(num_graphs):
        mask = graph_ids == graph_id
        if torch.any(mask):
            graph_nodes = node_repr[mask]
            pooled_mean[graph_id] = graph_nodes.mean(dim=0)
            pooled_max[graph_id] = graph_nodes.max(dim=0).values
    return torch.cat([pooled_mean, pooled_max], dim=-1)
