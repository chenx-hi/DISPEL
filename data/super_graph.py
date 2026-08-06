from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Union

import torch


@dataclass
class GraphRecord:
    """One original graph before disjoint-union packing."""

    x: torch.Tensor
    edge_index: torch.Tensor
    dataset_id: int
    graph_y: Optional[torch.Tensor] = None
    node_y: Optional[torch.Tensor] = None
    edge_label: Optional[torch.Tensor] = None
    edge_type: Optional[torch.Tensor] = None


@dataclass
class SuperGraphStore:
    """Disjoint union of all graphs used by DISPEL.

    CSR is kept next to edge_index_all so Stage 2 can gather one-hop ego
    neighborhoods for only the current node batch. node_graph_id answers
    "which original graph"; node_dataset_id answers "which dataset/domain".
    Prototype/domain losses must use dataset ids, never graph ids.
    """

    x_all: torch.Tensor
    edge_index_all: torch.Tensor
    indptr: torch.Tensor
    indices: torch.Tensor
    node_graph_id: torch.Tensor
    node_dataset_id: torch.Tensor
    graph_ptr: torch.Tensor
    graph_dataset_id: torch.Tensor
    graph_y: Optional[torch.Tensor] = None
    node_y: Optional[torch.Tensor] = None
    edge_label: Optional[torch.Tensor] = None
    edge_type: Optional[torch.Tensor] = None
    valid_anchor_nodes: Optional[torch.Tensor] = None
    dataset_name_to_id: Dict[str, int] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return int(self.x_all.size(0))

    @property
    def num_edges(self) -> int:
        return int(self.edge_index_all.size(1))

    @property
    def num_graphs(self) -> int:
        return int(self.graph_dataset_id.numel())

    @property
    def num_datasets(self) -> int:
        if self.dataset_name_to_id:
            return len(self.dataset_name_to_id)
        if self.graph_dataset_id.numel() == 0:
            return 0
        return int(self.graph_dataset_id.max().item()) + 1

    def to(self, device: Union[torch.device, str]) -> "SuperGraphStore":
        kwargs = {}
        for key, value in self.__dict__.items():
            if isinstance(value, torch.Tensor):
                kwargs[key] = value.to(device)
            else:
                kwargs[key] = value
        return SuperGraphStore(**kwargs)

    def degrees(self) -> torch.Tensor:
        return self.indptr[1:] - self.indptr[:-1]

    def neighbors(self, node_id: Union[int, torch.Tensor]) -> torch.Tensor:
        node = int(node_id.item() if isinstance(node_id, torch.Tensor) else node_id)
        return self.indices[self.indptr[node]: self.indptr[node + 1]]

    def sample_one_neighbor(self, node_ids: torch.Tensor) -> torch.Tensor:
        """Sample exactly one first-hop neighbor per anchor from CSR."""
        node_ids = node_ids.long()
        deg = self.indptr[node_ids + 1] - self.indptr[node_ids]
        if torch.any(deg <= 0):
            raise ValueError("sample_one_neighbor received isolated anchors; use valid_anchor_nodes.")
        offsets = (torch.rand(node_ids.numel(), device=node_ids.device) * deg.float()).long()
        return self.indices[self.indptr[node_ids] + offsets]

    @classmethod
    def from_graph_records(
        cls,
        records: Iterable[GraphRecord],
        dataset_name_to_id: Optional[Dict[str, int]] = None,
    ) -> "SuperGraphStore":
        records = list(records)
        if not records:
            raise ValueError("Cannot build SuperGraphStore from an empty graph list.")

        x_parts: List[torch.Tensor] = []
        edge_parts: List[torch.Tensor] = []
        node_graph_parts: List[torch.Tensor] = []
        node_dataset_parts: List[torch.Tensor] = []
        graph_ptr = [0]
        graph_dataset_id = []
        graph_y_parts = []
        node_y_parts = []
        edge_label_parts = []
        edge_type_parts = []

        node_offset = 0
        for graph_id, rec in enumerate(records):
            if rec.x is None:
                raise ValueError("Every graph record must have node features after preprocessing.")
            x = rec.x.float()
            num_nodes = int(x.size(0))
            edge_index = _normalize_edge_index(rec.edge_index, num_nodes)

            x_parts.append(x)
            if edge_index.numel() > 0:
                edge_parts.append(edge_index.long() + node_offset)
            node_graph_parts.append(torch.full((num_nodes,), graph_id, dtype=torch.long))
            node_dataset_parts.append(torch.full((num_nodes,), rec.dataset_id, dtype=torch.long))
            graph_dataset_id.append(rec.dataset_id)
            graph_ptr.append(graph_ptr[-1] + num_nodes)

            if rec.graph_y is not None:
                graph_y_parts.append(rec.graph_y.reshape(-1).long())
            if rec.node_y is not None:
                node_y_parts.append(rec.node_y.reshape(-1).long())
            if rec.edge_label is not None:
                edge_label_parts.append(rec.edge_label.reshape(-1).long())
            if rec.edge_type is not None:
                edge_type_parts.append(rec.edge_type.reshape(-1).long())

            node_offset += num_nodes

        x_all = torch.cat(x_parts, dim=0)
        if edge_parts:
            edge_index_all = torch.cat(edge_parts, dim=1)
        else:
            edge_index_all = torch.empty((2, 0), dtype=torch.long)

        edge_index_all, indptr, indices, edge_order = build_csr(edge_index_all, x_all.size(0), return_order=True)
        degrees = indptr[1:] - indptr[:-1]
        valid_anchor_nodes = torch.where(degrees > 0)[0]

        graph_y = torch.cat(graph_y_parts, dim=0) if len(graph_y_parts) == len(records) else None
        node_y = torch.cat(node_y_parts, dim=0) if node_y_parts else None
        edge_label = torch.cat(edge_label_parts, dim=0)[edge_order] if edge_label_parts else None
        edge_type = torch.cat(edge_type_parts, dim=0)[edge_order] if edge_type_parts else None

        return cls(
            x_all=x_all,
            edge_index_all=edge_index_all,
            indptr=indptr,
            indices=indices,
            node_graph_id=torch.cat(node_graph_parts, dim=0),
            node_dataset_id=torch.cat(node_dataset_parts, dim=0),
            graph_ptr=torch.tensor(graph_ptr, dtype=torch.long),
            graph_dataset_id=torch.tensor(graph_dataset_id, dtype=torch.long),
            graph_y=graph_y,
            node_y=node_y,
            edge_label=edge_label,
            edge_type=edge_type,
            valid_anchor_nodes=valid_anchor_nodes,
            dataset_name_to_id=dataset_name_to_id or {},
        )


def _normalize_edge_index(edge_index: Optional[torch.Tensor], num_nodes: int) -> torch.Tensor:
    if edge_index is None:
        return torch.empty((2, 0), dtype=torch.long)
    edge_index = edge_index.long()
    if edge_index.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=edge_index.device)
    if edge_index.dim() != 2 or edge_index.size(0) != 2:
        raise ValueError(f"edge_index must have shape [2, E], got {tuple(edge_index.shape)}")
    mask = (edge_index[0] >= 0) & (edge_index[0] < num_nodes) & (edge_index[1] >= 0) & (edge_index[1] < num_nodes)
    return edge_index[:, mask]


def build_csr(edge_index: torch.Tensor, num_nodes: int, return_order: bool = False):
    """Sort edge_index by source node and build CSR row pointers."""
    edge_index = _normalize_edge_index(edge_index, num_nodes)
    if edge_index.numel() == 0:
        indptr = torch.zeros(num_nodes + 1, dtype=torch.long, device=edge_index.device)
        indices = torch.empty((0,), dtype=torch.long, device=edge_index.device)
        if return_order:
            return edge_index, indptr, indices, torch.empty((0,), dtype=torch.long, device=edge_index.device)
        return edge_index, indptr, indices

    row, col = edge_index
    order = torch.argsort(row * max(num_nodes, 1) + col)
    row = row[order]
    col = col[order]
    edge_index_sorted = torch.stack([row, col], dim=0)
    deg = torch.bincount(row, minlength=num_nodes)
    indptr = torch.cat([torch.zeros(1, dtype=torch.long, device=edge_index.device), deg.cumsum(0)])
    if return_order:
        return edge_index_sorted, indptr, col.contiguous(), order
    return edge_index_sorted, indptr, col.contiguous()
