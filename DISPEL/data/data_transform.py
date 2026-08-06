import torch

from data.data_process import unify_feature_dimension

try:
    from torch_geometric.transforms import BaseTransform
    from torch_geometric.nn import Node2Vec
except Exception:  # pragma: no cover - optional dependency
    BaseTransform = object
    Node2Vec = None


class FlattenLabels(BaseTransform):
    def __call__(self, data):
        if hasattr(data, "y") and data.y is not None:
            data.y = data.y.reshape(-1)
        return data


class UnifyFeatureDims(BaseTransform):
    def __init__(self, uni_dim: int, mode: str = "svd", standardize: bool = True):
        self.uni_dim = uni_dim
        self.mode = mode
        self.standardize = standardize

    def __call__(self, data):
        if getattr(data, "x", None) is None:
            data.x = torch.eye(data.num_nodes, dtype=torch.float)
        if self.mode == "svd":
            data.x = unify_feature_dimension(
                data.x,
                self.uni_dim,
                standardize=self.standardize,
            )
        else:
            x = data.x.float()
            if x.dim() == 1:
                x = x.unsqueeze(-1)
            x = (x - x.mean(dim=0, keepdim=True)) / (x.std(dim=0, keepdim=True) + 1e-6)
            weight = torch.randn(x.size(-1), self.uni_dim, device=x.device) / max(1, x.size(-1)) ** 0.5
            data.x = x @ weight
        return data


class Node2VecEmbedding(BaseTransform):
    def __init__(
        self,
        embed_dim=128,
        batch_size=128,
        walk_length=20,
        context_size=10,
        lr=0.01,
        walks_per_node=10,
        p=1.0,
        q=1.0,
        num_epochs=100,
        device=None,
    ):
        self.embed_dim = embed_dim
        self.batch_size = batch_size
        self.walk_length = walk_length
        self.context_size = context_size
        self.lr = lr
        self.walks_per_node = walks_per_node
        self.p = p
        self.q = q
        self.num_epochs = num_epochs
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    def __call__(self, data):
        if Node2Vec is None:
            raise ImportError("torch_geometric Node2Vec is required for featureless KG datasets.")
        model = Node2Vec(
            data.edge_index,
            num_nodes=data.num_nodes,
            embedding_dim=self.embed_dim,
            walk_length=self.walk_length,
            context_size=self.context_size,
            walks_per_node=self.walks_per_node,
            p=self.p,
            q=self.q,
            sparse=True,
        ).to(self.device)
        optimizer = torch.optim.SparseAdam(model.parameters(), lr=self.lr)
        model.train()
        loader = model.loader(batch_size=self.batch_size, shuffle=True)
        for _ in range(self.num_epochs):
            for pos_rw, neg_rw in loader:
                optimizer.zero_grad()
                loss = model.loss(pos_rw.to(self.device), neg_rw.to(self.device))
                loss.backward()
                optimizer.step()
        data.x = model.embedding.weight.detach().cpu()
        return data
