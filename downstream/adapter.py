import torch
import torch.nn as nn

from cores.models import EgoContrastModel, FeedForwardMLP, ego_readout_from_h, mean_max_pool_by_graph, normalized_csr_propagation, pool_by_graph
from cores.tokenizer import BernoulliVQVAE, token_representation_dim
from data.super_graph import build_csr
from utils import load_checkpoint


def sync_arch_from_checkpoint(configs, ckpt_config):
    for key in [
        "in_dim",
        "token_dim",
        "token_representation",
        "tokenizer_discretization",
        "target_sparsity",
        "token_latent_dim",
        "tokenizer_hidden_dim",
        "tokenizer_layers",
        "tokenizer_threshold",
        "tokenizer_temperature",
        "encoder_hidden_dim",
        "encoder_out_dim",
        "encoder_layers",
        "projection_dim",
        "projection_layers",
    ]:
        if key in ckpt_config:
            setattr(configs, key, ckpt_config[key])
    # Checkpoints created before representation selection always trained their
    # Stage-2 encoder on hard multi-hot inputs.
    if "token_representation" not in ckpt_config:
        configs.token_representation = "multi_hot"
    # Top-k fixes per-node cardinality, so these two targets are the same
    # invariant even when architecture values are restored after __post_init__.
    configs.target_bit_usage = configs.target_sparsity
    token_representation_dim(
        configs.token_representation,
        configs.token_dim,
        configs.token_latent_dim,
        configs.in_dim,
    )


def _checkpoint_encoder_input_dim(state_dict):
    for key, value in state_dict.items():
        if key.startswith("encoder.") and key.endswith("weight") and value.dim() == 2:
            return int(value.size(1))
    raise ValueError("Checkpoint does not contain an encoder input projection.")


class TaskHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.head = FeedForwardMLP(in_dim, hidden_dim, out_dim, layers, dropout, norm="layer")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(x)


class LinkHead(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.head = FeedForwardMLP(4 * in_dim, hidden_dim, out_dim, layers, dropout, norm="layer")

    def forward(self, r_u: torch.Tensor, r_v: torch.Tensor) -> torch.Tensor:
        pair = torch.cat([r_u, r_v, r_u * r_v, (r_u - r_v).abs()], dim=-1)
        return self.head(pair)


class DISPELDownstreamAdapter(nn.Module):
    def __init__(self, configs, checkpoint_path: str, map_location=None):
        super().__init__()
        checkpoint = load_checkpoint(checkpoint_path, map_location=map_location)
        self.stage2_stats = checkpoint.get("stage2_stats", {})
        checkpoint_config = checkpoint.get("config", {})
        checkpoint_discretization = checkpoint_config.get(
            "tokenizer_discretization", "legacy_threshold"
        )
        if checkpoint_discretization != "topk":
            raise ValueError(
                "This checkpoint predates deterministic Top-k tokenization and is "
                "incompatible with the current encoder. Retrain Stage 1 and Stage 2."
            )
        sync_arch_from_checkpoint(configs, checkpoint_config)
        self.configs = configs
        self.tokenizer = BernoulliVQVAE(
            in_dim=configs.in_dim,
            token_dim=configs.token_dim,
            hidden_dim=configs.tokenizer_hidden_dim,
            latent_dim=configs.token_latent_dim,
            layers=configs.tokenizer_layers,
            threshold=configs.tokenizer_threshold,
            temperature=configs.tokenizer_temperature,
            target_sparsity=configs.target_sparsity,
        )
        encoder_input_dim = token_representation_dim(
            configs.token_representation,
            configs.token_dim,
            configs.token_latent_dim,
            configs.in_dim,
        )
        self.ego_model = EgoContrastModel(
            token_dim=encoder_input_dim,
            hidden_dim=configs.encoder_hidden_dim,
            out_dim=configs.encoder_out_dim,
            encoder_layers=configs.encoder_layers,
            projection_dim=configs.projection_dim,
            projection_layers=configs.projection_layers,
        )
        self.tokenizer.load_state_dict(checkpoint["tokenizer_state"])
        ego_model_state = {
            key: value
            for key, value in checkpoint["ego_model_state"].items()
            if key not in {"center_role", "neighbor_role"}
        }
        checkpoint_input_dim = _checkpoint_encoder_input_dim(ego_model_state)
        if checkpoint_input_dim != encoder_input_dim:
            raise ValueError(
                "Checkpoint encoder input width does not match its token representation: "
                f"representation={configs.token_representation!r}, "
                f"expected={encoder_input_dim}, checkpoint={checkpoint_input_dim}. "
                "Retrain Stage 2 with the selected representation."
            )
        self.ego_model.load_state_dict(ego_model_state)
        self.tokenizer.freeze()
        if not configs.allow_encoder_tune:
            self.ego_model.freeze_backbone()

    @property
    def repr_dim(self) -> int:
        return 2 * self.configs.encoder_out_dim

    def _encode_features(self, x: torch.Tensor, batch_size=None) -> torch.Tensor:
        representation = self.configs.token_representation
        if representation == "svd":
            if x.dim() != 2 or x.size(1) != self.configs.in_dim:
                raise ValueError(
                    "SVD representation expects unified features with shape "
                    f"[N, {self.configs.in_dim}], got {tuple(x.shape)}."
                )
            return x.float()
        if batch_size is None:
            return self.tokenizer.encode_representation(x, representation)
        return self.tokenizer.encode_representation_batched(
            x,
            representation,
            batch_size=batch_size,
        )

    def node_representations(self, store):
        node_inputs = self._encode_features(
            store.x_all,
            batch_size=max(1, self.configs.batch_size),
        )
        h0 = self.ego_model.encode_all_nodes(node_inputs)
        h_prop = normalized_csr_propagation(
            h0,
            store.indptr,
            store.indices,
            self.configs.propagation_steps,
            self.configs.propagation_alpha,
        )
        return ego_readout_from_h(
            h_prop,
            store.indptr,
            store.indices,
        )

    def graph_representations(self, node_repr: torch.Tensor, store) -> torch.Tensor:
        return pool_by_graph(node_repr, store.node_graph_id, store.num_graphs)

    def graph_batch_representations(self, batch) -> torch.Tensor:
        node_inputs = self._encode_features(batch.x.float())
        h0 = self.ego_model.encode_all_nodes(node_inputs)
        _, indptr, indices = build_csr(batch.edge_index.long(), batch.x.size(0))
        h_prop = normalized_csr_propagation(
            h0,
            indptr,
            indices,
            self.configs.propagation_steps,
            self.configs.propagation_alpha,
        )
        return mean_max_pool_by_graph(h_prop, batch.batch, batch.num_graphs)
