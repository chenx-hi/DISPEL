import argparse
import os
from dataclasses import dataclass, field
from typing import List, Optional


def _as_name_part(names: Optional[List[str]]) -> str:
    if not names:
        return "none"
    return "_".join(str(name) for name in names)


@dataclass
class DISPELConfig:
    # Run
    run_type: str = "full"
    seed: int = 42
    device: str = "auto"
    root: str = "./datasets"

    # Pretrain data
    pretrain_single_graph_data: List[str] = field(default_factory=lambda: ["Cora"])
    pretrain_multi_graph_data: List[str] = field(default_factory=list)

    # Downstream data/task
    data_name: str = "Cora"
    task_type: str = "node_cls"
    metric: str = "acc"
    k_shot: int = 5
    num_trials: int = 5
    num_val: float = 0.1
    num_way_link: int = 10

    # Feature/tokenizer
    in_dim: int = 128
    tokenizer_hidden_dim: int = 256
    token_dim: int = 64
    token_latent_dim: int = 256
    token_representation: str = "multi_hot"
    tokenizer_layers: int = 1
    tokenizer_discretization: str = "topk"
    tokenizer_threshold: float = 0.5
    tokenizer_temperature: float = 1.0
    recon_weight: float = 1.0
    commitment_weight: float = 0.25
    balance_weight: float = 0.5
    sparsity_weight: float = 0.0
    target_bit_usage: float = 0.25
    target_sparsity: float = 0.25

    # Stage 1
    stage1_epochs: int = 100
    stage1_batch_size: int = 2048
    pretrain_lr: float = 1e-3
    pretrain_wd: float = 0.0

    # Stage 2
    encoder_hidden_dim: int = 256
    encoder_out_dim: int = 256
    encoder_layers: int = 1
    dropout: float = 0.35
    projection_dim: int = 128
    projection_layers: int = 1
    stage2_epochs: int = 10
    stage2_batch_size: int = 2048 #256
    temperature: float = 0.2
    max_grad_norm: float = 1.0
    use_prototype_loss: bool = False
    prototype_weight: float = 0.0
    prototype_momentum: float = 0.99

    # Downstream
    pretrained_checkpoint: str = "checkpoints/pretrain/pretrain_final_model.pth"
    allow_encoder_tune: bool = False
    allow_tokenizer_tune: bool = True
    tokenizer_tune_epochs: int = 10 #10
    propagation_steps: int = 2
    propagation_alpha: float = 0.05
    task_hidden_dim: int = 128
    task_head_layers: int = 1
    task_epochs: int = 1000
    batch_size: int = 4096
    adapt_lr: float = 1e-3
    adapt_wd: float = 0.0
    patience: int = 50
    eval_interval: int = 1

    # Loader/runtime
    num_workers: int = 4
    log_interval: int = 1

    # Paths
    checkpoint_dir: str = "checkpoints/pretrain"
    log_path: str = "logs/pretrain.log"

    def __post_init__(self) -> None:
        if self.token_representation not in {"multi_hot", "soft_latent", "svd"}:
            raise ValueError(
                "token_representation must be one of 'multi_hot', 'soft_latent', or 'svd'."
            )
        if self.token_latent_dim <= 0:
            raise ValueError("token_latent_dim must be positive.")
        if not 0.0 < self.target_sparsity <= 1.0:
            raise ValueError("target_sparsity must be in (0, 1].")
        if self.stage1_epochs <= 0:
            raise ValueError("stage1_epochs must be positive.")
        # Fixed-cardinality Top-k makes these two global targets identical.
        self.target_bit_usage = self.target_sparsity


def _add_shared_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run_type", type=str, default="full", choices=["pretrain", "adapt", "full"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--root", type=str, default="./datasets")
    parser.add_argument("--pretrain_single_graph_data", type=str, nargs="+", default=["Reddit","PubMed","FB15k_237"])
    parser.add_argument("--pretrain_multi_graph_data", type=str, nargs="*", default=["PROTEINS"])
    parser.add_argument("--data_name", type=str, default="HIV")
    parser.add_argument("--task_type", type=str, default="graph_cls", choices=["node_cls", "graph_cls", "link_cls"])
    parser.add_argument("--metric", type=str, default="auc", choices=["acc", "auc"])
    parser.add_argument("--k_shot", type=int, default=1)
    parser.add_argument("--num_trials", type=int, default=10)
    parser.add_argument("--num_val", type=float, default=0.1)
    parser.add_argument("--num_way_link", type=int, default=10)


def _add_boolean_optional(parser: argparse.ArgumentParser, name: str, default: bool) -> None:
    if hasattr(argparse, "BooleanOptionalAction"):
        parser.add_argument(f"--{name}", action=argparse.BooleanOptionalAction, default=default)
        return

    group = parser.add_mutually_exclusive_group()
    group.add_argument(f"--{name}", dest=name, action="store_true")
    group.add_argument(f"--no-{name}", dest=name, action="store_false")
    parser.set_defaults(**{name: default})


def _add_model_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--in_dim", type=int, default=64)
    parser.add_argument("--token_dim", type=int, default=128)
    parser.add_argument(
        "--token_representation",
        type=str,
        choices=["multi_hot", "soft_latent", "svd"],
        default="multi_hot",
    )
    parser.add_argument("--target_sparsity", type=float, default=0.375)
    parser.add_argument("--encoder_hidden_dim", type=int, default=256)
    parser.add_argument("--encoder_out_dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--projection_dim", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--stage1_epochs", type=int, default=100)
    parser.add_argument("--pretrain_lr", type=float, default=0.001)
    parser.add_argument("--pretrain_wd", type=float, default=0)
    _add_boolean_optional(parser, "allow_encoder_tune", default=False)
    _add_boolean_optional(parser, "allow_tokenizer_tune", default=True)
    parser.add_argument("--tokenizer_tune_epochs", type=int, default=10)

    parser.add_argument("--propagation_steps", type=int, default=10)
    parser.add_argument("--adapt_lr", type=float, default=0.005)
    parser.add_argument("--adapt_wd", type=float, default=0.0005)


def finalize_paths(config: DISPELConfig) -> DISPELConfig:
    pretrain_name = f"{_as_name_part(config.pretrain_single_graph_data)}_{_as_name_part(config.pretrain_multi_graph_data)}"
    if config.token_representation != "multi_hot":
        pretrain_name = f"{pretrain_name}_{config.token_representation}"
    config.checkpoint_dir = os.path.join("checkpoints", "pretrain", pretrain_name)

    if config.run_type == "pretrain":
        config.log_path = os.path.join("logs", "pretrain", f"{pretrain_name}.log")
    else:
        suffix = os.path.join(pretrain_name, config.task_type, f"{config.k_shot}-shot_{config.data_name}")
        config.log_path = os.path.join("logs", "adapt", f"{suffix}.log")
    config.pretrained_checkpoint = os.path.join(config.checkpoint_dir, "pretrain_final_model.pth")
    return config


def parse_config(argv=None) -> DISPELConfig:
    parser = argparse.ArgumentParser(description="DISPEL")
    _add_shared_args(parser)
    _add_model_args(parser)
    args = parser.parse_args(argv)

    config = DISPELConfig(**vars(args))
    return finalize_paths(config)
