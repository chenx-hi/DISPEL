import os
import sys
import time
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cores.losses import DatasetPrototypeManager, InfoNCELoss, bernoulli_tokenizer_loss
from cores.models import EgoContrastModel
from cores.tokenizer import BernoulliVQVAE, token_representation_dim
from data import build_pretrain_super_graph
from utils import create_logger, get_device, save_checkpoint, set_seed


# Stage-1 keeps a single user-facing learning rate and weight decay. Scheduler
# details are intentionally internal so every tokenizer parameter shares the
# same optimizer settings without adding more command-line hyperparameters.
_STAGE1_LR_PATIENCE = 3
_STAGE1_LR_FACTOR = 0.5
_STAGE1_MIN_LR_RATIO = 0.01
_STAGE1_MIN_DELTA = 1e-5


class Pretrainer:
    def __init__(self, configs, logger=None):
        self.configs = configs
        self.device = get_device(configs.device)
        self.logger = logger or create_logger(configs.log_path)
        set_seed(configs.seed)
        os.makedirs(configs.checkpoint_dir, exist_ok=True)

    def train(self):
        store = build_pretrain_super_graph(self.configs).to(self.device)
        self.logger.info(
            "Built SuperGraphStore: nodes=%d edges=%d graphs=%d datasets=%d valid_anchors=%d",
            store.num_nodes,
            store.num_edges,
            store.num_graphs,
            store.num_datasets,
            int(store.valid_anchor_nodes.numel()),
        )
        tokenizer = self._build_tokenizer().to(self.device)
        if self._token_representation() == "svd":
            self.logger.info(
                "Stage1 tokenizer skipped: representation=svd uses the unified SVD features directly."
            )
        else:
            self._train_stage1(tokenizer, store.x_all)
        tokenizer.freeze()
        node_inputs = self._get_or_build_representations(tokenizer, store.x_all)
        model = self._build_ego_model().to(self.device)
        stage2_stats = self._train_stage2(model, node_inputs, store)
        final_path = os.path.join(self.configs.checkpoint_dir, "pretrain_final_model.pth")
        save_checkpoint(
            final_path,
            tokenizer_state=tokenizer.state_dict(),
            ego_model_state=model.state_dict(),
            config=self.configs.__dict__,
            dataset_name_to_id=store.dataset_name_to_id,
            stage2_stats=stage2_stats,
        )
        self.logger.info("Saved final pretrain checkpoint to %s", final_path)

    def _build_tokenizer(self):
        return BernoulliVQVAE(
            in_dim=self.configs.in_dim,
            token_dim=self.configs.token_dim,
            hidden_dim=self.configs.tokenizer_hidden_dim,
            latent_dim=self.configs.token_latent_dim,
            layers=self.configs.tokenizer_layers,
            threshold=self.configs.tokenizer_threshold,
            temperature=self.configs.tokenizer_temperature,
            target_sparsity=self.configs.target_sparsity,
        )

    def _build_ego_model(self):
        return EgoContrastModel(
            token_dim=self._encoder_input_dim(),
            hidden_dim=self.configs.encoder_hidden_dim,
            out_dim=self.configs.encoder_out_dim,
            encoder_layers=self.configs.encoder_layers,
            projection_dim=self.configs.projection_dim,
            projection_layers=self.configs.projection_layers,
        )

    def _token_representation(self) -> str:
        representation = getattr(self.configs, "token_representation", "multi_hot")
        token_representation_dim(
            representation,
            self.configs.token_dim,
            self.configs.token_latent_dim,
            self.configs.in_dim,
        )
        return representation

    def _encoder_input_dim(self) -> int:
        return token_representation_dim(
            self._token_representation(),
            self.configs.token_dim,
            self.configs.token_latent_dim,
            self.configs.in_dim,
        )

    @staticmethod
    def _random_batches(candidate_indices, batch_size: int):
        """Yield one ordinary globally shuffled pass over candidate node ids."""
        candidate_indices = torch.as_tensor(
            candidate_indices,
            dtype=torch.long,
        ).detach().reshape(-1).cpu()
        if candidate_indices.numel() == 0:
            raise ValueError("Random batching requires at least one candidate node.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        order = torch.randperm(candidate_indices.numel())
        shuffled = candidate_indices[order]
        yield from shuffled.split(int(batch_size))

    @staticmethod
    def _num_batches(num_samples: int, batch_size: int) -> int:
        return (int(num_samples) + int(batch_size) - 1) // int(batch_size)

    def _train_stage1(self, tokenizer, x_all):
        optimizer = torch.optim.AdamW(
            tokenizer.parameters(),
            lr=self.configs.pretrain_lr,
            weight_decay=self.configs.pretrain_wd,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=_STAGE1_LR_FACTOR,
            patience=_STAGE1_LR_PATIENCE,
            threshold=_STAGE1_MIN_DELTA,
            threshold_mode="abs",
            min_lr=self.configs.pretrain_lr * _STAGE1_MIN_LR_RATIO,
        )
        candidate_indices = torch.arange(x_all.size(0))
        num_batches = self._num_batches(
            candidate_indices.numel(),
            self.configs.stage1_batch_size,
        )
        self.logger.info(
            "Stage1 random node sampling | nodes=%d batch=%d steps=%d",
            candidate_indices.numel(),
            self.configs.stage1_batch_size,
            num_batches,
        )
        best_loss = float("inf")
        best_epoch = 0
        best_state = None
        best_path = os.path.join(
            self.configs.checkpoint_dir,
            "stage1_best_tokenizer.pth",
        )

        for epoch in range(1, self.configs.stage1_epochs + 1):
            # Warm balance over the first half of Stage-1 (50/100 epochs by
            # default), derived from stage1_epochs rather than another option.
            warmup_epochs = max(1, self.configs.stage1_epochs // 2)
            current_balance_weight = self.configs.balance_weight * min(
                1.0,
                epoch / float(warmup_epochs),
            )

            tokenizer.train()
            for idx_cpu in self._random_batches(
                candidate_indices,
                self.configs.stage1_batch_size,
            ):
                idx = idx_cpu.to(self.device)
                x = x_all[idx]
                optimizer.zero_grad(set_to_none=True)
                out = tokenizer(x)
                losses = bernoulli_tokenizer_loss(
                    x,
                    out["recon"],
                    out["probs"],
                    out["hard_tokens"],
                    tokens_st=out["tokens_st"],
                    recon_weight=self.configs.recon_weight,
                    commitment_weight=self.configs.commitment_weight,
                    balance_weight=current_balance_weight,
                    sparsity_weight=self.configs.sparsity_weight,
                    target_bit_usage=self.configs.target_bit_usage,
                    target_sparsity=self.configs.target_sparsity,
                )
                losses["loss"].backward()
                if self.configs.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(
                        tokenizer.parameters(),
                        self.configs.max_grad_norm,
                    )
                optimizer.step()

            # Always evaluate with the final balance weight. The warm-up loss
            # changes scale over time and therefore cannot be compared fairly
            # when choosing the best epoch or scheduling the learning rate.
            metrics = self._evaluate_stage1(tokenizer, x_all)
            selection_loss = metrics["loss"]
            improved = selection_loss < best_loss - _STAGE1_MIN_DELTA
            if improved:
                best_loss = selection_loss
                best_epoch = epoch
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in tokenizer.state_dict().items()
                }
                save_checkpoint(
                    best_path,
                    tokenizer_state=best_state,
                    best_epoch=best_epoch,
                    best_loss=best_loss,
                    config=dict(vars(self.configs)),
                )

            previous_lr = optimizer.param_groups[0]["lr"]
            scheduler.step(selection_loss)
            current_lr = optimizer.param_groups[0]["lr"]
            self.logger.info(
                "Stage1 epoch %03d | eval_loss %.6f | recon %.6f | "
                "commitment %.6f | balance %.6f | sparsity %.6f | "
                "balance_weight %.6f | lr %.3e | best_epoch %03d",
                epoch,
                selection_loss,
                metrics["recon"],
                metrics["commitment"],
                metrics["balance"],
                metrics["sparsity"],
                current_balance_weight,
                current_lr,
                best_epoch,
            )
            if current_lr < previous_lr:
                self.logger.info(
                    "Stage1 learning rate reduced: %.3e -> %.3e",
                    previous_lr,
                    current_lr,
                )

        if best_state is None:
            raise RuntimeError("Stage1 did not produce a finite best tokenizer state.")
        tokenizer.load_state_dict(best_state)
        tokenizer.eval()
        self.logger.info(
            "Stage1 restored best tokenizer from epoch %03d "
            "(eval_loss %.6f); checkpoint=%s",
            best_epoch,
            best_loss,
            best_path,
        )
        return {
            "best_epoch": best_epoch,
            "best_loss": best_loss,
            "checkpoint_path": best_path,
            "final_lr": optimizer.param_groups[0]["lr"],
        }

    @torch.no_grad()
    def _evaluate_stage1(
        self,
        tokenizer,
        x_all,
    ):
        tokenizer.eval()
        metrics = {
            "recon": 0.0,
            "commitment": 0.0,
            "sparsity": 0.0,
        }
        bit_counts = torch.zeros(
            self.configs.token_dim,
            dtype=torch.float32,
            device=self.device,
        )
        num_examples = int(x_all.size(0))
        for start in range(0, num_examples, self.configs.stage1_batch_size):
            x = x_all[start:start + self.configs.stage1_batch_size]
            out = tokenizer(x)
            losses = bernoulli_tokenizer_loss(
                x,
                out["recon"],
                out["probs"],
                out["hard_tokens"],
                tokens_st=out["tokens_st"],
                recon_weight=self.configs.recon_weight,
                commitment_weight=self.configs.commitment_weight,
                balance_weight=self.configs.balance_weight,
                sparsity_weight=self.configs.sparsity_weight,
                target_bit_usage=self.configs.target_bit_usage,
                target_sparsity=self.configs.target_sparsity,
            )
            chunk_size = x.size(0)
            for name in metrics:
                metrics[name] += float(losses[name].item()) * chunk_size
            bit_counts += out["hard_tokens"].float().sum(dim=0)

        for name in metrics:
            metrics[name] /= num_examples
        bit_usage = bit_counts / num_examples

        metrics["balance"] = float(
            (bit_usage - self.configs.target_bit_usage).pow(2).mean().item()
        )
        metrics["loss"] = (
            self.configs.recon_weight * metrics["recon"]
            + self.configs.commitment_weight * metrics["commitment"]
            + self.configs.balance_weight * metrics["balance"]
            + self.configs.sparsity_weight * metrics["sparsity"]
        )
        return metrics


    @torch.no_grad()
    def _get_or_build_representations(self, tokenizer, x_all):
        representation = self._token_representation()
        if representation == "svd":
            node_inputs = x_all.float()
        else:
            node_inputs = tokenizer.encode_representation_batched(
                x_all,
                representation,
                batch_size=self.configs.stage1_batch_size,
            )
        if representation == "multi_hot":
            self._validate_multi_hot(node_inputs, tokenizer)
        elif representation == "soft_latent":
            self._validate_soft_latent(node_inputs, tokenizer)
        self.logger.info(
            "Stage2 encoder input: representation=%s shape=%s dtype=%s",
            representation,
            tuple(node_inputs.shape),
            node_inputs.dtype,
        )
        return node_inputs

    def _validate_multi_hot(self, q_all, tokenizer):
        counts = q_all.sum(dim=1)
        bit_usage = q_all.sum(dim=0, dtype=torch.float32) / q_all.size(0)
        diagnostic_sample_size = min(q_all.size(0), 65536)
        diagnostic_codes = q_all[:diagnostic_sample_size].detach().cpu()
        unique_codes = torch.unique(diagnostic_codes, dim=0).size(0)
        self.logger.info(
            "Token diagnostics: active_bits_per_node=%d density=%.6f "
            "bit_usage_min=%.6f bit_usage_max=%.6f active_bits=%d/%d "
            "unique_codes=%d/%d_sampled",
            tokenizer.num_active_bits,
            float(counts.float().mean().item() / tokenizer.token_dim),
            float(bit_usage.min().item()),
            float(bit_usage.max().item()),
            int((bit_usage > 0).sum().item()),
            tokenizer.token_dim,
            int(unique_codes),
            diagnostic_sample_size,
        )
        if torch.any(counts != tokenizer.num_active_bits):
            raise RuntimeError("Top-k tokenizer emitted an invalid number of active bits.")
        active_bit_count = int((bit_usage > 0).sum().item())
        minimum_active_bits = min(
            tokenizer.token_dim,
            max(tokenizer.num_active_bits, tokenizer.token_dim // 2),
        )
        minimum_unique_codes = min(100, max(2, diagnostic_sample_size // 10))
        if q_all.size(0) > 1 and active_bit_count < minimum_active_bits:
            raise RuntimeError(
                "Tokenizer bit collapse detected: "
                f"only {active_bit_count}/{tokenizer.token_dim} bits are used."
            )
        if q_all.size(0) > 1 and unique_codes < minimum_unique_codes:
            raise RuntimeError(
                "Tokenizer code collapse detected: "
                f"only {int(unique_codes)} distinct codes were found in "
                f"{diagnostic_sample_size} sampled nodes."
            )

    def _validate_soft_latent(self, node_inputs, tokenizer):
        expected_dim = tokenizer.latent_dim
        if node_inputs.dim() != 2 or node_inputs.size(1) != expected_dim:
            raise RuntimeError(
                "Soft-latent tokenizer output has invalid shape: "
                f"expected [N, {expected_dim}], got {tuple(node_inputs.shape)}."
            )
        if not torch.is_floating_point(node_inputs):
            raise RuntimeError("Soft-latent tokenizer output must be floating point.")
        if not torch.isfinite(node_inputs).all():
            raise RuntimeError("Soft-latent tokenizer output contains NaN or infinity.")
        diagnostic_sample_size = min(node_inputs.size(0), 65536)
        sample = node_inputs[:diagnostic_sample_size].float()
        row_norm = sample.norm(p=2, dim=-1)
        feature_std = sample.std(dim=0, unbiased=False)
        self.logger.info(
            "Soft-latent diagnostics: dim=%d row_norm_min=%.6f "
            "row_norm_mean=%.6f row_norm_max=%.6f feature_std_mean=%.6f",
            expected_dim,
            float(row_norm.min().item()),
            float(row_norm.mean().item()),
            float(row_norm.max().item()),
            float(feature_std.mean().item()),
        )
        if node_inputs.size(0) > 1 and feature_std.max().item() <= 1e-8:
            raise RuntimeError("Soft-latent representation collapse detected.")

    def _train_stage2(self, model, node_inputs, store):
        if store.valid_anchor_nodes is None or store.valid_anchor_nodes.numel() == 0:
            raise ValueError("Stage 2 requires at least one non-isolated valid anchor node.")
        candidate_indices = store.valid_anchor_nodes.detach().cpu()
        num_batches = self._num_batches(
            candidate_indices.numel(),
            self.configs.stage2_batch_size,
        )
        self.logger.info(
            "Stage2 random node sampling | valid_anchors=%d batch=%d steps=%d",
            candidate_indices.numel(),
            self.configs.stage2_batch_size,
            num_batches,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.configs.pretrain_lr, weight_decay=self.configs.pretrain_wd)
        loss_fn = InfoNCELoss(self.configs.temperature)
        proto_manager = DatasetPrototypeManager(store.num_datasets, self.configs.projection_dim, self.configs.prototype_momentum, self.configs.temperature).to(self.device)

        use_cuda_stats = self.device.type == "cuda" and torch.cuda.is_available()
        if use_cuda_stats:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start_time = time.perf_counter()

        model.train()
        for epoch in range(1, self.configs.stage2_epochs + 1):
            total = 0.0
            for batch_nodes_cpu in self._random_batches(
                candidate_indices,
                self.configs.stage2_batch_size,
            ):
                batch_nodes = batch_nodes_cpu.to(self.device)
                pos_nodes = store.sample_one_neighbor(batch_nodes)
                z_anchor = model.encode_ego(batch_nodes, node_inputs, store.indptr, store.indices)
                z_pos = model.encode_ego(pos_nodes, node_inputs, store.indptr, store.indices)
                loss = loss_fn(z_anchor, z_pos)
                if self.configs.use_prototype_loss and self.configs.prototype_weight > 0:
                    dataset_id = store.node_dataset_id[batch_nodes]
                    loss = loss + self.configs.prototype_weight * proto_manager.dataset_prototype_loss(z_anchor, dataset_id)
                optimizer.zero_grad()
                loss.backward()
                if self.configs.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), self.configs.max_grad_norm)
                optimizer.step()
                if self.configs.use_prototype_loss:
                    proto_manager.update_dataset_prototypes(z_anchor.detach(), store.node_dataset_id[batch_nodes])
                total += float(loss.item())
            if epoch % max(1, self.configs.log_interval) == 0 or epoch == 1 or epoch == self.configs.stage2_epochs:
                self.logger.info("Stage2 epoch %03d | loss %.6f", epoch, total / max(1, num_batches))

        if use_cuda_stats:
            torch.cuda.synchronize(self.device)
        elapsed_seconds = time.perf_counter() - start_time
        bytes_per_mb = 1024.0 ** 2
        stage2_stats = {
            "pretrain_time_seconds": elapsed_seconds,
            "peak_memory_allocated_mb": (
                torch.cuda.max_memory_allocated(self.device) / bytes_per_mb
                if use_cuda_stats
                else 0.0
            ),
            "peak_memory_reserved_mb": (
                torch.cuda.max_memory_reserved(self.device) / bytes_per_mb
                if use_cuda_stats
                else 0.0
            ),
        }
        self.logger.info(
            "Stage2 resources | time %.3f s | peak allocated %.2f MiB | "
            "peak reserved %.2f MiB",
            stage2_stats["pretrain_time_seconds"],
            stage2_stats["peak_memory_allocated_mb"],
            stage2_stats["peak_memory_reserved_mb"],
        )
        return stage2_stats
