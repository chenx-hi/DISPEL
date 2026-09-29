import math
import os
import csv

import torch
from torch.utils.data import DataLoader, Subset, TensorDataset

from cores.losses import bernoulli_tokenizer_loss
from data import load_downstream_graph_cls_data, load_downstream_super_graph
from downstream.adapter import DISPELDownstreamAdapter, LinkHead, TaskHead
from downstream.tasks import cross_entropy_loss, mask_to_index, metric_from_logits
from utils import create_logger, get_device, save_checkpoint, set_seed

try:
    from torch_geometric.loader import DataLoader as GraphDataLoader
except Exception:  # pragma: no cover - optional dependency
    GraphDataLoader = None


class AdaptTrainer:
    def __init__(self, configs, logger=None):
        self.configs = configs
        self.device = get_device(configs.device)
        self.logger = logger or create_logger(configs.log_path)
        self.stage2_stats = {}
        set_seed(configs.seed)
        os.makedirs(configs.checkpoint_dir, exist_ok=True)

    def train(self):
        if self.configs.task_type == "graph_cls":
            return self._train_graph_cls()
        else:
            return self._train_node_cls()

    def _split_to_device(self, split):
        for name in ["train_mask", "val_mask", "test_mask", "edge_label_index", "edge_label"]:
            value = getattr(split, name, None)
            if isinstance(value, torch.Tensor):
                setattr(split, name, value.to(self.device))
        return split

    def _tokenizer_tune_enabled(self) -> bool:
        return bool(
            self.configs.token_representation != "svd"
            and getattr(self.configs, "allow_tokenizer_tune", False)
            and self.configs.tokenizer_tune_epochs > 0
        )

    def _tokenizer_loss(self, tokenizer, x: torch.Tensor):
        out = tokenizer(x.float())
        return bernoulli_tokenizer_loss(
            x.float(),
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

    def _tune_tokenizer_on_features(self, adapter, x_all: torch.Tensor) -> None:
        if not self._tokenizer_tune_enabled():
            return
        if self.configs.token_representation == "soft_latent" and not self.configs.allow_encoder_tune:
            self.logger.warning(
                "Tuning a soft-latent tokenizer while the encoder is frozen can "
                "shift both probability and codebook coordinates."
            )
        self.logger.info(
            "Tuning tokenizer on downstream features: nodes=%d epochs=%d batch_size=%d lr=%.6g wd=%.6g",
            x_all.size(0),
            self.configs.tokenizer_tune_epochs,
            self.configs.batch_size,
            self.configs.adapt_lr,
            self.configs.adapt_wd,
        )
        adapter.ego_model.eval()
        #adapter.tokenizer.unfreeze()
        adapter.tokenizer.unfreeze_encoder()
        adapter.tokenizer.train()
        optimizer = torch.optim.AdamW(adapter.tokenizer.parameters(), lr=self.configs.adapt_lr, weight_decay=self.configs.adapt_wd)
        loader = DataLoader(
            TensorDataset(torch.arange(x_all.size(0))),
            batch_size=self.configs.batch_size,
            shuffle=True,
        )
        for epoch in range(1, self.configs.tokenizer_tune_epochs + 1):
            total = 0.0
            count = 0
            for (idx_cpu,) in loader:
                idx = idx_cpu.to(self.device)
                losses = self._tokenizer_loss(adapter.tokenizer, x_all[idx])
                optimizer.zero_grad()
                losses["loss"].backward()
                optimizer.step()
                total += float(losses["loss"].item())
                count += 1
            if epoch == 1 or epoch == self.configs.tokenizer_tune_epochs or epoch % max(1, self.configs.log_interval) == 0:
                self.logger.info("Tokenizer tune epoch %03d | loss %.6f", epoch, total / max(1, count))
        adapter.tokenizer.freeze()

    def _tune_tokenizer_on_graph_dataset(self, adapter, dataset) -> None:
        if not self._tokenizer_tune_enabled():
            return
        if self.configs.token_representation == "soft_latent" and not self.configs.allow_encoder_tune:
            self.logger.warning(
                "Tuning a soft-latent tokenizer while the encoder is frozen can "
                "shift both probability and codebook coordinates."
            )
        self.logger.info(
            "Tuning tokenizer on downstream graph dataset: graphs=%d epochs=%d batch_size=%d lr=%.6g wd=%.6g",
            len(dataset),
            self.configs.tokenizer_tune_epochs,
            self.configs.batch_size,
            self.configs.adapt_lr,
            self.configs.adapt_wd,
        )
        adapter.ego_model.eval()
        #adapter.tokenizer.unfreeze()
        adapter.tokenizer.unfreeze_encoder()
        adapter.tokenizer.train()
        optimizer = torch.optim.AdamW(adapter.tokenizer.parameters(), lr=self.configs.adapt_lr, weight_decay=self.configs.adapt_wd)
        loader = self._make_graph_loader(dataset, shuffle=True)
        for epoch in range(1, self.configs.tokenizer_tune_epochs + 1):
            total = 0.0
            count = 0
            for batch in loader:
                batch = batch.to(self.device)
                losses = self._tokenizer_loss(adapter.tokenizer, batch.x)
                optimizer.zero_grad()
                losses["loss"].backward()
                optimizer.step()
                total += float(losses["loss"].item())
                count += 1
            if epoch == 1 or epoch == self.configs.tokenizer_tune_epochs or epoch % max(1, self.configs.log_interval) == 0:
                self.logger.info("Tokenizer tune epoch %03d | loss %.6f", epoch, total / max(1, count))
        adapter.tokenizer.freeze()
    
    def _train_node_cls(self):
        adapter = DISPELDownstreamAdapter(self.configs, self.configs.pretrained_checkpoint, map_location=self.device).to(self.device)
        self.stage2_stats = adapter.stage2_stats
        store, split, num_classes = load_downstream_super_graph(self.configs)
        store = store.to(self.device)
        split = self._split_to_device(split)
        self.logger.info(
            "Loaded downstream store: task=%s nodes=%d edges=%d graphs=%d classes=%d",
            self.configs.task_type,
            store.num_nodes,
            store.num_edges,
            store.num_graphs,
            num_classes,
        )
        self._tune_tokenizer_on_features(adapter, store.x_all)

        cached_node_repr = None
        if not self.configs.allow_encoder_tune:
            self.logger.info("Computing frozen downstream node representations once before all trials.")
            with torch.no_grad():
                cached_node_repr = adapter.node_representations(store).detach()

        trial_metrics = []
        for trial in range(self.configs.num_trials):
            metric = self._run_trial(trial, adapter, store, split, num_classes, cached_node_repr)
            trial_metrics.append(metric)
            self.logger.info("Trial %02d test %s %.6f", trial, self.configs.metric, metric)
        values = torch.tensor([m for m in trial_metrics if not math.isnan(m)])
        if values.numel() > 0:
            mean = values.mean().item()
            std = values.std(unbiased=False).item()
            self.logger.info("Final test %s %.6f +/- %.6f", self.configs.metric, mean, std)
            self._save_result_csv(mean, std)
        return values.mean().item()
    
    def _train_graph_cls(self):
        adapter = DISPELDownstreamAdapter(self.configs, self.configs.pretrained_checkpoint, map_location=self.device).to(self.device)
        self.stage2_stats = adapter.stage2_stats
        dataset, split, graph_y, num_classes = load_downstream_graph_cls_data(self.configs)
        split = self._split_to_device(split)
        graph_y = graph_y.to(self.device)
        self.logger.info(
            "Loaded downstream graph dataset: task=%s graphs=%d classes=%d",
            self.configs.task_type,
            len(dataset),
            num_classes,
        )
        self._tune_tokenizer_on_graph_dataset(adapter, dataset)

        cached_graph_repr = None
        if not self.configs.allow_encoder_tune:
            self.logger.info("Computing frozen downstream graph representations in mini-batches before all trials.")
            cached_graph_repr = self._cache_graph_representations(adapter, dataset)

        trial_metrics = []
        for trial in range(self.configs.num_trials):
            metric = self._run_graph_cls_trial(trial, adapter, dataset, split, graph_y, num_classes, cached_graph_repr)
            trial_metrics.append(metric)
            self.logger.info("Trial %02d test %s %.6f", trial, self.configs.metric, metric)
        values = torch.tensor([m for m in trial_metrics if not math.isnan(m)])
        if values.numel() > 0:
            mean = values.mean().item()
            std = values.std(unbiased=False).item()
            self.logger.info("Final test %s %.6f +/- %.6f", self.configs.metric, mean, std)
            self._save_result_csv(mean, std)
        return values.mean().item()
    

    def _ensure_result_csv_schema(self, result_path: str, fieldnames) -> None:
        if not os.path.exists(result_path) or os.path.getsize(result_path) == 0:
            return
        with open(result_path, newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            existing_fields = reader.fieldnames or []
            if existing_fields == fieldnames:
                return
            deprecated_fields = {"dataset_sampling_exponent"}
            incompatible_fields = [
                field
                for field in existing_fields
                if field not in fieldnames and field not in deprecated_fields
            ]
            if incompatible_fields:
                raise ValueError(
                    f"Cannot migrate incompatible result CSV schema in {result_path}: "
                    f"{incompatible_fields}."
                )
            existing_rows = list(reader)

        temp_path = f"{result_path}.schema.tmp"
        with open(temp_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(existing_rows)
        os.replace(temp_path, result_path)

    def _save_result_csv(self, mean: float, std: float) -> None:
        result_dir = "result"
        os.makedirs(result_dir, exist_ok=True)
        result_path = os.path.join(result_dir, f"{self.configs.data_name}.csv")
        fieldnames = [
            "shot",
            "result_mean",
            "result_std",
            "in_dim",
            "token_dim",
            "target_sparsity",
            "encoder_out_dim",
            "projection_dim",
            "temperature",
            "pretrain_lr",
            "pretrain_wd",
            "propagation_steps",
            "propagation_alpha",
            "adapt_lr",
            "adapt_wd",
            "allow_tokenizer_tune",
            "tokenizer_tune_epochs",
            "token_representation",
            "token_latent_dim",
            "stage2_pretrain_time_seconds",
            "stage2_peak_memory_allocated_mb",
            "stage2_peak_memory_reserved_mb",
        ]
        row = {
            "shot": self.configs.k_shot,
            "result_mean": mean * 100.0,
            "result_std": std * 100.0,
            "in_dim": self.configs.in_dim,
            "token_dim": self.configs.token_dim,
            "target_sparsity": self.configs.target_sparsity,
            "encoder_out_dim": self.configs.encoder_out_dim,
            "projection_dim": self.configs.projection_dim,
            "temperature": self.configs.temperature,
            "pretrain_lr": self.configs.pretrain_lr,
            "pretrain_wd": self.configs.pretrain_wd,
            "propagation_steps": self.configs.propagation_steps,
            "propagation_alpha": self.configs.propagation_alpha,
            "adapt_lr": self.configs.adapt_lr,
            "adapt_wd": self.configs.adapt_wd,
            "allow_tokenizer_tune": self.configs.allow_tokenizer_tune,
            "tokenizer_tune_epochs": self.configs.tokenizer_tune_epochs,
            "token_representation": self.configs.token_representation,
            "token_latent_dim": self.configs.token_latent_dim,
            "stage2_pretrain_time_seconds": self.stage2_stats.get(
                "pretrain_time_seconds"
            ),
            "stage2_peak_memory_allocated_mb": self.stage2_stats.get(
                "peak_memory_allocated_mb"
            ),
            "stage2_peak_memory_reserved_mb": self.stage2_stats.get(
                "peak_memory_reserved_mb"
            ),
        }
        self._ensure_result_csv_schema(result_path, fieldnames)
        write_header = not os.path.exists(result_path) or os.path.getsize(result_path) == 0
        with open(result_path, "a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
        self.logger.info("Saved result CSV row to %s", result_path)

    def _make_graph_loader(self, dataset, indices=None, shuffle: bool = False):
        if GraphDataLoader is None:
            raise ImportError("torch_geometric.loader.DataLoader is required for graph_cls.")
        if indices is not None:
            indices = indices.detach().cpu().tolist() if isinstance(indices, torch.Tensor) else list(indices)
            dataset = Subset(dataset, indices)
        return GraphDataLoader(
            dataset,
            batch_size=self.configs.batch_size,
            shuffle=shuffle,
            num_workers=self.configs.num_workers,
        )

    @torch.no_grad()
    def _cache_graph_representations(self, adapter, dataset):
        adapter.eval()
        reps = []
        loader = self._make_graph_loader(dataset, shuffle=False)
        for batch in loader:
            batch = batch.to(self.device)
            reps.append(adapter.graph_batch_representations(batch).detach())
        return torch.cat(reps, dim=0)

    def _run_graph_cls_trial(self, trial: int, adapter, dataset, split, graph_y, num_classes: int, cached_graph_repr=None) -> float:
        head = TaskHead(adapter.repr_dim, self.configs.task_hidden_dim, num_classes, self.configs.task_head_layers).to(self.device)
        params = list(head.parameters())
        if self.configs.allow_encoder_tune:
            adapter.ego_model.unfreeze_backbone()
            params += list(adapter.ego_model.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.configs.adapt_lr, weight_decay=self.configs.adapt_wd)

        best_val = float("-inf")
        best_test = float("nan")
        patience_count = 0

        for epoch in range(1, self.configs.task_epochs + 1):
            if self.configs.allow_encoder_tune:
                train_loss = self._train_graph_cls_epoch(head, optimizer, adapter, dataset, split, trial)
            else:
                train_loss = self._train_cached_graph_cls_epoch(head, optimizer, cached_graph_repr, graph_y, split, trial)
            if epoch % self.configs.eval_interval == 0 or epoch == 1:
                with torch.no_grad():
                    if self.configs.allow_encoder_tune:
                        val_metric = self._evaluate_graph_cls(head, adapter, dataset, split, trial, "val")
                        test_metric = self._evaluate_graph_cls(head, adapter, dataset, split, trial, "test")
                    else:
                        val_metric = self._evaluate_cached_graph_cls(head, cached_graph_repr, graph_y, split, trial, "val")
                        test_metric = self._evaluate_cached_graph_cls(head, cached_graph_repr, graph_y, split, trial, "test")
                self.logger.info(
                    "Trial %02d epoch %03d | train loss %.6f | val %.6f | test %.6f",
                    trial,
                    epoch,
                    train_loss,
                    val_metric,
                    test_metric,
                )
                if val_metric > best_val:
                    best_val = val_metric
                    best_test = test_metric
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= self.configs.patience:
                        break
        return best_test

    def _train_cached_graph_cls_epoch(self, head, optimizer, graph_repr, graph_y, split, trial: int) -> float:
        head.train()
        train_idx = mask_to_index(split.train_mask, trial)
        loader = DataLoader(TensorDataset(train_idx.detach().cpu()), batch_size=self.configs.batch_size, shuffle=True)
        total = 0.0
        count = 0
        for (idx_cpu,) in loader:
            idx = idx_cpu.to(self.device)
            logits = head(graph_repr[idx])
            target = graph_y[idx]
            loss = cross_entropy_loss(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            count += 1
        return total / max(1, count)

    def _train_graph_cls_epoch(self, head, optimizer, adapter, dataset, split, trial: int) -> float:
        head.train()
        adapter.train()
        train_idx = mask_to_index(split.train_mask, trial)
        loader = self._make_graph_loader(dataset, train_idx, shuffle=True)
        total = 0.0
        count = 0
        for batch in loader:
            batch = batch.to(self.device)
            logits = head(adapter.graph_batch_representations(batch))
            target = batch.y.reshape(-1).long()
            loss = cross_entropy_loss(logits, target)
            optimizer.zero_grad()
            loss.backward()
            if self.configs.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(adapter.ego_model.parameters(), self.configs.max_grad_norm)
            optimizer.step()
            total += float(loss.item())
            count += 1
        return total / max(1, count)

    @torch.no_grad()
    def _evaluate_cached_graph_cls(self, head, graph_repr, graph_y, split, trial: int, split_name: str) -> float:
        head.eval()
        mask = getattr(split, f"{split_name}_mask")
        idx = mask_to_index(mask, trial)
        if idx.numel() == 0:
            return float("nan")
        logits = head(graph_repr[idx])
        target = graph_y[idx]
        return metric_from_logits(logits, target, self.configs.metric)

    @torch.no_grad()
    def _evaluate_graph_cls(self, head, adapter, dataset, split, trial: int, split_name: str) -> float:
        head.eval()
        adapter.eval()
        mask = getattr(split, f"{split_name}_mask")
        idx = mask_to_index(mask, trial)
        if idx.numel() == 0:
            return float("nan")
        loader = self._make_graph_loader(dataset, idx, shuffle=False)
        logits_parts = []
        target_parts = []
        for batch in loader:
            batch = batch.to(self.device)
            logits_parts.append(head(adapter.graph_batch_representations(batch)))
            target_parts.append(batch.y.reshape(-1).long())
        return metric_from_logits(torch.cat(logits_parts, dim=0), torch.cat(target_parts, dim=0), self.configs.metric)

    def _run_trial(self, trial: int, adapter, store, split, num_classes: int, cached_node_repr=None) -> float:
        if self.configs.task_type == "link_cls":
            head = LinkHead(adapter.repr_dim, self.configs.task_hidden_dim, num_classes, self.configs.task_head_layers).to(self.device)
        else:
            head = TaskHead(adapter.repr_dim, self.configs.task_hidden_dim, num_classes, self.configs.task_head_layers).to(self.device)

        params = list(head.parameters())
        if self.configs.allow_encoder_tune:
            adapter.ego_model.unfreeze_backbone()
            params += list(adapter.ego_model.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.configs.adapt_lr, weight_decay=self.configs.adapt_wd)

        best_val = float("-inf")
        best_test = float("nan")
        patience_count = 0

        for epoch in range(1, self.configs.task_epochs + 1):
            node_repr = adapter.node_representations(store) if self.configs.allow_encoder_tune else cached_node_repr
            train_loss = self._train_epoch(head, optimizer, node_repr, adapter, store, split, trial)
            if epoch % self.configs.eval_interval == 0 or epoch == 1:
                with torch.no_grad():
                    node_repr_eval = adapter.node_representations(store).detach() if self.configs.allow_encoder_tune else cached_node_repr
                    val_metric = self._evaluate(head, node_repr_eval, adapter, store, split, trial, split_name="val")
                    test_metric = self._evaluate(head, node_repr_eval, adapter, store, split, trial, split_name="test")
                self.logger.info(
                    "Trial %02d epoch %03d | train loss %.6f | val %.6f | test %.6f",
                    trial,
                    epoch,
                    train_loss,
                    val_metric,
                    test_metric,
                )
                if val_metric > best_val:
                    best_val = val_metric
                    best_test = test_metric
                    patience_count = 0
                else:
                    patience_count += 1
                    if patience_count >= self.configs.patience:
                        break
        return best_test

    def _train_epoch(self, head, optimizer, node_repr, adapter, store, split, trial: int) -> float:
        head.train()
        if self.configs.allow_encoder_tune:
            adapter.train()
        else:
            adapter.eval()
        train_idx = mask_to_index(split.train_mask, trial)
        loader = DataLoader(TensorDataset(train_idx.detach().cpu()), batch_size=self.configs.batch_size, shuffle=True)
        total = 0.0
        count = 0
        for (idx_cpu,) in loader:
            idx = idx_cpu.to(self.device)
            logits, target = self._logits_and_target(head, node_repr, adapter, store, split, idx)
            loss = cross_entropy_loss(logits, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
            count += 1
        return total / max(1, count)

    @torch.no_grad()
    def _evaluate(self, head, node_repr, adapter, store, split, trial: int, split_name: str) -> float:
        head.eval()
        mask = getattr(split, f"{split_name}_mask")
        idx = mask_to_index(mask, trial)
        if idx.numel() == 0:
            return float("nan")
        logits, target = self._logits_and_target(head, node_repr, adapter, store, split, idx)
        return metric_from_logits(logits, target, self.configs.metric)

    def _logits_and_target(self, head, node_repr, adapter, store, split, idx):
        if self.configs.task_type == "node_cls":
            logits = head(node_repr[idx])
            target = store.node_y[idx]
            return logits, target

        if self.configs.task_type == "graph_cls":
            raise ValueError("graph_cls is handled by the mini-batch graph classification path.")

        if self.configs.task_type == "link_cls":
            edge_index = split.edge_label_index[:, idx]
            r_u = node_repr[edge_index[0]]
            r_v = node_repr[edge_index[1]]
            logits = head(r_u, r_v)
            target = split.edge_label[idx]
            return logits, target

        raise ValueError(f"Unsupported task_type: {self.configs.task_type}")
