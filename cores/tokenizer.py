import math

import torch
import torch.nn as nn
import torch.nn.functional as F


TOKEN_REPRESENTATIONS = ("multi_hot", "soft_latent", "svd")


def token_representation_dim(
    representation: str,
    token_dim: int,
    latent_dim: int,
    input_dim: int = None,
) -> int:
    if representation == "multi_hot":
        return token_dim
    if representation == "soft_latent":
        return latent_dim
    if representation == "svd":
        if input_dim is None or input_dim <= 0:
            raise ValueError("input_dim must be positive for the 'svd' representation.")
        return input_dim
    raise ValueError(
        f"Unsupported token_representation: {representation!r}. "
        f"Expected one of {TOKEN_REPRESENTATIONS}."
    )


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, layers: int, dropout: float = 0.0):
        super().__init__()
        if layers <= 1:
            self.net = nn.Linear(in_dim, out_dim)
            return
        modules = [nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        for _ in range(layers - 2):
            modules += [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
        modules.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class BernoulliVQVAE(nn.Module):
    """Deterministic Top-k tokenizer that emits hard 0/1 multi-hot IDs."""

    def __init__(
        self,
        in_dim: int,
        token_dim: int,
        hidden_dim: int = 256,
        latent_dim: int = 128,
        layers: int = 2,
        threshold: float = 0.5,
        temperature: float = 1.0,
        target_sparsity: float = 0.25,
    ):
        super().__init__()
        if token_dim <= 0:
            raise ValueError("token_dim must be positive.")
        if latent_dim <= 0:
            raise ValueError("latent_dim must be positive.")
        if not 0.0 < target_sparsity <= 1.0:
            raise ValueError("target_sparsity must be in (0, 1].")
        self.in_dim = in_dim
        self.token_dim = token_dim
        self.latent_dim = latent_dim
        # Retained for loading legacy configuration dictionaries. Top-k does
        # not use an absolute threshold because that caused all-zero codes.
        self.threshold = threshold
        self.temperature = temperature
        self.target_sparsity = target_sparsity
        self.num_active_bits = max(1, min(token_dim, round(token_dim * target_sparsity)))
        self.encoder = _MLP(in_dim, hidden_dim, token_dim, layers)
        # A random output bias dominates small centered/SVD features and gives
        # every node the same initial Top-k indices. Start all bit priors equal
        # so rankings are determined by node features instead.
        encoder_linears = [module for module in self.encoder.modules() if isinstance(module, nn.Linear)]
        if encoder_linears[-1].bias is not None:
            nn.init.zeros_(encoder_linears[-1].bias)
        # Multi-hot tokens are projected through a learnable Bernoulli codebook
        # before reconstruction. Stage 2 can consume either the 0/1 token or a
        # separately encoded L2-normalized soft latent.
        self.codebook = nn.Parameter(torch.empty(token_dim, latent_dim))
        nn.init.kaiming_uniform_(self.codebook, a=math.sqrt(5))
        self.decoder = _MLP(latent_dim, hidden_dim, in_dim, layers)

    def discretize(self, probs: torch.Tensor) -> torch.Tensor:
        """Return deterministic fixed-cardinality 0/1 multi-hot codes."""
        if probs.size(-1) != self.token_dim:
            raise ValueError(
                f"Expected probability dimension {self.token_dim}, got {probs.size(-1)}."
            )
        topk_indices = probs.topk(self.num_active_bits, dim=-1).indices
        hard = torch.zeros_like(probs)
        return hard.scatter(-1, topk_indices, 1.0)

    def forward(self, x: torch.Tensor):
        logits = self.encoder(x)
        temperature = max(self.temperature, 1e-6)
        probs = torch.sigmoid(logits / temperature)
        hard = self.discretize(probs)
        # The forward value is exactly hard 0/1 in both train and eval modes;
        # gradients follow the deterministic soft probabilities in training.
        tokens_st = hard.detach() - probs.detach() + probs
        denom = tokens_st.sum(dim=-1, keepdim=True).clamp(min=1.0).sqrt()
        latent = tokens_st @ self.codebook / denom
        recon = self.decoder(latent)
        return {
            "recon": recon,
            "logits": logits,
            "probs": probs,
            "hard_tokens": hard,
            "tokens_st": tokens_st,
        }

    def probabilities(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.encoder(x)
        return torch.sigmoid(logits / max(self.temperature, 1e-6))

    def project_soft_latent(self, probs: torch.Tensor) -> torch.Tensor:
        """Project independent Bernoulli probabilities into codebook space.

        L2 normalization generalizes the hard-token ``sqrt(k)`` normalization:
        for a k-hot binary vector, ``||q||_2 == sqrt(k)`` exactly.
        """
        if probs.size(-1) != self.token_dim:
            raise ValueError(
                f"Expected probability dimension {self.token_dim}, got {probs.size(-1)}."
            )
        denom = probs.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-6)
        return probs @ self.codebook / denom

    @torch.no_grad()
    def encode_tokens(self, x: torch.Tensor, as_uint8: bool = True) -> torch.Tensor:
        self.eval()
        probs = self.probabilities(x)
        tokens = self.discretize(probs)
        return tokens.to(torch.uint8) if as_uint8 else tokens

    @torch.no_grad()
    def encode_soft_latent(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        return self.project_soft_latent(self.probabilities(x))

    @torch.no_grad()
    def encode_representation(self, x: torch.Tensor, representation: str) -> torch.Tensor:
        if representation == "multi_hot":
            return self.encode_tokens(x, as_uint8=True)
        if representation == "soft_latent":
            return self.encode_soft_latent(x)
        if representation == "svd":
            if x.dim() != 2 or x.size(1) != self.in_dim:
                raise ValueError(
                    f"SVD representation expects [N, {self.in_dim}], got {tuple(x.shape)}."
                )
            return x.float()
        token_representation_dim(
            representation,
            self.token_dim,
            self.latent_dim,
            self.in_dim,
        )
        raise AssertionError("unreachable")

    @torch.no_grad()
    def encode_representation_batched(
        self,
        x: torch.Tensor,
        representation: str,
        batch_size: int,
    ) -> torch.Tensor:
        """Encode a full node matrix without materializing full-size logits."""
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        output_dim = token_representation_dim(
            representation,
            self.token_dim,
            self.latent_dim,
            self.in_dim,
        )
        output_dtype = torch.uint8 if representation == "multi_hot" else self.codebook.dtype
        encoded = torch.empty(
            (x.size(0), output_dim),
            dtype=output_dtype,
            device=x.device,
        )
        for start in range(0, x.size(0), batch_size):
            end = min(start + batch_size, x.size(0))
            encoded[start:end].copy_(self.encode_representation(x[start:end], representation))
        return encoded

    def freeze(self) -> None:
        self.eval()
        for param in self.parameters():
            param.requires_grad_(False)

    def unfreeze(self) -> None:
        for param in self.parameters():
            param.requires_grad_(True)

    def unfreeze_encoder(self) -> None:
        """Train only the tokenizer encoder while preserving token semantics."""
        self.train()
        for param in self.parameters():
            param.requires_grad_(False)
        for param in self.encoder.parameters():
            param.requires_grad_(True)
