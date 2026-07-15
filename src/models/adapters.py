"""Parameter-efficient adaptation modules for few-shot cross-cell adaptation.

Provides bottleneck adapters, a FiLM adapter, and LoRA on the attention q/v projections,
plus a wrapper that freezes a source-trained residual model and exposes only the chosen
few-shot trainable parameters. Modes:

  zero_shot          : no parameters updated.
  head_only          : only the regression head (delta_head / m0_proj) updated.
  adapter            : a bottleneck adapter on the context features + head updated.
  lora               : LoRA added to attention q/v in-projections + head updated.
  full_finetune      : the entire model updated (control).

This file ADDS modules; it does not modify any existing model.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize

FEWSHOT_MODES = ("zero_shot", "head_only", "adapter", "lora", "full_finetune")
_HEAD_ATTRS = ("m0_proj", "delta_head", "boundary_mlp", "head_boundary", "gate_mlp")


class BottleneckAdapter(nn.Module):
    """Residual down/up projection adapter applied to a feature vector."""

    def __init__(self, dim: int, bottleneck: int = 32, dropout: float = 0.1) -> None:
        super().__init__()
        self.down = nn.Linear(dim, bottleneck)
        self.up = nn.Linear(bottleneck, dim)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.up(self.act(self.down(x))))


class FiLMAdapter(nn.Module):
    """Per-feature learned scale and shift (FiLM) adapter applied to a feature vector."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * (1.0 + self.gamma) + self.beta


class LoRAInProj(nn.Module):
    """LoRA delta for a fused MultiheadAttention in_proj_weight of shape (3E, E).

    Adds a low-rank update to the q rows [0:E] and v rows [2E:3E] only; k is untouched.
    B initialised to zero so the initial delta is exactly zero (identity at load time).
    """

    def __init__(self, embed_dim: int, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.E = int(embed_dim)
        self.scaling = float(alpha) / float(rank)
        self.A_q = nn.Parameter(torch.randn(rank, embed_dim) * 0.01)
        self.B_q = nn.Parameter(torch.zeros(embed_dim, rank))
        self.A_v = nn.Parameter(torch.randn(rank, embed_dim) * 0.01)
        self.B_v = nn.Parameter(torch.zeros(embed_dim, rank))

    def forward(self, weight: torch.Tensor) -> torch.Tensor:
        E = self.E
        out = weight.clone()
        out[:E] = out[:E] + self.scaling * (self.B_q @ self.A_q)
        out[2 * E:3 * E] = out[2 * E:3 * E] + self.scaling * (self.B_v @ self.A_v)
        return out


def _iter_attention_modules(backbone: nn.Module):
    """Yield the MultiheadAttention modules whose q/v projections receive LoRA."""
    if hasattr(backbone, "cross_attn") and isinstance(backbone.cross_attn, nn.MultiheadAttention):
        yield backbone.cross_attn
    transformer = getattr(backbone, "transformer", None)
    if transformer is not None:
        for layer in transformer.layers:
            attn = getattr(layer, "self_attn", None)
            if isinstance(attn, nn.MultiheadAttention):
                yield attn


def attach_lora(backbone: nn.Module, rank: int = 4, alpha: float = 8.0) -> int:
    """Register LoRA parametrizations on every attention in_proj_weight. Returns the count."""
    count = 0
    for attn in _iter_attention_modules(backbone):
        embed_dim = int(attn.embed_dim)
        parametrize.register_parametrization(attn, "in_proj_weight", LoRAInProj(embed_dim, rank, alpha))
        count += 1
    return count


def _unfreeze_head(model: nn.Module) -> None:
    for attr in _HEAD_ATTRS:
        module = getattr(model, attr, None)
        if isinstance(module, nn.Module):
            for p in module.parameters():
                p.requires_grad_(True)


class FewShotModel(nn.Module):
    """Wraps a source-trained residual model and exposes only the chosen few-shot params."""

    def __init__(
        self,
        base: nn.Module,
        mode: str,
        adapter_bottleneck: int = 32,
        lora_rank: int = 4,
        lora_alpha: float = 8.0,
    ) -> None:
        super().__init__()
        if mode not in FEWSHOT_MODES:
            raise ValueError(f"unknown few-shot mode {mode!r}; allowed {FEWSHOT_MODES}")
        self.base = base
        self.mode = mode
        self.adapter: nn.Module | None = None

        for p in self.base.parameters():
            p.requires_grad_(False)

        if mode == "zero_shot":
            pass
        elif mode == "head_only":
            _unfreeze_head(self.base)
        elif mode == "adapter":
            self.adapter = BottleneckAdapter(int(base.context_feat_dim), adapter_bottleneck)
            _unfreeze_head(self.base)
        elif mode == "lora":
            attach_lora(self.base.backbone, lora_rank, lora_alpha)
            _unfreeze_head(self.base)
        elif mode == "full_finetune":
            for p in self.base.parameters():
                p.requires_grad_(True)

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor, m0_feats: torch.Tensor) -> torch.Tensor:
        if self.adapter is None:
            return self.base(fine, coarse, m0_feats)
        # adapter path: adapt the context vector, decode with the (trainable) context head
        h = self.base.context_features(fine, coarse, m0_feats)
        h = self.adapter(h)
        return self.base.delta_head(h).squeeze(-1)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [p for p in self.parameters() if p.requires_grad]

    def count_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
