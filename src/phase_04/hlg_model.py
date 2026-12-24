"""The submitted Phase 4 model: Hierarchical Local-Global SwiGLU-LoRMA (HLG).

It reads a whole judgment and predicts whether the appeal was allowed (1) or
dismissed (0), in two levels:

  Local, one 512-token window at a time:
      The frozen Phase 1 language model (the full-attention V1 model, 12 layers,
      768 dimensions) reads the window. Small trainable SwiGLU-LoRMA adapters
      sit on its query, key, value and output projections. A pooler turns the
      window's 512 token vectors into a single 768-dimensional vector.
  Global, the whole case:
      A 2-layer Transformer reads the case's window vectors (up to 8) after a
      learned "verdict" token. A linear layer on the verdict token's output
      gives the two class scores.

Only the adapters (2.0M parameters), the pooler (1.4M) and the global
Transformer (11.0M) are trained. The 94.8M language-model weights stay frozen.

Ported from the original training script, swiglu_local_global_experiment_phase_4.py.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

# The original script saved only names starting with "adapters", "pooler" or
# "global_transformer". No parameter name starts with "adapters", so its
# checkpoint silently left out every adapter weight. These helpers save and
# load everything that trains, adapters included.
from src.common.trainable_state import load_trainable_state, trainable_state_dict  # noqa: F401

ADAPTED_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "out_proj")


class SwiGLULoRMALinear(nn.Module):
    """A frozen linear layer plus a small trainable correction.

    With z = W x the frozen layer's output and g the mean of z over the window:
        output = z + (alpha / rank) * B( silu(A_gate z + G_gate g) * (A_lin z + G_lin g) )
    Every A, G and B is a rank-16 linear map, so each projection adds 5 * 16 * d
    parameters. B and the G maps start at zero, so at step 0 the model is exactly
    the pre-trained language model.
    """

    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        d_out = base.out_features
        self.A_gate = nn.Linear(d_out, rank, bias=False)       # reads each token
        self.A_lin = nn.Linear(d_out, rank, bias=False)
        self.A_glob_gate = nn.Linear(d_out, rank, bias=False)  # reads the window mean
        self.A_glob_lin = nn.Linear(d_out, rank, bias=False)
        self.B = nn.Linear(rank, d_out, bias=False)            # back to d_out
        nn.init.kaiming_uniform_(self.A_gate.weight, a=math.sqrt(5))
        nn.init.kaiming_uniform_(self.A_lin.weight, a=math.sqrt(5))
        nn.init.zeros_(self.A_glob_gate.weight)
        nn.init.zeros_(self.A_glob_lin.weight)
        nn.init.zeros_(self.B.weight)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        z = self.base(x)                                        # (batch, tokens, d_out)
        # The attention layer calls this without a mask, so in practice the
        # window mean includes padding positions. Kept as trained.
        if mask is not None:
            m = mask.unsqueeze(-1).to(z.dtype)
            g = (z * m).sum(dim=1, keepdim=True) / m.sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            g = z.mean(dim=1, keepdim=True)
        z_drop = self.dropout(z)
        u = self.A_gate(z_drop) + self.A_glob_gate(g)
        v = self.A_lin(z_drop) + self.A_glob_lin(g)
        return z + self.B(F.silu(u) * v) * self.scale


class WindowDualPooler(nn.Module):
    """Summarize a window's token vectors as [mean ; attention-weighted mean], then project to 768."""

    def __init__(self, dim: int = 768):
        super().__init__()
        self.query_attn = nn.Sequential(nn.Linear(dim, 256), nn.Tanh(), nn.Linear(256, 1, bias=False))
        self.proj = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(0.10))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        m = mask.unsqueeze(-1).to(x.dtype)
        mean_pool = (x * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
        scores = self.query_attn(x).squeeze(-1).masked_fill(~mask.bool(), -1e9)  # padding gets no weight
        weights = torch.softmax(scores, dim=-1).unsqueeze(-1).to(x.dtype)
        attn_pool = (x * weights).sum(dim=1)
        return self.proj(torch.cat([mean_pool, attn_pool], dim=-1))


class GlobalDocumentTransformer(nn.Module):
    """Read [verdict token, window 1, ..., window k] and classify from the verdict token."""

    def __init__(self, dim: int = 768, num_layers: int = 2, num_heads: int = 8, max_windows: int = 8):
        super().__init__()
        self.max_windows = max_windows
        self.verdict_token = nn.Parameter(torch.empty(1, 1, dim))
        nn.init.normal_(self.verdict_token, std=0.02)
        self.pos_emb = nn.Parameter(torch.empty(1, 1 + max_windows, dim))  # one per window position
        nn.init.normal_(self.pos_emb, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model=dim, nhead=num_heads, dim_feedforward=2048, dropout=0.10,
                                           activation="gelu", batch_first=True, norm_first=True)
        # enable_nested_tensor=False only silences a warning: PyTorch never uses
        # the nested-tensor fast path with norm_first=True.
        self.transformer = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.classifier = nn.Sequential(nn.Dropout(0.15), nn.Linear(dim, 2))

    def forward(self, window_vectors: torch.Tensor, window_mask: torch.Tensor) -> torch.Tensor:
        batch, k, dim = window_vectors.shape
        seq = torch.cat([self.verdict_token.expand(batch, 1, dim), window_vectors], dim=1)
        seq = seq + self.pos_emb[:, :1 + k]
        keep = torch.cat([torch.ones(batch, 1, dtype=torch.bool, device=seq.device), window_mask], dim=1)
        out = self.transformer(seq, src_key_padding_mask=~keep)
        return self.classifier(self.norm(out[:, 0]))


class HierarchicalLocalGlobalModel(nn.Module):
    """Phase 1 backbone with adapters, plus the pooler and the global Transformer."""

    def __init__(self, backbone: nn.Module, rank: int = 16, alpha: float = 32.0, dim: int = 768, max_windows: int = 8):
        super().__init__()
        self.backbone = backbone
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        for block in self.backbone.blocks:
            attn = block.attention
            for name in ADAPTED_PROJECTIONS:
                setattr(attn, name, SwiGLULoRMALinear(getattr(attn, name), rank, alpha))
        self.dim = dim
        self.pooler = WindowDualPooler(dim)
        self.global_transformer = GlobalDocumentTransformer(dim, num_layers=2, num_heads=8, max_windows=max_windows)

    def encode_windows(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """(windows, 512) token ids -> (windows, 768) window vectors."""
        x = self.backbone.token_embedding(input_ids)
        for block in self.backbone.blocks:
            x, _ = block(x, past_key_value=None, use_cache=False)
        return self.pooler(self.backbone.final_norm(x), attention_mask)

    def forward(self, case_windows: Sequence[torch.Tensor], case_masks: Sequence[torch.Tensor]) -> torch.Tensor:
        """Score a batch of cases. Each case is a (k_i, 512) tensor of windows; returns (cases, 2) logits."""
        counts = [len(w) for w in case_windows]
        vectors = self.encode_windows(torch.cat(list(case_windows)), torch.cat(list(case_masks)))
        batch, max_k = len(counts), max(counts)
        padded = vectors.new_zeros(batch, max_k, self.dim)
        mask = torch.zeros(batch, max_k, dtype=torch.bool, device=vectors.device)
        start = 0
        for b, k in enumerate(counts):
            padded[b, :k] = vectors[start:start + k]
            mask[b, :k] = True
            start += k
        return self.global_transformer(padded, mask)
