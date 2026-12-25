"""LoRA adapters for the V2 model (rank 32 on all 74 linear layers, as in the submitted run).

LoRA keeps a frozen layer W and learns a small correction: y = W x + (alpha / rank) * B(A(x)).
B starts at zero, so a freshly added adapter changes nothing until it is trained.

The submitted run lost one set of trained adapters: its training script saved only the
keys containing "lora_", but the adapter weights are named "A" and "B", so the saved file
was empty, and loading it with strict=False went unnoticed. `adapter_state_dict` and
`load_adapters` below check the keys, so that can't happen silently here.
"""

import math

import torch.nn as nn


class LoRALinear(nn.Module):
    """A frozen linear layer plus a trainable low-rank update: base(x) + B(A(dropout(x))) * alpha / rank.

    B starts at zero, so a freshly added adapter changes nothing until it is trained.
    """

    def __init__(self, base, rank=32, alpha=64.0, dropout=0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.scale = alpha / rank
        self.dropout = nn.Dropout(dropout)
        w = base.weight
        self.A = nn.Linear(base.in_features, rank, bias=False, device=w.device, dtype=w.dtype)
        self.B = nn.Linear(rank, base.out_features, bias=False, device=w.device, dtype=w.dtype)
        nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
        nn.init.zeros_(self.B.weight)

    def forward(self, x):
        return self.base(x) + self.B(self.A(self.dropout(x))) * self.scale


def _targets(model):
    """Yield (module, attribute name) for the 74 linear layers that get an adapter."""
    for layer in model.encoder_layers:
        for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
            yield layer.self_attention, name
        for name in ("fc1", "fc2"):
            yield layer.ffn, name
    for layer in model.decoder_layers:
        for block in (layer.self_attention, layer.cross_attention):
            for name in ("q_proj", "k_proj", "v_proj", "out_proj"):
                yield block, name
        for name in ("fc1", "fc2"):
            yield layer.ffn, name


def add_lora_to_v2(model, rank=32, alpha=64.0, dropout=0.05, train_final_norms=True):
    """Freeze V2 and add adapters; the two final norms stay trainable. Returns the trainable count."""
    for p in model.parameters():
        p.requires_grad_(False)
    for module, name in _targets(model):
        layer = getattr(module, name)
        if not isinstance(layer, LoRALinear):
            setattr(module, name, LoRALinear(layer, rank=rank, alpha=alpha, dropout=dropout))
    if train_final_norms:
        for norm in (model.encoder_final_norm, model.decoder_final_norm):
            for p in norm.parameters():
                p.requires_grad_(True)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _is_adapter_key(key):
    return key.endswith((".A.weight", ".B.weight")) or "final_norm." in key


def adapter_state_dict(model):
    """The trained part only: adapter weights and the two final norms."""
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if _is_adapter_key(k)}


def load_adapters(model, state):
    """Load adapters, refusing an empty or mismatched set instead of silently skipping it."""
    expected = {k for k in model.state_dict() if _is_adapter_key(k)}
    given = set(state)
    if not given:
        raise ValueError("the adapter checkpoint is empty")
    if given != expected:
        missing, extra = sorted(expected - given), sorted(given - expected)
        raise ValueError(f"adapter keys don't match the model: {len(missing)} missing (e.g. {missing[:2]}), "
                         f"{len(extra)} unexpected (e.g. {extra[:2]})")
    model.load_state_dict(state, strict=False)
    return len(given)
