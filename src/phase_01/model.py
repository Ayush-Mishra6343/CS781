"""
Phase 1: In-house legal language model (HybridLegalLM).

This module mirrors the model cell of
`notebooks/phase_01_legal_language_model/00_BEST_OFFICIAL_IMPLEMENTATION.ipynb`
exactly, so the checkpoints trained in that notebook load with `strict=True`.

Architecture (94,762,752 parameters with the default settings):
- 12 decoder layers, hidden size 768, 25,000-token byte-level BPE vocabulary
- Grouped-query attention: 12 query heads share 4 key/value heads
- Hybrid attention: layers 0, 4, 8 and 11 attend to the whole context; the other
  layers attend only to the most recent 256 tokens (including the current one)
- Rotary position embeddings (RoPE), RMSNorm pre-normalisation
- GELU feed-forward network (4x width, with bias terms)
- Input embedding and output layer share weights
- Key/value cache for fast generation
"""
import math
from dataclasses import dataclass, field
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

GLOBAL_ATTENTION_LAYERS = [0, 4, 8, 11]
LOCAL_ATTN_WINDOW = 256


@dataclass
class ModelConfig:
    """The model's size settings; the defaults are the hybrid V4 model."""

    vocab_size: int = 25000
    n_embd: int = 768
    n_layer: int = 12
    n_head: int = 12
    n_kv_head: int = 4
    max_seq_len: int = 1024
    ffn_multiplier: int = 4
    dropout: float = 0.0
    global_layers: List[int] = field(default_factory=lambda: list(GLOBAL_ATTENTION_LAYERS))
    local_window: int = LOCAL_ATTN_WINDOW

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        """Build a config from a checkpoint's `config` or a repo config file.

        Accepts flat keys or keys nested under "architecture", and the key names
        used by the notebooks (context_length, local_attention_window,
        global_attention_layers). A config without hybrid attention (the V1
        baseline) gets full attention in every layer.
        """
        arch = data.get("architecture") if isinstance(data.get("architecture"), dict) else data
        cfg = cls()
        cfg.vocab_size = int(arch.get("vocab_size", cfg.vocab_size))
        cfg.n_embd = int(arch.get("n_embd", cfg.n_embd))
        cfg.n_layer = int(arch.get("n_layer", cfg.n_layer))
        cfg.n_head = int(arch.get("n_head", cfg.n_head))
        cfg.n_kv_head = int(arch.get("n_kv_head", cfg.n_kv_head))
        cfg.max_seq_len = int(arch.get("max_seq_len", arch.get("context_length", cfg.max_seq_len)))
        cfg.ffn_multiplier = int(arch.get("ffn_multiplier", cfg.ffn_multiplier))
        cfg.dropout = float(arch.get("dropout", cfg.dropout))
        cfg.local_window = int(arch.get("local_window", arch.get("local_attention_window", cfg.local_window)))
        if "global_layers" in arch or "global_attention_layers" in arch:
            cfg.global_layers = list(arch.get("global_layers", arch.get("global_attention_layers")))
        elif arch.get("attention_mode", "global") != "hybrid":
            cfg.global_layers = list(range(cfg.n_layer))
        return cfg


class RMSNorm(nn.Module):
    """Scale each vector to unit root-mean-square, then by a learned per-channel weight (no mean shift)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(rms + self.eps)
        return self.weight * x


class RotaryEmbedding(nn.Module):
    """Rotary position embedding: rotate each pair of query/key channels by an angle that grows with
    the token's position, so attention scores depend on how far apart two tokens are."""

    def __init__(self, head_dim, max_seq_len, base=10000):
        super().__init__()
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len):
        positions = torch.arange(seq_len, device=self.inv_freq.device).float()
        freqs = torch.outer(positions, self.inv_freq)
        self.register_buffer("cos_cached", freqs.cos(), persistent=False)
        self.register_buffer("sin_cached", freqs.sin(), persistent=False)

    def forward(self, q, k, position_offset=0):
        seq_len = q.size(-2)
        required_len = position_offset + seq_len
        if required_len > self.max_seq_len:
            self._build_cache(required_len)
            self.max_seq_len = required_len

        cos = self.cos_cached[position_offset : position_offset + seq_len]
        sin = self.sin_cached[position_offset : position_offset + seq_len]
        cos_full = torch.repeat_interleave(cos.unsqueeze(0).unsqueeze(0), 2, dim=-1)
        sin_full = torch.repeat_interleave(sin.unsqueeze(0).unsqueeze(0), 2, dim=-1)

        def _rotate(x):
            x1 = x[..., ::2]
            x2 = x[..., 1::2]
            return torch.stack((-x2, x1), dim=-1).flatten(-2)

        q = (q * cos_full) + (_rotate(q) * sin_full)
        k = (k * cos_full) + (_rotate(k) * sin_full)
        return q, k


class Attention(nn.Module):
    """Grouped-query self-attention: 12 query heads share 4 key/value heads (a smaller cache).

    Global layers see every earlier token; local layers see only the last `local_window` tokens.
    With `use_cache`, the keys and values of earlier tokens are kept, so generation computes
    only the new token at each step.
    """

    def __init__(self, n_embd, n_head, n_kv_head, max_seq_len, dropout, layer_index, global_attention_layers, local_window):
        super().__init__()
        assert n_embd % n_head == 0 and n_head % n_kv_head == 0 and local_window > 0
        self.n_embd = n_embd
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.head_dim = n_embd // n_head
        self.num_queries_per_kv = n_head // n_kv_head
        self.layer_index = layer_index
        self.is_global = layer_index in global_attention_layers
        self.local_window = local_window
        self.dropout_p = dropout

        self.q_proj = nn.Linear(n_embd, n_head * self.head_dim, bias=False)
        self.k_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.v_proj = nn.Linear(n_embd, n_kv_head * self.head_dim, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.rotary = RotaryEmbedding(self.head_dim, max_seq_len)

    def build_attention_mask(self, query_length, key_length, query_offset, device):
        """True where attention is allowed.

        Global layers: causal. Local layers: causal and limited to the last
        `local_window` positions, counting the current token.
        """
        q_pos = torch.arange(query_offset, query_offset + query_length, device=device).unsqueeze(1)
        k_pos = torch.arange(key_length, device=device).unsqueeze(0)
        mask = k_pos <= q_pos
        if not self.is_global:
            mask = mask & (k_pos >= q_pos - self.local_window + 1)
        return mask

    def forward(self, x, past_key_value=None, use_cache=False):
        B, S, _ = x.shape
        q = self.q_proj(x).view(B, S, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, S, self.n_kv_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, S, self.n_kv_head, self.head_dim).transpose(1, 2)

        offset = past_key_value[0].size(-2) if past_key_value is not None else 0
        q, k = self.rotary(q, k, position_offset=offset)

        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=-2)
            v = torch.cat([past_key_value[1], v], dim=-2)
        present = (k, v) if use_cache else None

        if self.num_queries_per_kv > 1:
            k = k.repeat_interleave(self.num_queries_per_kv, dim=1)
            v = v.repeat_interleave(self.num_queries_per_kv, dim=1)

        mask = self.build_attention_mask(S, k.size(-2), offset, x.device)
        context = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )
        context = context.transpose(1, 2).contiguous().view(B, S, self.n_embd)
        return self.out_proj(context), present


class FeedForward(nn.Module):
    """Per-token two-layer network: widen 4x, GELU, project back."""

    def __init__(self, n_embd, multiplier=4, dropout=0.0):
        super().__init__()
        hidden_dim = int(n_embd * multiplier)
        self.fc1 = nn.Linear(n_embd, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class TransformerBlock(nn.Module):
    """One layer: normalise, attend, add back; normalise, feed-forward, add back."""

    def __init__(self, n_embd, n_head, n_kv_head, max_seq_len, ffn_multiplier, dropout, layer_index,
                 global_attention_layers=None, local_window=LOCAL_ATTN_WINDOW):
        super().__init__()
        if global_attention_layers is None:
            global_attention_layers = GLOBAL_ATTENTION_LAYERS
        self.norm1 = RMSNorm(n_embd)
        self.attention = Attention(n_embd, n_head, n_kv_head, max_seq_len, dropout, layer_index,
                                   global_attention_layers, local_window)
        self.norm2 = RMSNorm(n_embd)
        self.ffn = FeedForward(n_embd, ffn_multiplier, dropout)

    def forward(self, x, past_key_value=None, use_cache=False):
        attn_out, present = self.attention(self.norm1(x), past_key_value=past_key_value, use_cache=use_cache)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x, present


class HybridLegalLM(nn.Module):
    """The Phase 1 decoder (hybrid V4 by default, V1 when every layer is global): predicts the next token from those before it.

    Token embeddings -> 12 transformer blocks -> final RMSNorm -> scores over the 25,000-token
    vocabulary. The output layer reuses the embedding matrix.
    """

    def __init__(self, vocab_size=25000, n_embd=768, n_layer=12, n_head=12, n_kv_head=4, max_seq_len=1024,
                 ffn_multiplier=4, dropout=0.0, global_layers=None, local_window=LOCAL_ATTN_WINDOW):
        super().__init__()
        if global_layers is None:
            global_layers = GLOBAL_ATTENTION_LAYERS
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.global_layers = list(global_layers)
        self.local_window = local_window
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.blocks = nn.ModuleList([
            TransformerBlock(n_embd, n_head, n_kv_head, max_seq_len, ffn_multiplier, dropout, i,
                             self.global_layers, local_window)
            for i in range(n_layer)
        ])
        self.final_norm = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight  # weight tying
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    @classmethod
    def from_config(cls, cfg: ModelConfig) -> "HybridLegalLM":
        """Build the model from a ModelConfig."""
        return cls(vocab_size=cfg.vocab_size, n_embd=cfg.n_embd, n_layer=cfg.n_layer, n_head=cfg.n_head,
                   n_kv_head=cfg.n_kv_head, max_seq_len=cfg.max_seq_len, ffn_multiplier=cfg.ffn_multiplier,
                   dropout=cfg.dropout, global_layers=cfg.global_layers, local_window=cfg.local_window)

    def forward(self, input_ids, targets=None, past_key_values=None, use_cache=False):
        """Returns (logits, presents), or (logits, presents, loss) when targets are given."""
        x = self.token_embedding(input_ids)
        presents = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            past = past_key_values[i] if past_key_values is not None else None
            x, present = block(x, past_key_value=past, use_cache=use_cache)
            if use_cache:
                presents.append(present)
        logits = self.lm_head(self.final_norm(x))
        if targets is None:
            return logits, presents
        loss = F.cross_entropy(logits.reshape(-1, self.vocab_size).float(), targets.reshape(-1), ignore_index=-100)
        return logits, presents, loss


def load_checkpoint(path: str, device="cpu"):
    """Load a Phase 1 checkpoint saved by the notebooks.

    Accepts a dict with "model_state_dict" (and optionally "config"), or a bare
    state dict. Loads with strict=True, so a mismatched architecture fails loudly.
    Returns (model, config, checkpoint_dict).
    """
    # mmap reads the weights straight from the file as they're copied into the
    # model, instead of first holding a second full copy (about 380 MB) in memory.
    ckpt = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    state = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
    cfg = ModelConfig.from_dict(ckpt.get("config", {})) if isinstance(ckpt, dict) else ModelConfig()
    model = HybridLegalLM.from_config(cfg)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), cfg, (ckpt if isinstance(ckpt, dict) else {})


def _apply_repetition_penalty(logits, generated, penalty):
    """Make tokens already generated less likely: divide a positive score by `penalty`, multiply a negative one.

    Done for all those tokens in one operation; a per-token loop gives the same numbers but waits on
    the GPU once per token at every step.
    """
    if penalty == 1.0 or not generated:
        return logits
    ids = torch.tensor(sorted(set(generated)), device=logits.device)
    scores = logits[ids]
    logits[ids] = torch.where(scores < 0, scores * penalty, scores / penalty)
    return logits


def _sample(logits, temperature, top_k, top_p, banned_ids):
    """Draw the next token: scale by temperature, drop banned tokens, keep the top_k and the top_p mass."""
    logits = logits / max(temperature, 1e-6)
    if banned_ids:
        logits[list(banned_ids)] = float("-inf")
    if top_k > 0:
        cutoff = torch.topk(logits, min(top_k, logits.numel())).values[-1]
        logits[logits < cutoff] = float("-inf")
    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True)
        remove = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1) > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits[remove] = float("-inf")
        logits = torch.full_like(logits, float("-inf")).scatter(0, sorted_idx, sorted_logits)
    return torch.multinomial(torch.softmax(logits, dim=-1), num_samples=1).item()


@torch.inference_mode()
def generate(model, tokenizer, prompt, max_new_tokens=384, target_words=128, temperature=0.7, top_k=50,
             top_p=0.95, repetition_penalty=1.1, device="cpu"):
    """Continue `prompt` with the sampling settings of the Phase 1 notebook.

    Stops after `target_words` words or `max_new_tokens` tokens, whichever comes first.
    """
    token_ids = tokenizer.encode(prompt)
    max_prompt = model.max_seq_len - max_new_tokens
    if len(token_ids) > max_prompt:
        token_ids = token_ids[-max_prompt:]
    if not token_ids:
        token_ids = [tokenizer.bos_token_id]
    banned = [tokenizer.pad_token_id, tokenizer.bos_token_id]

    logits, past = model(torch.tensor([token_ids], device=device), use_cache=True)
    next_logits = logits[0, -1].float()
    generated = []
    while len(generated) < max_new_tokens:
        next_logits = _apply_repetition_penalty(next_logits, generated, repetition_penalty)
        token = _sample(next_logits.clone(), temperature, top_k, top_p, banned)
        generated.append(token)
        if len(tokenizer.decode(generated).split()) >= target_words:
            break
        if len(token_ids) + len(generated) >= model.max_seq_len:
            break
        logits, past = model(torch.tensor([[token]], device=device), past_key_values=past, use_cache=True)
        next_logits = logits[0, -1].float()
    return " ".join(tokenizer.decode(generated).split()[:target_words])
