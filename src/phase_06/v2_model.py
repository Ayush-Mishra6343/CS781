"""The Phase 1 V2 model: a small encoder-decoder (4 encoder and 5 decoder layers).

Phase 6 uses it to read a judgment and write a draft summary, which is then
turned into the "evidence" block of the prompt (see evidence.py). The layer and
parameter names match the Phase 1 V2 checkpoint (`v2_model.pt`), so it loads
with strict=True.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_TOKEN_ID = 0  # padding; also the label value the loss ignores

# The architecture of the V2 checkpoint trained in Phase 1.
V2_CONFIG = dict(vocab_size=25000, n_embd=768, n_encoder_layers=4, n_decoder_layers=5, n_head=12,
                 source_length=512, target_length=512, ffn_multiplier=4, dropout=0.0)


def _split_heads(x, n_head):
    batch, length, width = x.shape
    return x.view(batch, length, n_head, width // n_head).transpose(1, 2)


def _merge_heads(x):
    batch, heads, length, head_dim = x.shape
    return x.transpose(1, 2).contiguous().view(batch, length, heads * head_dim)


class MultiHeadAttention(nn.Module):
    """Self-attention. Causal in the decoder, two-way in the encoder; keeps a key/value cache for decoding."""

    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        self.n_head = n_head
        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.v_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = dropout

    def forward(self, x, past_key_value=None, use_cache=False, causal=True):
        q = _split_heads(self.q_proj(x), self.n_head)
        k = _split_heads(self.k_proj(x), self.n_head)
        v = _split_heads(self.v_proj(x), self.n_head)
        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=-2)
            v = torch.cat([past_key_value[1], v], dim=-2)
        present = (k, v) if use_cache else None
        # With a cache, the new token may see everything before it, so no mask is needed.
        mask = None
        if causal and past_key_value is None:
            mask = torch.tril(torch.ones(q.size(-2), k.size(-2), device=x.device, dtype=torch.bool))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                           dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        return self.out_proj(_merge_heads(y)), present


class CrossAttention(nn.Module):
    """The decoder looks at the encoder's output (the judgment)."""

    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        self.n_head = n_head
        self.q_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.k_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.v_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.out_proj = nn.Linear(n_embd, n_embd, bias=False)
        self.dropout = dropout

    def forward(self, x, encoder_output):
        q = _split_heads(self.q_proj(x), self.n_head)
        k = _split_heads(self.k_proj(encoder_output), self.n_head)
        v = _split_heads(self.v_proj(encoder_output), self.n_head)
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0, is_causal=False)
        return self.out_proj(_merge_heads(y))


class FeedForward(nn.Module):
    """Per-token two-layer network: widen 4x, GELU, project back."""

    def __init__(self, n_embd, multiplier=4, dropout=0.0):
        super().__init__()
        self.fc1 = nn.Linear(n_embd, n_embd * multiplier)
        self.fc2 = nn.Linear(n_embd * multiplier, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.fc2(F.gelu(self.fc1(x))))


class EncoderLayer(nn.Module):
    """Self-attention over the whole judgment (no causal mask), then feed-forward; pre-norm, residual."""

    def __init__(self, n_embd, n_head, ffn_multiplier=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(n_embd)
        self.self_attention = MultiHeadAttention(n_embd, n_head, dropout)
        self.norm2 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, ffn_multiplier, dropout)

    def forward(self, x):
        x = x + self.self_attention(self.norm1(x), causal=False)[0]
        return x + self.ffn(self.norm2(x))


class DecoderLayer(nn.Module):
    """Causal self-attention over the summary so far, cross-attention to the judgment, then feed-forward."""

    def __init__(self, n_embd, n_head, ffn_multiplier=4, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(n_embd)
        self.self_attention = MultiHeadAttention(n_embd, n_head, dropout)
        self.norm2 = nn.LayerNorm(n_embd)
        self.cross_attention = CrossAttention(n_embd, n_head, dropout)
        self.norm3 = nn.LayerNorm(n_embd)
        self.ffn = FeedForward(n_embd, ffn_multiplier, dropout)

    def forward(self, x, encoder_output, past_key_value=None, use_cache=False):
        attn, present = self.self_attention(self.norm1(x), past_key_value=past_key_value, use_cache=use_cache, causal=True)
        x = x + attn
        x = x + self.cross_attention(self.norm2(x), encoder_output)
        return x + self.ffn(self.norm3(x)), present


class V2LegalLM(nn.Module):
    """Encoder-decoder with learned positions and an output layer tied to the token embedding."""

    def __init__(self, vocab_size=25000, n_embd=768, n_encoder_layers=4, n_decoder_layers=5, n_head=12,
                 source_length=512, target_length=512, ffn_multiplier=4, dropout=0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, n_embd)
        self.encoder_position_embedding = nn.Embedding(source_length, n_embd)
        self.decoder_position_embedding = nn.Embedding(target_length, n_embd)
        self.encoder_layers = nn.ModuleList(EncoderLayer(n_embd, n_head, ffn_multiplier, dropout)
                                            for _ in range(n_encoder_layers))
        self.decoder_layers = nn.ModuleList(DecoderLayer(n_embd, n_head, ffn_multiplier, dropout)
                                            for _ in range(n_decoder_layers))
        self.encoder_final_norm = nn.LayerNorm(n_embd)
        self.decoder_final_norm = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight

    def encode(self, encoder_input_ids):
        """Judgment token ids -> encoder states (token + learned position embeddings, 4 layers, final norm)."""
        positions = torch.arange(encoder_input_ids.size(1), device=encoder_input_ids.device)
        x = self.token_embedding(encoder_input_ids) + self.encoder_position_embedding(positions).unsqueeze(0)
        for layer in self.encoder_layers:
            x = layer(x)
        return self.encoder_final_norm(x)

    def decode(self, decoder_input_ids, encoder_output, past_key_values=None, use_cache=False):
        """Summary token ids and encoder states -> next-token scores; with a cache only the new tokens are computed."""
        offset = 0 if past_key_values is None else past_key_values[0][0].size(-2)
        positions = torch.arange(offset, offset + decoder_input_ids.size(1), device=decoder_input_ids.device)
        x = self.token_embedding(decoder_input_ids) + self.decoder_position_embedding(positions).unsqueeze(0)
        presents = [] if use_cache else None
        for i, layer in enumerate(self.decoder_layers):
            x, present = layer(x, encoder_output, past_key_values[i] if past_key_values is not None else None, use_cache)
            if use_cache:
                presents.append(present)
        return self.lm_head(self.decoder_final_norm(x)), presents

    def forward(self, encoder_input_ids, decoder_input_ids, labels=None):
        """Teacher-forced pass for training: returns (logits, loss); padding (id 0) is not scored."""
        logits, _ = self.decode(decoder_input_ids, self.encode(encoder_input_ids))
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1), ignore_index=PAD_TOKEN_ID)
        return logits, loss


def load_v2_checkpoint(path, device="cpu"):
    """Load the Phase 1 V2 weights. The checkpoint's own "config" is used if present (the tests use a tiny one)."""
    checkpoint = torch.load(path, map_location=device, weights_only=True, mmap=True)
    stored = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    config = {**V2_CONFIG, **{k: v for k, v in stored.items() if k in V2_CONFIG}}  # e.g. skip "architecture"
    state = checkpoint.get("model_state_dict", checkpoint)
    model = V2LegalLM(**config)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()
