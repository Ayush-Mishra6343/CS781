"""The Phase 2 model: the Phase 1 language model plus a small per-character tagger.

    window tokens -> Phase 1 V1 model (12 layers, fine-tuned) -> a 768-number state per token
    each character -> its token's state, projected to 128
                    + a 32-number embedding of the character itself
                    + a 16-number embedding of its position inside the token
                 -> Linear 176 -> 128, GELU
                 -> two convolutions over each 3-character neighbourhood, with a skip connection
                 -> Linear 128 -> 25 scores (O, 12 B- tags, 12 I- tags)

The convolutions let each character see its neighbours, which is what decides
where an entity starts and ends. The language model sees only tokens; the
head works at the character level, so boundaries inside a token are exact.

Attribute names (backbone, char_head and the layers inside) match the
notebook's V1CharacterBoundaryNERModel, so weights saved there load here.
"""

from __future__ import annotations

import contextlib
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.phase_02.windows import CHAR_PAD_ID, IGNORE_INDEX, MAX_CHAR_POSITION

HEAD_SETTINGS = {"char_dim": 32, "token_feature_dim": 128, "relative_position_dim": 16, "dropout": 0.1}

# The batch fields the model's forward() takes.
MODEL_INPUTS = ("input_ids", "char_ids", "char_to_token", "char_positions", "char_mask")


class CharacterBoundaryHead(nn.Module):
    """Scores every character of a window for each of the 25 BIO tags."""

    def __init__(self, hidden_dim: int, char_vocab_size: int, num_tags: int, char_dim: int = 32,
                 token_feature_dim: int = 128, relative_position_dim: int = 16, dropout: float = 0.1):
        super().__init__()
        self.token_projection = nn.Linear(hidden_dim, token_feature_dim)
        self.char_embedding = nn.Embedding(char_vocab_size, char_dim, padding_idx=CHAR_PAD_ID)
        self.relative_position_embedding = nn.Embedding(MAX_CHAR_POSITION, relative_position_dim)
        self.input_projection = nn.Sequential(
            nn.Linear(token_feature_dim + char_dim + relative_position_dim, token_feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv1 = nn.Conv1d(token_feature_dim, token_feature_dim, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(token_feature_dim, token_feature_dim, kernel_size=3, padding=1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(token_feature_dim, num_tags)

    def forward(self, token_states, char_ids, char_to_token, char_positions, char_mask):
        # Give each character the state of the token that holds it.
        token_index = char_to_token.clamp(0, token_states.shape[1] - 1)
        char_context = token_states.gather(1, token_index.unsqueeze(-1).expand(-1, -1, token_states.shape[-1]))
        features = torch.cat([
            self.token_projection(char_context),
            self.char_embedding(char_ids),
            self.relative_position_embedding(char_positions.clamp(0, MAX_CHAR_POSITION - 1)),
        ], dim=-1)
        mask = char_mask.unsqueeze(-1)  # zero out padding so it can't leak through the convolutions
        x = self.input_projection(features) * mask
        h = F.gelu(self.conv1(x.transpose(1, 2)).transpose(1, 2)) * mask
        h = self.dropout(h)
        h = F.gelu(self.conv2(h.transpose(1, 2)).transpose(1, 2))
        h = self.dropout(h + x) * mask  # skip connection
        return self.classifier(h)


class CharacterBoundaryNER(nn.Module):
    """The Phase 1 language model (backbone) with the character head on top."""

    def __init__(self, backbone: nn.Module, char_vocab_size: int, num_tags: int,
                 freeze_backbone: bool = False, **head_settings):
        super().__init__()
        self.backbone = backbone
        self.freeze_backbone = freeze_backbone
        settings = {**HEAD_SETTINGS, **head_settings}
        self.char_head = CharacterBoundaryHead(backbone.token_embedding.embedding_dim, char_vocab_size,
                                               num_tags, **settings)
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad = False

    def token_states(self, input_ids):
        """The backbone's final normalised states, one per token. The
        language-model output layer (25,000 scores per token) is skipped."""
        x = self.backbone.token_embedding(input_ids)
        for block in self.backbone.blocks:
            x, _ = block(x)
        return self.backbone.final_norm(x)

    def forward(self, input_ids, char_ids, char_to_token, char_positions, char_mask):
        if self.freeze_backbone:
            with torch.no_grad():
                states = self.token_states(input_ids)
        else:
            states = self.token_states(input_ids)
        return self.char_head(states, char_ids, char_to_token, char_positions, char_mask)


def tag_class_weights(samples: Sequence[dict], num_tags: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Loss weights that make rare tags count more, as in the notebook.

    Most characters are O, so unweighted training would mostly learn "O".
    weight = sqrt(total / (num_tags * count)), divided by the mean and capped
    at 4; O is kept at 0.15 or more; then divided by the mean and capped again.
    Returns (weights, character count per tag).

    A tag that never occurs is counted as 1, which gives it a huge weight
    before the division by the mean and so shrinks every other tag's weight.
    All 25 tags occur in the real training folds; train.py warns otherwise.
    """
    raw_counts = torch.zeros(num_tags, dtype=torch.float64)
    for sample in samples:
        targets = torch.from_numpy(sample["char_labels"].astype(np.int64))
        targets = targets[targets != IGNORE_INDEX]
        if targets.numel():
            raw_counts += torch.bincount(targets, minlength=num_tags).double()
    counts = raw_counts.float().clamp_min(1.0)
    weights = (counts.sum() / (num_tags * counts)).sqrt()
    weights = (weights / weights.mean()).clamp(max=4.0)
    weights[0] = max(float(weights[0]), 0.15)  # tag 0 is O
    weights = (weights / weights.mean()).clamp(max=4.0)
    return weights, raw_counts


class WeightedFocalLoss(nn.Module):
    """Class-weighted focal loss over the characters that have a target.

    Focal loss scales each character's loss by (1 - p)^gamma, where p is the
    probability the model already gives the right tag, so easy characters
    (mostly O) count less. Targets of -100 are skipped.
    """

    def __init__(self, class_weights: torch.Tensor, gamma: float = 1.5, ignore_index: int = IGNORE_INDEX):
        super().__init__()
        self.register_buffer("class_weights", class_weights.detach().float().clone())
        self.gamma = float(gamma)
        self.ignore_index = int(ignore_index)

    def forward(self, logits, targets):
        logits = logits.reshape(-1, logits.shape[-1])
        targets = targets.reshape(-1).long()
        valid = targets != self.ignore_index
        if not torch.any(valid):
            return logits.sum() * 0.0
        log_probs = F.log_softmax(logits[valid], dim=-1)
        log_pt = log_probs.gather(1, targets[valid].unsqueeze(1)).squeeze(1)
        weight = self.class_weights.to(logits.device)[targets[valid]]
        return (-weight * (1.0 - log_pt.exp()).clamp_min(0.0) ** self.gamma * log_pt).mean()


def build_backbone(config: Dict | None = None, checkpoint: str | None = None):
    """The Phase 1 V1 model: from a Phase 1 checkpoint (weights loaded), or
    from a saved config (weights to be loaded by the caller). Returns (model, config)."""
    from src.phase_01.model import HybridLegalLM, ModelConfig, load_checkpoint
    if checkpoint is not None:
        model, cfg, _ = load_checkpoint(checkpoint, device="cpu")
        return model, cfg
    cfg = ModelConfig.from_dict(config or {})
    return HybridLegalLM.from_config(cfg), cfg


def autocast_context(device: torch.device, amp_dtype: Optional[torch.dtype]):
    """Mixed precision (bfloat16) when amp_dtype is given, otherwise full precision as in the notebook."""
    if amp_dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=amp_dtype)
