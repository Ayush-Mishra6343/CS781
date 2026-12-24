"""Shared access to the Phase 1 HybridLegalLM.

The model is defined once, in `src/phase_01/model.py`, which matches the
notebook that trained the saved checkpoints. This module re-exports it so
older imports (`from src.common import HybridLegalLM`) keep working.
"""
from ..phase_01.model import (  # noqa: F401
    GLOBAL_ATTENTION_LAYERS,
    LOCAL_ATTN_WINDOW,
    Attention,
    FeedForward,
    HybridLegalLM,
    ModelConfig,
    RMSNorm,
    RotaryEmbedding,
    TransformerBlock,
    load_checkpoint,
)
