"""Save and load only the weights that training changes.

The task models keep the 95M-parameter Phase 1 language model frozen and train
a few million adapter and head weights on top. Saving just those makes a
checkpoint about 50 MB instead of about 400 MB; the frozen part is rebuilt
from the Phase 1 checkpoint when the model is loaded.
"""

from typing import Dict, List

import torch
import torch.nn as nn


def trainable_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Every parameter with requires_grad=True, copied to the CPU."""
    return {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}


def load_trainable_state(model: nn.Module, state: Dict[str, torch.Tensor]) -> List[str]:
    """Load saved trained weights onto a freshly built model.

    Fails on names the model doesn't have; returns the trainable names that the
    file lacks, so the caller can decide whether that's acceptable.
    """
    expected = {name for name, p in model.named_parameters() if p.requires_grad}
    unknown = sorted(set(state) - set(model.state_dict()))
    if unknown:
        raise KeyError(f"Checkpoint has weights this model doesn't: {unknown[:5]}")
    model.load_state_dict(state, strict=False)
    return sorted(expected - set(state))
