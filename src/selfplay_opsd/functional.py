"""Paired policy probes on verified edit tokens. The language-model head is frozen."""

from __future__ import annotations

from statistics import mean
from typing import Any

import torch


@torch.inference_mode()
def selected_states(policy: Any, probe: list) -> list[torch.Tensor]:
    if any(p.requires_grad for p in policy.base.lm_head.parameters()):
        raise ValueError("Hidden-state comparison needs the identical frozen output head")
    policy.model.eval()
    states = []
    for prompt, tokens, mask in probe:
        if not prompt or not any(mask) or len(mask) != len(tokens):
            raise ValueError("Missing action tokens")
        context = torch.tensor([prompt + tokens[:-1]], device=policy.device)
        hidden = policy._forward(context).last_hidden_state[0, len(prompt) - 1 :]
        states.append(hidden[torch.tensor(mask, device=hidden.device)].cpu())
    return states


@torch.inference_mode()
def divergence(policy: Any, before: list[torch.Tensor], after: list[torch.Tensor]) -> float:
    """KL before || after. Equal weight per task, uniform within the verified action."""
    results = []
    for x, y in zip(before, after, strict=True):
        if x.shape != y.shape or not len(x):
            raise ValueError("Mismatched paired probe states")
        total = 0.0
        for old, new in zip(x.split(16), y.split(16), strict=True):
            lhs = policy.base.lm_head(old.to(policy.device)).double().log_softmax(-1)
            rhs = policy.base.lm_head(new.to(policy.device)).double().log_softmax(-1)
            total += float((lhs.exp() * (lhs - rhs)).sum())
        results.append(total / len(x))
    return mean(results)
