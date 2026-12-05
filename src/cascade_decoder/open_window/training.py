"""Losses for the archived physical-risk and conditional mismatch tasks."""

import torch
from torch.nn import functional as F


def risk_loss(output, failures, weights, *, mismatch=None, mismatch_weight=0.1):
    row_loss = F.binary_cross_entropy_with_logits(output["risk_logit"], failures.float(), reduction="none")
    if "hidden_mismatch_logits" in output:
        if mismatch is None:
            raise ValueError("joint model training requires offline mismatch labels")
        branch = output["hidden_mismatch_logits"].gather(1, failures.long().reshape(-1, 1)).squeeze(1)
        row_loss = row_loss + mismatch_weight * F.binary_cross_entropy_with_logits(
            branch, mismatch.float(), reduction="none")
    return (row_loss * weights).sum() / weights.sum()
