from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Loss weights shared with train.py, so validation measures the objective
# that training minimizes (and best-checkpoint selection follows it).
LAMBDA_VALUE = 0.5
LABEL_SMOOTHING = 0.05


def masked_value_mse(
    value: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Mean squared error over the positions whose target is not NaN.

    A NaN target marks a position left out of the value loss (see
    ``PackedPolicyValueDataset(value_komi_range=...)``). With no NaN this
    equals ``F.mse_loss(value, target)``; with every target masked it is 0 and
    contributes no gradient.

    Returns:
        tuple[Tensor, Tensor]: the loss and the number of unmasked positions
    """
    value = value.view(-1)
    target = target.view(-1)
    valid = ~torch.isnan(target)
    diff = torch.where(valid, value - torch.nan_to_num(target), 0.0)
    count = valid.sum()
    return diff.pow(2).sum() / count.clamp(min=1), count


def policy_loss(
    logits: torch.Tensor, target: torch.Tensor, label_smoothing: float = 0.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Cross-entropy of the policy against a move index or a distribution.

    `target` is either ``(B,)`` move indices (plain ``F.cross_entropy``) or
    ``(B, 362)`` probabilities, e.g. a search's visit distribution (see
    ``PackedPolicyValueDataset(soft_policy=True)``). An all-zero row marks a
    position left out of the policy loss; the loss is averaged over the rest.
    Label smoothing mixes each target with the uniform distribution, as
    ``F.cross_entropy`` does, so a one-hot row gives the same loss as its index.

    Returns:
        tuple[Tensor, Tensor]: the loss and the number of positions it covers
    """
    if target.dim() == 1:
        loss = F.cross_entropy(logits, target, label_smoothing=label_smoothing)
        return loss, torch.tensor(target.shape[0], device=target.device)
    target = target.float()
    mass = target.sum(dim=1)
    valid = mass > 0
    target = target / mass.clamp(min=1e-12).unsqueeze(1)
    if label_smoothing > 0:
        target = target * (1.0 - label_smoothing) + label_smoothing / target.shape[1]
    per_position = -(target * F.log_softmax(logits.float(), dim=1)).sum(dim=1)
    count = valid.sum()
    loss = torch.where(valid, per_position, 0.0).sum() / count.clamp(min=1)
    return loss, count


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    *,
    lambda_value: float = LAMBDA_VALUE,
    label_smoothing: float = LABEL_SMOOTHING,
) -> tuple[float, float, float]:
    """
    Evaluate the output policy against the validate set

    Args:
        model (nn.Module): the agent model
        loader (DataLoader[Any]): the DataLoader
        device (torch.device): the device type (e.g., "cpu")
        lambda_value (float, optional): weight of the value loss. Defaults to LAMBDA_VALUE.
        label_smoothing (float, optional): policy label smoothing. Defaults to LABEL_SMOOTHING.

    Returns:
        tuple[float, float, float]: the average loss, top 1 pick accuracy, and top 5 pick accuracy
    """
    model.eval()
    correct1 = 0
    correct5 = 0
    total = 0
    value_loss_sum = 0.0
    value_count = 0
    policy_loss_sum = 0.0
    policy_count = 0

    for batch in loader:
        x, y_policy, y_value = batch

        non_blocking = device.type == "cuda"
        x = x.to(device, non_blocking=non_blocking)
        y_policy = y_policy.to(device, non_blocking=non_blocking)
        y_value = y_value.to(device, non_blocking=non_blocking)

        policy_logits, value = model(x)
        probs = torch.softmax(policy_logits, dim=1)
        y_value = y_value.view(-1)
        value = value.view(-1)

        p_loss, p_count = policy_loss(
            policy_logits, y_policy, label_smoothing=label_smoothing
        )
        value_loss, count = masked_value_mse(value, y_value)
        policy_loss_sum += p_loss.item() * int(p_count)
        policy_count += int(p_count)
        value_loss_sum += value_loss.item() * int(count)
        value_count += int(count)

        # Accuracy counts the positions that train the policy, against the
        # target's most likely move (the move itself for index targets).
        if y_policy.dim() == 2:
            keep = y_policy.sum(dim=1) > 0
            probs, y_policy = probs[keep], y_policy[keep].argmax(dim=1)
        top1_prediction = probs.argmax(dim=1)  # (B,)
        _, top5_indices = probs.topk(k=5, dim=1)  # (B, 5)

        correct1 += int((top1_prediction == y_policy).sum().item())
        y_expanded = y_policy.unsqueeze(1)  # (B, 1) for broadcasting with (B, 5)
        correct5 += int(torch.any(top5_indices == y_expanded, dim=1).sum().item())

        total += int(y_policy.shape[0])

    # Each loss is averaged over the positions it covers (identical to the
    # per-position average when nothing is masked).
    avg_loss = policy_loss_sum / max(1, policy_count) + lambda_value * (
        value_loss_sum / max(1, value_count)
    )
    acc1 = correct1 / max(1, total)
    acc5 = correct5 / max(1, total)
    return avg_loss, acc1, acc5
