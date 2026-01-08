"""
Auxiliary losses for MoE load balancing.

Two standard losses:
1. Load balancing loss (Switch Transformer): encourages uniform expert utilization
2. Router z-loss (ST-MoE): penalizes large logits to stabilize training
"""
import torch
import torch.nn.functional as F
from typing import Optional, Tuple


def load_balancing_loss(
    gate_logits: torch.Tensor,      # [S, N]
    expert_indices: torch.Tensor,   # [S, K]
    num_experts: int,
    top_k: int,
) -> torch.Tensor:
    """
    Compute the load balancing auxiliary loss from Switch Transformer.

    L_balance = N * sum_i(f_i * P_i)

    where:
        f_i = fraction of tokens assigned to expert i
        P_i = mean routing probability for expert i

    This loss is minimized when all experts receive equal load and equal
    routing probability. The N multiplier makes the gradient scale-invariant
    to the number of experts.

    Args:
        gate_logits: [S, N] raw gate logits (before topk)
        expert_indices: [S, K] selected expert indices
        num_experts: N
        top_k: K

    Returns:
        scalar loss
    """
    S = gate_logits.shape[0]
    N = num_experts

    # f_i: fraction of tokens dispatched to each expert
    # count how many times each expert appears in expert_indices
    # expert_indices might contain -1 for overflow, mask those out
    valid_mask = expert_indices >= 0
    flat_indices = expert_indices[valid_mask].long()

    if flat_indices.numel() == 0:
        return torch.tensor(0.0, device=gate_logits.device, dtype=gate_logits.dtype)

    expert_counts = torch.zeros(N, device=gate_logits.device, dtype=gate_logits.dtype)
    expert_counts.scatter_add_(
        0, flat_indices, torch.ones_like(flat_indices, dtype=gate_logits.dtype)
    )
    f = expert_counts / flat_indices.numel()  # [N]

    # P_i: mean routing probability for each expert
    # routing probs = softmax(logits) over all experts
    routing_probs = F.softmax(gate_logits.float(), dim=-1)  # [S, N]
    P = routing_probs.mean(dim=0)  # [N]

    # loss = N * sum(f_i * P_i)
    loss = N * torch.sum(f * P)

    return loss


def router_z_loss(
    gate_logits: torch.Tensor,  # [S, N]
) -> torch.Tensor:
    """
    Router z-loss from ST-MoE.

    L_z = (1/S) * sum_s( log(sum_n(exp(logit_{s,n}))) )^2

    Penalizes large pre-softmax logits, encouraging the router to produce
    smaller, more stable values. This helps prevent the router from becoming
    too confident and improves training stability.
    """
    # log-sum-exp for each token
    logsumexp = torch.logsumexp(gate_logits.float(), dim=-1)  # [S]
    z_loss = torch.mean(logsumexp ** 2)
    return z_loss


def expert_utilization(
    expert_indices: torch.Tensor,  # [S, K]
    num_experts: int,
) -> Tuple[torch.Tensor, float]:
    """
    Compute expert utilization stats.

    Returns:
        expert_counts: [N] how many tokens each expert got
        utilization_ratio: fraction of experts that received at least one token
    """
    valid = expert_indices[expert_indices >= 0].long()
    counts = torch.zeros(num_experts, dtype=torch.int64, device=expert_indices.device)
    if valid.numel() > 0:
        counts.scatter_add_(0, valid, torch.ones_like(valid))

    active = (counts > 0).sum().item()
    ratio = active / num_experts

    return counts, ratio


def compute_ideal_counts(seq_len: int, top_k: int, num_experts: int) -> float:
    """What each expert would get under perfectly uniform routing."""
    return seq_len * top_k / num_experts


def expert_load_imbalance(
    expert_indices: torch.Tensor,
    num_experts: int,
    top_k: int,
) -> float:
    """
    Coefficient of variation of expert load.
    0.0 = perfectly balanced, higher = more imbalanced.
    """
    counts, _ = expert_utilization(expert_indices, num_experts)
    counts_f = counts.float()
    mean = counts_f.mean()
    if mean < 1e-8:
        return 0.0
    std = counts_f.std()
    return (std / mean).item()


def combined_aux_loss(
    gate_logits: torch.Tensor,
    expert_indices: torch.Tensor,
    num_experts: int,
    top_k: int,
    balance_weight: float = 0.01,
    z_weight: float = 0.001,
) -> Tuple[torch.Tensor, dict]:
    """
    Compute combined auxiliary loss with breakdown.

    Returns:
        total_loss: scalar
        loss_dict: breakdown of individual losses and metrics
    """
    l_balance = load_balancing_loss(gate_logits, expert_indices, num_experts, top_k)
    l_z = router_z_loss(gate_logits)

    total = balance_weight * l_balance + z_weight * l_z

    counts, util_ratio = expert_utilization(expert_indices, num_experts)
    imbalance = expert_load_imbalance(expert_indices, num_experts, top_k)

    loss_dict = {
        "balance_loss": l_balance.item(),
        "z_loss": l_z.item(),
        "total_aux_loss": total.item(),
        "utilization_ratio": util_ratio,
        "load_imbalance_cv": imbalance,
        "expert_counts": counts,
    }

    return total, loss_dict
