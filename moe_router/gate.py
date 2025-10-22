"""
Gate linear layer — projects hidden states to expert logits.

Two modes:
1. Standard: plain nn.Linear, TopK + softmax done separately
2. Fused: calls the Triton kernel that does gate + topk + softmax in one pass
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import math

from moe_router.config import MoEConfig


class GateLinear(nn.Module):
    """Linear projection from hidden_dim to num_experts, producing routing logits."""

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.weight = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_dim)
        )
        if config.gate_bias:
            self.bias = nn.Parameter(torch.zeros(config.num_experts))
        else:
            self.register_parameter("bias", None)

        self._init_weights()

    def _init_weights(self):
        # kaiming uniform, same as nn.Linear default
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in = self.config.hidden_dim
            bound = 1 / math.sqrt(fan_in)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [batch_size * seq_len, hidden_dim] or [S, D]
        Returns:
            logits: [S, num_experts]
        """
        logits = F.linear(x, self.weight, self.bias)

        # optional jitter noise for training
        if self.training and self.config.gate_noise > 0:
            noise = torch.randn_like(logits) * self.config.gate_noise
            logits = logits + noise

        return logits


def topk_softmax_pytorch(
    logits: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Pure PyTorch fallback for topk + softmax routing.

    Args:
        logits: [S, N] gate logits
        k: number of experts to select per token

    Returns:
        expert_indices: [S, K] int64
        expert_weights: [S, K] float32, softmax-normalized
    """
    topk_vals, topk_idx = torch.topk(logits, k, dim=-1)  # [S, K]

    # softmax only over selected experts
    weights = F.softmax(topk_vals.float(), dim=-1)

    return topk_idx, weights


def topk_softmax_iterative(
    logits: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Iterative argmax + mask implementation of TopK, matching
    what the Triton kernel does. Useful for numerical comparison.
    """
    S, N = logits.shape
    device = logits.device

    expert_indices = torch.empty(S, k, dtype=torch.int64, device=device)
    selected_logits = torch.empty(S, k, dtype=torch.float32, device=device)

    masked = logits.float().clone()
    for i in range(k):
        max_vals, max_idx = masked.max(dim=-1)  # [S]
        expert_indices[:, i] = max_idx
        selected_logits[:, i] = max_vals
        # mask out chosen expert
        masked.scatter_(1, max_idx.unsqueeze(1), float("-inf"))

    # softmax over selected
    weights = F.softmax(selected_logits, dim=-1)

    return expert_indices, weights


class GateRouter(nn.Module):
    """
    Full gate + routing module. Combines GateLinear with TopK selection.

    Supports three backends:
    - 'pytorch': standard torch.topk
    - 'iterative': argmax loop (matches triton semantics)
    - 'triton': fused Triton kernel
    """

    def __init__(self, config: MoEConfig, backend: str = "pytorch"):
        super().__init__()
        self.config = config
        self.gate = GateLinear(config)
        self.backend = backend

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            x: [S, D] input tokens

        Returns:
            expert_indices: [S, K]
            expert_weights: [S, K]
            gate_logits: [S, N] (for aux loss computation)
        """
        gate_logits = self.gate(x)  # [S, N]

        if self.backend == "triton" and self.config.use_triton_gate:
            from moe_router.kernels.triton_gate import triton_topk_softmax
            expert_indices, expert_weights = triton_topk_softmax(
                gate_logits, self.config.top_k
            )
        elif self.backend == "iterative":
            expert_indices, expert_weights = topk_softmax_iterative(
                gate_logits, self.config.top_k
            )
        else:
            expert_indices, expert_weights = topk_softmax_pytorch(
                gate_logits, self.config.top_k
            )

        return expert_indices, expert_weights, gate_logits

    def set_backend(self, backend: str):
        assert backend in ("pytorch", "iterative", "triton")
        self.backend = backend


class NoisyTopKGate(nn.Module):
    """
    Noisy top-k gating from the original Switch Transformer / ST-MoE paper.
    Adds tunable Gaussian noise before top-k selection to encourage exploration.
    """

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.gate = GateLinear(config)
        # learnable noise scale per expert
        self.noise_weight = nn.Parameter(
            torch.zeros(config.num_experts, config.hidden_dim)
        )

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.gate(x)  # [S, N]

        if self.training:
            noise_logits = F.linear(x, self.noise_weight)  # [S, N]
            noise = torch.randn_like(logits) * F.softplus(noise_logits)
            logits = logits + noise

        expert_indices, expert_weights = topk_softmax_pytorch(
            logits, self.config.top_k
        )
        return expert_indices, expert_weights, logits
