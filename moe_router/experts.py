"""
Expert GEMM dispatcher.

Each expert is an independent FFN (two linear layers with activation).
After tokens are permuted so each expert's tokens are contiguous, we
dispatch batched matmuls — one per expert — over the variable-length
token slices.

Two strategies:
1. Sequential loop: simple, works always
2. Grouped GEMM: uses torch._C._nn.grouped_gemm if available (nightly),
   or falls back to padding + batched matmul
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List

from moe_router.config import MoEConfig


class ExpertFFN(nn.Module):
    """Single expert: up-project → activation → down-project."""

    def __init__(self, hidden_dim: int, expert_dim: int):
        super().__init__()
        self.w_up = nn.Linear(hidden_dim, expert_dim, bias=False)
        self.w_down = nn.Linear(expert_dim, hidden_dim, bias=False)
        # some models (llama, mixtral) have a gate projection for SwiGLU
        self.w_gate = nn.Linear(hidden_dim, expert_dim, bias=False)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # SwiGLU: act(gate(x)) * up(x), then down-project
        return self.w_down(self.act(self.w_gate(x)) * self.w_up(x))


class ExpertLinear(nn.Module):
    """
    Single expert as a simple two-layer MLP (no gated activation).
    Lighter weight, used for benchmarking.
    """

    def __init__(self, hidden_dim: int, expert_dim: int):
        super().__init__()
        self.w1 = nn.Linear(hidden_dim, expert_dim, bias=False)
        self.w2 = nn.Linear(expert_dim, hidden_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.relu(self.w1(x)))


class ExpertDispatcher(nn.Module):
    """
    Manages N expert FFNs and dispatches tokens to them.

    The dispatcher takes permuted tokens and expert_offsets, slices out
    each expert's token block, runs the expert FFN, and concatenates
    the results.
    """

    def __init__(self, config: MoEConfig, use_swiglu: bool = True):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts

        expert_cls = ExpertFFN if use_swiglu else ExpertLinear
        self.experts = nn.ModuleList([
            expert_cls(config.hidden_dim, config.expert_dim)
            for _ in range(config.num_experts)
        ])

    def forward(
        self,
        permuted_tokens: torch.Tensor,   # [total_assigned, D]
        expert_offsets: torch.Tensor,     # [N+1]
        expert_counts: torch.Tensor,      # [N]
    ) -> torch.Tensor:
        """
        Run each expert on its token slice.

        Returns:
            expert_outputs: [total_assigned, D]
        """
        return self._dispatch_sequential(permuted_tokens, expert_offsets, expert_counts)

    def _dispatch_sequential(
        self,
        permuted_tokens: torch.Tensor,
        expert_offsets: torch.Tensor,
        expert_counts: torch.Tensor,
    ) -> torch.Tensor:
        """Simple loop over experts. Easy to debug, not great for GPU util."""
        outputs = torch.empty_like(permuted_tokens)
        offsets = expert_offsets.cpu().tolist()

        for e in range(self.num_experts):
            start = offsets[e]
            end = offsets[e + 1]
            if start == end:
                continue
            expert_input = permuted_tokens[start:end]
            outputs[start:end] = self.experts[e](expert_input)

        return outputs


class BatchedExpertDispatcher(nn.Module):
    """
    Batched GEMM expert dispatcher.

    Instead of per-expert parameters in separate nn.Linear modules, we store
    all expert weights in stacked tensors and use torch.bmm or
    torch._foreach operations.

    Weight layout:
        w_gate: [N, D, E]    (gate projection for SwiGLU)
        w_up:   [N, D, E]    (up projection)
        w_down: [N, E, D]    (down projection)
    """

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        N = config.num_experts
        D = config.hidden_dim
        E = config.expert_dim

        self.w_gate = nn.Parameter(torch.empty(N, D, E))
        self.w_up = nn.Parameter(torch.empty(N, D, E))
        self.w_down = nn.Parameter(torch.empty(N, E, D))
        self.act = nn.SiLU()

        self._init_weights()

    def _init_weights(self):
        for w in [self.w_gate, self.w_up, self.w_down]:
            nn.init.kaiming_uniform_(w, a=5**0.5)

    def forward(
        self,
        permuted_tokens: torch.Tensor,  # [total, D]
        expert_offsets: torch.Tensor,    # [N+1]
        expert_counts: torch.Tensor,     # [N]
    ) -> torch.Tensor:
        """
        Dispatch via batched matmul.

        For each expert e with count_e tokens starting at offset_e:
          gate_out = tokens[offset_e:offset_e+count_e] @ w_gate[e]   -> [count_e, E]
          up_out   = tokens[offset_e:offset_e+count_e] @ w_up[e]     -> [count_e, E]
          hidden   = silu(gate_out) * up_out                         -> [count_e, E]
          output   = hidden @ w_down[e]                              -> [count_e, D]
        """
        outputs = torch.empty_like(permuted_tokens)
        offsets = expert_offsets.cpu().tolist()
        counts = expert_counts.cpu().tolist()

        for e in range(self.config.num_experts):
            cnt = counts[e]
            if cnt == 0:
                continue
            start = offsets[e]
            end = start + cnt

            x = permuted_tokens[start:end]  # [cnt, D]
            gate_out = x @ self.w_gate[e]   # [cnt, E]
            up_out = x @ self.w_up[e]       # [cnt, E]
            hidden = self.act(gate_out) * up_out  # SwiGLU
            outputs[start:end] = hidden @ self.w_down[e]  # [cnt, D]

        return outputs

    def forward_padded(
        self,
        permuted_tokens: torch.Tensor,  # [total, D]
        expert_offsets: torch.Tensor,    # [N+1]
        expert_counts: torch.Tensor,     # [N]
    ) -> torch.Tensor:
        """
        Padded batched GEMM — pad each expert's tokens to the max count,
        then use a single torch.bmm call. Wastes some compute on padding
        but better GPU utilization for uniform distributions.
        """
        N = self.config.num_experts
        D = self.config.hidden_dim
        E = self.config.expert_dim
        device = permuted_tokens.device

        max_count = expert_counts.max().item()
        if max_count == 0:
            return torch.zeros_like(permuted_tokens)

        # pad tokens into [N, max_count, D]
        padded_input = torch.zeros(N, max_count, D, dtype=permuted_tokens.dtype, device=device)
        offsets = expert_offsets.cpu().tolist()
        counts = expert_counts.cpu().tolist()

        for e in range(N):
            cnt = counts[e]
            if cnt > 0:
                padded_input[e, :cnt] = permuted_tokens[offsets[e]:offsets[e] + cnt]

        # batched matmul
        gate_out = torch.bmm(padded_input, self.w_gate)  # [N, max_count, E]
        up_out = torch.bmm(padded_input, self.w_up)      # [N, max_count, E]
        hidden = self.act(gate_out) * up_out
        padded_output = torch.bmm(hidden, self.w_down)    # [N, max_count, D]

        # unpad back to [total, D]
        outputs = torch.empty_like(permuted_tokens)
        for e in range(N):
            cnt = counts[e]
            if cnt > 0:
                outputs[offsets[e]:offsets[e] + cnt] = padded_output[e, :cnt]

        return outputs


def grouped_gemm_dispatch(
    permuted_tokens: torch.Tensor,
    expert_offsets: torch.Tensor,
    expert_counts: torch.Tensor,
    weights_list: List[torch.Tensor],
) -> torch.Tensor:
    """
    Try to use torch grouped GEMM (requires nightly or triton grouped gemm).
    This is the optimal path when available — no padding, no loops.

    Falls back to sequential dispatch.
    """
    try:
        # triton grouped gemm via megablocks-style interface
        # this is experimental and may not be available
        from torch._C._nn import grouped_gemm  # type: ignore
        raise ImportError("not yet stable")
    except (ImportError, AttributeError):
        pass

    # fallback: sequential
    outputs = torch.empty_like(permuted_tokens)
    offsets = expert_offsets.cpu().tolist()
    counts = expert_counts.cpu().tolist()

    for e, w in enumerate(weights_list):
        cnt = counts[e]
        if cnt == 0:
            continue
        start = offsets[e]
        end = start + cnt
        outputs[start:end] = permuted_tokens[start:end] @ w

    return outputs
