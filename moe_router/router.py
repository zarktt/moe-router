"""
MoE Router — top-level module that orchestrates the full dispatch pipeline.

Input tokens [S, D]
    → Gate Linear [S, N] logits
    → TopK + Softmax
    → Token Permute
    → Expert GEMMs
    → Unpermute + Weighted Sum
    → Output [S, D]
"""
import torch
import torch.nn as nn
from typing import Optional, Tuple, Dict

from moe_router.config import MoEConfig
from moe_router.gate import GateRouter
from moe_router.permute import (
    compute_permutation,
    permute_tokens,
    unpermute_tokens,
    PermuteInfo,
)
from moe_router.experts import ExpertDispatcher, BatchedExpertDispatcher
from moe_router.loss import combined_aux_loss


class MoERouter(nn.Module):
    """
    Full Mixture-of-Experts dispatch pipeline.

    Fuses gating, routing, permutation, expert computation, and unpermutation
    into a single forward pass with minimal intermediate materialization.
    """

    def __init__(
        self,
        config: MoEConfig,
        gate_backend: str = "pytorch",
        use_batched_experts: bool = False,
        use_swiglu: bool = True,
    ):
        super().__init__()
        self.config = config
        self.gate_router = GateRouter(config, backend=gate_backend)

        if use_batched_experts:
            self.expert_dispatcher = BatchedExpertDispatcher(config)
        else:
            self.expert_dispatcher = ExpertDispatcher(config, use_swiglu=use_swiglu)

        self._use_cuda_permute = config.use_cuda_permute

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_aux_loss: bool = True,
        return_metrics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[Dict]]:
        """
        Full MoE forward pass.

        Args:
            hidden_states: [S, D] input token representations
            return_aux_loss: compute and return auxiliary load balancing loss
            return_metrics: return detailed routing metrics

        Returns:
            output: [S, D] expert-processed hidden states
            aux_loss: scalar auxiliary loss (or None)
            metrics: dict with routing statistics (or None)
        """
        S, D = hidden_states.shape
        assert D == self.config.hidden_dim, (
            f"hidden_dim mismatch: got {D}, expected {self.config.hidden_dim}"
        )

        # ── 1. Gate + TopK + Softmax ──
        expert_indices, expert_weights, gate_logits = self.gate_router(hidden_states)

        # ── 2. Compute permutation ──
        capacity = self.config.compute_capacity(S)
        perm_info = compute_permutation(
            expert_indices,
            self.config.num_experts,
            capacity=capacity,
        )

        if perm_info.total_assigned == 0:
            # edge case: all tokens overflowed (shouldn't happen normally)
            output = torch.zeros_like(hidden_states)
            aux_loss = torch.tensor(0.0, device=hidden_states.device)
            return output, aux_loss, None

        # ── 3. Permute tokens ──
        permuted = permute_tokens(
            hidden_states, perm_info, use_cuda=self._use_cuda_permute
        )

        # ── 4. Expert GEMMs ──
        expert_output = self.expert_dispatcher(
            permuted, perm_info.expert_offsets, perm_info.expert_counts
        )

        # ── 5. Unpermute + Weighted Sum ──
        output = unpermute_tokens(
            expert_output, perm_info, expert_weights,
            seq_len=S, hidden_dim=D,
            use_cuda=self._use_cuda_permute,
        )

        # ── Aux loss ──
        aux_loss = None
        metrics = None

        if return_aux_loss and self.training:
            aux_loss, loss_dict = combined_aux_loss(
                gate_logits, expert_indices,
                self.config.num_experts, self.config.top_k,
                balance_weight=self.config.aux_loss_weight,
                z_weight=self.config.z_loss_weight,
            )
            if return_metrics:
                metrics = loss_dict

        elif return_metrics:
            _, metrics = combined_aux_loss(
                gate_logits, expert_indices,
                self.config.num_experts, self.config.top_k,
            )

        return output, aux_loss, metrics

    def set_gate_backend(self, backend: str):
        """Switch gate backend at runtime (for benchmarking)."""
        self.gate_router.set_backend(backend)


class MoEBlock(nn.Module):
    """
    Drop-in MoE block with residual connection and optional layer norm.

    Intended to replace a standard FFN block in a transformer:
        x = x + MoEBlock(LayerNorm(x))
    """

    def __init__(
        self,
        config: MoEConfig,
        gate_backend: str = "pytorch",
        use_batched_experts: bool = False,
        pre_norm: bool = True,
    ):
        super().__init__()
        self.config = config
        self.moe = MoERouter(
            config,
            gate_backend=gate_backend,
            use_batched_experts=use_batched_experts,
        )
        self.pre_norm = pre_norm
        if pre_norm:
            self.norm = nn.RMSNorm(config.hidden_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        return_aux_loss: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        residual = hidden_states

        if self.pre_norm:
            hidden_states = self.norm(hidden_states)

        moe_output, aux_loss, _ = self.moe(
            hidden_states, return_aux_loss=return_aux_loss
        )

        output = residual + moe_output
        return output, aux_loss


class NaiveSequentialMoE(nn.Module):
    """
    Naive sequential MoE baseline — no permutation, just loops over tokens
    and dispatches each to its selected experts. Used as a comparison baseline
    in benchmarks.

    This is intentionally slow. It's what you'd write first before optimizing.
    """

    def __init__(self, config: MoEConfig, use_swiglu: bool = True):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_dim, config.num_experts, bias=config.gate_bias)

        expert_cls = lambda: (
            nn.Sequential(
                nn.Linear(config.hidden_dim, config.expert_dim, bias=False),
                nn.SiLU(),
                nn.Linear(config.expert_dim, config.hidden_dim, bias=False),
            )
        )
        self.experts = nn.ModuleList([
            expert_cls() for _ in range(config.num_experts)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        S, D = x.shape
        K = self.config.top_k

        logits = self.gate(x)  # [S, N]
        topk_vals, topk_idx = torch.topk(logits, K, dim=-1)
        weights = torch.softmax(topk_vals.float(), dim=-1)

        output = torch.zeros_like(x)

        # the naive way: loop over each token, each selected expert
        for s in range(S):
            for k in range(K):
                e = topk_idx[s, k].item()
                w = weights[s, k]
                output[s] += w * self.experts[e](x[s:s+1]).squeeze(0)

        return output, None, None


class NaiveBatchedMoE(nn.Module):
    """
    Slightly less naive baseline — groups tokens by expert, runs each expert
    on its batch, then scatters back. No custom kernels, but uses vectorized
    ops instead of per-token loops.
    """

    def __init__(self, config: MoEConfig):
        super().__init__()
        self.config = config
        self.gate = nn.Linear(config.hidden_dim, config.num_experts, bias=config.gate_bias)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(config.hidden_dim, config.expert_dim, bias=False),
                nn.SiLU(),
                nn.Linear(config.expert_dim, config.hidden_dim, bias=False),
            )
            for _ in range(config.num_experts)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, None, None]:
        S, D = x.shape
        K = self.config.top_k

        logits = self.gate(x)
        topk_vals, topk_idx = torch.topk(logits, K, dim=-1)
        weights = torch.softmax(topk_vals.float(), dim=-1)

        output = torch.zeros(S, D, dtype=x.dtype, device=x.device)

        for e in range(self.config.num_experts):
            # find all (token, k) pairs assigned to this expert
            mask = (topk_idx == e)  # [S, K] bool
            if not mask.any():
                continue

            # get token indices
            token_indices = mask.any(dim=1).nonzero(as_tuple=True)[0]
            expert_input = x[token_indices]  # [n_tokens, D]
            expert_output = self.experts[e](expert_input)  # [n_tokens, D]

            # weight by gate scores — sum over k positions for this expert
            for k in range(K):
                k_mask = mask[:, k]
                k_tokens = k_mask.nonzero(as_tuple=True)[0]
                if len(k_tokens) == 0:
                    continue
                w = weights[k_tokens, k].unsqueeze(1)
                # find position in expert_input for each k_token
                # since expert_input is indexed by token_indices, we need mapping
                local_idx = torch.searchsorted(token_indices, k_tokens)
                output[k_tokens] += w * expert_output[local_idx]

        return output, None, None
