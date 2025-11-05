"""
Triton kernels for fused gate routing.

Two variants:
1. topk_softmax_kernel: takes pre-computed logits [S, N], does TopK + softmax
2. fused_gate_topk_softmax_kernel: takes tokens [S, D] + gate weights [D, N],
   computes gate linear -> TopK -> softmax in a single kernel launch

The TopK is implemented via K iterations of argmax + masking since Triton has
no native tl.topk. Each iteration finds the current max, records it, and masks
it out with -inf before the next iteration.
"""
import torch
import triton
import triton.language as tl
from typing import Tuple, Optional


# ─── TopK + Softmax kernel (logits already computed) ───────────────────────


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 16}, num_warps=1),
        triton.Config({"BLOCK_N": 32}, num_warps=2),
        triton.Config({"BLOCK_N": 64}, num_warps=2),
        triton.Config({"BLOCK_N": 128}, num_warps=4),
        triton.Config({"BLOCK_N": 256}, num_warps=4),
    ],
    key=["N"],
)
@triton.jit
def _topk_softmax_kernel(
    logits_ptr,
    expert_indices_ptr,
    expert_weights_ptr,
    S,
    N: tl.constexpr,
    K: tl.constexpr,
    stride_ls,
    stride_ln,
    stride_eis,
    stride_eik,
    stride_ews,
    stride_ewk,
    BLOCK_N: tl.constexpr,
):
    """
    Per-token TopK via iterative argmax + softmax normalization.

    Each program instance handles one token. We load all N expert logits
    (N is typically small: 8, 16, 64, 128), find the top K via repeated
    argmax-and-mask, then softmax-normalize the K selected weights.
    """
    pid = tl.program_id(0)
    if pid >= S:
        return

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    # load all logits for this token
    logits = tl.load(
        logits_ptr + pid * stride_ls + n_offs * stride_ln,
        mask=n_mask,
        other=float("-inf"),
    )

    NEG_INF = float("-inf")
    masked_logits = logits

    # track which experts we've already picked
    selected_mask = tl.zeros([BLOCK_N], dtype=tl.int1)

    # --- TopK via K rounds of argmax + mask ---
    # we store indices/raw-logits to output memory on each iteration,
    # then re-read them for softmax at the end
    for k in tl.static_range(K):
        # current max over unselected experts
        cur = tl.where(selected_mask, NEG_INF, masked_logits)
        max_val = tl.max(cur, axis=0)

        # find which position(s) equal the max — take the smallest index
        # to break ties deterministically
        is_max = (cur == max_val) & n_mask & ~selected_mask
        max_idx = tl.min(tl.where(is_max, n_offs, N), axis=0)

        # store index and raw logit value
        tl.store(expert_indices_ptr + pid * stride_eis + k * stride_eik, max_idx)
        tl.store(expert_weights_ptr + pid * stride_ews + k * stride_ewk, max_val)

        # mask out this expert for next iteration
        selected_mask = selected_mask | (n_offs == max_idx)

    # --- softmax over the K selected logits ---
    # reload selected values from output buffer
    k_offs = tl.arange(0, K)
    sel_vals = tl.load(
        expert_weights_ptr + pid * stride_ews + k_offs * stride_ewk,
        mask=k_offs < K,
        other=NEG_INF,
    )

    # numerically stable softmax
    max_sel = tl.max(sel_vals, axis=0)
    exp_vals = tl.exp(sel_vals - max_sel)
    sum_exp = tl.sum(exp_vals, axis=0)
    softmax_vals = exp_vals / sum_exp

    # write normalized weights back
    tl.store(
        expert_weights_ptr + pid * stride_ews + k_offs * stride_ewk,
        softmax_vals,
        mask=k_offs < K,
    )


def triton_topk_softmax(
    logits: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Launch the Triton TopK + softmax kernel.

    Args:
        logits: [S, N] float gate logits
        k: number of experts per token

    Returns:
        expert_indices: [S, K] int32
        expert_weights: [S, K] float32
    """
    assert logits.is_cuda, "triton kernel requires CUDA tensors"
    S, N = logits.shape
    assert k <= N

    expert_indices = torch.empty(S, k, dtype=torch.int32, device=logits.device)
    expert_weights = torch.empty(S, k, dtype=torch.float32, device=logits.device)

    grid = (S,)
    _topk_softmax_kernel[grid](
        logits,
        expert_indices,
        expert_weights,
        S,
        N,
        k,
        logits.stride(0),
        logits.stride(1),
        expert_indices.stride(0),
        expert_indices.stride(1),
        expert_weights.stride(0),
        expert_weights.stride(1),
    )

    return expert_indices, expert_weights


# ─── Fully fused gate linear + TopK + softmax ────────────────────────────


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_D": 64, "BLOCK_N": 16}, num_warps=2),
        triton.Config({"BLOCK_D": 128, "BLOCK_N": 32}, num_warps=4),
        triton.Config({"BLOCK_D": 128, "BLOCK_N": 64}, num_warps=4),
        triton.Config({"BLOCK_D": 256, "BLOCK_N": 64}, num_warps=4),
        triton.Config({"BLOCK_D": 256, "BLOCK_N": 128}, num_warps=8),
    ],
    key=["D", "N"],
)
@triton.jit
def _fused_gate_topk_softmax_kernel(
    # inputs
    tokens_ptr,       # [S, D]
    gate_w_ptr,       # [N, D] — stored as [num_experts, hidden_dim]
    gate_b_ptr,       # [N] or nullptr
    # outputs
    expert_indices_ptr,  # [S, K]
    expert_weights_ptr,  # [S, K]
    logits_out_ptr,      # [S, N] optional — saved for aux loss
    # dims
    S, D, N,
    K: tl.constexpr,
    # strides
    stride_ts, stride_td,
    stride_gn, stride_gd,
    stride_eis, stride_eik,
    stride_ews, stride_ewk,
    stride_los, stride_lon,
    # flags
    HAS_BIAS: tl.constexpr,
    SAVE_LOGITS: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Fully fused: gate_linear → TopK → softmax in a single kernel.

    Each program handles one token. It computes logits by tiling over the D
    dimension, then runs the same iterative argmax TopK as above.

    For the gate linear, we compute:
        logits[n] = sum_d( token[d] * gate_w[n, d] ) + bias[n]
    by loading [BLOCK_D] chunks of the token and the corresponding weight
    tile [BLOCK_N, BLOCK_D], doing an outer-product-style accumulation.
    """
    pid = tl.program_id(0)
    if pid >= S:
        return

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    # ── gate linear: accumulate logits [BLOCK_N] ──
    logits = tl.zeros([BLOCK_N], dtype=tl.float32)

    for d_start in range(0, D, BLOCK_D):
        d_offs = d_start + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D

        # token chunk: [BLOCK_D]
        tok = tl.load(
            tokens_ptr + pid * stride_ts + d_offs * stride_td,
            mask=d_mask,
            other=0.0,
        )

        # weight tile: [BLOCK_N, BLOCK_D]
        # gate_w is [N, D], so gate_w[n, d]
        w = tl.load(
            gate_w_ptr + n_offs[:, None] * stride_gn + d_offs[None, :] * stride_gd,
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        # accumulate: logits[n] += sum_d(tok[d] * w[n, d])
        logits += tl.sum(w * tok[None, :], axis=1)

    # add bias if present
    if HAS_BIAS:
        bias = tl.load(gate_b_ptr + n_offs, mask=n_mask, other=0.0)
        logits += bias

    # optionally save full logits for aux loss
    if SAVE_LOGITS:
        tl.store(
            logits_out_ptr + pid * stride_los + n_offs * stride_lon,
            logits,
            mask=n_mask,
        )

    # ── TopK via iterative argmax ──
    NEG_INF = float("-inf")
    selected_mask = tl.zeros([BLOCK_N], dtype=tl.int1)

    for k in tl.static_range(K):
        cur = tl.where(selected_mask, NEG_INF, logits)
        cur = tl.where(n_mask, cur, NEG_INF)
        max_val = tl.max(cur, axis=0)

        is_max = (cur == max_val) & n_mask & ~selected_mask
        max_idx = tl.min(tl.where(is_max, n_offs, N), axis=0)

        tl.store(expert_indices_ptr + pid * stride_eis + k * stride_eik, max_idx)
        tl.store(expert_weights_ptr + pid * stride_ews + k * stride_ewk, max_val)

        selected_mask = selected_mask | (n_offs == max_idx)

    # ── softmax over selected ──
    k_offs = tl.arange(0, K)
    sel_vals = tl.load(
        expert_weights_ptr + pid * stride_ews + k_offs * stride_ewk,
        mask=k_offs < K,
        other=NEG_INF,
    )
    max_sel = tl.max(sel_vals, axis=0)
    exp_vals = tl.exp(sel_vals - max_sel)
    sum_exp = tl.sum(exp_vals, axis=0)
    softmax_vals = exp_vals / sum_exp

    tl.store(
        expert_weights_ptr + pid * stride_ews + k_offs * stride_ewk,
        softmax_vals,
        mask=k_offs < K,
    )


def fused_gate_topk_softmax(
    tokens: torch.Tensor,
    gate_weight: torch.Tensor,
    gate_bias: Optional[torch.Tensor],
    k: int,
    save_logits: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """
    Launch the fully fused gate + TopK + softmax kernel.

    Args:
        tokens: [S, D] input hidden states
        gate_weight: [N, D] gate linear weight
        gate_bias: [N] or None
        k: top-k experts per token
        save_logits: whether to output full logits (needed for aux loss)

    Returns:
        expert_indices: [S, K] int32
        expert_weights: [S, K] float32
        gate_logits: [S, N] float32 or None
    """
    assert tokens.is_cuda
    S, D = tokens.shape
    N = gate_weight.shape[0]
    assert gate_weight.shape[1] == D

    expert_indices = torch.empty(S, k, dtype=torch.int32, device=tokens.device)
    expert_weights = torch.empty(S, k, dtype=torch.float32, device=tokens.device)

    if save_logits:
        gate_logits = torch.empty(S, N, dtype=torch.float32, device=tokens.device)
    else:
        # still need a valid pointer for triton, allocate dummy
        gate_logits = torch.empty(1, 1, dtype=torch.float32, device=tokens.device)

    has_bias = gate_bias is not None
    if not has_bias:
        gate_bias = torch.empty(1, dtype=torch.float32, device=tokens.device)

    grid = (S,)
    _fused_gate_topk_softmax_kernel[grid](
        tokens,
        gate_weight,
        gate_bias,
        expert_indices,
        expert_weights,
        gate_logits,
        S, D, N,
        k,
        tokens.stride(0), tokens.stride(1),
        gate_weight.stride(0), gate_weight.stride(1),
        expert_indices.stride(0), expert_indices.stride(1),
        expert_weights.stride(0), expert_weights.stride(1),
        gate_logits.stride(0), gate_logits.stride(1),
        HAS_BIAS=has_bias,
        SAVE_LOGITS=save_logits,
    )

    return expert_indices, expert_weights, gate_logits if save_logits else None


# ─── Gate + TopK + Softmax with capacity overflow ────────────────────────


@triton.jit
def _topk_softmax_with_capacity_kernel(
    logits_ptr,
    expert_indices_ptr,
    expert_weights_ptr,
    expert_counts_ptr,      # [N] atomically incremented
    overflow_mask_ptr,       # [S, K] — 1 if token was dropped
    S,
    N: tl.constexpr,
    K: tl.constexpr,
    capacity,               # max tokens per expert
    stride_ls, stride_ln,
    stride_eis, stride_eik,
    stride_ews, stride_ewk,
    stride_oms, stride_omk,
    BLOCK_N: tl.constexpr,
):
    """
    Same as _topk_softmax_kernel but with expert capacity enforcement.
    Uses atomic adds on expert_counts to track how many tokens each expert
    has been assigned. If an expert is full, the token-expert pair is masked
    out (weight set to 0, index set to -1).
    """
    pid = tl.program_id(0)
    if pid >= S:
        return

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    logits = tl.load(
        logits_ptr + pid * stride_ls + n_offs * stride_ln,
        mask=n_mask,
        other=float("-inf"),
    )

    NEG_INF = float("-inf")
    selected_mask = tl.zeros([BLOCK_N], dtype=tl.int1)

    for k in tl.static_range(K):
        cur = tl.where(selected_mask, NEG_INF, logits)
        cur = tl.where(n_mask, cur, NEG_INF)
        max_val = tl.max(cur, axis=0)

        is_max = (cur == max_val) & n_mask & ~selected_mask
        max_idx = tl.min(tl.where(is_max, n_offs, N), axis=0)

        # try to claim a slot for this expert
        # atomic add returns the old count
        old_count = tl.atomic_add(expert_counts_ptr + max_idx, 1)
        is_overflow = old_count >= capacity

        if is_overflow:
            # expert is full — mark overflow, set weight=0, index=-1
            tl.store(expert_indices_ptr + pid * stride_eis + k * stride_eik, -1)
            tl.store(expert_weights_ptr + pid * stride_ews + k * stride_ewk, 0.0)
            tl.store(overflow_mask_ptr + pid * stride_oms + k * stride_omk, 1)
        else:
            tl.store(expert_indices_ptr + pid * stride_eis + k * stride_eik, max_idx)
            tl.store(expert_weights_ptr + pid * stride_ews + k * stride_ewk, max_val)
            tl.store(overflow_mask_ptr + pid * stride_oms + k * stride_omk, 0)

        selected_mask = selected_mask | (n_offs == max_idx)

    # softmax normalization — only over non-overflowed entries
    k_offs = tl.arange(0, K)
    sel_vals = tl.load(
        expert_weights_ptr + pid * stride_ews + k_offs * stride_ewk,
        mask=k_offs < K,
        other=0.0,
    )
    overflow = tl.load(
        overflow_mask_ptr + pid * stride_oms + k_offs * stride_omk,
        mask=k_offs < K,
        other=1,  # treat out-of-range as overflow
    )

    # mask out overflow entries for softmax
    sel_for_softmax = tl.where(overflow == 0, sel_vals, NEG_INF)
    max_sel = tl.max(sel_for_softmax, axis=0)

    # guard against all-overflow (max_sel would be -inf)
    safe_max = tl.where(max_sel == NEG_INF, 0.0, max_sel)
    exp_vals = tl.exp(sel_for_softmax - safe_max)
    exp_vals = tl.where(overflow == 0, exp_vals, 0.0)
    sum_exp = tl.sum(exp_vals, axis=0) + 1e-8  # epsilon for stability

    softmax_vals = exp_vals / sum_exp

    tl.store(
        expert_weights_ptr + pid * stride_ews + k_offs * stride_ewk,
        softmax_vals,
        mask=k_offs < K,
    )


def triton_topk_softmax_with_capacity(
    logits: torch.Tensor,
    k: int,
    capacity: int,
    num_experts: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    TopK + softmax with capacity overflow handling.

    Returns:
        expert_indices: [S, K] int32 (-1 for overflow)
        expert_weights: [S, K] float32 (0 for overflow)
        overflow_mask: [S, K] int32 (1 where overflow occurred)
        expert_counts: [N] int32 final assignment counts
    """
    assert logits.is_cuda
    S, N = logits.shape
    assert N == num_experts

    expert_indices = torch.empty(S, k, dtype=torch.int32, device=logits.device)
    expert_weights = torch.empty(S, k, dtype=torch.float32, device=logits.device)
    overflow_mask = torch.zeros(S, k, dtype=torch.int32, device=logits.device)
    expert_counts = torch.zeros(N, dtype=torch.int32, device=logits.device)

    grid = (S,)
    # pick a reasonable BLOCK_N
    block_n = triton.next_power_of_2(N)
    block_n = max(block_n, 16)

    _topk_softmax_with_capacity_kernel[grid](
        logits,
        expert_indices,
        expert_weights,
        expert_counts,
        overflow_mask,
        S, N, k,
        capacity,
        logits.stride(0), logits.stride(1),
        expert_indices.stride(0), expert_indices.stride(1),
        expert_weights.stride(0), expert_weights.stride(1),
        overflow_mask.stride(0), overflow_mask.stride(1),
        BLOCK_N=block_n,
    )

    return expert_indices, expert_weights, overflow_mask, expert_counts
