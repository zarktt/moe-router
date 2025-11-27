"""
Python wrapper for the CUDA permute/unpermute kernels.

Falls back to pure PyTorch if the CUDA extension isn't compiled.
The CUDA extension is JIT-compiled on first use via torch.utils.cpp_extension.
"""
import os
import torch
from typing import Optional, Tuple

_permute_cuda = None
_compile_attempted = False


def _try_load_cuda_ext():
    """JIT compile the CUDA permute kernels."""
    global _permute_cuda, _compile_attempted
    if _compile_attempted:
        return _permute_cuda
    _compile_attempted = True

    try:
        from torch.utils.cpp_extension import load

        csrc_dir = os.path.join(os.path.dirname(__file__), "csrc")
        _permute_cuda = load(
            name="moe_permute_cuda",
            sources=[os.path.join(csrc_dir, "permute_kernel.cu")],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            verbose=False,
        )
    except Exception as e:
        import warnings
        warnings.warn(
            f"Failed to compile CUDA permute kernels, falling back to PyTorch: {e}",
            RuntimeWarning,
        )
        _permute_cuda = None

    return _permute_cuda


def token_permute_cuda(
    tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    expert_offsets: torch.Tensor,
    total_assigned: int,
) -> torch.Tensor:
    """
    Permute tokens so each expert's assigned tokens are contiguous.

    Args:
        tokens: [S, D] input hidden states
        sorted_indices: [total_assigned] mapping from output position to input token
        expert_offsets: [N+1] cumulative token counts per expert
        total_assigned: number of token-expert assignments (S * K minus overflows)

    Returns:
        permuted: [total_assigned, D]
    """
    ext = _try_load_cuda_ext()
    if ext is not None:
        return ext.token_permute_forward(tokens, sorted_indices, expert_offsets, total_assigned)

    # pytorch fallback
    return tokens[sorted_indices.long()]


def token_unpermute_cuda(
    permuted_output: torch.Tensor,
    sorted_indices: torch.Tensor,
    expert_weights: torch.Tensor,
    expert_k_indices: torch.Tensor,
    seq_len: int,
    hidden_dim: int,
) -> torch.Tensor:
    """
    Unpermute expert outputs back to original positions with weighted sum.

    Args:
        permuted_output: [total_assigned, D] outputs from expert GEMMs
        sorted_indices: [total_assigned] original token indices
        expert_weights: [S, K] gate weights
        expert_k_indices: [total_assigned] which k-slot each entry belongs to
        seq_len: S
        hidden_dim: D

    Returns:
        output: [S, D] reconstructed hidden states
    """
    ext = _try_load_cuda_ext()
    if ext is not None:
        return ext.token_unpermute_forward(
            permuted_output, sorted_indices, expert_weights,
            expert_k_indices, seq_len, hidden_dim,
        )

    # pytorch fallback — scatter + weighted accumulate
    output = torch.zeros(seq_len, hidden_dim, dtype=permuted_output.dtype, device=permuted_output.device)

    orig_idx = sorted_indices.long()  # [total]
    k_idx = expert_k_indices.long()   # [total]

    # gather weights: for each permuted entry, get the gate weight
    weights = expert_weights[orig_idx, k_idx]  # [total]

    # weighted values
    weighted = permuted_output * weights.unsqueeze(1)  # [total, D]

    # scatter add back to original positions
    output.scatter_add_(0, orig_idx.unsqueeze(1).expand_as(weighted), weighted)

    return output
