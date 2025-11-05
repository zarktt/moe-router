"""
Triton softmax helpers — used standalone or as building blocks.
"""
import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 32}, num_warps=1),
        triton.Config({"BLOCK_N": 64}, num_warps=2),
        triton.Config({"BLOCK_N": 128}, num_warps=4),
        triton.Config({"BLOCK_N": 256}, num_warps=4),
        triton.Config({"BLOCK_N": 512}, num_warps=8),
        triton.Config({"BLOCK_N": 1024}, num_warps=8),
    ],
    key=["N"],
)
@triton.jit
def _softmax_1d_kernel(
    input_ptr,
    output_ptr,
    S,
    N: tl.constexpr,
    stride_is,
    stride_in,
    stride_os,
    stride_on,
    BLOCK_N: tl.constexpr,
):
    """Row-wise softmax. One program per row."""
    pid = tl.program_id(0)
    if pid >= S:
        return

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    x = tl.load(
        input_ptr + pid * stride_is + n_offs * stride_in,
        mask=n_mask,
        other=float("-inf"),
    )

    x_max = tl.max(x, axis=0)
    exp_x = tl.exp(x - x_max)
    exp_x = tl.where(n_mask, exp_x, 0.0)
    sum_exp = tl.sum(exp_x, axis=0)
    out = exp_x / sum_exp

    tl.store(
        output_ptr + pid * stride_os + n_offs * stride_on,
        out,
        mask=n_mask,
    )


def triton_softmax_1d(x: torch.Tensor) -> torch.Tensor:
    """
    Row-wise softmax via Triton.

    Args:
        x: [S, N] float tensor

    Returns:
        [S, N] softmax output
    """
    assert x.is_cuda and x.ndim == 2
    S, N = x.shape
    out = torch.empty_like(x)

    grid = (S,)
    _softmax_1d_kernel[grid](
        x, out, S, N,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
    )
    return out


@triton.jit
def _log_softmax_1d_kernel(
    input_ptr,
    output_ptr,
    S,
    N: tl.constexpr,
    stride_is,
    stride_in,
    stride_os,
    stride_on,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid >= S:
        return

    n_offs = tl.arange(0, BLOCK_N)
    n_mask = n_offs < N

    x = tl.load(
        input_ptr + pid * stride_is + n_offs * stride_in,
        mask=n_mask,
        other=float("-inf"),
    )

    x_max = tl.max(x, axis=0)
    shifted = x - x_max
    exp_x = tl.exp(shifted)
    exp_x = tl.where(n_mask, exp_x, 0.0)
    log_sum = tl.log(tl.sum(exp_x, axis=0))
    out = shifted - log_sum

    tl.store(
        output_ptr + pid * stride_os + n_offs * stride_on,
        out,
        mask=n_mask,
    )


def triton_log_softmax_1d(x: torch.Tensor) -> torch.Tensor:
    assert x.is_cuda and x.ndim == 2
    S, N = x.shape
    out = torch.empty_like(x)

    # manual block size selection (no autotune on this one to keep it simple)
    block_n = triton.next_power_of_2(N)
    block_n = max(block_n, 32)
    grid = (S,)
    _log_softmax_1d_kernel[grid](
        x, out, S, N,
        x.stride(0), x.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_N=block_n,
    )
    return out
