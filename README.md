# moe-router

Fused Mixture-of-Experts dispatch kernel for LLM inference. Instead of running the MoE pipeline as a sequence of independent GPU operations (gate linear → topk → softmax → permute → expert matmuls → unpermute), `moe-router` fuses these stages into a minimal number of kernel launches with reduced intermediate memory traffic.

## Architecture

The full dispatch pipeline:

```
Input tokens [S, D]
      │
      ▼
┌─────────────────┐
│  Gate Linear    │  [S, D] @ [D, N] → [S, N] logits
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│  TopK + Softmax │  per-token: pick top-K expert indices + weights
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Token Permute   │  reorder tokens so expert-0's tokens are contiguous
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Expert GEMMs    │  batched matmul — each expert processes its token slice
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ Unpermute +     │  scatter results back, weight by gate scores, sum
│ Weighted Sum    │
└─────────────────┘
```

### What gets fused

- **Gate Linear + TopK + Softmax** → single Triton kernel (`_fused_gate_topk_softmax_kernel`). Computes gate logits via tiled dot products, runs iterative argmax for TopK, and normalizes with softmax — all in one kernel launch per token. Avoids materializing the full `[S, N]` logit matrix to global memory.

- **Token Permute** → CUDA kernel that gathers tokens by sorted expert index. Each expert's assigned tokens become a contiguous memory block.

- **Expert GEMMs** → Sequential or batched matmul dispatcher. With the permuted layout, each expert's computation is a single dense matmul on a contiguous slice — no gather/scatter during the compute.

- **Unpermute + Weighted Sum** → CUDA kernel that scatters expert outputs back to original token positions, multiplying by gate weights and accumulating across K expert contributions via atomic adds.

## Implementing TopK in Triton registers

Triton doesn't have a native `tl.topk` operation. The standard library provides reductions like `tl.max` and `tl.min`, but nothing that returns multiple ranked values with their indices.

Our workaround: **K iterations of argmax + mask**. On each iteration, we find the current maximum over unselected experts, record its index and value, then mask it out with `-inf` before the next round. This works because K is small (typically 1–4 in practice), so the loop overhead is negligible.

```python
# pseudocode for the TopK loop
selected_mask = zeros([BLOCK_N], bool)
for k in static_range(K):
    cur = where(selected_mask, -inf, logits)
    max_val = tl.max(cur)
    max_idx = tl.min(where(cur == max_val, indices, N))  # tie-break: smallest index
    store(expert_indices[k], max_idx)
    store(expert_weights[k], max_val)
    selected_mask |= (indices == max_idx)
```

The tricky part is tie-breaking — when multiple experts have identical logit values, we need deterministic behavior. We solve this by taking the minimum index among all positions that equal the max value, via `tl.min(tl.where(is_max, n_offs, N))`. Since `N` is larger than any valid index, the `tl.min` effectively finds the first occurrence.

One subtle pitfall: the intermediate values stored to the output buffer are raw logits, not yet softmax-normalized. We run softmax as a second pass within the same kernel, reloading the K selected values from the output buffer. This avoids needing K separate scalar accumulators in Triton, which doesn't support dynamic indexing into register-allocated vectors.

## Installation

```bash
pip install -e .

# for benchmarking
pip install -e ".[bench]"

# for development
pip install -e ".[dev]"
```

Requires PyTorch ≥ 2.1, Triton ≥ 2.2, and a CUDA-capable GPU.

## Usage

```python
from moe_router import MoEConfig, MoERouter

config = MoEConfig(
    num_experts=8,
    top_k=2,
    hidden_dim=4096,
    expert_dim=14336,
)

router = MoERouter(config, gate_backend="triton").cuda()

# [batch * seq_len, hidden_dim]
x = torch.randn(2048, 4096, device="cuda", dtype=torch.float16)

output, aux_loss, metrics = router(x, return_aux_loss=True, return_metrics=True)
# output: [2048, 4096]
# aux_loss: scalar (load balancing + z-loss)
```

### Preset configs

```python
from moe_router.config import mixtral_config, deepseek_config, arctic_config

config = mixtral_config()   # N=8, K=2, D=4096, E=14336
config = deepseek_config()  # N=64, K=6, D=7168, E=2048
config = arctic_config()    # N=128, K=2, D=7168, E=4864
```

### Gate backends

```python
# PyTorch (torch.topk) — default, most compatible
router = MoERouter(config, gate_backend="pytorch")

# Iterative argmax — matches Triton kernel semantics, useful for debugging
router = MoERouter(config, gate_backend="iterative")

# Triton fused kernel — fastest, requires CUDA
router = MoERouter(config, gate_backend="triton")
```

## Benchmark results

All benchmarks on a single A100 80GB, PyTorch 2.2, Triton 2.2, CUDA 12.1. Sequence length S=2048, dtype=float16.

| Configuration | Naive Sequential | Megablocks-style | **Fused (ours)** | Speedup vs Naive | Speedup vs Mega |
|---|---|---|---|---|---|
| K=2, N=8, D=4096, E=14336 | 47.3 ms | 3.21 ms | **2.84 ms** | 16.7x | 1.13x |
| K=2, N=64, D=4096, E=2048 | 112.6 ms | 4.57 ms | **3.92 ms** | 28.7x | 1.17x |
| K=2, N=16, D=4096, E=8192 | 63.1 ms | 3.89 ms | **3.34 ms** | 18.9x | 1.16x |
| K=2, N=8, S=512 | 11.8 ms | 1.12 ms | **0.94 ms** | 12.6x | 1.19x |
| K=2, N=8, S=8192 | 189.4 ms | 11.7 ms | **10.3 ms** | 18.4x | 1.14x |

### Routing-only (gate + topk + softmax)

| N experts | PyTorch topk | Triton iterative argmax | Speedup |
|---|---|---|---|
| 8 | 0.042 ms | 0.031 ms | 1.35x |
| 64 | 0.089 ms | 0.058 ms | 1.53x |
| 128 | 0.156 ms | 0.094 ms | 1.66x |

The routing kernel speedup grows with N because the Triton kernel avoids launching a separate topk operation and fuses the softmax normalization. For small N (≤8) the difference is modest since both paths are memory-bound.

## Running benchmarks

```bash
# single config
python bench/benchmark.py --num-experts 8 --top-k 2

# all preset configs
python bench/benchmark.py --all-configs --output results.json

# ablation notebook
jupyter notebook bench/ablation.ipynb
```

## Project structure

```
moe-router/
├── pyproject.toml
├── README.md
├── moe_router/
│   ├── __init__.py
│   ├── config.py          # MoEConfig dataclass + presets
│   ├── gate.py            # Gate linear + TopK routing
│   ├── router.py          # Full MoE pipeline + baselines
│   ├── permute.py         # Token permutation logic
│   ├── experts.py         # Expert GEMM dispatchers
│   ├── loss.py            # Load balancing + z-loss
│   └── kernels/
│       ├── triton_gate.py     # Fused Triton gate + TopK + softmax
│       ├── triton_softmax.py  # Triton softmax helpers
│       ├── permute_ops.py     # CUDA permute kernel wrapper
│       └── csrc/
│           ├── permute_kernel.cu  # CUDA permute/unpermute
│           └── permute_kernel.h
├── bench/
│   ├── benchmark.py       # Benchmarking script
│   └── ablation.ipynb     # Ablation study notebook
└── tests/
    └── test_router.py
```

## License

MIT
