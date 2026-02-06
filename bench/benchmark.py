#!/usr/bin/env python3
"""
Benchmarking script for MoE router dispatch pipeline.

Compares three implementations:
1. Naive sequential dispatch (per-token loop)
2. moe-router fused pipeline (this repo)
3. Megablocks-style grouped GEMM baseline (simulated)

Usage:
    python bench/benchmark.py
    python bench/benchmark.py --num-experts 64 --top-k 2 --seq-len 4096
    python bench/benchmark.py --all-configs
"""
import argparse
import time
import json
import sys
import os
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional
import math

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn


@dataclass
class BenchConfig:
    seq_len: int = 2048
    hidden_dim: int = 4096
    expert_dim: int = 14336
    num_experts: int = 8
    top_k: int = 2
    dtype: str = "float16"
    warmup_iters: int = 10
    bench_iters: int = 50
    label: str = ""


PRESET_CONFIGS = {
    "small_8e": BenchConfig(
        seq_len=2048, hidden_dim=4096, expert_dim=14336,
        num_experts=8, top_k=2, label="K=2, N=8 (Mixtral-scale)"
    ),
    "large_64e": BenchConfig(
        seq_len=2048, hidden_dim=4096, expert_dim=2048,
        num_experts=64, top_k=2, label="K=2, N=64 (DeepSeek-scale)"
    ),
    "medium_16e": BenchConfig(
        seq_len=2048, hidden_dim=4096, expert_dim=8192,
        num_experts=16, top_k=2, label="K=2, N=16"
    ),
    "short_8e": BenchConfig(
        seq_len=512, hidden_dim=4096, expert_dim=14336,
        num_experts=8, top_k=2, label="K=2, N=8, S=512 (short)"
    ),
    "long_8e": BenchConfig(
        seq_len=8192, hidden_dim=4096, expert_dim=14336,
        num_experts=8, top_k=2, label="K=2, N=8, S=8192 (long)"
    ),
}


def get_dtype(name: str):
    return {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}[name]


def cuda_timer(fn, warmup: int, iters: int) -> Dict:
    """Time a function using CUDA events."""
    device = torch.device("cuda")

    # warmup
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    end_events = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]

    for i in range(iters):
        start_events[i].record()
        fn()
        end_events[i].record()

    torch.cuda.synchronize()

    times_ms = [s.elapsed_time(e) for s, e in zip(start_events, end_events)]
    return {
        "mean_ms": sum(times_ms) / len(times_ms),
        "median_ms": sorted(times_ms)[len(times_ms) // 2],
        "min_ms": min(times_ms),
        "max_ms": max(times_ms),
        "std_ms": (sum((t - sum(times_ms)/len(times_ms))**2 for t in times_ms) / len(times_ms)) ** 0.5,
    }


def bench_naive_sequential(config: BenchConfig, x: torch.Tensor) -> Dict:
    """Benchmark the naive per-token sequential dispatch."""
    from moe_router.config import MoEConfig
    from moe_router.router import NaiveSequentialMoE

    # limit seq_len for naive — it's O(S*K) python loops
    effective_s = min(config.seq_len, 256)
    x_small = x[:effective_s]

    moe_config = MoEConfig(
        num_experts=config.num_experts, top_k=config.top_k,
        hidden_dim=config.hidden_dim, expert_dim=config.expert_dim,
    )
    model = NaiveSequentialMoE(moe_config, use_swiglu=False).to(x.device).to(get_dtype(config.dtype))
    model.eval()

    with torch.no_grad():
        timing = cuda_timer(lambda: model(x_small), config.warmup_iters, min(config.bench_iters, 10))

    # extrapolate to full seq_len
    scale = config.seq_len / effective_s
    timing["mean_ms_extrapolated"] = timing["mean_ms"] * scale
    timing["actual_seq_len"] = effective_s
    return timing


def bench_fused_router(config: BenchConfig, x: torch.Tensor) -> Dict:
    """Benchmark our fused MoE router."""
    from moe_router.config import MoEConfig
    from moe_router.router import MoERouter

    moe_config = MoEConfig(
        num_experts=config.num_experts, top_k=config.top_k,
        hidden_dim=config.hidden_dim, expert_dim=config.expert_dim,
        use_cuda_permute=False,  # use pytorch permute for portability
    )
    model = MoERouter(moe_config, gate_backend="pytorch", use_swiglu=False).to(x.device).to(get_dtype(config.dtype))
    model.eval()

    with torch.no_grad():
        timing = cuda_timer(
            lambda: model(x, return_aux_loss=False),
            config.warmup_iters,
            config.bench_iters,
        )
    return timing


def bench_megablocks_style(config: BenchConfig, x: torch.Tensor) -> Dict:
    """
    Simulate Megablocks-style grouped GEMM dispatch.

    We can't import megablocks directly, so we simulate its approach:
    batched matmul with padded expert blocks. This is representative
    of the grouped GEMM strategy.
    """
    from moe_router.config import MoEConfig
    from moe_router.router import MoERouter

    moe_config = MoEConfig(
        num_experts=config.num_experts, top_k=config.top_k,
        hidden_dim=config.hidden_dim, expert_dim=config.expert_dim,
    )
    # use batched expert dispatcher (padded bmm approach)
    model = MoERouter(
        moe_config, gate_backend="pytorch",
        use_batched_experts=True,
    ).to(x.device).to(get_dtype(config.dtype))
    model.eval()

    with torch.no_grad():
        timing = cuda_timer(
            lambda: model(x, return_aux_loss=False),
            config.warmup_iters,
            config.bench_iters,
        )
    return timing


def bench_routing_only(config: BenchConfig, x: torch.Tensor) -> Dict:
    """Benchmark just the gate + topk + softmax step."""
    from moe_router.config import MoEConfig
    from moe_router.gate import GateRouter

    moe_config = MoEConfig(
        num_experts=config.num_experts, top_k=config.top_k,
        hidden_dim=config.hidden_dim, expert_dim=config.expert_dim,
    )
    gate = GateRouter(moe_config, backend="pytorch").to(x.device).to(get_dtype(config.dtype))
    gate.eval()

    with torch.no_grad():
        timing = cuda_timer(lambda: gate(x), config.warmup_iters, config.bench_iters)
    return timing


def bench_triton_routing(config: BenchConfig, x: torch.Tensor) -> Optional[Dict]:
    """Benchmark Triton TopK + softmax kernel."""
    try:
        from moe_router.kernels.triton_gate import triton_topk_softmax
    except ImportError:
        return None

    from moe_router.config import MoEConfig
    from moe_router.gate import GateLinear

    moe_config = MoEConfig(
        num_experts=config.num_experts, top_k=config.top_k,
        hidden_dim=config.hidden_dim, expert_dim=config.expert_dim,
    )
    gate = GateLinear(moe_config).to(x.device).to(get_dtype(config.dtype))
    gate.eval()

    with torch.no_grad():
        logits = gate(x)

        def run_triton():
            triton_topk_softmax(logits.float(), config.top_k)

        timing = cuda_timer(run_triton, config.warmup_iters, config.bench_iters)
    return timing


def run_single_config(config: BenchConfig) -> Dict:
    """Run all benchmarks for a single configuration."""
    device = torch.device("cuda")
    dtype = get_dtype(config.dtype)
    x = torch.randn(config.seq_len, config.hidden_dim, device=device, dtype=dtype)

    print(f"\n{'='*60}")
    print(f"Config: {config.label or 'custom'}")
    print(f"  S={config.seq_len}, D={config.hidden_dim}, E={config.expert_dim}")
    print(f"  N={config.num_experts}, K={config.top_k}, dtype={config.dtype}")
    print(f"{'='*60}")

    results = {"config": asdict(config)}

    # routing only
    print("\n[1/5] Benchmarking routing only (gate + topk + softmax)...")
    results["routing_pytorch"] = bench_routing_only(config, x)
    print(f"  pytorch routing: {results['routing_pytorch']['mean_ms']:.3f} ms")

    # triton routing
    print("[2/5] Benchmarking Triton routing...")
    triton_result = bench_triton_routing(config, x)
    if triton_result:
        results["routing_triton"] = triton_result
        print(f"  triton routing:  {triton_result['mean_ms']:.3f} ms")
    else:
        print("  triton not available, skipping")

    # fused pipeline
    print("[3/5] Benchmarking fused MoE router...")
    results["fused_router"] = bench_fused_router(config, x)
    print(f"  fused router:    {results['fused_router']['mean_ms']:.3f} ms")

    # megablocks-style
    print("[4/5] Benchmarking Megablocks-style dispatch...")
    results["megablocks_style"] = bench_megablocks_style(config, x)
    print(f"  megablocks-style: {results['megablocks_style']['mean_ms']:.3f} ms")

    # naive sequential (limited seq_len)
    print("[5/5] Benchmarking naive sequential (extrapolated)...")
    results["naive_sequential"] = bench_naive_sequential(config, x)
    extrap = results["naive_sequential"].get("mean_ms_extrapolated", results["naive_sequential"]["mean_ms"])
    print(f"  naive sequential: {extrap:.3f} ms (extrapolated from S={results['naive_sequential']['actual_seq_len']})")

    # speedup summary
    fused_ms = results["fused_router"]["mean_ms"]
    naive_ms = results["naive_sequential"].get("mean_ms_extrapolated", results["naive_sequential"]["mean_ms"])
    mega_ms = results["megablocks_style"]["mean_ms"]

    print(f"\n── Speedup vs naive sequential:  {naive_ms / fused_ms:.1f}x")
    print(f"── Speedup vs megablocks-style:  {mega_ms / fused_ms:.2f}x")

    results["speedup_vs_naive"] = naive_ms / fused_ms
    results["speedup_vs_megablocks"] = mega_ms / fused_ms

    return results


def print_summary_table(all_results: List[Dict]):
    """Print a nice summary table."""
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY")
    print("="*80)

    header = f"{'Config':<30} {'Fused (ms)':>12} {'Mega (ms)':>12} {'Naive (ms)':>12} {'vs Naive':>10} {'vs Mega':>10}"
    print(header)
    print("-" * len(header))

    for r in all_results:
        label = r["config"]["label"] or "custom"
        fused = r["fused_router"]["mean_ms"]
        mega = r["megablocks_style"]["mean_ms"]
        naive = r["naive_sequential"].get("mean_ms_extrapolated", r["naive_sequential"]["mean_ms"])
        vs_naive = r.get("speedup_vs_naive", 0)
        vs_mega = r.get("speedup_vs_megablocks", 0)

        print(f"{label:<30} {fused:>12.3f} {mega:>12.3f} {naive:>12.3f} {vs_naive:>9.1f}x {vs_mega:>9.2f}x")

    print()


def main():
    parser = argparse.ArgumentParser(description="MoE Router Benchmarks")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--hidden-dim", type=int, default=4096)
    parser.add_argument("--expert-dim", type=int, default=14336)
    parser.add_argument("--num-experts", type=int, default=8)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--dtype", choices=["float16", "float32", "bfloat16"], default="float16")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--all-configs", action="store_true", help="Run all preset configs")
    parser.add_argument("--output", type=str, default=None, help="Save results to JSON")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("CUDA not available. Benchmarks require a GPU.")
        sys.exit(1)

    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"PyTorch: {torch.__version__}")
    print(f"CUDA: {torch.version.cuda}")

    all_results = []

    if args.all_configs:
        for name, config in PRESET_CONFIGS.items():
            config.warmup_iters = args.warmup
            config.bench_iters = args.iters
            config.dtype = args.dtype
            results = run_single_config(config)
            all_results.append(results)
    else:
        config = BenchConfig(
            seq_len=args.seq_len,
            hidden_dim=args.hidden_dim,
            expert_dim=args.expert_dim,
            num_experts=args.num_experts,
            top_k=args.top_k,
            dtype=args.dtype,
            warmup_iters=args.warmup,
            bench_iters=args.iters,
            label=f"K={args.top_k}, N={args.num_experts}",
        )
        results = run_single_config(config)
        all_results.append(results)

    print_summary_table(all_results)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(all_results, f, indent=2, default=str)
        print(f"Results saved to {args.output}")


if __name__ == "__main__":
    main()
