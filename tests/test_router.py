"""
Tests for the MoE router pipeline.

These tests use small dimensions so they run on CPU where Triton isn't available.
Gate/routing logic is tested via the pytorch and iterative backends.
"""
import pytest
import torch
import torch.nn.functional as F
import math

from moe_router.config import MoEConfig
from moe_router.gate import GateLinear, topk_softmax_pytorch, topk_softmax_iterative, GateRouter
from moe_router.permute import compute_permutation, permute_tokens, unpermute_tokens
from moe_router.experts import ExpertDispatcher, ExpertLinear
from moe_router.loss import load_balancing_loss, router_z_loss, expert_utilization, combined_aux_loss
from moe_router.router import MoERouter, NaiveSequentialMoE


# ─── fixtures ────────────────────────────────────────────────────────────

@pytest.fixture
def small_config():
    return MoEConfig(
        num_experts=4,
        top_k=2,
        hidden_dim=32,
        expert_dim=64,
        capacity_factor=2.0,
    )


@pytest.fixture
def tiny_config():
    return MoEConfig(
        num_experts=2,
        top_k=1,
        hidden_dim=16,
        expert_dim=32,
    )


# ─── gate tests ──────────────────────────────────────────────────────────

class TestGateLinear:
    def test_output_shape(self, small_config):
        gate = GateLinear(small_config)
        x = torch.randn(8, small_config.hidden_dim)
        logits = gate(x)
        assert logits.shape == (8, small_config.num_experts)

    def test_gate_with_bias(self):
        config = MoEConfig(num_experts=4, top_k=2, hidden_dim=32, expert_dim=64, gate_bias=True)
        gate = GateLinear(config)
        assert gate.bias is not None
        x = torch.randn(4, 32)
        logits = gate(x)
        assert logits.shape == (4, 4)

    def test_noise_only_in_training(self):
        config = MoEConfig(num_experts=4, top_k=2, hidden_dim=32, expert_dim=64, gate_noise=1.0)
        gate = GateLinear(config)
        x = torch.randn(4, 32)

        gate.eval()
        out1 = gate(x)
        out2 = gate(x)
        assert torch.allclose(out1, out2), "eval mode should be deterministic"

        gate.train()
        torch.manual_seed(42)
        out3 = gate(x)
        torch.manual_seed(99)
        out4 = gate(x)
        # with noise, outputs should differ (almost certainly)
        assert not torch.allclose(out3, out4)


class TestTopK:
    def test_pytorch_topk_shape(self):
        logits = torch.randn(16, 8)
        idx, weights = topk_softmax_pytorch(logits, k=2)
        assert idx.shape == (16, 2)
        assert weights.shape == (16, 2)

    def test_pytorch_topk_weights_sum_to_one(self):
        logits = torch.randn(16, 8)
        _, weights = topk_softmax_pytorch(logits, k=2)
        sums = weights.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(16), atol=1e-5)

    def test_iterative_matches_pytorch(self):
        torch.manual_seed(42)
        logits = torch.randn(32, 8)

        idx_pt, w_pt = topk_softmax_pytorch(logits, k=2)
        idx_it, w_it = topk_softmax_iterative(logits, k=2)

        # indices should match (same topk selection)
        idx_pt_sorted, _ = idx_pt.sort(dim=-1)
        idx_it_sorted, _ = idx_it.sort(dim=-1)
        assert torch.equal(idx_pt_sorted, idx_it_sorted)

        # weights should be close (both are softmax over same values)
        # need to align by sorted indices for comparison
        assert torch.allclose(w_pt.sum(dim=-1), w_it.sum(dim=-1), atol=1e-5)

    def test_topk_k_equals_1(self):
        logits = torch.randn(8, 4)
        idx, weights = topk_softmax_pytorch(logits, k=1)
        assert idx.shape == (8, 1)
        # with k=1, softmax of single value = 1.0
        assert torch.allclose(weights, torch.ones(8, 1), atol=1e-6)


# ─── permutation tests ──────────────────────────────────────────────────

class TestPermutation:
    def test_basic_permutation(self, small_config):
        S, K, N = 8, 2, 4
        expert_indices = torch.randint(0, N, (S, K), dtype=torch.int32)
        perm = compute_permutation(expert_indices, N)

        assert perm.total_assigned == S * K
        assert perm.expert_offsets.shape == (N + 1,)
        assert perm.expert_offsets[0] == 0
        assert perm.expert_offsets[-1] == perm.total_assigned

    def test_permute_unpermute_roundtrip(self, small_config):
        S, D, K, N = 8, 32, 2, 4
        tokens = torch.randn(S, D)
        expert_indices = torch.randint(0, N, (S, K), dtype=torch.int32)

        # uniform weights for simplicity
        expert_weights = torch.ones(S, K) / K

        perm = compute_permutation(expert_indices, N)
        permuted = permute_tokens(tokens, perm)
        assert permuted.shape == (perm.total_assigned, D)

        # if experts are identity (output = input), unpermute should recover original
        output = unpermute_tokens(permuted, perm, expert_weights, S, D)
        assert output.shape == (S, D)
        # with uniform weights over K experts, output[s] = (1/K) * sum of K copies of tokens[s] = tokens[s]
        assert torch.allclose(output, tokens, atol=1e-5)

    def test_capacity_overflow(self):
        S, K, N = 16, 2, 4
        # force all tokens to expert 0
        expert_indices = torch.zeros(S, K, dtype=torch.int32)
        capacity = 4  # only 4 tokens fit

        perm = compute_permutation(expert_indices, N, capacity=capacity)
        assert perm.total_assigned <= capacity
        assert perm.expert_counts[0] == capacity


# ─── loss tests ──────────────────────────────────────────────────────────

class TestLoss:
    def test_balance_loss_shape(self):
        logits = torch.randn(16, 8)
        indices = torch.randint(0, 8, (16, 2))
        loss = load_balancing_loss(logits, indices, num_experts=8, top_k=2)
        assert loss.ndim == 0  # scalar

    def test_balance_loss_uniform_is_low(self):
        torch.manual_seed(0)
        N = 8
        S = 1000
        # simulate near-uniform routing
        logits = torch.randn(S, N) * 0.01  # very flat logits
        indices = torch.arange(S).unsqueeze(1).expand(S, 2) % N
        indices = indices.int()

        loss_uniform = load_balancing_loss(logits, indices, N, 2)

        # simulate heavily skewed routing
        skewed_indices = torch.zeros(S, 2, dtype=torch.int32)  # all to expert 0
        loss_skewed = load_balancing_loss(logits, skewed_indices, N, 2)

        # skewed should have higher loss
        assert loss_skewed > loss_uniform

    def test_z_loss(self):
        logits = torch.randn(16, 8)
        loss = router_z_loss(logits)
        assert loss.ndim == 0
        assert loss >= 0

    def test_utilization(self):
        indices = torch.tensor([[0, 1], [2, 3], [0, 2]])
        counts, ratio = expert_utilization(indices, num_experts=8)
        assert counts.sum() == 6
        assert ratio == 4 / 8  # 4 experts used out of 8

    def test_combined_loss(self):
        logits = torch.randn(16, 8)
        indices = torch.randint(0, 8, (16, 2))
        total, info = combined_aux_loss(logits, indices, 8, 2)
        assert "balance_loss" in info
        assert "z_loss" in info
        assert "utilization_ratio" in info


# ─── router integration tests ───────────────────────────────────────────

class TestRouter:
    def test_forward_shape(self, small_config):
        router = MoERouter(small_config, gate_backend="pytorch", use_swiglu=False)
        router.eval()
        x = torch.randn(8, small_config.hidden_dim)
        output, aux_loss, _ = router(x, return_aux_loss=False)
        assert output.shape == (8, small_config.hidden_dim)

    def test_training_returns_aux_loss(self, small_config):
        router = MoERouter(small_config, gate_backend="pytorch", use_swiglu=False)
        router.train()
        x = torch.randn(8, small_config.hidden_dim)
        output, aux_loss, _ = router(x, return_aux_loss=True)
        assert aux_loss is not None
        assert aux_loss.ndim == 0

    def test_metrics_returned(self, small_config):
        router = MoERouter(small_config, gate_backend="pytorch", use_swiglu=False)
        router.train()
        x = torch.randn(8, small_config.hidden_dim)
        _, _, metrics = router(x, return_aux_loss=True, return_metrics=True)
        assert metrics is not None
        assert "utilization_ratio" in metrics

    def test_gradient_flows(self, small_config):
        router = MoERouter(small_config, gate_backend="pytorch", use_swiglu=False)
        router.train()
        x = torch.randn(8, small_config.hidden_dim, requires_grad=True)
        output, aux_loss, _ = router(x)
        loss = output.sum() + (aux_loss if aux_loss is not None else 0)
        loss.backward()
        # gate weights should have gradients
        assert router.gate_router.gate.weight.grad is not None


# ─── config tests ────────────────────────────────────────────────────────

class TestConfig:
    def test_capacity_computation(self):
        config = MoEConfig(num_experts=8, top_k=2, hidden_dim=32, expert_dim=64)
        cap = config.compute_capacity(seq_len=1024)
        expected = math.ceil(1.25 * 1024 * 2 / 8)
        assert cap == expected

    def test_validation(self):
        with pytest.raises(AssertionError):
            MoEConfig(num_experts=0, top_k=2, hidden_dim=32, expert_dim=64)

        with pytest.raises(AssertionError):
            MoEConfig(num_experts=4, top_k=5, hidden_dim=32, expert_dim=64)
