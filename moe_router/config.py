from dataclasses import dataclass, field
from typing import Optional
import math


@dataclass
class MoEConfig:
    """Configuration for the MoE router and dispatch pipeline."""

    num_experts: int = 8
    top_k: int = 2
    hidden_dim: int = 4096
    expert_dim: int = 14336  # typical FFN intermediate for llama-style models
    capacity_factor: float = 1.25
    # if an expert gets more than capacity_factor * (S * K / N) tokens, overflow
    # tokens get dropped and zero-weighted in the output

    # gate
    gate_noise: float = 0.0  # jitter noise for load balancing during training
    gate_bias: bool = False

    # loss
    aux_loss_weight: float = 0.01
    z_loss_weight: float = 0.001

    # kernel tuning
    use_triton_gate: bool = True
    use_cuda_permute: bool = True
    # block sizes for triton kernels — autotune picks from these
    triton_block_d: int = 128
    triton_block_n: int = 64

    # expert parallelism (for multi-gpu, not implemented yet)
    expert_parallel_size: int = 1

    @property
    def expert_capacity(self) -> int:
        """Max tokens per expert. Needs seq_len at runtime, so this is a placeholder."""
        # actual capacity computed in forward pass as:
        #   capacity = ceil(capacity_factor * seq_len * top_k / num_experts)
        return -1

    def compute_capacity(self, seq_len: int) -> int:
        raw = self.capacity_factor * seq_len * self.top_k / self.num_experts
        return math.ceil(raw)

    def validate(self):
        assert self.num_experts > 0, "num_experts must be positive"
        assert 1 <= self.top_k <= self.num_experts, (
            f"top_k={self.top_k} must be in [1, {self.num_experts}]"
        )
        assert self.hidden_dim > 0
        assert self.expert_dim > 0
        assert self.capacity_factor > 0

    def __post_init__(self):
        self.validate()


# some common presets
def mixtral_config(hidden_dim: int = 4096, expert_dim: int = 14336) -> MoEConfig:
    return MoEConfig(
        num_experts=8,
        top_k=2,
        hidden_dim=hidden_dim,
        expert_dim=expert_dim,
        capacity_factor=1.25,
    )


def arctic_config(hidden_dim: int = 7168, expert_dim: int = 4864) -> MoEConfig:
    """Snowflake Arctic style — 128 experts, top-2."""
    return MoEConfig(
        num_experts=128,
        top_k=2,
        hidden_dim=hidden_dim,
        expert_dim=expert_dim,
        capacity_factor=1.5,
    )


def deepseek_config(hidden_dim: int = 7168, expert_dim: int = 2048) -> MoEConfig:
    """DeepSeek-V2 style — 64 routed experts + shared expert (shared not modeled here)."""
    return MoEConfig(
        num_experts=64,
        top_k=6,
        hidden_dim=hidden_dim,
        expert_dim=expert_dim,
        capacity_factor=1.5,
    )
