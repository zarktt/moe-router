"""
Token permutation and unpermutation logic.

Takes expert indices [S, K] and produces the sorted index mappings
needed to reorder tokens so each expert's tokens are contiguous.
Then provides unpermute to scatter results back.
"""
import torch
from typing import Tuple, NamedTuple


class PermuteInfo(NamedTuple):
    """All the index tensors needed for permute/unpermute."""
    sorted_indices: torch.Tensor     # [total_assigned] — src token for each output slot
    expert_offsets: torch.Tensor     # [N+1] — cumulative start positions per expert
    expert_k_indices: torch.Tensor   # [total_assigned] — which k-slot (0..K-1)
    total_assigned: int
    expert_counts: torch.Tensor      # [N] — how many tokens each expert got


def compute_permutation(
    expert_indices: torch.Tensor,  # [S, K]
    num_experts: int,
    capacity: int = -1,
) -> PermuteInfo:
    """
    Compute the permutation ordering from expert assignments.

    This sorts token-expert pairs so that all tokens assigned to expert 0
    come first, then expert 1, etc. Within each expert's block, tokens
    appear in their original order (stable sort).

    Args:
        expert_indices: [S, K] int32, expert assignments per token
        num_experts: N
        capacity: max tokens per expert, -1 for unlimited

    Returns:
        PermuteInfo with all index tensors
    """
    S, K = expert_indices.shape
    device = expert_indices.device

    # flatten to [S*K] pairs
    flat_indices = expert_indices.reshape(-1)  # [S*K]

    # create token index and k-slot index for each entry
    token_ids = torch.arange(S, device=device).unsqueeze(1).expand(S, K).reshape(-1)
    k_slots = torch.arange(K, device=device).unsqueeze(0).expand(S, K).reshape(-1)

    # mask out overflow entries (index == -1)
    valid_mask = flat_indices >= 0
    valid_expert = flat_indices[valid_mask]
    valid_tokens = token_ids[valid_mask]
    valid_k = k_slots[valid_mask]

    # sort by expert index (stable to preserve token order within each expert)
    sort_order = torch.argsort(valid_expert, stable=True)
    sorted_expert = valid_expert[sort_order]
    sorted_tokens = valid_tokens[sort_order]
    sorted_k = valid_k[sort_order]

    # compute expert counts and offsets
    expert_counts = torch.zeros(num_experts, dtype=torch.int32, device=device)
    for e in range(num_experts):
        expert_counts[e] = (sorted_expert == e).sum()

    # apply capacity if set
    if capacity > 0:
        # for each expert, keep at most `capacity` tokens
        keep_mask = torch.ones(len(sorted_expert), dtype=torch.bool, device=device)
        for e in range(num_experts):
            expert_mask = sorted_expert == e
            expert_positions = torch.where(expert_mask)[0]
            if len(expert_positions) > capacity:
                drop = expert_positions[capacity:]
                keep_mask[drop] = False
                expert_counts[e] = capacity

        sorted_expert = sorted_expert[keep_mask]
        sorted_tokens = sorted_tokens[keep_mask]
        sorted_k = sorted_k[keep_mask]

    total_assigned = len(sorted_tokens)

    # compute offsets: cumulative sum of expert_counts, prepend 0
    offsets = torch.zeros(num_experts + 1, dtype=torch.int32, device=device)
    offsets[1:] = torch.cumsum(expert_counts, dim=0)

    return PermuteInfo(
        sorted_indices=sorted_tokens.int(),
        expert_offsets=offsets,
        expert_k_indices=sorted_k.int(),
        total_assigned=total_assigned,
        expert_counts=expert_counts,
    )


def permute_tokens(
    tokens: torch.Tensor,
    perm_info: PermuteInfo,
    use_cuda: bool = False,
) -> torch.Tensor:
    """
    Reorder tokens according to permutation info.

    Args:
        tokens: [S, D]
        perm_info: output of compute_permutation
        use_cuda: use CUDA kernel instead of pytorch indexing

    Returns:
        permuted: [total_assigned, D]
    """
    if use_cuda:
        from moe_router.kernels.permute_ops import token_permute_cuda
        return token_permute_cuda(
            tokens, perm_info.sorted_indices,
            perm_info.expert_offsets, perm_info.total_assigned,
        )

    return tokens[perm_info.sorted_indices.long()]


def unpermute_tokens(
    permuted_output: torch.Tensor,
    perm_info: PermuteInfo,
    expert_weights: torch.Tensor,
    seq_len: int,
    hidden_dim: int,
    use_cuda: bool = False,
) -> torch.Tensor:
    """
    Scatter expert outputs back to original positions with weighted sum.

    Args:
        permuted_output: [total_assigned, D]
        perm_info: permutation info
        expert_weights: [S, K] gate weights
        seq_len: S
        hidden_dim: D
        use_cuda: use CUDA kernel

    Returns:
        output: [S, D]
    """
    if use_cuda:
        from moe_router.kernels.permute_ops import token_unpermute_cuda
        return token_unpermute_cuda(
            permuted_output, perm_info.sorted_indices,
            expert_weights, perm_info.expert_k_indices,
            seq_len, hidden_dim,
        )

    # pytorch fallback
    output = torch.zeros(
        seq_len, hidden_dim,
        dtype=permuted_output.dtype, device=permuted_output.device,
    )

    idx = perm_info.sorted_indices.long()
    k_idx = perm_info.expert_k_indices.long()

    weights = expert_weights[idx, k_idx].unsqueeze(1)  # [total, 1]
    weighted = permuted_output * weights

    output.scatter_add_(0, idx.unsqueeze(1).expand_as(weighted), weighted)
    return output


def compute_permutation_padded(
    expert_indices: torch.Tensor,
    num_experts: int,
    capacity: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Alternative permutation that pads each expert's token block to a fixed
    capacity. This is less memory-efficient but enables regular-shaped batched
    GEMMs without variable-length slicing.

    Returns:
        padded_indices: [N, capacity] — token indices, -1 for padding
        padded_k_slots: [N, capacity] — k-slot indices
        expert_counts: [N] — actual count before padding
    """
    S, K = expert_indices.shape
    device = expert_indices.device

    padded_indices = torch.full(
        (num_experts, capacity), -1, dtype=torch.int32, device=device
    )
    padded_k_slots = torch.full(
        (num_experts, capacity), -1, dtype=torch.int32, device=device
    )
    expert_counts = torch.zeros(num_experts, dtype=torch.int32, device=device)

    # flatten assignments
    for k in range(K):
        for s in range(S):
            e = expert_indices[s, k].item()
            if e < 0:
                continue
            c = expert_counts[e].item()
            if c < capacity:
                padded_indices[e, c] = s
                padded_k_slots[e, c] = k
                expert_counts[e] += 1

    return padded_indices, padded_k_slots, expert_counts
