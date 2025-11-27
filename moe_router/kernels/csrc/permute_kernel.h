#pragma once

#include <torch/extension.h>

// forward declarations
torch::Tensor token_permute_forward(
    torch::Tensor tokens,           // [S, D]
    torch::Tensor sorted_indices,   // [total_assigned]
    torch::Tensor expert_offsets,   // [N+1] — cumulative offsets per expert
    int64_t total_assigned
);

torch::Tensor token_unpermute_forward(
    torch::Tensor permuted_output,  // [total_assigned, D]
    torch::Tensor sorted_indices,   // [total_assigned]
    torch::Tensor expert_weights,   // [S, K]
    torch::Tensor expert_k_indices, // [total_assigned] — which k-slot each entry came from
    int64_t seq_len,
    int64_t hidden_dim
);
