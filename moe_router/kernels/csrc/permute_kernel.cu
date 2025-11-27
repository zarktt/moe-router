#include "permute_kernel.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

// ─── Token Permute ──────────────────────────────────────────────────────
// Gathers tokens according to sorted_indices so that each expert's tokens
// are contiguous in the output buffer.
//
// sorted_indices[i] = source token index for output position i
// Each thread handles one (output_position, dim_chunk) pair.

template <typename scalar_t>
__global__ void token_permute_kernel(
    const scalar_t* __restrict__ tokens,        // [S, D]
    const int32_t*  __restrict__ sorted_indices, // [total]
    scalar_t*       __restrict__ output,         // [total, D]
    int D,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = total * D;
    if (idx >= total_elements) return;

    int out_row = idx / D;
    int d = idx % D;

    int src_row = sorted_indices[out_row];
    output[out_row * D + d] = tokens[src_row * D + d];
}


torch::Tensor token_permute_forward(
    torch::Tensor tokens,
    torch::Tensor sorted_indices,
    torch::Tensor expert_offsets,
    int64_t total_assigned
) {
    TORCH_CHECK(tokens.is_cuda(), "tokens must be on CUDA");
    TORCH_CHECK(sorted_indices.is_cuda(), "sorted_indices must be on CUDA");

    int64_t D = tokens.size(1);
    auto output = torch::empty({total_assigned, D}, tokens.options());

    int64_t total_elements = total_assigned * D;
    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(tokens.scalar_type(), "token_permute", ([&] {
        token_permute_kernel<scalar_t><<<blocks, threads>>>(
            tokens.data_ptr<scalar_t>(),
            sorted_indices.data_ptr<int32_t>(),
            output.data_ptr<scalar_t>(),
            D,
            total_assigned
        );
    }));

    return output;
}


// ─── Token Unpermute + Weighted Sum ─────────────────────────────────────
// Scatters expert outputs back to original token positions, weighted by
// gate scores, and accumulates across the K expert contributions.
//
// For each entry in permuted_output:
//   - sorted_indices tells us which original token it belongs to
//   - expert_k_indices tells us which k-slot (0..K-1) to read the weight from
//   - we atomicAdd the weighted result into the output at the original position

template <typename scalar_t>
__global__ void token_unpermute_kernel(
    const scalar_t* __restrict__ permuted_output,  // [total, D]
    const int32_t*  __restrict__ sorted_indices,    // [total]
    const float*    __restrict__ expert_weights,    // [S, K]
    const int32_t*  __restrict__ expert_k_indices,  // [total]
    scalar_t*       __restrict__ output,            // [S, D]
    int D,
    int K,
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = total * D;
    if (idx >= total_elements) return;

    int perm_row = idx / D;
    int d = idx % D;

    int orig_token = sorted_indices[perm_row];
    int k_slot = expert_k_indices[perm_row];

    float weight = expert_weights[orig_token * K + k_slot];
    scalar_t val = permuted_output[perm_row * D + d];

    // atomic add to handle multiple experts writing to the same token
    atomicAdd(&output[orig_token * D + d], static_cast<scalar_t>(weight * static_cast<float>(val)));
}


// fp16 atomicAdd fallback — not all GPUs support native fp16 atomic
__device__ __forceinline__ void atomicAddHalf(__half* addr, __half val) {
    unsigned int* addr_as_uint = (unsigned int*)((size_t)addr & ~(size_t)2);
    unsigned int old, assumed;
    unsigned short shift = ((size_t)addr & 2) ? 16 : 0;
    old = *addr_as_uint;
    do {
        assumed = old;
        unsigned short old_val = (unsigned short)(old >> shift);
        __half sum = __hadd(*reinterpret_cast<__half*>(&old_val), val);
        unsigned short new_val = *reinterpret_cast<unsigned short*>(&sum);
        unsigned int mask = 0xFFFF << shift;
        unsigned int new_uint = (old & ~mask) | ((unsigned int)new_val << shift);
        old = atomicCAS(addr_as_uint, assumed, new_uint);
    } while (assumed != old);
}


torch::Tensor token_unpermute_forward(
    torch::Tensor permuted_output,
    torch::Tensor sorted_indices,
    torch::Tensor expert_weights,
    torch::Tensor expert_k_indices,
    int64_t seq_len,
    int64_t hidden_dim
) {
    TORCH_CHECK(permuted_output.is_cuda(), "permuted_output must be on CUDA");

    auto output = torch::zeros({seq_len, hidden_dim}, permuted_output.options());

    int64_t total = permuted_output.size(0);
    int64_t D = hidden_dim;
    int K = expert_weights.size(1);

    int64_t total_elements = total * D;
    int threads = 256;
    int blocks = (total_elements + threads - 1) / threads;

    AT_DISPATCH_FLOATING_TYPES_AND_HALF(permuted_output.scalar_type(), "token_unpermute", ([&] {
        token_unpermute_kernel<scalar_t><<<blocks, threads>>>(
            permuted_output.data_ptr<scalar_t>(),
            sorted_indices.data_ptr<int32_t>(),
            expert_weights.data_ptr<float>(),
            expert_k_indices.data_ptr<int32_t>(),
            output.data_ptr<scalar_t>(),
            D,
            K,
            total
        );
    }));

    return output;
}


// ─── pybind registration ────────────────────────────────────────────────

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("token_permute_forward", &token_permute_forward,
          "Permute tokens by sorted expert indices (CUDA)");
    m.def("token_unpermute_forward", &token_unpermute_forward,
          "Unpermute + weighted sum of expert outputs (CUDA)");
}
