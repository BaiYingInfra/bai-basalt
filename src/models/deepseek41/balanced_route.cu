#include "models/deepseek41/balanced_route.hpp"

#include <cuda_runtime.h>

namespace basalt::models::deepseek41 {
namespace {

// Bias can change the selection order. Drop by actual contribution, breaking ties in favour of earlier picks.
__device__ int balance_row(int32_t* ids, float* w) {
    int last = 0, next = 1;
    if (w[1] <= w[0]) { last = 1; next = 0; }
    float total = w[0] + w[1];
    for (int i = 2; i < 6; ++i) {
        total += w[i];
        if (w[i] <= w[last]) {
            next = last;
            last = i;
        } else if (w[i] <= w[next]) {
            next = i;
        }
    }
    const float budget = 0.15f * total;
    if (!(total > 0.f) || !isfinite(total) || w[last] < 0.f || w[last] > budget) return 6;
    const bool two = w[last] + w[next] <= budget;
    const float scale = total / (total - (two ? w[last] + w[next] : w[last]));
    for (int i = 0; i < 6; ++i) {
        if (i == last || (two && i == next)) {
            ids[i] = -1;
            w[i] = 0.f;
        } else {
            w[i] *= scale;
        }
    }
    return two ? 4 : 5;
}

__global__ void balance_kernel(int32_t* ids, float* weights, int rows, unsigned long long* counts) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r < rows) atomicAdd(counts + (balance_row(ids + 6 * r, weights + 6 * r) - 4), 1ull);
}

}  // namespace

void balanced_route(int32_t* ids, float* weights, int rows, unsigned long long* counts, void* stream) {
    if (rows > 0) balance_kernel<<<(rows + 127) / 128, 128, 0, (cudaStream_t) stream>>>(ids, weights, rows, counts);
}

}  // namespace basalt::models::deepseek41
