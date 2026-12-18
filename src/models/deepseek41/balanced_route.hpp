#pragma once

#include <cstdint>

namespace basalt::models::deepseek41 {

// Six router picks per row. Keep the original slots for the weighted sum. The host skips ids of -1.
void balanced_route(int32_t* ids, float* weights, int rows, unsigned long long* counts, void* stream);

}  // namespace basalt::models::deepseek41
