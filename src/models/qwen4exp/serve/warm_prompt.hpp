#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>

namespace basalt::models::qwen4exp::serve {

// Warm two prompt shapes without filling the page cache with synthetic expert reads.
// Each pass reserves its last token. Real requests retain the full prefill chunk.
constexpr std::pair<int64_t, int64_t> warm_prompt_sizes(int64_t chunk, int64_t context, bool mapped_unified_slot) {
    const int64_t cap = context - 2;
    const int64_t first = std::min(chunk + 1, cap);
    const int64_t second = std::min(chunk / 2 + 257, cap);
    if (!mapped_unified_slot) return {first, second};
    return {std::min<int64_t>(first, 257), std::min<int64_t>(second, 129)};
}

}  // namespace basalt::models::qwen4exp::serve
