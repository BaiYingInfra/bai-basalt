#pragma once

#include "basalt/core/conversation_cache.hpp"

namespace basalt::core {

// Full segments can be recycled without a plan. A completed prefault plan
// also contains smaller tails. Only count the payload that will be used.
inline size_t untiered_park_credit(ConversationCache& cache, size_t full, size_t estimate,
                                   const std::vector<size_t>* plan, bool& dropped) {
    constexpr size_t segment = ConversationBuffer::segment_bytes;
    const size_t target = std::min(full, estimate / segment);
    auto& pool = cache.segment_pool();
    if (plan) pool.retain_for(*plan);
    else pool.trim(target, /*reclaim_heap=*/false);
    dropped = cache.drop_untiered_park(target * segment);
    return std::min(estimate, plan ? pool.reusable_bytes(*plan) : pool.bytes());
}

}  // namespace basalt::core
