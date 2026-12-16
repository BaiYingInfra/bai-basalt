#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace basalt::prefill::detail {

// Pack adjacent file ranges only if the entire run owns distinct slots of
// the same allocation. Keep several independent reads in flight.
template<class Job>
size_t file_run(const Job* jobs, size_t remaining, size_t slots, size_t stride) {
    const auto& first = jobs[0];
    if (first.fd < 0 || !first.bytes || first.bytes > stride) return 1;
    size_t n = 1;
    uint64_t end = first.off;
    while (n < std::min({remaining, slots, size_t{4}})) {
        const auto& next = jobs[n];
        if (jobs[n-1].bytes > UINT64_MAX - end) break;
        end += jobs[n-1].bytes;
        if (next.fd != first.fd || next.off != end || !next.bytes || next.bytes > stride) break;
        ++n;
    }
    return n;
}
}  // namespace basalt::prefill::detail
