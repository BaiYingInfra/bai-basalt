#include "../../src/models/qwen4exp/serve/warm_prompt.hpp"
#include <cassert>

int main() {
    using basalt::models::qwen4exp::serve::warm_prompt_sizes;
    for (int64_t context : {512, 513, 1024, 4096, 8192, 131072, 1048576}) {
        for (int64_t chunk = 1; chunk <= 65536; ++chunk) {
            const auto [a, b] = warm_prompt_sizes(chunk, context, false);
            const auto [x, y] = warm_prompt_sizes(chunk, context, true);
            assert(a == std::min(chunk + 1, context - 2));
            assert(b == std::min(chunk / 2 + 257, context - 2));
            assert(x > 1 && x <= a && x <= 257);
            assert(y > 1 && y <= b && y <= 129);
            assert(x == a || x == 257);
            assert(y == b || y == 129);
        }
    }
}
