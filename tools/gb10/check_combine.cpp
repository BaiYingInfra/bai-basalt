// Compare the two-launch reference with the integrated FP32 expert combine.
// Use the same weights and gate order for both, including a permuted slot map.
#include "basalt/models/qwen4exp/prefill/kernels.hpp"
#include "basalt/models/qwen4exp/shape.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <type_traits>
#include <vector>

namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(e));
        std::exit(2);
    }
}
std::mt19937 rng(42);
template <class T>
struct Buffer {
    T* dev = nullptr;
    std::vector<T> host;
    explicit Buffer(int n) : host(n) {
        check(cudaMalloc(&dev, bytes()));
        if constexpr (std::is_same_v<T, int32_t>) {
            std::iota(host.begin(), host.end(), 0);
            std::shuffle(host.begin(), host.end(), rng);
        } else if constexpr (!std::is_same_v<T, uint8_t>) {
            for (auto& v : host) {
                const float f = std::uniform_real_distribution<float>(-1.f, 1.f)(rng);
                if constexpr (std::is_same_v<T, float>) v = f;
                else v = (uint16_t) (std::bit_cast<uint32_t>(f) >> 16);
            }
        }
        reset();
    }
    size_t bytes() const { return host.size() * sizeof(T); }
    void reset() { check(cudaMemcpy(dev, host.data(), bytes(), cudaMemcpyHostToDevice)); }
    std::vector<T> read() {
        auto out = host;
        check(cudaMemcpy(out.data(), dev, bytes(), cudaMemcpyDeviceToHost));
        return out;
    }
    ~Buffer() { cudaFree(dev); }
};

void compare(int n, int k, int t) {
    using namespace basalt::prefill;
    const int d = n * 4;
    Buffer<float> rows(t*k*n), weights(t*k), gate(t), inj(t*4), norm(d), scale(t*4);
    Buffer<uint16_t> shared(t*n), bo(t*n), residual(t*d), wi(4*d), result(t*d);
    Buffer<int32_t> slot(t*k);
    HcCombine cb{nullptr, slot.dev, weights.dev, shared.dev, gate.dev, k, rows.dev};
    auto run = [&](bool fused) {
        if (!fused) moe_combine(rows.dev, slot.dev, weights.dev, shared.dev, gate.dev, bo.dev, t, k, nullptr);
        hc_read(residual.dev, fused ? nullptr : bo.dev, inj.dev, norm.dev, wi.dev, 1e-6f, scale.dev,
                result.dev, nullptr, nullptr, t, nullptr, fused ? &cb : nullptr);
    };
    run(false);
    const auto r = residual.read(), y = result.read();
    const auto a = scale.read(), b = inj.read();
    residual.reset();
    inj.reset();
    run(true);
    if (r != residual.read() || y != result.read() || a != scale.read() || b != inj.read()) {
        std::fprintf(stderr, "mismatch n=%d k=%d t=%d\n", n, k, t);
        std::exit(1);
    }
    std::printf("match n=%d k=%d t=%d", n, k, t);
    if (t >= 1024) {
        cudaEvent_t begin, end;
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
        for (bool fused : {false, true, true, false}) {
            residual.reset();
            inj.reset();
            run(fused);
            check(cudaEventRecord(begin));
            for (int i = 0; i < 50; ++i) run(fused);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            float ms = 0;
            check(cudaEventElapsedTime(&ms, begin, end));
            std::printf(" %c=%.2fus", fused ? 'B' : 'A', ms * 20);
        }
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
    }
    // Also exercise the encoded activation paths used by real packs.
    // Reuse bo from the reference combine, with identical residual and injection inputs.
    Buffer<uint8_t> codes(t*d);
    Buffer<float> xs(t);
    for (bool fp8 : {false, true}) {
        if (fp8 && n != 2048) continue;
        auto encode = [&](bool fused) {
            residual.reset();
            inj.reset();
            codes.reset();
            xs.reset();
            const auto* input = fused ? nullptr : bo.dev;
            const auto* combine = fused ? &cb : nullptr;
            if (fp8) {
                hc_read_f8(residual.dev, input, inj.dev, norm.dev, wi.dev, 1e-6f, scale.dev,
                           codes.dev, xs.dev, t, nullptr, combine);
            } else {
                hc_read(residual.dev, input, inj.dev, norm.dev, wi.dev, 1e-6f, scale.dev, nullptr,
                        reinterpret_cast<int8_t*>(codes.dev), xs.dev, t, nullptr, combine);
            }
        };
        encode(false);
        const auto expected = codes.read();
        const auto scales = xs.read();
        encode(true);
        if (expected != codes.read() || scales != xs.read() || r != residual.read()
            || a != scale.read() || b != inj.read()) {
            std::fprintf(stderr, "encoded mismatch n=%d k=%d t=%d fp8=%d\n", n, k, t, int(fp8));
            std::exit(1);
        }
        std::printf(" %s=match", fp8 ? "fp8" : "int8");
    }
    std::puts("");
}
}  // namespace

int main() {
    using namespace basalt::models::qwen4exp;
    for (int t : {1, 31, 129, 1024, 3756}) {
        active_shape_index_ref() = kA3bShape;
        compare(2048, 8, t);
        active_shape_index_ref() = kFlashShape;
        compare(2560, 10, t);
    }
}
