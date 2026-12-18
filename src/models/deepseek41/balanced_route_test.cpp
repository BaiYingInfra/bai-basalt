// Six real-width routing slots, including ties, non-ranked weights and different launch boundaries.
#include "models/deepseek41/balanced_route.hpp"
#include "models/deepseek41/kernels/test_util.hpp"

#include <array>
#include <numeric>

using basalt::models::deepseek41::balanced_route;
using namespace dstest;

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return 77;
    constexpr int rows = 4097, k = 6;
    std::vector<int32_t> ids(k * rows);
    std::vector<float> w(k * rows);
    std::mt19937 rng(149);
    for (int i = 0; i < k * rows; ++i) {
        ids[i] = (37 * i) % 384;
        w[i] = (float) (rng() % 1000 + 1);
    }
    const float cases[][6] = {{1,1,1,1,1,1}, {3,7,3,15,11,4}, {1,1,5,5,5,5},
                              {3,3,3,3,5,3}, {0,0,0,0,0,0}, {3,3,5,5,5,5}};
    std::memcpy(w.data(), cases, sizeof cases);
    // Random exact binary fractions keep the 15% boundary unambiguous.
    for (auto& x : w) x /= 2048;
    Dev<int32_t> di(ids);
    Dev<float> dw(w);
    Dev<unsigned long long> h(3);
    const auto reset = [&] {
        di.up(ids);
        dw.up(w);
        check(cudaMemset(h.p, 0, 3 * sizeof(*h.p)), "reset");
    };
    reset();
    balanced_route(di.p, dw.p, rows, h.p, nullptr);
    const auto got = di.down();
    const auto weights = dw.down();
    const auto counts = h.down();
    std::vector<unsigned long long> hist(3);
    double max_abs = 0, max_rel = 0;
    for (int r = 0; r < rows; ++r) {
        const int a = r * k;
        std::array<int, k> order{};
        std::iota(order.begin(), order.end(), a);
        std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return w[x] > w[y]; });
        const double sum = std::accumulate(w.begin() + a, w.begin() + a + k, 0.);
        int keep = 6;
        double kept = sum;
        while (keep > 4 && sum > 0 && 20 * (kept - w[order[keep - 1]]) >= 17 * sum)
            kept -= w[order[--keep]];
        ++hist[keep - 4];
        for (int j = 0; j < k; ++j) {
            const int i = order[j];
            if (got[i] != (j < keep ? ids[i] : -1)) return 1;
            if (keep == 6 && weights[i] != w[i]) return 1;
            if (j >= keep && weights[i] != 0.f) return 1;
            const double ref = j < keep && kept > 0 ? w[i] * sum / kept : 0.;
            const double err = std::abs(weights[i] - ref);
            max_abs = std::max(max_abs, err);
            if (ref > 0) max_rel = std::max(max_rel, err / ref);
            if (!std::isfinite(weights[i]) || err > 2e-7) return 1;
        }
    }
    if (counts != hist || !hist[0] || !hist[1] || !hist[2]) return 1;
    for (int width : {1, 6, 127, 128, 129, 3000}) {
        reset();
        for (int r = 0; r < rows; r += width)
            balanced_route(di.p + k*r, dw.p + k*r, std::min(width, rows - r), h.p, nullptr);
        if (di.down() != got || dw.down() != weights || h.down() != hist) return 1;
    }
    std::printf("balanced: %llu/%llu/%llu max abs %.3g rel %.3g\n", hist[0], hist[1], hist[2], max_abs, max_rel);
    // Time one pass per fresh slice. Each repeat reinitializes inputs outside the event interval.
    for (int width : {1, 6, 3000}) {
        double us = 0;
        cudaEvent_t begin, end;
        check(cudaEventCreate(&begin), "create");
        check(cudaEventCreate(&end), "create");
        for (int i = 0; i < 110; ++i) {
            reset();
            check(cudaEventRecord(begin), "start");
            balanced_route(di.p, dw.p, width, h.p, nullptr);
            check(cudaEventRecord(end), "end");
            check(cudaEventSynchronize(end), "wait");
            float ms;
            check(cudaEventElapsedTime(&ms, begin, end), "elapsed");
            if (i >= 10) us += ms * 10.;
        }
        cudaEventDestroy(begin);
        cudaEventDestroy(end);
        std::printf("balanced: %d rows %.3f us, %.3f GB/s input weights\n", width, us, 24. * width / us / 1000);
    }
}
