// Test whether mapping a new, empty KV extent waits for an unrelated CUDA stream.
// The bounded host callback simulates pending work without consuming GPU cycles.
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        std::exit(1);
    }
}

static void CUDART_CB pending(void* arg) {
    auto& phase = *static_cast<std::atomic<int>*>(arg);
    phase.store(1);
    std::this_thread::sleep_for(10ms);
    phase.store(2);
}

int main() {
    using namespace basalt::core;
    if (cudaSetDevice(0) != cudaSuccess || !vmm::supported()) return 77;
    const auto gran = vmm::granularity();
    std::string err;
    KvReservoir pool;
    require(pool.hold(gran, gran, vmm_page_source(), err), "pool");
    KvArena::set_card_reservoir(0, &pool);
    KvArena arena;
    require(arena.open({gran}, 1, 1, err), "open");
    cudaStream_t unrelated;
    require(cudaStreamCreateWithFlags(&unrelated, cudaStreamNonBlocking) == cudaSuccess, "stream");
    for (bool busy : {false, true}) {
        int overlaps = 0;
        std::vector<double> samples;
        for (int i = -2; i < 32; ++i) {
            std::atomic<int> phase{0};
            if (busy) {
                require(cudaLaunchHostFunc(unrelated, pending, &phase) == cudaSuccess, "launch");
                const auto deadline = Clock::now() + 5s;
                while (phase.load() == 0 && Clock::now() < deadline) std::this_thread::yield();
                require(phase.load() == 1, "missed callback start");
            }
            const auto start = Clock::now();
            require(arena.map(1, err), "map");
            const auto stop = Clock::now();
            const bool overlapped = phase.load() == 1;
            require(cudaStreamSynchronize(unrelated) == cudaSuccess, "join");
            if (i >= 0) {
                samples.push_back(std::chrono::duration<double, std::micro>(stop - start).count());
                overlaps += overlapped;
            }
            require(arena.unmap(0, err), "unmap");
        }
        std::sort(samples.begin(), samples.end());
        std::printf("granule=%llu pending_ms=%d cycles=32 map_before_completion=%d median_us=%.2f p95_us=%.2f\n",
                    (unsigned long long) gran, busy ? 10 : 0, overlaps, (samples[15] + samples[16]) / 2, samples[30]);
    }
    KvArena::set_card_reservoir(0, nullptr);
    require(cudaStreamDestroy(unrelated) == cudaSuccess, "cleanup");
}
