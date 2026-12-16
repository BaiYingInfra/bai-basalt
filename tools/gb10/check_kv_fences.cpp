// GB10/Linux: count device-wide fences around KV mapping with --wrap=cudaDeviceSynchronize.
// Inspect the new bytes from a separate non-blocking stream before any other device fence.
#include "basalt/models/qwen4exp/decode/kv_arena.hpp"
#include "basalt/core/vmm.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static unsigned fences;
extern "C" cudaError_t __real_cudaDeviceSynchronize();
extern "C" cudaError_t __wrap_cudaDeviceSynchronize() {
    ++fences;
    return __real_cudaDeviceSynchronize();
}
static void require(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL %s\n", what);
        std::exit(1);
    }
}

int main() {
    using namespace basalt::core;
    if (cudaSetDevice(0) != cudaSuccess || !vmm::supported()) return 77;
    const uint64_t gran = vmm::granularity();
    const size_t bytes = gran * 2;
    uint8_t* buffer = nullptr;
    cudaStream_t reader;
    require(cudaMallocHost(&buffer, bytes) == cudaSuccess, "readback");
    require(cudaStreamCreateWithFlags(&reader, cudaStreamNonBlocking) == cudaSuccess, "stream");
    for (const bool pooled : {false, true}) {
        std::string err;
        unsigned created = 0, released = 0;
        {
            KvReservoir pool;
            if (pooled) {
                auto source = vmm_page_source();
                source.create = [&, create = source.create](uint64_t n, bool* oom) {
                    ++created;
                    return create(n, oom);
                };
                source.release = [&, release = source.release](unsigned long long h) {
                    ++released;
                    release(h);
                };
                require(pool.hold(bytes, gran, source, err), "pool floor");
                KvArena::set_card_reservoir(0, &pool);
            }
            for (const bool table : {false, true}) {
                KvArena arena;
                require(arena.open({gran}, 2, 1, err), "open");
                if (table) arena.set_contents(0, std::vector<uint8_t>(bytes, 37));
                unsigned count = 0;
                for (unsigned i = 0; i < 32; ++i) {
                    const unsigned before = fences;
                    require(arena.map(2, err), "map");
                    count += fences - before;
                    require(!pooled || (!pool.free_bytes() && pool.owned_bytes() == bytes), "floor charged");
                    require(cudaMemcpyAsync(buffer, arena.array(0), bytes, cudaMemcpyDeviceToHost, reader) == cudaSuccess,
                            "inspect newly mapped range");
                    require(cudaStreamSynchronize(reader) == cudaSuccess, "readback completion");
                    require(std::all_of(buffer, buffer + bytes, [table](uint8_t v) { return v == (table ? 37 : 0); }),
                            "stale or missing data");
                    require(cudaMemsetAsync(arena.array(0), 99, bytes, reader) == cudaSuccess, "dirty both pages");
                    require(arena.unmap(0, err) && !arena.mapped_bytes(), "release");
                    require(!pooled || (pool.free_bytes() == bytes && created == 2 && !released), "floor recycled");
                }
                std::printf("pooled=%d table=%d cycles=32 map_device_fences=%u contents=ok\n", pooled, table, count);
            }
            KvArena::set_card_reservoir(0, nullptr);
        }
        if (pooled) {
            require(released == created, "floor returned to driver");
            std::printf("floor_page_creates=%u floor_page_releases=%u\n", created, released);
        }
    }
    require(cudaStreamDestroy(reader) == cudaSuccess && cudaFreeHost(buffer) == cudaSuccess, "cleanup");
}
