// Check both the independent and tiled rings across wraps, cancellations,
// variable blob sizes, mixed sources and short reads.
#include "models/qwen4exp/prefill/staging.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>

using basalt::prefill::Stager;
static void check(bool ok) {
    if (!ok) std::abort();
}

int main() {
    constexpr size_t stride = 4096;
    std::mt19937 rng(2241);
    std::vector<uint8_t> source(260 * stride);
    for (auto& byte : source) byte = (uint8_t) rng();
    auto* f = std::tmpfile();
    check(f && std::fwrite(source.data(), 1, source.size(), f) == source.size() && std::fflush(f) == 0);
    int fd = basalt::platform::file_fd(f);
    check(fd >= 0);
    using basalt::prefill::detail::file_run;
    for (int i = 0; i < 10000; ++i) {
        Stager::Job js[4]{};
        uint64_t off = 0;
        for (auto& j : js) {
            j.fd = rng() % 5 == 0 ? -1 : fd;
            j.off = off + (rng() % 7 == 0);
            j.bytes = 1 + rng() % stride;
            off += j.bytes;
        }
        size_t count = 1 + rng() % 4, room = 1 + rng() % 4;
        size_t n = file_run(js, count, room, stride);
        check(1 <= n && n <= std::min(count, room));
        for (size_t k = 1; k < n; ++k)
            check(js[k].fd == fd && js[k-1].fd == fd && js[k].off == js[k-1].off + js[k-1].bytes);
        if (n < std::min(count, room))
            check(js[n].fd != fd || js[n-1].fd != fd || js[n].off != js[n-1].off + js[n-1].bytes);
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) return 77;
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    uint8_t* gpu = nullptr;
    check(cudaMalloc(&gpu, source.size()) == cudaSuccess);
    std::vector<uint8_t> got(source.size());
    for (bool tiled : {false, true}) {
        Stager stage;
        check(stage.init(stride, 4, tiled));
        check((stage.slab != nullptr) == tiled);
        for (int pass = 0; pass < 72; ++pass) {
            const int n = pass < 36 ? 29 + pass : 65 + rng() % 160;
            std::vector<Stager::Job> jobs;
            size_t off = 0;
            for (int j = 0; j < n; ++j) {
                size_t len = 1 + rng() % stride;
                jobs.push_back({source.data() + off, len, j % 13 == 0 ? -1 : fd,
                                off + (j % 23 == 0 ? source.size() : 0)});
                off += len;
            }
            const int take = (pass % 5 == 0) ? rng() % n : n;
            stage.start(std::move(jobs));
            size_t bytes = 0;
            for (int j = 0; j < take; ++j) {
                size_t len = stage.jobs[j].bytes;
                check(cudaMemcpyAsync(gpu + bytes, stage.wait(j), len, cudaMemcpyHostToDevice, stream) == cudaSuccess);
                stage.issued_one(j, stream);
                bytes += len;
            }
            stage.finish();
            check(cudaStreamSynchronize(stream) == cudaSuccess);
            check(cudaMemcpy(got.data(), gpu, bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            check(std::equal(got.begin(), got.begin() + bytes, source.begin()));
        }
    }
    check(cudaFree(gpu) == cudaSuccess && cudaStreamDestroy(stream) == cudaSuccess);
    std::fclose(f);
    std::puts("10000 file runs, 144 CUDA ring generations passed");
}
