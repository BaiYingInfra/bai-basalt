// tests/core/file_reads_test.cpp - FileReads lands every blob byte for byte, whatever its alignment (no GPU).
#include "basalt/core/file_reads.hpp"

#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef BASALT_TEST_TMPDIR
#define BASALT_TEST_TMPDIR "."
#endif

static int g_fail = 0;
#define CHECK(c)                                                       \
    do {                                                               \
        if (!(c)) {                                                    \
            std::fprintf(stderr, "%s:%d: CHECK(%s)\n", __FILE__, __LINE__, #c); \
            ++g_fail;                                                  \
        }                                                              \
    } while (0)

using basalt::core::FileReads;

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test.bin";
    constexpr size_t kBytes = (9u << 20) + 12345;   // not a multiple of the alignment: the last blob ends mid-page
    std::vector<uint8_t> data(kBytes);
    std::mt19937 rng(7);
    for (uint8_t& b : data) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(path.c_str(), "wb");
        CHECK(f && std::fwrite(data.data(), 1, data.size(), f) == data.size());
        if (f) std::fclose(f);
    }
    const int fd = basalt::platform::open_fd_utf8(path);
    CHECK(fd >= 0);
    std::string err;
    FileReads reads;
    CHECK(reads.open(path, fd, err));
    std::printf("file_reads_test: %s\n", reads.unbuffered() ? "unbuffered" : "through the file cache");

    // blobs at aligned and unaligned offsets, shorter and longer than a piece, one ending at the end of the file
    const uint64_t offs[] = {0, 4096, 1, 4095, 123457, (3u << 20) - 7, kBytes - 2500000, kBytes - 777};
    const uint64_t lens[] = {4096, 1u << 20, 2500001, 10, (1u << 20) + 1, 3333333, 2500000, 777};
    for (int round = 0; round < 3; ++round) {
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        reads.start(blobs);
        CHECK(reads.busy());
        CHECK(reads.wait(err));
        CHECK(!reads.busy());
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);
    }
    // a blob past the end of the file fails the batch, and the next batch works again
    std::vector<uint8_t> past(100);
    reads.start({{kBytes - 50, 100, past.data()}});
    CHECK(!reads.wait(err));
    std::vector<uint8_t> again(5000);
    reads.start({{10, 5000, again.data()}});
    CHECK(reads.wait(err));
    CHECK(std::memcmp(again.data(), data.data() + 10, 5000) == 0);
    CHECK(reads.wait(err));   // nothing out: returns at once

    // Every placement must recover from short reads and return the exact same bytes, even for a
    // partially cached range. Probe support depends on the filesystem.
    for (auto mode : {FileReads::Mode::Direct, FileReads::Mode::Reuse}) {
        FileReads around;
        CHECK(around.open(path, fd, err, mode));
        around.start({{kBytes - 50, 100, past.data()}});
        CHECK(!around.wait(err));
        CHECK(around.cache_hits() == 0);  // a partial range at EOF must never count as a hit
        std::printf("file_reads_test: refills %s\n", around.unbuffered() ? "unbuffered" : "through the file cache");
        std::vector<std::vector<uint8_t>> dst;
        std::vector<FileReads::Blob> blobs;
        for (size_t i = 0; i < sizeof(offs) / sizeof(offs[0]); ++i) dst.emplace_back(lens[i], 0);
        for (size_t i = 0; i < dst.size(); ++i) blobs.push_back({offs[i], lens[i], dst[i].data()});
        around.start(blobs);
        CHECK(around.wait(err));
        CHECK(around.cache_hits() <= blobs.size());
        if (mode == FileReads::Mode::Direct) CHECK(around.cache_hits() == 0);
        for (size_t i = 0; i < dst.size(); ++i) CHECK(std::memcmp(dst[i].data(), data.data() + offs[i], lens[i]) == 0);

        // Vary both alignments and cross the piece boundary. Sentinel bytes on either side
        // must survive even if the direct request had to be rounded out to whole pages.
        std::mt19937 offsets(1214);
        for (int round = 0; round < 32; ++round) {
            const size_t len = 1 + offsets() % ((1u << 20) + 8192);
            const size_t start = offsets() % (data.size() - len + 1);
            const size_t pad = 1 + offsets() % 4096;
            std::vector<uint8_t> output(pad + len + 1, 0x5a);
            around.start({{start, len, output.data() + pad}});
            CHECK(around.wait(err));
            CHECK(output[pad - 1] == 0x5a && output.back() == 0x5a);
            CHECK(std::memcmp(output.data() + pad, data.data() + start, len) == 0);
        }
    }

    // Sector-aligned blobs can start half a page into the file or destination.
    // Exercise the handle directly too, since a cache hit can hide a rejected read.
    {
        using basalt::platform::DirectFile;
        DirectFile file;
        CHECK(file.open(path, err, 2, true));
        const auto unit = file.read_alignment();
        CHECK(unit && DirectFile::alignment() % unit == 0);
        constexpr size_t length = 1u << 20;
        auto* buf = (uint8_t*) DirectFile::alloc_aligned(length + 12288);
        CHECK(buf);
        if (!buf || unit == 0) return 1;
        for (size_t off = unit; off <= 4096; off *= 2) {
            std::memset(buf, 0x5a, length + 12288);
            const size_t count = length + off;
            if (!file.submit(off, buf + off, (uint32_t) count, off, err)) {
                CHECK(false);
                break;
            }
            basalt::platform::Completion done{};
            CHECK(file.wait(&done, 1, -1) == 1);
            CHECK(done.ok && done.tag == off && done.bytes == count);
            CHECK(buf[off - 1] == 0x5a && buf[off + count] == 0x5a);
            CHECK(std::memcmp(buf + off, data.data() + off, count) == 0);
        }
        file.close();
        CHECK(file.read_alignment() == DirectFile::alignment());
        DirectFile::free_aligned(buf);
    }

    // the direct path: 4096-aligned offsets, lengths and destinations land in place, no staging copy
    const std::string apath = std::string(BASALT_TEST_TMPDIR) + "/file_reads_test_aligned.bin";
    constexpr size_t kABytes = 6u << 20;   // a whole number of pages: every blob can go direct
    std::vector<uint8_t> adata(kABytes);
    for (uint8_t& b : adata) b = (uint8_t) rng();
    {
        std::FILE* f = std::fopen(apath.c_str(), "wb");
        CHECK(f && std::fwrite(adata.data(), 1, adata.size(), f) == adata.size());
        if (f) std::fclose(f);
    }
    const int afd = basalt::platform::open_fd_utf8(apath);
    CHECK(afd >= 0);
    FileReads areads;
    CHECK(areads.open(apath, afd, err, FileReads::Mode::Direct));   // direct on Windows too
    const uint64_t aoffs[] = {0, 4096, 1u << 20, kABytes - (2u << 20)};
    const uint64_t alens[] = {4096, (1u << 20) + 4096, 2u << 20, 2u << 20};   // multiples of 4096; the last ends at EOF
    std::vector<uint8_t*> adst;
    for (size_t i = 0; i < sizeof(alens) / sizeof(alens[0]); ++i)
        adst.push_back((uint8_t*) basalt::platform::alloc_aligned(alens[i], 4096));
    std::vector<FileReads::Blob> ablobs;
    for (size_t i = 0; i < adst.size(); ++i) ablobs.push_back({aoffs[i], alens[i], adst[i]});
    areads.start(ablobs);
    CHECK(areads.wait(err));
    for (size_t i = 0; i < adst.size(); ++i) {
        CHECK(std::memcmp(adst[i], adata.data() + aoffs[i], alens[i]) == 0);
        basalt::platform::free_aligned(adst[i]);
    }
    // a direct candidate past the end of the file fails the batch, and the next batch works again
    uint8_t* past_al = (uint8_t*) basalt::platform::alloc_aligned(8192, 4096);
    areads.start({{kABytes - 4096, 8192, past_al}});
    CHECK(!areads.wait(err));
    basalt::platform::free_aligned(past_al);
    uint8_t* again_al = (uint8_t*) basalt::platform::alloc_aligned(4096, 4096);
    areads.start({{0, 4096, again_al}});
    CHECK(areads.wait(err));
    CHECK(std::memcmp(again_al, adata.data(), 4096) == 0);
    basalt::platform::free_aligned(again_al);
    // an empty batch completes at once
    areads.start({});
    CHECK(areads.wait(err));

    basalt::platform::close_fd(afd);
    std::remove(apath.c_str());
    basalt::platform::close_fd(fd);
    std::remove(path.c_str());
    if (g_fail) return 1;
    std::printf("file_reads_test: ok\n");
    return 0;
}
