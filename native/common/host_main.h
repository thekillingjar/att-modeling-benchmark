#pragma once
#include "acl/acl.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

inline void CheckAcl(aclError result, const char *op)
{
    if (result != ACL_SUCCESS) {
        const char *detail = aclGetRecentErrMsg();
        const std::string message = std::string(op) + ": " + std::to_string(result);
        throw std::runtime_error(detail == nullptr ? message : message + "\n" + detail);
    }
}

inline void RuntimeStage(const char *stage)
{
    std::fprintf(stderr, "ATT_STAGE=%s\n", stage);
    std::fflush(stderr);
}

struct BenchRuntime {
    int device;
    bool initialized = false;
    aclrtStream stream = nullptr;
    void *buffers[6] = {};
    explicit BenchRuntime(int id) : device(id) {}
    void Init()
    {
        RuntimeStage("aclInit");
        CheckAcl(aclInit(nullptr), "aclInit");
        initialized = true;
        RuntimeStage("aclrtSetDevice");
        CheckAcl(aclrtSetDevice(device), "aclrtSetDevice");
        RuntimeStage("aclrtGetSocName");
        const char *soc = aclrtGetSocName();
        if (soc == nullptr) { throw std::runtime_error("aclrtGetSocName returned null"); }
        const std::string name(soc);
        if (name.compare(0, std::strlen(BENCH_SOC_PREFIX), BENCH_SOC_PREFIX) != 0) {
            throw std::runtime_error("SoC does not match compiled target: " + name);
        }
        std::printf("ATT_DEVICE,%d,%s\n", device, soc);
        std::fflush(stdout);
        RuntimeStage("aclrtCreateStream");
        CheckAcl(aclrtCreateStream(&stream), "aclrtCreateStream");
        RuntimeStage("runtime_ready");
    }
    ~BenchRuntime()
    {
        if (stream) { (void)aclrtSynchronizeStream(stream); }
        for (auto buffer : buffers) { if (buffer) { (void)aclrtFree(buffer); } }
        if (stream) { (void)aclrtDestroyStream(stream); }
        // Each invocation owns a short-lived process. Default device/context resources are
        // reclaimed when it exits; avoid the costly explicit reset on 950.
        RuntimeStage("device_cleanup_deferred_to_process_exit");
        if (initialized) { RuntimeStage("aclFinalize"); (void)aclFinalize(); }
    }
};

inline std::vector<uint8_t> ReadBytes(const std::string &path, uint32_t expected)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file || file.tellg() != static_cast<std::streamoff>(expected)) {
        throw std::runtime_error("input size mismatch: " + path);
    }
    std::vector<uint8_t> bytes(AlignBytes(expected), 0);
    file.seekg(0);
    file.read(reinterpret_cast<char *>(bytes.data()), expected);
    if (!file) { throw std::runtime_error("read failed: " + path); }
    return bytes;
}

int main(int argc, char **argv)
{
    try {
        if (argc != 4) { throw std::runtime_error("usage: att_api_bench input_directory output_directory device"); }
        const std::string input(argv[1]), output(argv[2]);
        const int device = std::stoi(argv[3]);
        if (device < 0) { throw std::runtime_error("invalid device"); }
        auto raw = ReadBytes(input + "/request.bin", sizeof(BenchRequest));
        BenchRequest request;
        std::memcpy(&request, raw.data(), sizeof(request));
#ifdef BENCH_CUBE
        const uint64_t m = request.m, n = request.n, k = request.k;
        if (m == 0 || n == 0 || k == 0 || m > 128 || n > 32 || k > 128 ||
            m % 16 != 0 || n % 16 != 0 || k % 16 != 0 ||
            request.inputBytes[0] != m * k * 2 || request.inputBytes[1] != k * n * 2 ||
            request.outputBytes[0] != m * n * 4 || request.inputBytes[2] != 0 ||
            request.outputBytes[1] != 0 || request.outputBytes[2] != 0 ||
            (request.params[5] != 1 && request.params[5] != 9)) {
            throw std::runtime_error("invalid Cube request: dimensions, tensor bytes or repetition count");
        }
        std::fprintf(stderr, "ATT_CUBE_REQUEST,api=%s,m=%u,n=%u,k=%u,target_repeats=%u\n",
                     BENCH_API_NAME, request.m, request.n, request.k, request.params[5]);
        std::fflush(stderr);
#endif
        uint64_t total = request.params[6];
        for (uint32_t i = 0; i < 3; ++i) {
            if (request.inputBytes[i] > 1024 * 1024 || request.outputBytes[i] > 1024 * 1024) {
                throw std::runtime_error("tensor exceeds benchmark bound");
            }
#ifndef BENCH_INPUTS_IN_GM
            total += AlignBytes(request.inputBytes[i]);
#endif
            total += AlignBytes(request.outputBytes[i]);
        }
#ifndef BENCH_CUBE
        if (total > 160 * 1024) { throw std::runtime_error("UB budget exceeded (32 KiB reserved for runtime)"); }
#endif
        BenchRuntime runtime(device);
        runtime.Init();
        for (uint32_t i = 0; i < 6; ++i) {
            uint32_t size = i < 3 ? request.inputBytes[i] : request.outputBytes[i - 3];
            if (!size) { continue; }
            uint32_t padded = AlignBytes(size);
            CheckAcl(aclrtMalloc(&runtime.buffers[i], padded, ACL_MEM_MALLOC_NORMAL_ONLY), "allocate");
            if (i < 3) {
                auto bytes = ReadBytes(input + "/input_" + std::to_string(i) + ".bin", size);
                CheckAcl(aclrtMemcpy(runtime.buffers[i], padded, bytes.data(), padded, ACL_MEMCPY_HOST_TO_DEVICE), "upload");
            } else {
                CheckAcl(aclrtMemset(runtime.buffers[i], padded, 0xFF, padded), "poison output");
            }
        }
        att_api_kernel<<<1, 0, runtime.stream>>>(
            static_cast<uint8_t *>(runtime.buffers[0]), static_cast<uint8_t *>(runtime.buffers[1]),
            static_cast<uint8_t *>(runtime.buffers[2]), static_cast<uint8_t *>(runtime.buffers[3]),
            static_cast<uint8_t *>(runtime.buffers[4]), static_cast<uint8_t *>(runtime.buffers[5]), request);
        RuntimeStage("kernel_synchronize");
        CheckAcl(aclrtSynchronizeStream(runtime.stream), "kernel synchronize");
        for (uint32_t i = 0; i < 3; ++i) {
            uint32_t size = request.outputBytes[i];
            if (!size) { continue; }
            std::vector<uint8_t> bytes(size);
            CheckAcl(aclrtMemcpy(bytes.data(), size, runtime.buffers[i + 3], size, ACL_MEMCPY_DEVICE_TO_HOST), "download");
            std::ofstream file(output + "/output_" + std::to_string(i) + ".bin", std::ios::binary);
            file.write(reinterpret_cast<char *>(bytes.data()), size);
            if (!file) { throw std::runtime_error("write output failed"); }
        }
        std::printf("RESULT,%s,EXECUTED\n", BENCH_API_NAME);
        std::fflush(stdout);
        return 0; // Python independently verifies every output before accepting profiling.
    } catch (const std::exception &e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}
