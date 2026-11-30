#pragma once
#include "kernel_operator.h"
#include <cstdint>

struct BenchRequest {
    uint32_t count, rows, cols, axis, m, n, k;
    uint32_t inputBytes[3];
    uint32_t outputBytes[3];
    uint32_t params[7];
    float scalars[4];
};
static_assert(sizeof(BenchRequest) == 96, "request wire ABI must be 96 bytes");

ASCENDC_HOST_AICORE inline constexpr uint32_t AlignBytes(uint32_t bytes)
{
    return (bytes + 255U) / 256U * 256U;
}
