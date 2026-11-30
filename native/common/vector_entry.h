#pragma once
#if __NPU_ARCH__ == 3510
#define BENCH_CORE __vector__
#else
#define BENCH_CORE __aicore__
#endif

__global__ BENCH_CORE void att_api_kernel(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                         BenchRequest request)
{
#if __NPU_ARCH__ == 3510
    InitSocState();
#endif
    BenchContext context;
    context.Init(a, b, c, x, y, z, request);
    BenchOperation(context);
    context.Finish();
}
#include "host_main.h"
