// Copyright (c) 2025 Huawei Technologies Co., Ltd.
// Derived from CANN 9.2.0 examples/01_simd_cpp_api/01_utilities/09_log/log.asc.
// Licensed under CANN Open Software License Agreement Version 2.0; see ../../LICENSE.
// All selected movements are consumed by Mmad and validated through the final matrix output.
// Control and repeated-stage runs share all companion work. The runner differences their pipe counters.
#pragma once
#include "kernel_operator.h"
#include "request.h"
#include <cstring>
using namespace AscendC;
#define BENCH_CUBE 1

__global__ __cube__ void att_api_kernel(GM_ADDR a, GM_ADDR b, GM_ADDR unused, GM_ADDR y, GM_ADDR out1, GM_ADDR out2,
                                        BenchRequest r)
{
    InitSocState();
    const uint16_t m = r.m, n = r.n, k = r.k;
    GlobalTensor<half> ag, bg;
    GlobalTensor<float> cg;
    ag.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(a));
    bg.SetGlobalBuffer(reinterpret_cast<__gm__ half *>(b));
    cg.SetGlobalBuffer(reinterpret_cast<__gm__ float *>(y));
#if BENCH_CACHE_POLICY == 0
    ag.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    bg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    cg.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
#else
    // A cache hint is not proof of L2 residency. The run manifest retains this qualification.
    ag.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    bg.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
    cg.SetL2CacheHint(CacheMode::CACHE_MODE_NORMAL);
#endif
    LocalMemAllocator<Hardware::L1> l1;
    LocalMemAllocator<Hardware::L0A> l0a;
    LocalMemAllocator<Hardware::L0B> l0b;
    LocalMemAllocator<Hardware::L0C> l0c;
    auto a1 = l1.Alloc<TPosition::A1,half>(m*k);
    auto b1 = l1.Alloc<TPosition::B1,half>(k*n);
    auto a2 = l0a.Alloc<TPosition::A2,half>(m*k);
    auto b2 = l0b.Alloc<TPosition::B2,half>(k*n);
    auto acc = l0c.Alloc<TPosition::CO1,float>(m*n);
    for (uint32_t rep=0; rep<(BENCH_TARGET_STAGE == 1 ? r.params[5] : 1U); ++rep) {
        DataCopy(a1, ag, Nd2NzParams{1,m,k,0,k,m,1,0});
        PipeBarrier<PIPE_MTE2>();
    }
    DataCopy(b1, bg, Nd2NzParams{1,k,n,0,n,k,1,0});
    SetFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_MTE1>(EVENT_ID0);
#if __NPU_ARCH__ == 2201
    for (uint32_t rep=0; rep<(BENCH_TARGET_STAGE == 2 ? r.params[5] : 1U); ++rep) {
    for (uint32_t i=0; i<m/16; ++i) {
        LoadData(a2[i*k*16], a1[i*256], LoadData2DParams{0,static_cast<uint8_t>(k/16),
                 static_cast<uint16_t>(m/16),0,0,false,0});
    }
    PipeBarrier<PIPE_MTE1>();
    }
    for (uint32_t rep=0; rep<(BENCH_TARGET_STAGE == 3 ? r.params[5] : 1U); ++rep) {
    for (uint32_t i=0; i<k/16; ++i) {
        LoadData(b2[i*n*16], b1[i*256], LoadData2DParams{0,static_cast<uint8_t>(n/16),
                 static_cast<uint16_t>(k/16),0,0,true,0});
    }
    PipeBarrier<PIPE_MTE1>();
    }
#elif __NPU_ARCH__ == 3510
    for (uint32_t rep=0; rep<(BENCH_TARGET_STAGE == 2 ? r.params[5] : 1U); ++rep) {
    LoadData(a2,a1,LoadData2DParamsV2{0,0,static_cast<uint16_t>(m/16),static_cast<uint16_t>(k/16),
             static_cast<uint16_t>(m/16),static_cast<uint16_t>(m/16),false,0});
    PipeBarrier<PIPE_MTE1>();
    }
    for (uint32_t rep=0; rep<(BENCH_TARGET_STAGE == 3 ? r.params[5] : 1U); ++rep) {
    LoadData(b2,b1,LoadData2DParamsV2{0,0,static_cast<uint16_t>(k/16),static_cast<uint16_t>(n/16),
             static_cast<uint16_t>(k/16),static_cast<uint16_t>(n/16),true,0});
    PipeBarrier<PIPE_MTE1>();
    }
#endif
    SetFlag<HardEvent::MTE1_M>(EVENT_ID0);
    WaitFlag<HardEvent::MTE1_M>(EVENT_ID0);
    for (uint32_t rep=0; rep<(BENCH_TARGET_STAGE == 4 ? r.params[5] : 1U); ++rep) {
        Mmad(acc,a2,b2,MmadParams{m,n,k,0,false,true});
        PipeBarrier<PIPE_M>();
    }
    SetFlag<HardEvent::M_FIX>(EVENT_ID0);
    WaitFlag<HardEvent::M_FIX>(EVENT_ID0);
    // FP32 accumulator -> FP32 GM output. Initialize deqScalar as well as all control fields.
    FixpipeParamsV220 fix{n, m, m, n, false, QuantMode_t::NoQuant, 0, 1, 0, 0, 0};
    for (uint32_t rep=0; rep<(BENCH_TARGET_STAGE == 5 ? r.params[5] : 1U); ++rep) {
        Fixpipe(cg,acc,fix);
        PipeBarrier<PIPE_FIX>();
    }
    PipeBarrier<PIPE_ALL>();
}
#include "host_main.h"
