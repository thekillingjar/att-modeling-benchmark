#pragma once
#include "kernel_operator.h"
#include "request.h"
#include <type_traits>

using namespace AscendC;
using T = BENCH_INPUT_TYPE;
using O = BENCH_OUTPUT_TYPE;

class BenchContext {
public:
    BenchRequest r;
    TPipe pipe;
    TQue<TPosition::VECIN, 1> iq[3];
    TQue<TPosition::VECOUT, 1> oq[3];
    TBuf<TPosition::VECCALC> scratch;
    LocalTensor<uint8_t> inputs[3], outputs[3], tmp;
    bool inputsAllocated[3] = {false, false, false};
    GlobalTensor<uint8_t> gin[3], gout[3];

    __aicore__ inline void Init(GM_ADDR a, GM_ADDR b, GM_ADDR c, GM_ADDR x, GM_ADDR y, GM_ADDR z,
                                const BenchRequest &request, bool copyInput = true)
    {
        r = request;
        // Bind GM addresses directly: an automatic array of GM_ADDR is not legal on all ASC targets.
        if (r.inputBytes[0]) { gin[0].SetGlobalBuffer(a, AlignBytes(r.inputBytes[0])); }
        if (r.inputBytes[1]) { gin[1].SetGlobalBuffer(b, AlignBytes(r.inputBytes[1])); }
        if (r.inputBytes[2]) { gin[2].SetGlobalBuffer(c, AlignBytes(r.inputBytes[2])); }
        if (r.outputBytes[0]) { gout[0].SetGlobalBuffer(x, AlignBytes(r.outputBytes[0])); }
        if (r.outputBytes[1]) { gout[1].SetGlobalBuffer(y, AlignBytes(r.outputBytes[1])); }
        if (r.outputBytes[2]) { gout[2].SetGlobalBuffer(z, AlignBytes(r.outputBytes[2])); }
        for (uint32_t i = 0; i < 3; ++i) {
            if (r.inputBytes[i]) {
                uint32_t bytes = AlignBytes(r.inputBytes[i]);
                if (copyInput) {
                    pipe.InitBuffer(iq[i], 1, bytes);
                    inputs[i] = iq[i].AllocTensor<uint8_t>();
                    inputsAllocated[i] = true;
                    DataCopy(inputs[i], gin[i], bytes);
                    iq[i].EnQue(inputs[i]);
                    inputs[i] = iq[i].DeQue<uint8_t>();
                }
            }
            if (r.outputBytes[i]) {
                uint32_t bytes = AlignBytes(r.outputBytes[i]);
                pipe.InitBuffer(oq[i], 1, bytes);
                outputs[i] = oq[i].AllocTensor<uint8_t>();
            }
        }
        pipe.InitBuffer(scratch, r.params[6]);
        tmp = scratch.Get<uint8_t>();
    }

    template <class U> __aicore__ inline LocalTensor<U> In(uint32_t i = 0)
    { return inputs[i].template ReinterpretCast<U>(); }
    template <class U> __aicore__ inline LocalTensor<U> Out(uint32_t i = 0)
    { return outputs[i].template ReinterpretCast<U>(); }

    __aicore__ inline void Finish(bool copyOutput = true)
    {
        PipeBarrier<PIPE_ALL>();
        for (uint32_t i = 0; i < 3; ++i) {
            if (r.outputBytes[i]) {
                if (copyOutput) {
                    oq[i].EnQue(outputs[i]);
                    outputs[i] = oq[i].DeQue<uint8_t>();
                    DataCopy(gout[i], outputs[i], AlignBytes(r.outputBytes[i]));
                }
                oq[i].FreeTensor(outputs[i]);
            }
            if (inputsAllocated[i]) { iq[i].FreeTensor(inputs[i]); }
        }
    }
};
