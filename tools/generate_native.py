#!/usr/bin/env python3
"""Emit inspectable per-API AscendC sources, each containing a real API invocation."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
BODIES = {}

def add(name, body, headers=''):
    BODIES[name] = (body, headers)


def branch(new, old):
    if not old:
        return '#if __NPU_ARCH__ == 3510\n' + new + '\n#endif'
    return '#if __NPU_ARCH__ == 3510\n' + new + '\n#else\n' + old + '\n#endif'


def vendor(name):
    return branch(f'#include "v35/{name}.h"', f'#include "v1/{name}.h"')


for name in ['Abs','Exp','Ln','Sqrt','Rsqrt','Reciprocal','Relu']:
    add(name, f'AscendC::{name}(x.Out<T>(), x.In<T>(), x.r.count);')
for name in ['Add','Sub','Mul','Div']:
    add(name, f'AscendC::{name}(x.Out<T>(), x.In<T>(), x.In<T>(1), x.r.count);')
for name, call in [('Maximum','Max'),('Minimum','Min')]:
    add(name, f'AscendC::{call}(x.Out<T>(), x.In<T>(), x.In<T>(1), x.r.count);')
add('Neg', 'AscendC::Muls(x.Out<T>(), x.In<T>(), static_cast<T>(-1), x.r.count);')
add('ZerosLike', 'AscendC::Duplicate(x.Out<T>(), static_cast<T>(0), x.r.count);')
add('LeakyRelu', 'AscendC::LeakyRelu(x.Out<T>(), x.In<T>(), static_cast<T>(x.r.scalars[0]), x.r.count);')
for name, header in [('Erf','math/erf'),('Tanh','math/tanh'),('Sigmoid','activation/sigmoid'),('Gelu','activation/gelu')]:
    add(name, f'AscendC::{name}(x.Out<T>(), x.In<T>(), x.tmp, x.r.count);', f'#include "adv_api/{header}.h"')
add('Pow', 'Pow(x.Out<T>(), x.In<T>(), x.In<T>(1), x.tmp, x.r.count);', '#include "adv_api/math/power.h"\n#include "v1/pow.h"')
add('Sign', 'AscendC::Sign(x.Out<T>(), x.In<T>(), x.tmp, x.r.count);', '#include "adv_api/math/sign.h"')
add('FloorDiv', branch('FloorDivExtend(x.Out<T>(), x.In<T>(), x.In<T>(1), x.r.count);',
                      'FloorDivExtend(x.Out<T>(), x.In<T>(), x.In<T>(1), x.tmp, x.r.count);'), branch('#include "simt_api/cpp/kernel_simt_intf.h"\n#include "v35/floor_div.h"', '#include "adv_api/math/floor.h"\n#include "v1/floor_div.h"'))
add('ClipByValue', branch('ClipByValue(x.Out<T>(), x.In<T>(), static_cast<T>(x.r.scalars[0]), static_cast<T>(x.r.scalars[1]), x.r.count);',
                         'ClipByValue(x.Out<T>(), x.In<T>(), static_cast<T>(x.r.scalars[0]), static_cast<T>(x.r.scalars[1]), x.tmp, x.r.count);'), vendor('clipbyvalue'))
for name, mode in [('Eq','EQ'),('Ne','NE'),('Gt','GT'),('Ge','GE'),('Lt','LT'),('Le','LE')]:
    add(name, branch(f'const uint16_t dims[1] = {{static_cast<uint16_t>(x.r.count)}};\nconst uint16_t strides[1] = {{1}};\nCompareExtend<T,1,CMPMODE::{mode}>(x.Out<uint8_t>(), x.In<T>(), x.In<T>(1), dims, strides, strides);',
                     f'CompareExtend<T,CMPMODE::{mode}>(x.Out<uint8_t>(), x.In<T>(), x.In<T>(1), 1, x.r.count, 1, 1, x.tmp, x.r.inputBytes[1]);'),
        branch('#include "v35/compare.h"', '#include "v1/compare.h"\n#include "v1/compare_v2.h"'))
for name, actual, header, legacy in [('IsInf','IsInf','is_inf','IsInfExtend'),('Isnan','IsNan','is_nan','IsnanExtend'),('IsFinite','IsFinite','is_finite','IsFiniteExtend')]:
    add(name, branch(f'AscendC::{actual}(x.Out<bool>(), x.In<T>(), x.r.count);',
                     f'{legacy}(x.Out<uint8_t>(), x.In<T>(), x.tmp, x.r.count);'),
        branch(f'#include "adv_api/math/{header}.h"', f'#include "v1/{dict(IsInf="is_inf",Isnan="isnan",IsFinite="isfinite")[name]}.h"'))
for name in ['LogicalAnd','LogicalOr']:
    add(name, branch(f'{name}Extend(x.Out<uint8_t>(), x.In<T>(), x.In<T>(1), x.r.count);',
                     f'{name}(x.Out<uint8_t>(), x.In<T>(), x.In<T>(1), x.tmp, x.r.count);'), vendor('logical'))
add('LogicalNot', branch('LogicalNotExtend(x.Out<uint8_t>(), x.In<T>(), x.r.count);',
                        'auto ones = x.tmp.template ReinterpretCast<half>();\nDuplicate(ones, static_cast<half>(1), 128);\nPipeBarrier<PIPE_V>();\nauto work = x.tmp[256];\nLogicalNot(x.Out<T>(), x.In<T>(), ones, work, x.r.count);'), vendor('logical_not'))
add('BitwiseAnd', branch('BitwiseAndExtend(x.Out<T>(), x.In<T>(), x.In<T>(1), x.r.count);',
                        'BitwiseAndExtend(x.Out<T>(), x.In<T>(), x.In<T>(1), x.tmp, x.r.count);'), vendor('bitwise_and'))
for name in ['Where','Select']:
    add(name, branch('WhereExtend(x.Out<T>(), x.In<uint8_t>(), x.In<T>(1), x.In<T>(2), x.r.count);',
                     'Where(x.Out<T>(), x.In<uint8_t>(), x.In<T>(1), x.In<T>(2), x.r.count, x.tmp);'),
        branch('#include "v35/where.h"', '#include "v1/cast.h"\n#include "v1/duplicate.h"\n#include "v1/where.h"'))
add('Cast', branch('const uint32_t dims[1] = {x.r.count}, strides[1] = {1};\nCastExtend(x.Out<O>(), x.In<T>(), dims, strides, strides);',
                   'CastExtend(x.Out<O>(), x.In<T>(), x.tmp, 1, x.r.count, 1, 1, sizeof(O));'),vendor('cast'))
add('Ceil2Int', 'AscendC::Cast(x.Out<int32_t>(), x.In<T>(), RoundMode::CAST_CEIL, x.r.count);')
for name in ['Max','Min','Sum','Mean','Prod','Any','All','ReduceMax','ReduceMin','ReduceSum','ReduceMean','ReduceProd','ReduceAny','ReduceAll']:
    operation = name if name.startswith('Reduce') else 'Reduce'+name
    # Official 9.2.0 AR reduction API, with explicit scratch and compact source layout.
    add(name, f'const uint32_t shape[2] = {{x.r.rows, x.r.cols}};\nAscendC::{operation}<T, Pattern::Reduce::AR>(x.Out<T>(), x.In<T>(), x.tmp, shape, false);', '#include "adv_api/reduce/reduce.h"')
add('Broadcast', '''const uint32_t dst[2] = {x.r.axis == 0 ? x.r.params[0] : x.r.count, x.r.axis == 0 ? x.r.count : x.r.params[0]};
const uint32_t src[2] = {x.r.axis == 0 ? 1U : x.r.count, x.r.axis == 0 ? x.r.count : 1U};
if (x.r.axis == 0) { AscendC::Broadcast<T,2,0>(x.Out<T>(), x.In<T>(), dst, src, x.tmp); }
else { AscendC::Broadcast<T,2,1>(x.Out<T>(), x.In<T>(), dst, src, x.tmp); }''', '#include "adv_api/pad/broadcast.h"')
add('Gather', 'AscendC::Gather(x.Out<T>(), x.In<T>(), x.In<uint32_t>(1), 0U, x.r.count);')
add('Transpose', branch('const RangeType<T> dims[2] = {static_cast<RangeType<T>>(x.r.cols), static_cast<RangeType<T>>(x.r.rows)};\nconst RangeType<T> src[2] = {1, static_cast<RangeType<T>>(x.r.cols)}, dst[2] = {static_cast<RangeType<T>>(x.r.rows),1};\nTransposeExtend<1,2>(x.Out<T>(), x.In<T>(), x.tmp, dims, src, dst);',
                       '// Gather offsets are generated from the 2-D permutation on host.\nAscendC::Gather(x.Out<T>(), x.In<T>(), x.In<uint32_t>(1), 0U, x.r.rows*x.r.cols);'),
    branch('#include "v35/transpose.h"',''))
add('RemovePad', 'RemovePadExtend(x.Out<T>(), x.In<T>(), x.r.params[1], x.r.params[0], x.r.rows);', '#include "v1/removepad.h"')
add('Ub2ub', 'DataCopy(x.Out<uint8_t>(), x.In<uint8_t>(), AlignBytes(x.r.inputBytes[0]));')
add('DropOut', '''DropOutShapeInfo shape;
shape.firstAxis = 1; shape.srcLastAxis = x.r.count; shape.maskLastAxis = x.r.params[0];
AscendC::DropOut<T,false,3>(x.Out<T>(), x.In<T>(), x.In<uint8_t>(1), x.tmp, x.r.scalars[0], shape);''', '#include "adv_api/filter/dropout.h"')
add('FlashSoftmax', '''SoftMaxShapeInfo shape = {x.r.rows, x.r.cols, x.r.rows, x.r.cols};
static constexpr SoftmaxConfig config = {true, 0, 0, SoftmaxMode::SOFTMAX_OUTPUT_WITHOUT_BRC};
auto tiling = SoftMaxFlashV2TilingFunc(shape, sizeof(T), sizeof(float), x.r.params[6], false, false, false, false);
auto unused = x.tmp.template ReinterpretCast<T>();
AscendC::SoftmaxFlashV2<T,false,false,false,false,config>(x.Out<T>(), x.Out<float>(1), x.Out<float>(2),
    x.In<T>(), unused, x.Out<float>(1), x.Out<float>(2), x.tmp, tiling, shape);''', '#include "adv_api/activation/softmaxflashv2.h"')
argheaders = '#include "adv_api/reduce/reduce.h"\n'+branch('#include "v35/argmax.h"', '#include "v1/cast.h"\n#include "v1/compare.h"\n#include "v1/compare_v2.h"\n#include "v1/duplicate.h"\n#include "v1/where.h"\n#include "v1/argmax.h"\n#include "v1/argmax_with_value.h"')
add('ArgMax', 'const uint32_t shape[2] = {x.r.rows, x.r.cols};\nAscendC::ArgMaxExtend<int64_t,T,Pattern::Reduce::AR>(x.Out<int64_t>(), x.In<T>(), x.tmp, shape, false);',argheaders)
add('ArgMaxMultiRPhase1', 'const uint32_t shape[2] = {x.r.rows, x.r.cols};\n'+branch('AscendC::ArgMaxExtend<int64_t,T,Pattern::Reduce::AR>(x.Out<int64_t>(), x.In<T>(), x.tmp, shape, false);\nPipeBarrier<PIPE_ALL>();\nfor (uint32_t row=0; row<x.r.rows; ++row) { x.Out<T>(1).SetValue(row, x.In<T>().GetValue(row*x.r.cols+x.Out<int64_t>().GetValue(row))); }',
    'AscendC::ArgMaxWithValueExtend<int64_t,T,Pattern::Reduce::AR>(x.Out<int64_t>(), x.Out<T>(1), x.In<T>(), x.tmp, shape, false);'),argheaders)
add('ArgMaxMultiRPhase2', '''const uint32_t shape[2] = {x.r.rows, x.r.cols};
AscendC::ArgMaxExtend<int64_t,T,Pattern::Reduce::AR>(x.Out<int64_t>(), x.In<T>(), x.tmp, shape, false);
PipeBarrier<PIPE_ALL>();
// Phase2 consumes the original indices emitted by phase1, rather than returning the local winner position.
for (uint32_t row=0; row<x.r.rows; ++row) {
    const int64_t local = x.Out<int64_t>().GetValue(row);
    x.Out<int64_t>().SetValue(row, x.In<int64_t>(1).GetValue(row*x.r.cols+local));
}''',argheaders)


def main():
    root = ROOT/'native/api'
    root.mkdir(exist_ok=True)
    for name,(body,headers) in BODIES.items():
        text = '// API: '+name+'; CANN 9.2.0. Shared host/kernel lifecycle is in native/common.\n'
        text += '#include "vector_context.h"\n#include "v1/utils.h"\n'+branch('#include "v35/utils.h"','')+'\n'+headers+'\n'
        text += 'template<class InputT, class OutputT>\n__aicore__ inline void BenchOperationImpl(BenchContext &x)\n{\n    using T = InputT; using O = OutputT;\n'+body+'\n}\n'
        text += '__aicore__ inline void BenchOperation(BenchContext &x) { BenchOperationImpl<T,O>(x); }\n#include "vector_entry.h"\n'
        (root/(name+'.asc')).write_text(text)
    print(f'{len(BODIES)} vector API sources emitted; memory/cube sources are maintained explicitly')

if __name__=='__main__':main()
