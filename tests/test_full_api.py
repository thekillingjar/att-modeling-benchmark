import copy
import json
import math
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import bench
from model import load_profile
from native_cases import prepare_case, verify_outputs, types_for, scope_for, repeated_stage_input
from profiler import profile_value
from reference import golden, pack, unpack


def example(name, inputs, outputs, params=None):
    return dict(instruction=name, inputs=inputs, output=outputs[0], outputs=outputs, params=params or {})


class ReferenceTests(unittest.TestCase):
    def test_phase1_returns_first_index_and_value(self):
        case = example("ArgMaxMultiRPhase1", [dict(shape=[2,3],dtype="float32")],
                       [dict(shape=[2],dtype="int64"),dict(shape=[2],dtype="float32")])
        result = golden(case,[pack([2,4,4,-1,-1,-3],"float32")])
        self.assertEqual(unpack(result[0],"int64"),[1,0])
        self.assertEqual(unpack(result[1],"float32"),[4,-1])

    def test_phase2_selects_original_indices(self):
        case = example("ArgMaxMultiRPhase2", [dict(shape=[1,3],dtype="float32"),dict(shape=[1,3],dtype="int64")],
                       [dict(shape=[1],dtype="int64")])
        result = golden(case,[pack([2,4,4],"float32"),pack([10,70,90],"int64")])
        self.assertEqual(unpack(result[0],"int64"),[70])

    def test_flash_softmax_is_not_normalized(self):
        case = example("FlashSoftmax",[dict(shape=[1,2],dtype="float32")],
                       [dict(shape=[1,2],dtype="float32"),dict(shape=[1],dtype="float32"),dict(shape=[1],dtype="float32")])
        result = golden(case,[pack([0,0],"float32")])
        self.assertEqual([unpack(v,"float32") for v in result],[[1,1],[2],[0]])

    def test_matmul_known_output(self):
        case = example("MatMul",[dict(shape=[2,2],dtype="float32")]*2,[dict(shape=[2,2],dtype="float32")],dict(m=2,n=2,k=2))
        result = golden(case,[pack([1,2,3,4],"float32"),pack([5,6,7,8],"float32")])
        self.assertEqual(unpack(result[0],"float32"),[19,22,43,50])

    def test_transpose_and_remove_pad(self):
        case = example("Transpose",[dict(shape=[2,3],dtype="int32")],[dict(shape=[3,2],dtype="int32")])
        self.assertEqual(unpack(golden(case,[pack([1,2,3,4,5,6],"int32")])[0],"int32"),[1,4,2,5,3,6])
        case = example("RemovePad",[dict(shape=[2,3],dtype="int32")],[dict(shape=[2,2],dtype="int32")],dict(valid_width=2,padded_width=3))
        self.assertEqual(unpack(golden(case,[pack([1,2,99,3,4,99],"int32")])[0],"int32"),[1,2,3,4])

    def test_dropout_scale_and_mask(self):
        case = example("DropOut",[dict(shape=[4],dtype="float32"),dict(shape=[4],dtype="bool")],
                       [dict(shape=[4],dtype="float32")],dict(keep_probability=0.5))
        result = golden(case,[pack([1,2,3,4],"float32"),pack([False,True,False,True],"bool")])
        self.assertEqual(unpack(result[0],"float32"),[0,4,0,8])


class NativeCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog, cls.cases = bench.read_cases()

    def test_every_catalog_api_has_source_and_golden(self):
        names = {x["instruction"] for x in self.catalog["inventory"]}
        sources = {p.stem for p in (bench.ROOT/"native/api").glob("*.asc")}
        self.assertEqual(names,sources)
        self.assertEqual(set(load_profile("950")["native_apis"]),names)
        self.assertEqual(set(load_profile("910b")["native_apis"]),names-{"Nddma"})
        for name in names:
            case = next(c for c in self.cases if c["instruction"] == name)
            payloads = [bench.input_bytes(s,case["seed"]+i,case["params"].get("index_limit")) for i,s in enumerate(case["inputs"])]
            self.assertEqual(len(golden(case,payloads)),len(case["outputs"]))
            source = (bench.ROOT/"native/api"/(name+".asc")).read_text()
            self.assertNotIn('TODO',source)
            self.assertNotIn('return 77',source)

    def test_wire_and_physical_layout_for_each_api_largest_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, dtype in {(c["instruction"], c["inputs"][0]["dtype"]) for c in self.cases}:
                case = max((c for c in self.cases if c["instruction"] == name and c["inputs"][0]["dtype"] == dtype),
                           key=lambda c: sum(math.prod(s["shape"]) for s in c["inputs"]))
                for profile in ("910b","950"):
                    if name == "Nddma" and profile == "910b":continue
                    folder = prepare_case(case,root/profile,profile)
                    req = struct.unpack('<20I4f',(folder/'request.bin').read_bytes())
                    self.assertEqual(req[0],case['params']['count'])
                    for i in range(3):
                        if req[7+i]:self.assertEqual((folder/f'input_{i}.bin').stat().st_size,req[7+i])
                        if req[10+i]:self.assertEqual((folder/f'golden_{i}.bin').stat().st_size,req[10+i])

    def test_gather_offsets_and_dropout_packing(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ('Gather','DropOut'):
                case = copy.deepcopy(next(c for c in self.cases if c['instruction']==name))
                case['params']['count']=8
                for spec in case['inputs'] + case['outputs']:
                    spec['shape']=[8]
                case['output']=case['outputs'][0]
                if name=='Gather':case['params']['index_limit']=8
                folder = prepare_case(case,Path(tmp),'950')
                b = (folder/'input_1.bin').read_bytes()
                if name=='Gather':self.assertEqual(list(struct.unpack('<8I',b)),[i*2 for i in range(8)])
                else:self.assertEqual(b[0],0b10101010)

    def test_all_outputs_checked_not_only_output_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            case=next(c for c in self.cases if c['instruction']=='FlashSoftmax')
            inputs=prepare_case(case,root,'950')
            out=root/'out';out.mkdir()
            for i in range(3):shutil.copy2(inputs/f'golden_{i}.bin',out/f'output_{i}.bin')
            self.assertEqual(len(verify_outputs(case,inputs,out)),3)
            (out/'output_2.bin').write_bytes(pack([math.nan]*4,'float32'))
            with self.assertRaises(ValueError):verify_outputs(case,inputs,out)

    def test_integer_verification_is_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            case=next(c for c in self.cases if c['instruction']=='ArgMax')
            inputs=prepare_case(case,root,'950')
            out=root/'out';out.mkdir()
            result=bytearray((inputs/'golden_0.bin').read_bytes());result[0]^=1
            (out/'output_0.bin').write_bytes(result)
            with self.assertRaises(ValueError):verify_outputs(case,inputs,out)

    def test_scope_separates_memory_and_cube(self):
        self.assertEqual(scope_for('Nddma'),'AIV_MTE2')
        self.assertEqual(scope_for('Store'),'AIV_MTE3')
        self.assertEqual(scope_for('MatMul'),'AIC_MAC')
        self.assertEqual(scope_for('MoveL1ToL0a'),'AIC_MTE1')

    def test_cube_entry_has_cube_execution_mode_and_initializes_soc(self):
        # Source contract only: this does not claim ASC compilation or hardware execution.
        source = (bench.ROOT / 'native/common/cube_context.h').read_text()
        self.assertIn('__global__ __cube__ void att_api_kernel', source)
        self.assertLess(source.index('InitSocState();'), source.index('GlobalTensor<half>'))
        self.assertNotIn('FixpipeParamsV220 fix;', source)
        for name in ('MatMul', 'MoveGmToL1', 'MoveL2ToL1', 'MoveL1ToL0a',
                     'MoveL1ToL0b', 'MoveL0cToGm', 'MoveL0cToL2'):
            self.assertIn('#include "cube_context.h"', (bench.ROOT / 'native/api' / (name + '.asc')).read_text())

    def test_shared_alignment_is_callable_on_host_and_device(self):
        # ASC source contract, not a substitute for an A5 compiler run.
        source = (bench.ROOT / 'native/common/request.h').read_text()
        self.assertIn('ASCENDC_HOST_AICORE inline constexpr uint32_t AlignBytes', source)
        self.assertIn('#include "kernel_operator.h"', source)

    def test_short_lived_host_does_not_reset_device(self):
        source = (bench.ROOT / 'native/common/host_main.h').read_text()
        self.assertNotIn('aclrtResetDevice(', source)
        self.assertIn('aclrtSynchronizeStream(stream)', source)
        self.assertIn('aclrtFree(buffer)', source)
        self.assertIn('aclrtDestroyStream(stream)', source)
        self.assertIn('aclFinalize()', source)
        self.assertLess(source.index('aclrtDestroyStream(stream)'), source.index('aclFinalize()'))

    def test_vector_context_binds_gm_addresses_without_pointer_arrays(self):
        source = (bench.ROOT / 'native/common/vector_context.h').read_text()
        self.assertNotIn('GM_ADDR ins[', source)
        self.assertNotIn('outs[', source)
        for index, (src, dst) in enumerate(zip('abc', 'xyz')):
            self.assertIn(f'gin[{index}].SetGlobalBuffer({src}, AlignBytes(r.inputBytes[{index}]))', source)
            self.assertIn(f'gout[{index}].SetGlobalBuffer({dst}, AlignBytes(r.outputBytes[{index}]))', source)

    def test_launch_uses_host_pointers_not_explicit_gm_casts(self):
        source = (bench.ROOT / 'native/common/host_main.h').read_text()
        self.assertNotIn('static_cast<GM_ADDR>', source)
        launch = source.split('att_api_kernel<<<', 1)[1].split('RuntimeStage', 1)[0]
        for index in range(6):
            self.assertIn(f'static_cast<uint8_t *>(runtime.buffers[{index}])', launch)

    def test_repeated_cube_only_changes_target_repeat_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            case=next(c for c in self.cases if c['instruction']=='MoveL1ToL0a')
            control=prepare_case(case,Path(tmp),'950')
            sample=repeated_stage_input(control)
            a=list(struct.unpack('<20I4f',(control/'request.bin').read_bytes()))
            b=list(struct.unpack('<20I4f',(sample/'request.bin').read_bytes()))
            self.assertEqual(a[18],1)
            self.assertEqual(b[18],9)
            b[18]=1
            self.assertEqual(a,b)
            self.assertEqual((control/'input_0.bin').read_bytes(),(sample/'input_0.bin').read_bytes())
            self.assertEqual((control/'golden_0.bin').read_bytes(),(sample/'golden_0.bin').read_bytes())

    def test_pipe_counter_selected_without_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'op_summary_test.csv').write_text('OP Type,Block Num,aic_total_cycles,aic_mte1_ratio,aiv_total_cycles,aiv_vec_ratio\natt_api_kernel,1,1000,20%,100,50%\n')
            self.assertEqual(profile_value(root,'att_api_kernel','AIC_MTE1')[0],200)
            self.assertEqual(profile_value(root,'att_api_kernel','AIV_VEC')[0],50)
            with self.assertRaises(ValueError):profile_value(root,'att_api_kernel','AIC_FIXPIPE')


if __name__=='__main__':unittest.main()
