import copy
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import bench
import model
from att_predictions import linear, micro
from prediction_io import populate_predictions
from tools.predict import reevaluate


class PredictionCoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog,cls.cases=bench.read_cases()

    def test_ten_cases_per_api_with_stable_ids(self):
        self.assertEqual(len(self.cases),750)
        self.assertEqual(set(Counter(c['instruction'] for c in self.cases).values()),{10})
        ids=[c['case_id'].split('.')[-1] for c in self.cases if c['instruction']=='Add']
        self.assertEqual(ids,[f'{i:03}' for i in range(1,11)])
        self.assertTrue(all('.large.' in c['case_id'] for c in self.cases))

    def test_matmul_requested_dimensions_and_onchip_capacities(self):
        for c in self.cases:
            if c['instruction']=='MatMul' or c['instruction'].startswith('Move'):
                p=c['params'];m,n,k=p['m'],p['n'],p['k']
                self.assertEqual(n,32)
                self.assertGreaterEqual(m,64)
                self.assertGreaterEqual(k,64)
                self.assertLessEqual(m*k*2,32768)
                self.assertLessEqual(k*n*2,32768)
                self.assertLessEqual(m*n*4,32768)

    def test_non_cube_inputs_are_in_requested_data_range(self):
        for c in self.cases:
            if c['instruction']=='Broadcast':
                count=math.prod(c['output']['shape'])
            else:count=math.prod(c['inputs'][0]['shape'])
            self.assertGreaterEqual(count,4096,c['case_id'])

    def test_matmul_exposes_raw_mte2_estimate_without_comparing_mac(self):
        for c in self.cases:
            if c['instruction']!='MatMul':continue
            p=model.predict(c,'950')
            self.assertGreater(p['raw_value'],0)
            self.assertEqual(p['raw_scope'],'AIC_MTE2')
            self.assertIsNone(p['value'])

    def test_tables_exactly_match_frozen_upstream_json(self):
        files={'v1':'att/gen_model_info/api_perf_register/v1/perf_param_v1.cpp',
               'v2':'v35/att/api_perf_register/perf_param_v2.cpp'}
        for version,source in files.items():
            text=(bench.ROOT/'models/source'/source).read_text()
            raw=re.search(r'kParamV[12]Info = R"\((.*?)\)"',text,re.S).group(1)
            self.assertEqual(json.loads(raw),json.loads((bench.ROOT/'models'/(version+'_table.json')).read_text()))

    def test_micro_table_includes_commented_load_store_entries(self):
        data=json.loads((bench.ROOT/'models/v2_micro.json').read_text())
        self.assertEqual(sum(len(v) for v in data.values()),74)
        self.assertEqual(micro([('kLoad','float32',100)],head=0)[0],0)
        self.assertEqual(micro([('kStore','float32',100)],head=0)[0],100)
        self.assertEqual(micro([('kStore','float16',100)],head=0)[0],500)

    def test_every_case_has_prediction_or_specific_source_backed_exclusion(self):
        for profile,expected in [('910b',580),('950',610)]:
            predictions=[model.predict(c,profile) for c in self.cases]
            self.assertEqual(sum(p['status']=='ok' for p in predictions),expected)
            for c,p in zip(self.cases,predictions):
                with self.subTest(profile=profile,case=c['case_id']):
                    self.assertNotIn(p['reason'],['model_not_ported','no_matching_v1_model_route','no_matching_v2_model_route'])
                    self.assertTrue(p['source'])
                    if p['status']=='ok':
                        self.assertTrue(math.isfinite(p['value']))
                        self.assertGreaterEqual(p['value'],0)
                        self.assertEqual(p['unit'],'cycles')
                    else:
                        self.assertIsNone(p['value'])
                        self.assertTrue(p['reason'])

    def test_upstream_placeholder_is_explicitly_labeled(self):
        case=next(c for c in self.cases if c['instruction']=='Ln')
        prediction=model.predict(case,'910b')
        self.assertEqual(prediction['value'],1)
        self.assertEqual(prediction['model_kind'],'upstream_placeholder')
        self.assertIn('kUnitVector',prediction['source'])

    def test_v1_linear_coefficients_and_dtype_fallback(self):
        self.assertAlmostEqual(linear('v1','Add','float32',128),25.8593,places=4)
        self.assertEqual(linear('v1','Abs','int32',128),linear('v1','Abs','float32',128))

    def test_v2_compare_has_calibrated_fixed_cost(self):
        # Includes two UpdateMask instructions (two cycles), not just compare/pack/select.
        for dtype,count,expected in [('float16',128,60),('float32',64,66)]:
            case=copy.deepcopy(next(c for c in self.cases if c['instruction']=='Eq' and c['inputs'][0]['dtype']==dtype))
            case['params']['count']=count
            for spec in case['inputs']+[case['output']]:spec['shape']=[count]
            self.assertEqual(model.predict(case,'950')['value'],expected)

    def test_v2_reduce_single_element_uses_aligned_branch(self):
        case=copy.deepcopy(next(c for c in self.cases if c['instruction']=='ReduceMax' and c['inputs'][0]['dtype']=='float16'))
        case['params']['count']=1
        case['inputs'][0]['shape']=[1,1]
        case['output']['shape']=[1]
        # BuildReduceVfGroupCost: Load(20), ReduceMax(20+3+1), Store(20+5).
        self.assertEqual(model.predict(case,'950')['value'],69)

    def test_pipe_mismatch_cannot_become_a_numeric_zero(self):
        case=next(c for c in self.cases if c['instruction']=='MatMul')
        for profile in ['910b','950']:
            prediction=model.predict(case,profile)
            self.assertEqual(prediction['status'],'unsupported')
            self.assertIn('AIC_MTE2_not_measured_AIC_MAC',prediction['reason'])
            self.assertIsNone(prediction['value'])


class PredictionWorkflowTests(unittest.TestCase):
    def test_fifty_case_historical_run_is_not_reduced_to_ten(self):
        historical=json.loads((bench.ROOT/'results/910b-complete-source-plan/cases.json').read_text())
        old_cases=[c for c in historical if c['instruction']=='Add']
        self.assertEqual(len(old_cases),50)
        with tempfile.TemporaryDirectory() as tmp:
            source=Path(tmp)/'old';output=Path(tmp)/'new'
            bench.prepare(source,['Add'],profile='910b')
            (source/'cases.json').write_text(json.dumps(old_cases))
            path=source/'manifest.json';meta=json.loads(path.read_text())
            meta['cases_sha256']=bench.digest_cases(old_cases)
            path.write_text(json.dumps(meta))
            rows=[dict(case_id=c['case_id'],status='ok',value=100,unit='cycles',scope='AIV_VEC',
                       target='Ascend910B3',source_commit=meta['source_commit'],evidence='test-only',repetition=rep)
                  for c in old_cases for rep in range(5)]
            bench.write_csv(source/'measurements.csv',rows,bench.FIELDS)
            target=reevaluate(source,output,'910b')
            counts=populate_predictions(output,'910b',target,retrospective=True)
            self.assertEqual((counts['total'],counts['comparable']),(50,50))
            self.assertEqual(bench.report(output)[0]['valid'],50)

    def test_offline_cli_needs_neither_CANN_nor_device(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'offline'
            p=subprocess.run([sys.executable,str(bench.ROOT/'tools/predict.py'),str(output),
                              '--profile','910b','--instructions','Add'],capture_output=True,text=True,timeout=30)
            self.assertEqual(p.returncode,0,p.stdout+p.stderr)
            summary=json.loads((output/'prediction_summary.json').read_text())
            self.assertEqual((summary['total'],summary['comparable']),(10,10))
            with (output/'measurements.csv').open() as f:measurements=list(csv.DictReader(f))
            self.assertTrue(all(r['value']=='' for r in measurements))

    def test_reevaluation_preserves_original_files_and_is_labeled_retrospective(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'old';output=root/'new'
            bench.prepare(source,['Add'],profile='910b')
            with (source/'measurements.csv').open() as f:rows=list(csv.DictReader(f))
            for row in rows:row.update(status='ok',value=100,target='Ascend910B3',scope='AIV_VEC',evidence='test-only')
            bench.write_csv(source/'measurements.csv',rows,bench.FIELDS)
            before={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()}
            target=reevaluate(source,output,'910b')
            counts=populate_predictions(output,'910b',target,retrospective=True)
            summary=bench.report(output)
            self.assertEqual(counts['comparable'],10)
            self.assertEqual(summary[0]['valid'],10)
            self.assertGreater(summary[0]['mae'],0)
            self.assertEqual(counts['evaluation_mode'],'retrospective_no_refitting')
            self.assertEqual(before,{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir() if p.is_file()})
            meta=json.loads((output/'manifest.json').read_text())
            self.assertNotIn('predictions_sha256_before_measurement',meta)
            self.assertIn('predictions_sha256_at_reevaluation',meta)

    def test_placeholder_count_is_visible_in_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            run=Path(tmp)/'run'
            bench.prepare(run,['Ln'],profile='910b')
            populate_predictions(run,'910b','offline:910b')
            summary=bench.report(run)
            self.assertEqual(summary[0]['placeholder_predictions'],10)
            self.assertEqual(summary[0]['measured_valid'],0)


if __name__=='__main__':unittest.main()
