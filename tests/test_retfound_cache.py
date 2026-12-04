"""Independent cache checks: synthetic RGB fixtures, fake encoder, temporary disk."""
import copy
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import cache_retfound_embeddings as cache


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dataset = self.root / 'dataset'
        (self.dataset / 'FundusImages').mkdir(parents=True)
        self.split = self.root / 'splits.csv'
        self.rows = []
        for patient in range(1, 5):
            for eye in ('OD', 'OS'):
                image_id = f'RET{patient:03d}{eye}'
                self.rows.append(dict(dataset='papila', image_id=image_id,
                                      patient_group=str(patient), partition='classifier_development',
                                      cv_fold=str(patient % 5), laterality=eye, duplicate_group='',
                                      included_in_classifier_development='True', clinical_diagnosis='healthy'))
                value = 255 if patient == 1 and eye == 'OD' else 20*patient + (eye == 'OS')
                Image.new('RGB', (224,224), (value, 30, 40)).save(
                    self.image(image_id), format='PNG')
        self.write_split()
        self.selected = ['RET001OD', 'RET001OS', 'RET002OD']
        self.calls = self.loads = 0

    def image(self, name):
        return self.dataset / 'FundusImages' / (name + '.jpg')

    def write_split(self):
        with self.split.open('w', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        self.sha = cache.file_sha(self.split)
        self.provenance = {'schema': cache.SCHEMA, 'split_sha256': self.sha,
                           'checkpoint_sha256': 'synthetic', 'device': 'cpu',
                           'precision': 'float32', 'source_sha256': {'fake': 'v1'}}

    def factory(self):
        self.loads += 1
        def encoder(x):
            self.calls += 1
            # Independent fixture: f(x)[j] = 2*x[red,0,0] + j.
            return (2*x[:,0,0,0].numpy()[:,None] + np.arange(1024,dtype=np.float32)[None,:]).astype(np.float32)
        return encoder

    def run_cache(self, **kwargs):
        args = dict(split_path=self.split, selected=self.selected, dataset_root=self.dataset,
                    cache_root=self.root/'cache', provenance=self.provenance,
                    encoder_factory=self.factory, expected_split_sha=self.sha,
                    run_metadata={'git_commit': 'original'})
        args.update(kwargs)
        return cache.run_cache(**args)

    def entry(self, result, index=0):
        return self.root/'cache'/result['version']/'entries'/result['selected_entry_keys'][index]

    def test_hand_calculated_float32_output_and_resume(self):
        first = self.run_cache()
        expected = np.arange(1024, dtype=np.float32) + np.float32(2*((1-.485)/.229))
        actual = np.load(self.entry(first)/'embedding.npy', allow_pickle=False)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=2e-6)
        second = self.run_cache(encoder_factory=lambda: self.fail('factory called on resume'))
        self.assertEqual((first['extracted'], second['reused'], second['encoder_calls']), (3,3,0))
        self.assertEqual((self.loads,self.calls), (1,3))
        self.assertEqual(first['embedding_payload_bytes'], 12288)

    def test_doc_commit_does_not_change_fingerprint(self):
        first = self.run_cache()
        second = self.run_cache(run_metadata={'git_commit': 'documentation-only-change'})
        self.assertEqual(first['version'],second['version'])
        self.assertEqual(second['encoder_calls'],0)

    def test_provenance_is_canonical_and_computational_change_versions_cache(self):
        self.assertEqual(cache.digest({'a':1,'b':2}), cache.digest({'b':2,'a':1}))
        first = self.run_cache()
        original = (self.entry(first)/'embedding.npy').read_bytes()
        altered = copy.deepcopy(self.provenance)
        altered['source_sha256']['fake'] = 'v2'
        second = self.run_cache(provenance=altered)
        self.assertNotEqual(first['version'],second['version'])
        self.assertEqual(second['extracted'],3)
        self.assertEqual((self.entry(first)/'embedding.npy').read_bytes(),original)

    def test_line_endings_do_not_change_source_digest(self):
        a,b = self.root/'a.py',self.root/'b.py'
        a.write_bytes(b'x=1\r\n'); b.write_bytes(b'x=1\n')
        self.assertEqual(cache.source_sha(a),cache.source_sha(b))

    def test_changed_input_creates_new_entry_preserving_old(self):
        first = self.run_cache()
        path = self.entry(first)
        original = (path/'embedding.npy').read_bytes()
        Image.new('RGB',(224,224),(77,88,99)).save(self.image('RET001OD'),format='PNG')
        second = self.run_cache()
        self.assertEqual((second['extracted'],second['reused']),(1,2))
        self.assertNotEqual(first['selected_entry_keys'][0],second['selected_entry_keys'][0])
        self.assertEqual((path/'embedding.npy').read_bytes(),original)

    def test_forbidden_partitions_fail_before_any_image_or_inference(self):
        for partition in ('calibration','threshold_selection','final_test','segmentation_only','chaksu_auxiliary'):
            with self.subTest(partition=partition):
                for row in self.rows[:2]: row['partition'] = partition
                self.write_split()
                with patch.object(cache,'read_selected',side_effect=AssertionError('image accessed')):
                    with self.assertRaises(cache.CacheError): self.run_cache()
        self.assertEqual((self.loads,self.calls),(0,0))

    def test_auxiliary_selection_rejected_before_image_access(self):
        for row in self.rows[:2]: row['dataset']='chaksu'
        self.write_split()
        with patch.object(cache,'read_selected',side_effect=AssertionError('image accessed')):
            with self.assertRaises(cache.CacheError): self.run_cache()

    def test_split_digest_checked_before_images(self):
        self.split.write_bytes(self.split.read_bytes()+b'\n')
        with patch.object(cache,'read_selected',side_effect=AssertionError('image accessed')):
            with self.assertRaisesRegex(cache.CacheError,'SHA-256'): self.run_cache()

    def test_patient_partition_fold_and_identity_errors(self):
        original = copy.deepcopy(self.rows)
        for field,value in [('partition','final_test'),('cv_fold','4'),('patient_group','9'),('laterality','OS')]:
            with self.subTest(field=field):
                self.rows = copy.deepcopy(original); self.rows[0][field]=value; self.write_split()
                with patch.object(cache,'read_selected',side_effect=AssertionError('image accessed')):
                    with self.assertRaises(cache.CacheError): self.run_cache()

    def test_invalid_fold_missing_eye_duplicate_row(self):
        original=copy.deepcopy(self.rows)
        for variant in ('fold','missing','duplicate'):
            self.rows=copy.deepcopy(original)
            if variant=='fold':
                for r in self.rows[:2]: r['cv_fold']='5'
            elif variant=='missing': self.rows.pop(1)
            else: self.rows.append(copy.deepcopy(self.rows[0]))
            self.write_split()
            with self.assertRaises(cache.CacheError): self.run_cache()
        self.assertEqual(self.calls,0)

    def test_bad_selection_empty_duplicate_unknown_and_bulk(self):
        for selected in ([],['RET001OD']*2,['unknown'],[r['image_id'] for r in self.rows], 'RET001OD', [None]):
            with self.subTest(selected=selected), self.assertRaises(cache.CacheError):
                self.run_cache(selected=selected)
        self.assertEqual(self.calls,0)

    def test_suspect_ineligible_and_known_duplicate_fail(self):
        original=copy.deepcopy(self.rows)
        for field,value in [('clinical_diagnosis','suspect'),('included_in_classifier_development','False'),('duplicate_group','known')]:
            self.rows=copy.deepcopy(original); self.rows[0][field]=value; self.write_split()
            with self.assertRaises(cache.CacheError): self.run_cache()
        self.assertEqual(self.calls,0)

    def test_duplicate_bytes_rejected_before_encoder(self):
        self.image('RET001OS').write_bytes(self.image('RET001OD').read_bytes())
        with self.assertRaisesRegex(cache.CacheError,'Duplicate'): self.run_cache()
        self.assertEqual(self.loads,0)

    def test_duplicate_decoded_pixels_with_different_bytes(self):
        with Image.open(self.image('RET001OD')) as image:
            image.save(self.image('RET001OS'),format='PNG',compress_level=0)
        self.assertNotEqual(cache.file_sha(self.image('RET001OD')),cache.file_sha(self.image('RET001OS')))
        with self.assertRaisesRegex(cache.CacheError,'Duplicate'): self.run_cache()
        self.assertEqual(self.loads,0)

    def test_duplicate_against_previous_selection(self):
        self.run_cache(selected=['RET001OD'])
        self.image('RET003OD').write_bytes(self.image('RET001OD').read_bytes())
        with self.assertRaisesRegex(cache.CacheError,'Duplicate'):
            self.run_cache(selected=['RET003OD'])
        self.assertEqual(self.calls,1)

    def test_invalid_output_shape_dtype_and_nonfinite(self):
        for output in (np.zeros((1024,),np.float32), np.zeros((2,1024),np.float32),
                       np.zeros((1,1023),np.float32), np.zeros((1,1024),np.float64),
                       np.full((1,1024),np.nan,np.float32),np.full((1,1024),np.inf,np.float32),
                       np.full((1,1024),-np.inf,np.float32),[[0]*1024]):
            with self.subTest(kind=str(type(output))), self.assertRaises(cache.CacheError):
                self.run_cache(encoder_factory=lambda: lambda x: output)

    def test_corruption_fails_then_explicit_repair_preserves_evidence(self):
        first=self.run_cache(); entry=self.entry(first)
        (entry/'embedding.npy').write_bytes(b'corrupt')
        with self.assertRaisesRegex(cache.CacheError,'Corruption'): self.run_cache()
        recovered=self.run_cache(repair_corrupt=True)
        self.assertEqual((recovered['repaired'],recovered['extracted'],recovered['reused']),(1,1,2))
        quarantined=list((self.root/'cache'/first['version']/'quarantine').glob('*/embedding.npy'))
        self.assertEqual(len(quarantined),1)
        self.assertEqual(quarantined[0].read_bytes(),b'corrupt')

    def test_record_corruption_and_wrong_identity(self):
        first=self.run_cache(); record=self.entry(first)/'record.json'
        payload=json.loads(record.read_text()); payload['identity']['patient_group']='wrong'
        record.write_text(json.dumps(payload))
        with self.assertRaises(cache.CacheError): self.run_cache()

    def test_object_pickle_and_nonfinite_storage_are_rejected(self):
        first=self.run_cache(); entry=self.entry(first)
        for array in (np.array([object()],dtype=object),np.full(1024,np.nan,np.float32)):
            np.save(entry/'embedding.npy',array)
            r=json.loads((entry/'record.json').read_text())
            r['embedding_sha256']=cache.file_sha(entry/'embedding.npy')
            (entry/'record.json').write_text(json.dumps(r))
            with self.assertRaises(cache.CacheError): self.run_cache()

    def test_stale_provenance_and_missing_provenance_fail_closed(self):
        first=self.run_cache(); path=self.root/'cache'/first['version']/'provenance.json'
        path.write_text('{}')
        with self.assertRaises(cache.CacheError): self.run_cache()
        path.unlink()
        with self.assertRaises(cache.CacheError): self.run_cache()

    def test_interruption_before_publish_recovers_without_reusing_partial(self):
        def fault(stage):
            if stage=='after_array': raise RuntimeError('simulated interruption')
        with self.assertRaises(RuntimeError): self.run_cache(fault=fault)
        resumed=self.run_cache()
        self.assertEqual((resumed['extracted'],resumed['interrupted_artifacts_quarantined']),(3,1))

    def test_interruption_after_publish_reuses_complete_entry(self):
        def fault(stage):
            if stage=='after_publish': raise RuntimeError('simulated interruption')
        with self.assertRaises(RuntimeError): self.run_cache(fault=fault)
        resumed=self.run_cache()
        self.assertEqual((resumed['reused'],resumed['extracted']),(1,2))

    def test_corrupt_index_is_rebuilt_from_validated_entries(self):
        first=self.run_cache(); path=self.root/'cache'/first['version']/'index.json'
        path.write_bytes(b'incomplete JSON')
        resumed=self.run_cache()
        self.assertEqual(resumed['encoder_calls'],0)
        self.assertEqual(resumed['corrupt_indexes_rebuilt'],1)
        self.assertEqual(len(json.loads(path.read_text())['entries']),3)

    def test_interrupted_initial_manifest_recovers(self):
        directory=self.root/'cache'/cache.digest(self.provenance)
        directory.mkdir(parents=True)
        (directory/'.pending-fixture').write_bytes(b'partial provenance')
        result=self.run_cache()
        self.assertEqual(result['extracted'],3)
        self.assertEqual(result['interrupted_artifacts_quarantined'],1)

    def test_declared_shape_dtype_and_trailing_bytes_checked(self):
        first=self.run_cache(); entry=self.entry(first)
        record=json.loads((entry/'record.json').read_text())
        for field,value in [('shape',[1,1024]),('dtype','float64')]:
            wrong=dict(record); wrong[field]=value
            (entry/'record.json').write_text(json.dumps(wrong))
            with self.assertRaises(cache.CacheError): self.run_cache()
        (entry/'embedding.npy').write_bytes((entry/'embedding.npy').read_bytes()+b'x')
        record['embedding_sha256']=cache.file_sha(entry/'embedding.npy')
        (entry/'record.json').write_text(json.dumps(record))
        with self.assertRaises(cache.CacheError): self.run_cache()

    def test_concurrent_writer_rejected_and_lock_released_after_exception(self):
        with cache.writer_lock(self.root/'cache'):
            with self.assertRaisesRegex(cache.CacheError,'writer'): self.run_cache()
        self.assertEqual(self.run_cache()['extracted'],3)

    def test_process_exit_releases_lock(self):
        code = ('import os,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
                'import cache_retfound_embeddings as c; '
                'ctx=c.writer_lock(Path(sys.argv[2])); ctx.__enter__(); os._exit(0)')
        subprocess.run([sys.executable,'-B','-c',code,str(Path(cache.__file__).parent),str(self.root/'cache')],check=True)
        with cache.writer_lock(self.root/'cache'): pass

    def test_bad_image_and_wrong_mode_fail_before_encoder(self):
        for content in (b'bad image',None):
            if content is None: Image.new('L',(5,5)).save(self.image('RET001OD'),format='PNG')
            else: self.image('RET001OD').write_bytes(content)
            with self.assertRaises((cache.CacheError,OSError)): self.run_cache()
        self.assertEqual(self.loads,0)

    def test_schema_mismatch_and_unignored_output(self):
        with self.assertRaises(cache.CacheError): self.run_cache(provenance={})
        with self.assertRaises(cache.CacheError): cache.require_private_output(self.root/'public')

    def test_production_provenance_contract_and_checkpoint_rejection(self):
        with patch.object(cache,'file_sha',return_value='incorrect'):
            with self.assertRaisesRegex(cache.CacheError,'Checkpoint'):
                cache.computational_provenance(self.root/'fake',4)
        with patch.object(cache,'file_sha',return_value=cache.CHECKPOINT_SHA256):
            p=cache.computational_provenance(self.root/'fake',4)
        for key in ('checkpoint_sha256','encoder','pooling','preprocessing','source_sha256',
                    'split_sha256','dependencies','device','precision','embedding_dtype'):
            self.assertIn(key,p)
        self.assertNotIn('git_commit',p)
        for key in ('checkpoint_sha256','split_sha256','device','precision','embedding_dtype'):
            altered=dict(p); altered[key]='changed'
            self.assertNotEqual(cache.digest(p),cache.digest(altered))

    def test_real_concurrent_process_is_denied(self):
        code = ('import sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); '
                'import cache_retfound_embeddings as c; '\
                '\ntry:\n with c.writer_lock(Path(sys.argv[2])): pass'\
                '\nexcept c.CacheError: sys.exit(0)\nelse: sys.exit(9)')
        with cache.writer_lock(self.root/'cache'):
            result=subprocess.run([sys.executable,'-B','-c',code,str(Path(cache.__file__).parent),
                                   str(self.root/'cache')],capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr.decode())


class BoundedNpyLoadingTests(unittest.TestCase):
    """Malformed files are synthetic, checksum-consistent, and never allocated."""
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.entry = Path(self.tmp.name)
        self.identity = {'fixture': 'synthetic-only'}
        self.expected = np.arange(1024, dtype='<f4')

    def encoded(self, shape=(1024,), descr='<f4', version=(1,0), fortran=False):
        stream = io.BytesIO()
        writer = {(1,0): np.lib.format.write_array_header_1_0,
                  (2,0): np.lib.format.write_array_header_2_0}[version]
        writer(stream, {'descr':descr, 'fortran_order':fortran, 'shape':shape})
        return stream.getvalue() + self.expected.tobytes()

    def store(self, data):
        (self.entry/'embedding.npy').write_bytes(data)
        (self.entry/'record.json').write_text(json.dumps({
            'identity':self.identity, 'version':'fixture', 'shape':[1024],
            'dtype':'float32', 'embedding_sha256':hashlib.sha256(data).hexdigest()}))

    def load(self):
        return cache.load_entry(self.entry,self.identity,'fixture')

    def reject_before_load(self, data):
        self.store(data)  # checksum matches even for malformed numerical files
        with patch.object(np,'load',side_effect=AssertionError('numerical loading reached')) as loading:
            with self.assertRaises(cache.CacheError): self.load()
            loading.assert_not_called()

    def test_billion_element_shape_rejected_before_allocation(self):
        data = self.encoded(shape=(1000000000,))
        self.reject_before_load(data[:-4096])  # original header-only reproduction
        self.reject_before_load(data)          # also supply exactly 4096 bytes

    def test_valid_v1_v2_float32_entries(self):
        for version in ((1,0),(2,0)):
            for order in (False,True):  # identical layout for a one-dimensional vector
                with self.subTest(version=version,fortran=order):
                    self.store(self.encoded(version=version,fortran=order))
                    with patch.object(np,'load',wraps=np.load) as loading:
                        actual=self.load()
                        self.assertIs(loading.call_args.kwargs['allow_pickle'],False)
                        self.assertIsInstance(loading.call_args.args[0],io.BytesIO)
                    np.testing.assert_array_equal(actual,self.expected)
                    self.assertEqual(actual.dtype,np.dtype('<f4'))

    def test_oversized_header_length_rejected_before_header_parser(self):
        for version,length_bytes in (((1,0),2),((2,0),4)):
            for length in (0,1025,(1<<(length_bytes*8))-1):
                data=b'\x93NUMPY'+bytes(version)+length.to_bytes(length_bytes,'little')+b' '*32+b'\0'*4096
                with patch.object(np.lib.format,'read_array_header_1_0',side_effect=AssertionError('parsed header')),\
                     patch.object(np.lib.format,'read_array_header_2_0',side_effect=AssertionError('parsed header')):
                    self.reject_before_load(data)

    def test_malformed_header_rejected_before_numerical_loading(self):
        for header in (b'not a literal\n', b"{'shape': (1024,)}\n", b'['*200+b']'*200+b'\n',
                       b'{', b"{'shape': (1024,), 'fortran_order': False, 'descr': '<f4'\n"):
            data=b'\x93NUMPY\x01\x00'+len(header).to_bytes(2,'little')+header+self.expected.tobytes()
            self.reject_before_load(data)

    def test_magic_versions_and_truncated_prefix(self):
        valid=self.encoded()
        for data in (b'',b'\x93NUMPY',valid[:9], b'BADMAG'+valid[6:],
                     valid[:6]+b'\x03\x00'+valid[8:],valid[:6]+b'\x01\x01'+valid[8:],
                     valid[:6]+b'\xff\xff'+valid[8:]):
            self.reject_before_load(data)

    def test_incorrect_shapes(self):
        for shape in ((),(1,1024),(1024,1),(1023,),(1025,),(0,),(-1,)):
            with self.subTest(shape=shape): self.reject_before_load(self.encoded(shape=shape))

    def test_unsupported_dtypes_and_byte_orders(self):
        for descr in ('<f8','<f2','<i4','<u4','>f4','|b1','<c8','|S4','|V4'):
            with self.subTest(descr=descr): self.reject_before_load(self.encoded(descr=descr))

    def test_object_structured_and_subarray_dtypes(self):
        for descr in ('|O',[('x','<f4')],[('x','|O')],[('x','<f4',(1,))]):
            with self.subTest(descr=descr): self.reject_before_load(self.encoded(descr=descr))

    def test_exact_payload_length_truncation_and_trailing_bytes(self):
        data=self.encoded()
        for bad in (data[:-4096],data[:-1],data[:12],data+b'\0',data+b'\0'*4096):
            self.reject_before_load(bad)

    def test_strict_bounded_read_even_without_reliable_stat(self):
        self.store(self.encoded())
        original_open=Path.open
        reads=[]
        class WatchedBuffer(io.BytesIO):
            def read(self,size=-1):
                reads.append(size)
                return super().read(size)
        def opened(path,*args,**kwargs):
            if path.name=='embedding.npy': return WatchedBuffer(b'x'*(cache.MAX_NPY_FILE_BYTES+100))
            return original_open(path,*args,**kwargs)
        with patch.object(Path,'open',opened):
            with self.assertRaises(cache.CacheError): self.load()
        self.assertEqual(reads,[cache.MAX_NPY_FILE_BYTES+1])

    def test_file_change_after_validation_uses_same_immutable_snapshot(self):
        data=self.encoded(); self.store(data)
        original_validate=cache.validate_npy_structure
        def mutate_path(snapshot):
            self.assertEqual(snapshot,data)
            original_validate(snapshot)
            (self.entry/'embedding.npy').write_bytes(b'replaced after validation')
        with patch.object(cache,'validate_npy_structure',side_effect=mutate_path):
            np.testing.assert_array_equal(self.load(),self.expected)
        with self.assertRaises(cache.CacheError): self.load()  # next snapshot detects change

    def test_wrong_checksum_rejected_before_header_and_numerical_loading(self):
        self.store(self.encoded())
        record=json.loads((self.entry/'record.json').read_text())
        record['embedding_sha256']='0'*64
        (self.entry/'record.json').write_text(json.dumps(record))
        with patch.object(cache,'validate_npy_structure',side_effect=AssertionError('header parsed')),\
             patch.object(np,'load',side_effect=AssertionError('loaded array')):
            with self.assertRaises(cache.CacheError): self.load()


class ScalableCacheTests(unittest.TestCase):
    """230 synthetic metadata rows, injected pixels; no medical dataset access."""
    def setUp(self):
        self.fixture=CacheTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        f=self.fixture
        f.rows=[]
        patient=0
        for fold,count in cache.EXPECTED_FOLD_PATIENTS.items():
            for _ in range(count):
                patient+=1
                for eye in ('OD','OS'):
                    f.rows.append(dict(dataset='papila',image_id=f'RET{patient:03d}{eye}',
                        patient_group=str(patient),partition='classifier_development',cv_fold=fold,
                        laterality=eye,duplicate_group='',included_in_classifier_development='True',
                        clinical_diagnosis='healthy'))
        f.write_split()
        self.reads=[]
        def synthetic_reader(root,row):
            self.reads.append(row['image_id'])
            raw=row['image_id'].encode()
            identity=dict(row,input_sha256=hashlib.sha256(raw).hexdigest(),
                          decoded_rgb_sha256=hashlib.sha256(b'pixels'+raw).hexdigest())
            value=int(row['patient_group'])/1000 + (row['laterality']=='OS')/10000
            return identity,cache.torch.full((1,3,224,224),value,dtype=cache.torch.float32)
        self.reader=patch.object(cache,'read_selected',side_effect=synthetic_reader)
        self.reader.start(); self.addCleanup(self.reader.stop)

    def run_full(self,**kwargs):
        options=dict(selected=None,scope='full_development',authorize_full_development=True,batch_size=2)
        options.update(kwargs)
        return self.fixture.run_cache(**options)

    def run_five(self,**kwargs):
        options=dict(selected=sorted(r['image_id'] for r in self.fixture.rows)[:5],scope='verify_five',batch_size=2)
        options.update(kwargs)
        return self.fixture.run_cache(**options)

    def test_full_authorization_is_required_and_subsets_are_not_full(self):
        for options in ({'authorize_full_development':False},{'authorize_full_development':'yes'},
                        {'selected':['RET001OD']},{'scope':'unknown'}):
            with self.assertRaises(cache.CacheError): self.run_full(**options)
        self.assertEqual(self.reads,[])
        self.assertEqual(self.fixture.loads,0)

    def test_full_metadata_count_and_deterministic_order(self):
        f=self.fixture; f.rows.reverse(); f.write_split()
        rows=cache.validate_selection(f.split,None,f.sha,scope='full_development',authorize_full_development=True)
        self.assertEqual([r['image_id'] for r in rows],sorted(r['image_id'] for r in f.rows))
        self.assertEqual(cache.coverage(rows),{'eyes':230,'patients':115,
            'patients_by_fold':{'0':24,'1':24,'2':23,'3':22,'4':22},
            'eyes_by_fold':{'0':48,'1':48,'2':46,'3':44,'4':44}})
        self.assertEqual(self.reads,[])

    def test_count_mismatch_rejected_before_pixels(self):
        f=self.fixture; f.rows=f.rows[2:]; f.write_split()
        with self.assertRaisesRegex(cache.CacheError,'230'): self.run_full()
        self.assertEqual(self.reads,[])

    def test_wrong_fold_distribution_rejected_before_pixels(self):
        f=self.fixture
        for r in f.rows[:2]: r['cv_fold']='4'
        f.write_split()
        with self.assertRaisesRegex(cache.CacheError,'fold coverage'): self.run_full()
        self.assertEqual(self.reads,[])

    def test_forbidden_partition_in_five_selection_rejected(self):
        f=self.fixture
        for side in ('OD','OS'):
            row=dict(f.rows[0],image_id='RET116'+side,patient_group='116',laterality=side,
                     partition='final_test',cv_fold='',included_in_classifier_development='False')
            f.rows.append(row)
        f.write_split()
        with self.assertRaises(cache.CacheError):
            self.run_five(selected=['RET001OD','RET001OS','RET002OD','RET002OS','RET116OD'])
        self.assertEqual(self.reads,[])

    def test_five_partial_batch_and_values(self):
        result=self.run_five()
        self.assertEqual(result['inference_batch_sizes'],[2,2,1])
        self.assertEqual((result['extracted'],result['max_prepared_images']),(5,2))
        self.assertEqual((self.fixture.loads,self.fixture.calls),(1,3))
        self.assertEqual(self.reads,sorted(self.reads))
        for i,key in enumerate(result['selected_entry_keys']):
            entry=self.fixture.root/'cache'/result['version']/'entries'/key
            record=json.loads((entry/'record.json').read_text())
            identity=record['identity']
            value=int(identity['patient_group'])/1000+(identity['laterality']=='OS')/10000
            expected=np.arange(1024,dtype=np.float32)+np.float32(2*value)
            np.testing.assert_array_equal(cache.load_entry(entry,identity,result['version']),expected)
            self.assertEqual(record['inference_batch_size'],2 if i<4 else 1)

    def test_full_streaming_progress_completeness_and_zero_call_resume(self):
        updates=[]
        result=self.run_full(batch_size=7,progress=lambda p:updates.append(dict(p)))
        self.assertEqual(result['extracted'],230)
        self.assertEqual(result['inference_batch_sizes'],[7]*32+[6])
        self.assertEqual(result['max_prepared_images'],7)
        self.assertEqual([p['processed'] for p in updates],list(range(7,230,7))+[230])
        self.assertEqual(len(self.reads),230)
        self.assertEqual(self.fixture.loads,1)
        index=json.loads((self.fixture.root/'cache'/result['version']/'index.json').read_text())
        self.assertTrue(index['complete']); self.assertEqual(index['coverage']['patients'],115)
        self.assertEqual(len(set(index['entries'])),230)
        again=self.run_full(batch_size=7,encoder_factory=lambda:self.fail('resume constructed model'))
        self.assertEqual((again['reused'],again['encoder_calls']),(230,0))

    def test_interruption_inside_batch_preserves_completed_eyes(self):
        published=0
        def fault(stage):
            nonlocal published
            if stage=='after_publish':
                published+=1
                if published==3: raise RuntimeError('stop mid-batch')
        with self.assertRaises(RuntimeError): self.run_five(fault=fault)
        version=cache.digest(self.fixture.provenance)
        index=json.loads((self.fixture.root/'cache'/version/'index.json').read_text())
        self.assertFalse(index['complete'])
        resumed=self.run_five()
        self.assertEqual((resumed['reused'],resumed['extracted']),(3,2))
        self.assertEqual(resumed['inference_batch_sizes'],[1,1])

    def test_progress_interruption_leaves_incomplete_index(self):
        def progress(p): raise RuntimeError('interrupted progress consumer')
        with self.assertRaises(RuntimeError): self.run_five(progress=progress)
        resumed=self.run_five()
        self.assertEqual((resumed['reused'],resumed['extracted']),(2,3))

    def test_completeness_rejects_missing_and_wrong_patient_metadata(self):
        result=self.run_five(); f=self.fixture
        directory=f.root/'cache'/result['version']
        identities=[json.loads((directory/'entries'/k/'record.json').read_text())['identity']
                    for k in result['selected_entry_keys']]
        rows=cache.validate_selection(f.split,sorted(r['image_id'] for r in f.rows)[:5],f.sha,scope='verify_five')
        with self.assertRaises(cache.CacheError): cache.verify_completeness(directory,rows,identities[:-1],result['version'])
        identities[0]['cv_fold']='4'
        with self.assertRaises(cache.CacheError): cache.verify_completeness(directory,rows,identities,result['version'])

    def test_batch_bounds_and_provenance_mismatch(self):
        for batch in (0,-1,9,True,1.5):
            with self.assertRaises(cache.CacheError): self.run_five(batch_size=batch)
        with self.assertRaises(cache.CacheError):
            self.run_five(provenance=dict(self.fixture.provenance,batch_size=1))
        self.assertEqual(self.reads,[])

    def test_no_implicit_adoption_of_old_schema(self):
        with self.assertRaises(cache.CacheError):
            self.run_five(provenance=dict(self.fixture.provenance,schema='retfound-development-cache-v1'))
        self.assertEqual(self.reads,[])

    def test_cli_scope_conflicts_stop_before_hashing(self):
        for args in (['--authorize-full-development','--smoke'],
                     ['--authorize-full-development','--verify-five','--batch-size','2'],
                     ['--selection','unused.json','--verify-five','--batch-size','1'],
                     ['--selection','unused.json','--authorize-full-development']):
            with patch.object(sys,'argv',['cache_retfound_embeddings.py']+args),\
                 patch.object(cache,'computational_provenance',side_effect=AssertionError('checkpoint hashed')),\
                 patch('sys.stderr',new=io.StringIO()):
                with self.assertRaises(SystemExit) as exc: cache.main()
                self.assertEqual(exc.exception.code,2)

    def test_checkpoint_hash_once_per_provenance_construction(self):
        with patch.object(cache,'file_sha',return_value=cache.CHECKPOINT_SHA256) as hashing:
            p=cache.computational_provenance(Path('synthetic-checkpoint'),4,2)
        hashing.assert_called_once()
        self.assertEqual(p['batch_size'],2)


if __name__=='__main__': unittest.main()
