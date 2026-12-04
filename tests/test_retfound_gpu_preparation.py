"""CPU synthetic checks of the GPU entry point; never execute CUDA or updates."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import benchmark_retfound_segmentation as benchmark
from models.retfound_spatial import FrozenRETFoundSpatialAdapter
from models.retfound_segmentation import FrozenRETFoundSegmenter, RETFoundSegmentationDecoder
from models.unet import UNet
from test_retfound_spatial import synthetic_encoder


class GPUPreparationTests(unittest.TestCase):
    def test_local_profile_preserves_base_versions(self):
        versions=dict(benchmark.REQUIRED_VERSIONS,torch='2.15.0+cpu')
        self.assertEqual(benchmark.validate_environment_profile('local-cpu',versions,'any',None),[])
        self.assertTrue(benchmark.validate_environment_profile('local-cpu',benchmark.KAGGLE_VERSIONS,'3.13.16','13.0'))

    def test_exact_kaggle_candidate_versions(self):
        self.assertEqual(benchmark.validate_environment_profile('kaggle-gpu-candidate',benchmark.KAGGLE_VERSIONS,'3.13.16','13.0'),[])

    def test_each_kaggle_package_mismatch_rejected(self):
        for package in benchmark.KAGGLE_VERSIONS:
            with self.subTest(package=package):
                versions=dict(benchmark.KAGGLE_VERSIONS);versions[package]='0.0'
                self.assertEqual(benchmark.validate_environment_profile('kaggle-gpu-candidate',versions,'3.13.16','13.0'),[package])

    def test_kaggle_wheel_suffix_python_and_cuda_exact(self):
        for torch_version in ('2.11.0','2.11.0+cpu','2.11.0+cu128'):
            versions=dict(benchmark.KAGGLE_VERSIONS,torch=torch_version)
            self.assertIn('torch',benchmark.validate_environment_profile('kaggle-gpu-candidate',versions,'3.13.16','13.0'))
        self.assertEqual(benchmark.validate_environment_profile('kaggle-gpu-candidate',benchmark.KAGGLE_VERSIONS,'3.13.15',None),['python','cuda_runtime'])

    def test_unknown_profile_rejected(self):
        with self.assertRaises(ValueError):benchmark.validate_environment_profile('automatic',{},'3.13.16','13.0')

    def test_missing_package_rejected(self):
        with patch.object(benchmark.importlib.metadata,'version',side_effect=benchmark.importlib.metadata.PackageNotFoundError),patch.object(torch.cuda,'is_available',return_value=False):
            report=benchmark.environment_report()
        self.assertFalse(report['version_match'])
        self.assertEqual(set(report['version_mismatches']),set(benchmark.REQUIRED_VERSIONS))

    def test_explicit_candidate_report_not_promoted_to_verified(self):
        with patch.object(benchmark.importlib.metadata,'version',side_effect=benchmark.KAGGLE_VERSIONS.__getitem__),patch.object(benchmark.sys,'version','3.13.16 synthetic'),patch.object(torch.version,'cuda','13.0'),patch.object(torch.cuda,'is_available',return_value=False):
            report=benchmark.environment_report('kaggle-gpu-candidate')
        self.assertTrue(report['version_match'])
        self.assertFalse(report['cuda_available'])
        self.assertEqual(report['profile_status'],'candidate')

    def test_candidate_cpu_cli_rejected_before_model_creation(self):
        argv=['benchmark','--environment-profile','kaggle-gpu-candidate','--device','cpu',
              '--expected-commit','0'*40,'--output','unused.json']
        with patch.object(sys,'argv',argv),patch.object(benchmark,'FrozenRETFoundEncoder') as encoder:
            with self.assertRaises(SystemExit) as error:benchmark.main()
        self.assertEqual(error.exception.code,2);encoder.assert_not_called()

    def test_defaults_and_bounded_configuration(self):
        benchmark.validate_config('retfound','cuda','fp32',1,10,3,12)
        for field,value in ((0,'other'),(1,'mps'),(2,'fp16'),(3,0),(3,3),(3,True),
                            (4,0),(4,11),(5,-1),(5,4),(6,0),(6,13),(6,float('nan'))):
            values=['retfound','cuda','fp32',1,10,3,12];values[field]=value
            with self.assertRaises(ValueError):benchmark.validate_config(*values)

    def test_cpu_amp_is_rejected(self):
        with self.assertRaises(ValueError):benchmark.validate_config('unet','cpu','amp-probe',1,1,0,12)

    def test_generated_batch_shape_experts_and_reproducibility(self):
        for model in ('unet','retfound'):
            a=benchmark.synthetic_batch(model,2,torch.device('cpu'))
            b=benchmark.synthetic_batch(model,2,torch.device('cpu'))
            self.assertEqual(tuple(a[0].shape),(2,3,224,224))
            self.assertEqual(tuple(a[1].shape),(2,2,2,224,224))
            self.assertFalse(torch.equal(a[1][:,0],a[1][:,1]))
            for x,y in zip(a,b):torch.testing.assert_close(x,y,atol=0,rtol=0)

    def test_unet_backward_without_weight_or_batchnorm_updates(self):
        torch.manual_seed(20261204);model=UNet(widths=(4,8))
        before={k:v.clone() for k,v in model.state_dict().items()}
        outcome=benchmark.backward_probe(model,*benchmark.synthetic_batch('unet',1,torch.device('cpu')))
        self.assertTrue(outcome['finite_gradients']);self.assertGreater(outcome['nonzero_gradient_tensors'],0)
        for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],atol=0,rtol=0)

    def test_shared_mock_ret_found_probe_freezes_backbone(self):
        torch.manual_seed(20261204);encoder=synthetic_encoder()
        model=FrozenRETFoundSegmenter(FrozenRETFoundSpatialAdapter(encoder),RETFoundSegmentationDecoder())
        before={k:v.clone() for k,v in model.state_dict().items()}
        outcome=benchmark.backward_probe(model,*benchmark.synthetic_batch('retfound',1,torch.device('cpu')))
        self.assertEqual(outcome['logit_dtype'],'torch.float32')
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in encoder.parameters()))
        self.assertFalse(any(m.training for m in encoder.modules()))
        for k,v in model.state_dict().items():torch.testing.assert_close(v,before[k],atol=0,rtol=0)

    def test_environment_detects_version_mismatch_and_missing_cuda(self):
        with patch.object(benchmark.importlib.metadata,'version',return_value='0.0'),patch.object(torch.cuda,'is_available',return_value=False):
            report=benchmark.environment_report()
        self.assertFalse(report['version_match']);self.assertFalse(report['cuda_available'])

    def test_nonfinite_synthetic_loss_rejected(self):
        model=UNet(widths=(4,8)); images,targets,weights=benchmark.synthetic_batch('unet',1,torch.device('cpu'))
        images.fill_(float('nan'))
        with self.assertRaises(ValueError):benchmark.backward_probe(model,images,targets,weights)
