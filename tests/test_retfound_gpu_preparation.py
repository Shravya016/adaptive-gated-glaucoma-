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
