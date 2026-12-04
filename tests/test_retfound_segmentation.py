"""Synthetic decoder checks; no real checkpoint, medical data or optimizer."""
import io
import math
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from models.retfound import RetFoundError
from models.retfound_spatial import FrozenRETFoundSpatialAdapter
from models.retfound_segmentation import (
    DecoderConfig, RETFoundSegmentationDecoder, FrozenRETFoundSegmenter,
)
from training.losses import segmentation_loss
from test_retfound_spatial import synthetic_encoder


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20261204)
        self.decoder = RETFoundSegmentationDecoder()
        self.features = torch.randn(1, 1024, 14, 14)

    def test_parameter_count_matches_independent_formula(self):
        expected = 1024*64 + 2*64
        for a,b in ((64,64),(64,32),(32,16),(16,8)):
            expected += 9*a*b + 2*b
        expected += 8*2 + 2
        self.assertEqual(expected,126978)
        self.assertEqual(sum(p.numel() for p in self.decoder.parameters()),expected)
        self.assertTrue(all(p.requires_grad for p in self.decoder.parameters()))

    def test_output_batch_shape_and_dtype(self):
        for batch in (1,2):
            with torch.no_grad(): result=self.decoder(self.features.expand(batch,-1,-1,-1))
            self.assertEqual(tuple(result.shape),(batch,2,224,224))
            self.assertEqual(result.dtype,torch.float32)
            self.assertTrue(torch.isfinite(result).all())

    def test_progressive_stage_geometry(self):
        observed=[]
        handles=[stage.register_forward_hook(lambda m,x,y: observed.append(tuple(y.shape[1:])))
                 for stage in self.decoder.stages]
        try:
            with torch.no_grad(): self.decoder(self.features)
        finally:
            for handle in handles: handle.remove()
        self.assertEqual(observed,[(64,28,28),(32,56,56),(16,112,112),(8,224,224)])

    def test_512_is_only_output_logit_resize(self):
        other=RETFoundSegmentationDecoder(DecoderConfig(output_size=512))
        other.load_state_dict(self.decoder.state_dict())
        with torch.no_grad():
            base=self.decoder(self.features); actual=other(self.features)
        expected=nn.functional.interpolate(base,size=(512,512),mode='bilinear',align_corners=False)
        self.assertEqual(tuple(actual.shape),(1,2,512,512))
        torch.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_invalid_configuration(self):
        for size in (None,True,224.0,'224',0,-1,14,225,1024,(224,224)):
            with self.assertRaises(RetFoundError): DecoderConfig(size)
        for config in ({},False,224):
            with self.assertRaises(RetFoundError): RETFoundSegmentationDecoder(config)

    def test_invalid_input_shape_rejected_before_convolution(self):
        with patch.object(self.decoder.projection,'forward',side_effect=AssertionError('convolution')):
            for shape in ((1024,14,14),(0,1024,14,14),(1,1023,14,14),(1,1024,7,28),(1,1024,14,15)):
                with self.assertRaises(RetFoundError): self.decoder(torch.zeros(shape))

    def test_invalid_input_type_dtype_layout_device(self):
        for value in (None,[],self.features.double(),self.features.half(),self.features.long(),
                      self.features.to_sparse(),torch.empty(1,1024,14,14,device='meta')):
            with self.assertRaises(RetFoundError): self.decoder(value)

    def test_nonfinite_input_before_convolution(self):
        with patch.object(self.decoder.projection,'forward',side_effect=AssertionError('convolution')):
            for value in (float('nan'),float('inf'),-float('inf')):
                x=self.features.clone(); x[0,0,0,0]=value
                with self.assertRaises(RetFoundError): self.decoder(x)

    def test_parameter_dtype_and_device_mismatch(self):
        self.decoder.double()
        with self.assertRaises(RetFoundError): self.decoder(self.features)
        self.decoder.to('meta')
        with self.assertRaises(RetFoundError): self.decoder(self.features)

    def test_nonfinite_output_rejected(self):
        for value in (float('nan'),float('inf'),-float('inf')):
            with torch.no_grad(): self.decoder.head.bias.fill_(value)
            with self.assertRaises(RetFoundError): self.decoder(self.features)

    def test_disc_cup_order_and_no_sigmoid_or_containment_repair(self):
        with torch.no_grad():
            self.decoder.head.weight.zero_(); self.decoder.head.bias.copy_(torch.tensor([-2.,3.]))
            logits=self.decoder(self.features)
        self.assertEqual(self.decoder.channel_names,('disc','cup'))
        self.assertTrue(torch.all(logits[:,0]==-2))
        self.assertTrue(torch.all(logits[:,1]==3))
        # Every predicted cup pixel is outside disc; intentionally left unchanged.
        self.assertTrue(torch.all(logits.sigmoid()[:,1]>.5))
        self.assertTrue(torch.all(logits.sigmoid()[:,0]<.5))

    def test_multi_expert_loss_matches_independent_zero_logit_formula(self):
        with torch.no_grad(): self.decoder.head.weight.zero_(); self.decoder.head.bias.zero_()
        logits=self.decoder(self.features)
        targets=torch.zeros(1,2,2,224,224); targets[:,0]=1
        actual=segmentation_loss(logits,targets,torch.tensor([[.5,.5]]))
        n=224*224
        expected=math.log(2)+.5*((1-(n+1)/(1.5*n+1))+(1-1/(.5*n+1)))
        self.assertAlmostEqual(actual.item(),expected,places=6)
        single=segmentation_loss(logits,targets,torch.tensor([[1.,0.]]))
        self.assertAlmostEqual(single.item(),math.log(2)+1-(n+1)/(1.5*n+1),places=6)

    def test_decoder_backward_has_finite_gradients_without_updates(self):
        before={k:v.clone() for k,v in self.decoder.state_dict().items()}
        features=self.features.requires_grad_(True)
        logits=self.decoder(features)
        targets=torch.zeros(1,2,2,224,224); targets[:,0,:,60:160,60:160]=1
        segmentation_loss(logits,targets,torch.tensor([[.5,.5]])).backward()
        for p in self.decoder.parameters():
            self.assertIsNotNone(p.grad); self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(self.decoder.head.weight.grad.abs().sum().item(),0)
        self.assertIsNotNone(features.grad)
        for k,v in self.decoder.state_dict().items(): torch.testing.assert_close(v,before[k],atol=0,rtol=0)

    def test_eval_determinism_and_train_mode_without_batch_statistics(self):
        self.decoder.eval()
        with torch.no_grad():
            a=self.decoder(self.features); b=self.decoder(self.features)
            self.decoder.train(); c=self.decoder(self.features)
        torch.testing.assert_close(a,b,atol=0,rtol=0)
        torch.testing.assert_close(a,c,atol=0,rtol=0)
        self.assertFalse(any(isinstance(m,nn.BatchNorm2d) for m in self.decoder.modules()))

    def test_batch_independence(self):
        with torch.no_grad():
            a=self.decoder(self.features)
            b=self.decoder(torch.cat((self.features,self.features*3)))[:1]
        torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)

    def test_safe_state_dict_serialization(self):
        buffer=io.BytesIO(); torch.save(self.decoder.state_dict(),buffer); buffer.seek(0)
        restored=RETFoundSegmentationDecoder(DecoderConfig(self.decoder.config.output_size))
        restored.load_state_dict(torch.load(buffer,weights_only=True,map_location='cpu'),strict=True)
        self.decoder.eval(); restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(self.features),self.decoder(self.features),atol=0,rtol=0)

    def test_noncontiguous_features(self):
        x=self.features.transpose(2,3)
        with torch.no_grad():
            torch.testing.assert_close(self.decoder(x),self.decoder(x.contiguous()),atol=0,rtol=0)

    def test_autocast_is_explicitly_disabled(self):
        with torch.no_grad(),torch.autocast('cpu',dtype=torch.bfloat16): y=self.decoder(self.features)
        self.assertEqual(y.dtype,torch.float32)
        with torch.no_grad(): torch.testing.assert_close(y,self.decoder(self.features),atol=0,rtol=0)


class IntegratedSegmenterTests(unittest.TestCase):
    def test_shared_frozen_backbone_parent_train_and_backward(self):
        torch.manual_seed(20261204)
        encoder=synthetic_encoder(); adapter=FrozenRETFoundSpatialAdapter(encoder)
        decoder=RETFoundSegmentationDecoder(); model=FrozenRETFoundSegmenter(adapter,decoder)
        model.train()
        self.assertTrue(decoder.training); self.assertFalse(adapter.training)
        self.assertFalse(any(m.training for m in encoder.modules()))
        self.assertIs(model.adapter.encoder,encoder)
        before={k:v.clone() for k,v in model.state_dict().items()}
        x=torch.zeros(1,3,224,224,requires_grad=True)
        logits=model(x)
        targets=torch.ones(1,2,2,224,224)
        segmentation_loss(logits,targets,torch.tensor([[.5,.5]])).backward()
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in encoder.parameters()))
        self.assertIsNone(x.grad)
        self.assertTrue(all(p.requires_grad and p.grad is not None for p in decoder.parameters()))
        self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),126978)
        for k,v in model.state_dict().items(): torch.testing.assert_close(v,before[k],atol=0,rtol=0)
        model.eval(); self.assertFalse(decoder.training)

    def test_invalid_components(self):
        adapter=FrozenRETFoundSpatialAdapter(synthetic_encoder())
        with self.assertRaises(RetFoundError): FrozenRETFoundSegmenter(None,RETFoundSegmentationDecoder())
        with self.assertRaises(RetFoundError): FrozenRETFoundSegmenter(adapter,nn.Identity())
