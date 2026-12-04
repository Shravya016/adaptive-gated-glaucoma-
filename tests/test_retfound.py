"""Lightweight frozen encoder checks; no official weights or real images needed."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.retfound import (FrozenRETFoundEncoder, RetFoundError, _build_backbone,
                             _read_checkpoint, _validate_state)


class TinyBackbone(nn.Module):
    num_features = 1024

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([2.0]))
        self.dropout = nn.Dropout(0.9)

    def forward_features(self, x):
        # Hand expectation: CLS = 2 * image mean. Patch i adds i, so
        # accidental patch averaging would produce a different result.
        values = self.dropout(x.mean((1, 2, 3))) * self.weight
        tokens = values[:, None, None] + torch.arange(197, device=x.device)[None, :, None]
        return tokens.expand(-1, -1, 1024)


class FrozenEncoderTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "fixture.pth"
        torch.save({"model": TinyBackbone().state_dict(), "args": argparse.Namespace(test=True)}, self.path)
        self.factory = patch("models.retfound._build_backbone", side_effect=TinyBackbone)
        self.factory.start()
        self.addCleanup(self.factory.stop)
        self.model = FrozenRETFoundEncoder(self.path)

    def test_hand_calculated_cls_and_batch(self):
        x = torch.stack((torch.ones(3, 224, 224), torch.full((3, 224, 224), 3.0)))
        y = self.model(x)
        self.assertEqual(tuple(y.shape), (2, 1024))
        torch.testing.assert_close(y[0], torch.full((1024,), 2.0), rtol=0, atol=0)
        torch.testing.assert_close(y[1], torch.full((1024,), 6.0), rtol=0, atol=0)
        torch.testing.assert_close(y[:1], self.model(x[:1]), rtol=0, atol=0)

    def test_frozen_eval_under_parent_training(self):
        parent = nn.Sequential(self.model)
        parent.train()
        self.assertFalse(any(m.training for m in self.model.modules()))
        self.assertTrue(all(not p.requires_grad for p in self.model.parameters()))
        x = torch.ones(1, 3, 224, 224, requires_grad=True)
        self.assertFalse(self.model(x).requires_grad)

    def test_repeated_inference_and_direct_child_train(self):
        x = torch.ones(1, 3, 224, 224)
        y = self.model(x)
        self.model.backbone.train()
        torch.testing.assert_close(y, self.model(x), rtol=0, atol=0)
        self.assertFalse(self.model.backbone.training)

    def test_invalid_shapes(self):
        for shape in ((3,224,224),(0,3,224,224),(1,1,224,224),(1,3,223,224)):
            with self.subTest(shape=shape), self.assertRaises(RetFoundError):
                self.model(torch.zeros(shape))

    def test_invalid_dtype_and_type(self):
        for dtype in (torch.int64, torch.float16, torch.float64):
            with self.subTest(dtype=dtype), self.assertRaises(RetFoundError):
                self.model(torch.zeros(1,3,224,224,dtype=dtype))
        with self.assertRaises(RetFoundError): self.model([])

    def test_nonfinite_input(self):
        for value in (float('nan'), float('inf'), -float('inf')):
            with self.subTest(value=value), self.assertRaises(RetFoundError):
                self.model(torch.full((1,3,224,224), value))

    def test_bad_output(self):
        for output in (torch.zeros(1,196,1024),torch.full((1,197,1024),float('nan'))):
            with patch.object(self.model.backbone,'forward_features',return_value=output):
                with self.assertRaises(RetFoundError): self.model(torch.zeros(1,3,224,224))

    def test_cpu_and_autocast(self):
        with torch.autocast('cpu',dtype=torch.bfloat16):
            y=self.model(torch.ones(1,3,224,224))
        self.assertEqual(y.dtype,torch.float32)
        self.assertEqual(y.device.type,'cpu')
        self.assertTrue(torch.isfinite(y).all())

    def test_device_mismatch(self):
        with self.assertRaisesRegex(RetFoundError,'same device'):
            self.model(torch.empty(1,3,224,224,device='meta'))

    def test_coverage_and_namespace(self):
        r=asdict(self.model.loading_report)
        self.assertEqual(r['loaded_tensors'],1)
        self.assertEqual(r['required_parameters'],1)
        self.assertEqual(r['missing_keys'],())
        self.assertEqual(r['unexpected_keys'],())


class CheckpointValidationTests(unittest.TestCase):
    def setUp(self):
        self.expected={'weight':torch.zeros(2,3)}

    def test_missing_backbone(self):
        with self.assertRaisesRegex(RetFoundError,'Missing backbone'):
            _validate_state({},self.expected)

    def test_wrong_shape(self):
        with self.assertRaisesRegex(RetFoundError,'Shape mismatch'):
            _validate_state({'weight':torch.ones(3,2)},self.expected)

    def test_wrong_dtype_and_nonfinite(self):
        for value in (torch.ones(2,3,dtype=torch.float64),torch.full((2,3),float('nan'))):
            with self.assertRaises(RetFoundError): _validate_state({'weight':value},self.expected)

    def test_explicit_unused_allowlist(self):
        state={'weight':torch.ones(2,3),'decoder_blocks.0.norm1.weight':torch.ones(512),'mask_token':torch.zeros(1,1,512)}
        r=_validate_state(state,self.expected)
        self.assertEqual(r.loaded_parameters,6)
        self.assertEqual(r.loaded_tensors,1)
        self.assertEqual(len(r.unused_keys),2)
        for key in ('decoder_surprise','decoder_blocks.8.norm1.weight','head.weight','fc_norm.weight'):
            with self.subTest(key=key), self.assertRaisesRegex(RetFoundError,'unexpected keys'):
                _validate_state(dict(state,**{key:torch.ones(1)}),self.expected)

    def test_nontensor(self):
        with self.assertRaisesRegex(RetFoundError,'not a tensor'):
            _validate_state({'weight':'invalid'},self.expected)

    def test_safe_loading_and_malformed_structure(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'test.pth'
            with self.assertRaises(FileNotFoundError): _read_checkpoint(path)
            for payload in ([],{'model':[]},{'model':{}}, {'model':{'bad':object()}}):
                torch.save(payload,path)
                with self.assertRaises(RetFoundError): _read_checkpoint(path)
            path.write_bytes(b'incomplete checkpoint')
            with self.assertRaisesRegex(RetFoundError,'Safe checkpoint loading failed'):
                _read_checkpoint(path)
            torch.save(self.expected,path)
            torch.testing.assert_close(_read_checkpoint(path)['weight'],self.expected['weight'])

    def test_architecture_without_full_allocation(self):
        model=_build_backbone()
        self.assertEqual(model.num_features,1024)
        self.assertEqual(len(model.blocks),24)
        self.assertEqual(model.patch_embed.patch_size,(16,16))
        self.assertEqual(model.patch_embed.num_patches,196)
        self.assertEqual(tuple(model.pos_embed.shape),(1,197,1024))
        self.assertEqual(tuple(model.cls_token.shape),(1,1,1024))
        self.assertIsInstance(model.head,nn.Identity)
        self.assertIsInstance(model.fc_norm,nn.Identity)
        for block in model.blocks:
            self.assertEqual(block.attn.num_heads,16)
            self.assertIsNotNone(block.attn.qkv.bias)
            self.assertEqual(block.mlp.fc1.out_features,4096)
        self.assertTrue(all(m.eps==1e-6 for m in model.modules() if isinstance(m,nn.LayerNorm)))
        self.assertTrue(all(m.p==0 for m in model.modules() if isinstance(m,nn.Dropout)))
        # Independent ViT parameter formula: embedding + 24 blocks + final LN.
        embedding=1024+197*1024+1024*3*16*16+1024
        block=4*1024+3*1024*1024+3*1024+1024*1024+1024+2*1024*4096+4096+1024
        self.assertEqual(sum(p.numel() for p in model.parameters()),embedding+24*block+2*1024)
        self.assertTrue(all(p.is_meta for p in model.parameters()))


if __name__ == '__main__':
    unittest.main()
