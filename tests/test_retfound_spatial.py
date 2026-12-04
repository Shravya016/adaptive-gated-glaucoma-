"""Synthetic adapter tests only: no medical images or actual checkpoint reads."""
from functools import partial
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import torch
from torch import nn
from timm.models.vision_transformer import VisionTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from models.retfound import FrozenRETFoundEncoder, RetFoundError
from models.retfound_spatial import FrozenRETFoundSpatialAdapter, patch_tokens_to_grid


class MockBackbone(nn.Module):
    """Emit a known post-norm sequence, with explicit approved contract metadata."""
    num_features = 1024
    num_prefix_tokens = 1
    num_reg_tokens = 0
    reg_token = None
    dynamic_img_size = False
    no_embed_class = False

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([2.0]))
        self.dropout = nn.Dropout(.9)
        self.norm = nn.LayerNorm(1024, eps=1e-6)
        self.register_buffer('cls_token', torch.zeros(1, 1, 1024))
        self.register_buffer('pos_embed', torch.zeros(1, 197, 1024))
        self.patch_embed = SimpleNamespace(img_size=(224,224), patch_size=(16,16),
            grid_size=(14,14), num_patches=196, flatten=True, strict_img_size=True,
            dynamic_img_pad=False)
        self.observed = []

    def forward_features(self, images):
        self.observed.append((torch.is_grad_enabled(), self.training,
                              torch.is_autocast_enabled(images.device.type)))
        base = self.dropout(images.mean((1,2,3))) * self.weight
        cls = base[:,None,None].expand(-1,1,1024)
        patches = (base[:,None,None]*1000000
                   + 1000*torch.arange(196,device=images.device)[None,:,None]
                   + torch.arange(1024,device=images.device)[None,None,:])
        return torch.cat((cls,patches),dim=1)


def synthetic_encoder(factory=MockBackbone):
    state = factory().state_dict()
    with patch('models.retfound._read_checkpoint',return_value=state) as read, \
         patch('models.retfound._build_backbone',side_effect=factory) as build:
        encoder = FrozenRETFoundEncoder('synthetic-only-unused-path')
        read.assert_called_once()
        build.assert_called_once()
    return encoder


class SpatialAdapterTests(unittest.TestCase):
    def setUp(self):
        self.encoder = synthetic_encoder()
        self.model = FrozenRETFoundSpatialAdapter(self.encoder)
        self.x = torch.zeros(1,3,224,224)

    def test_shares_one_encoder_without_loading_or_new_parameters(self):
        with (patch('models.retfound._read_checkpoint',side_effect=AssertionError('loaded')),
              patch('models.retfound._build_backbone',side_effect=AssertionError('built'))):
            another = FrozenRETFoundSpatialAdapter(self.encoder)
        self.assertIs(another.encoder, self.encoder)
        self.assertEqual({id(p) for p in another.parameters()}, {id(p) for p in self.encoder.parameters()})
        self.assertIs(another.encoder.loading_report, self.encoder.loading_report)

    def test_tokens_exclude_cls_with_hand_calculated_values(self):
        tokens = self.model.patch_tokens(self.x)
        self.assertEqual(tuple(tokens.shape),(1,196,1024))
        self.assertEqual(tokens[0,0,7].item(),7)
        self.assertEqual(tokens[0,14,7].item(),14007)
        self.assertEqual(tokens[0,195,1023].item(),196023)

    def test_raster_grid_order_every_coordinate(self):
        grid = self.model(self.x)
        expected = torch.tensor([[1000*(14*r+s)+7 for s in range(14)] for r in range(14)],dtype=torch.float32)
        torch.testing.assert_close(grid[0,7],expected,rtol=0,atol=0)
        self.assertEqual(tuple(grid.shape),(1,1024,14,14))
        self.assertTrue(grid.is_contiguous())

    def test_batch_and_singleton_agree(self):
        images = torch.stack((torch.ones(3,224,224),torch.full((3,224,224),3.0)))
        result = self.model(images)
        self.assertEqual(tuple(result.shape),(2,1024,14,14))
        self.assertEqual(result[0,7,2,3].item(),2031007)
        self.assertEqual(result[1,7,2,3].item(),6031007)
        torch.testing.assert_close(result[1:],self.model(images[1:]),rtol=0,atol=0)

    def test_only_existing_global_encoder_is_accepted(self):
        for value in (None, MockBackbone(), 'checkpoint.pth'):
            with self.assertRaises(RetFoundError): FrozenRETFoundSpatialAdapter(value)

    def test_special_token_contract_rejects_other_layouts(self):
        changes = [('num_prefix_tokens',0),('num_prefix_tokens',2),('num_reg_tokens',1),
                   ('reg_token',torch.zeros(1,1,1024)),('dist_token',torch.zeros(1,1,1024)),
                   ('cls_token',None),('cls_token',torch.zeros(1,2,1024)),
                   ('pos_embed',torch.zeros(1,198,1024))]
        for field,value in changes:
            with self.subTest(field=field), patch.object(self.encoder.backbone,field,value,create=True):
                with self.assertRaises(RetFoundError): self.model(self.x)
                with self.assertRaises(RetFoundError): FrozenRETFoundSpatialAdapter(self.encoder)

    def test_fixed_geometry_no_dynamic_interpolation(self):
        changes = [('img_size',(512,512)),('patch_size',(14,14)),('grid_size',(7,28)),
                   ('num_patches',195),('flatten',False),('strict_img_size',False),('dynamic_img_pad',True)]
        for field,value in changes:
            with self.subTest(field=field), patch.object(self.encoder.backbone.patch_embed,field,value):
                with self.assertRaises(RetFoundError): self.model(self.x)
        for field in ('dynamic_img_size','no_embed_class'):
            with patch.object(self.encoder.backbone,field,True):
                with self.assertRaises(RetFoundError): self.model(self.x)

    def test_final_normalization_contract_is_required(self):
        for norm in (nn.Identity(),nn.LayerNorm(1024,eps=1e-5),nn.LayerNorm(8,eps=1e-6),
                     nn.LayerNorm(1024,eps=1e-6,elementwise_affine=False)):
            with patch.object(self.encoder.backbone,'norm',norm):
                with self.assertRaises(RetFoundError): self.model(self.x)

    def test_invalid_input_shapes_before_backbone(self):
        for shape in ((3,224,224),(0,3,224,224),(1,1,224,224),(1,3,223,224),(1,3,512,512)):
            with self.subTest(shape=shape), self.assertRaises(RetFoundError): self.model(torch.zeros(shape))
        self.assertEqual(self.encoder.backbone.observed,[])

    def test_invalid_input_type_dtype_layout_device(self):
        values = [[],self.x.double(),self.x.half(),self.x.to(torch.int64),self.x.to_sparse(),
                  torch.empty(1,3,224,224,device='meta')]
        for value in values:
            with self.assertRaises(RetFoundError): self.model(value)

    def test_nonfinite_input_rejected_before_backbone(self):
        for value in (float('nan'),float('inf'),-float('inf')):
            with self.assertRaises(RetFoundError): self.model(torch.full_like(self.x,value))
        self.assertEqual(self.encoder.backbone.observed,[])

    def test_backbone_dtype_must_remain_float32(self):
        self.encoder.double()
        with self.assertRaisesRegex(RetFoundError,'float32 encoder'): self.model(self.x)

    def test_wrong_output_type_count_batch_width_dtype_layout(self):
        outputs = [None, [],torch.zeros(1,1024),torch.zeros(1,196,1024),torch.zeros(1,198,1024),
                   torch.zeros(2,197,1024),torch.zeros(1,197,8),torch.zeros(1,197,1024,dtype=torch.float64),
                   torch.zeros(1,197,1024).to_sparse(),torch.empty(1,197,1024,device='meta')]
        for output in outputs:
            with patch.object(self.encoder.backbone,'forward_features',return_value=output):
                with self.assertRaises(RetFoundError): self.model(self.x)

    def test_nonfinite_patch_and_cls_outputs_are_rejected(self):
        for token in (0,1,196):
            for value in (float('nan'),float('inf'),-float('inf')):
                output=torch.zeros(1,197,1024); output[0,token,0]=value
                with patch.object(self.encoder.backbone,'forward_features',return_value=output):
                    with self.assertRaises(RetFoundError): self.model(self.x)

    def test_parent_training_cannot_activate_adapter(self):
        nn.Sequential(self.model).train()
        self.assertFalse(any(m.training for m in self.model.modules()))
        self.assertTrue(all(not p.requires_grad for p in self.model.parameters()))
        self.assertIs(self.model.train(True),self.model)
        with self.assertRaises(ValueError): self.model.train(1)

    def test_direct_child_toggles_recovered_and_no_grad_inside_backbone(self):
        self.encoder.backbone.train()
        self.encoder.requires_grad_(True)
        self.model(self.x.requires_grad_(True))
        self.assertEqual(self.encoder.backbone.observed[-1],(False,False,False))
        self.assertTrue(all(not p.requires_grad for p in self.encoder.parameters()))
        self.assertFalse(any(m.training for m in self.encoder.modules()))

    def test_requires_grad_request_keeps_adapter_frozen(self):
        self.assertIs(self.model.requires_grad_(True),self.model)
        self.assertTrue(all(not p.requires_grad for p in self.model.parameters()))
        with self.assertRaises(ValueError): self.model.requires_grad_('yes')

    def test_detached_outputs_even_under_enabled_grad(self):
        self.x.requires_grad_(True)
        with torch.enable_grad():
            for output in (self.model(self.x),self.model.patch_tokens(self.x)):
                self.assertFalse(output.requires_grad)
                self.assertIsNone(output.grad_fn)
        self.assertIsNone(self.x.grad)

    def test_autocast_disabled_and_outputs_float32(self):
        with torch.autocast('cpu',dtype=torch.bfloat16): result=self.model(self.x)
        self.assertEqual(result.dtype,torch.float32)
        self.assertEqual(self.encoder.backbone.observed[-1],(False,False,False))

    def test_repeated_inference_and_weights_unchanged(self):
        before={k:v.clone() for k,v in self.encoder.state_dict().items()}
        first=self.model(self.x)
        torch.testing.assert_close(first,self.model(self.x),rtol=0,atol=0)
        for key,value in self.encoder.state_dict().items(): torch.testing.assert_close(value,before[key],rtol=0,atol=0)

    def test_existing_global_output_unchanged(self):
        x=torch.stack((torch.ones(3,224,224),torch.full((3,224,224),3.0)))
        before=self.encoder(x)
        self.model(x)
        after=self.encoder(x)
        torch.testing.assert_close(before,after,rtol=0,atol=0)
        torch.testing.assert_close(after[:,0],torch.tensor([2.,6.]),rtol=0,atol=0)

    def test_minimal_decoder_interface_gradient_probe_without_updates(self):
        # Test-only 1x1 consumer, no optimizer/parameter update or real decoder.
        consumer=nn.Conv2d(1024,2,1)
        parent=nn.Sequential(self.model,consumer).train()
        x=self.x.requires_grad_(True)
        output=parent(x)
        self.assertEqual(tuple(output.shape),(1,2,14,14))
        output.mean().backward()
        self.assertIsNotNone(consumer.weight.grad)
        self.assertIsNone(x.grad)
        self.assertTrue(all(p.grad is None for p in self.encoder.parameters()))
        self.assertFalse(self.model.training)


class SpatialGridTests(unittest.TestCase):
    def test_noncontiguous_token_input_and_hand_mapping(self):
        tokens=torch.arange(1024*196,dtype=torch.float32).reshape(1,1024,196).transpose(1,2)
        result=patch_tokens_to_grid(tokens)
        self.assertTrue(result.is_contiguous())
        self.assertEqual(result[0,7,2,3].item(),7*196+2*14+3)

    def test_helper_detaches_requires_grad_input(self):
        tokens=torch.ones(1,196,1024,requires_grad=True)
        result=patch_tokens_to_grid(tokens)
        self.assertFalse(result.requires_grad)
        self.assertIsNone(result.grad_fn)

    def test_helper_rejects_invalid_shapes_dtype_nonfinite_and_device(self):
        for value in (None,torch.zeros(0,196,1024),torch.zeros(1,197,1024),torch.zeros(1,196,8),
                      torch.zeros(1,196,1024,dtype=torch.float64),torch.full((1,196,1024),float('nan')),
                      torch.full((1,196,1024),float('inf')),torch.empty(1,196,1024,device='meta')):
            with self.assertRaises(RetFoundError): patch_tokens_to_grid(value)


class InstalledTimmContractTests(unittest.TestCase):
    def test_actual_timm_patch_order_and_final_norm_without_large_transformer(self):
        # Real timm patch embedding/sequence/norm, depth zero: about 1M parameters.
        def factory():
            return VisionTransformer(img_size=224,patch_size=16,in_chans=3,num_classes=0,
                embed_dim=1024,depth=0,num_heads=16,global_pool='token',fc_norm=False,
                norm_layer=partial(nn.LayerNorm,eps=1e-6))
        encoder=synthetic_encoder(factory)
        backbone=encoder.backbone
        class AddFour(nn.Module):
            def forward(self,x):
                result=x.clone(); result[:,:,0]+=4; return result
        backbone.blocks=nn.Sequential(AddFour())
        with torch.no_grad():
            backbone.patch_embed.proj.weight.zero_(); backbone.patch_embed.proj.bias.zero_()
            backbone.patch_embed.proj.weight[0,0,0,0]=1
            backbone.patch_embed.proj.weight[1,1,0,0]=1
            backbone.pos_embed.zero_(); backbone.cls_token.zero_()
            backbone.norm.weight.fill_(2); backbone.norm.bias.fill_(3)
        adapter=FrozenRETFoundSpatialAdapter(encoder)
        x=torch.zeros(1,3,224,224); x[:,1]=3
        for r in range(14):
            for s in range(14): x[0,0,16*r:16*(r+1),16*s:16*(s+1)]=1+14*r+s
        tokens=adapter.patch_tokens(x); grid=adapter(x)
        for r,s in ((0,0),(0,13),(1,0),(13,13)):
            first=5+14*r+s  # raster patch value + controlled last-block offset
            mean=(first+3)/1024
            variance=(first*first+9)/1024-mean*mean
            expected=2*(torch.tensor([first,3.,0.])-mean)/(variance+1e-6)**.5+3
            torch.testing.assert_close(grid[0,:3,r,s],expected,atol=1e-5,rtol=1e-5)
            torch.testing.assert_close(tokens[0,14*r+s,:3],grid[0,:3,r,s],atol=0,rtol=0)
        torch.testing.assert_close(encoder(x),backbone.forward_features(x)[:,0,:],atol=0,rtol=0)
        self.assertLess(sum(p.numel() for p in backbone.parameters()),1100000)


if __name__ == '__main__':
    unittest.main()
