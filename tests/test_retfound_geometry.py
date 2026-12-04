"""Analytic mask registration fixtures only; no dataset decoding."""
from dataclasses import replace
import math
import csv
import hashlib
from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from data.mask_utils import MaskIssue
from data.retfound_preprocess import preprocess_retfound, IMAGENET_MEAN, IMAGENET_STD
from data.retfound_segmentation import (
    MASK_NAMES, RegistrationError, register_expert_masks, inverse_binary_mask, inverse_probability_maps,
)
from training.losses import segmentation_loss
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import verify_retfound_geometry as verifier
import cache_retfound_embeddings as cache


def fixture(h=224,w=224):
    image=np.zeros((h,w,3),np.uint8)
    masks={n:np.zeros((h,w),np.uint8) for n in MASK_NAMES}
    return image,masks


class RegistrationTests(unittest.TestCase):
    def test_image_matches_unchanged_approved_preprocessor(self):
        image,masks=fixture(111,235); image[:,:,0]=np.arange(235,dtype=np.uint8)
        result=register_expert_masks(image,masks)
        reference=preprocess_retfound(image,color_order='RGB',return_metadata=True)
        torch.testing.assert_close(result.image,reference.image,atol=0,rtol=0)
        self.assertEqual(result.mapping,reference.mapping)

    def test_image_mask_alignment_without_resampling_blur(self):
        image,masks=fixture(100,224)
        image[20:60,80:120,:]=255
        masks['disc_exp1'][20:60,80:120]=1
        result=register_expert_masks(image,masks)
        rgb=result.image.numpy().transpose(1,2,0)*np.array(IMAGENET_STD)+np.array(IMAGENET_MEAN)
        np.testing.assert_array_equal(rgb[:,:,0]>.5,result.masks['disc_exp1'])
        self.assertEqual(np.argwhere(result.masks['disc_exp1']).min(0).tolist(),[82,80])

    def test_even_odd_and_portrait_padding(self):
        for h,w,pads in ((100,224,(0,62,0,62)),(101,224,(0,61,0,62)),
                         (224,101,(61,0,62,0)),(224,224,(0,0,0,0)),(4,7,(0,1,0,2))):
            with self.subTest(h=h,w=w):
                r=register_expert_masks(*fixture(h,w)); m=r.mapping
                self.assertEqual((m.pad_left,m.pad_top,m.pad_right,m.pad_bottom),pads)

    def test_nearest_sampling_matches_independent_pixel_center_formula(self):
        image,masks=fixture(241,337)
        masks['disc_exp1'][5:230,120:136]=1; masks['disc_exp1'][130:138,10:329]=1
        r=register_expert_masks(image,masks); m=r.mapping
        coordinates=np.floor((np.arange(224)+.5)*337/224).astype(int)
        expected=np.zeros((224,224),np.uint8)
        for y,source_y in enumerate(coordinates-m.pad_top):
            for x,source_x in enumerate(coordinates-m.pad_left):
                if 0<=source_y<241 and 0<=source_x<337:
                    expected[y,x]=masks['disc_exp1'][source_y,source_x]
        np.testing.assert_array_equal(r.masks['disc_exp1'],expected)

    def test_experts_channels_and_weights_remain_separate(self):
        image,masks=fixture()
        for i,n in enumerate(MASK_NAMES): masks[n][10+i,20]=1
        r=register_expert_masks(image,masks)
        self.assertEqual(tuple(r.targets.shape),(2,2,224,224))
        self.assertEqual(r.targets.dtype,torch.float32)
        self.assertEqual(r.weights.tolist(),[.5,.5])
        for i,n in enumerate(MASK_NAMES):
            self.assertEqual(r.targets[i//2,i%2,10+i,20].item(),1)
        self.assertEqual(r.expert_disagreement_original,(2,2))
        self.assertEqual(r.expert_disagreement_target,(2,2))

    def test_preserves_issues_and_outside_disc_without_repair(self):
        image,masks=fixture(); masks['cup_exp1'][5,5]=1
        issue=MaskIssue('synthetic','cup','exp1','self_intersection',1)
        r=register_expert_masks(image,masks,annotation_issues=(issue,))
        self.assertIs(r.annotation_issues[0],issue)
        self.assertEqual(r.cup_outside_disc_original,(1,0))
        self.assertEqual(r.cup_outside_disc_target,(1,0))
        self.assertEqual(r.targets[0,1,5,5].item(),1)

    def test_clinical_laterality_preserved(self):
        for side in ('OD','OS','unknown'):
            r=register_expert_masks(*fixture(7,4),clinical_laterality=side)
            self.assertEqual((r.clinical_laterality,r.augmented_laterality),(side,side))
        with self.assertRaises(ValueError): register_expert_masks(*fixture(),clinical_laterality='left')

    def test_thin_structure_and_small_cup_vanish_are_counted(self):
        image,masks=fixture(448,448)
        masks['cup_exp1'][0,0]=1; masks['disc_exp1'][0,:]=1
        r=register_expert_masks(image,masks)
        reports={x.name:x for x in r.mask_reports}
        self.assertTrue(reports['cup_exp1'].vanished)
        self.assertEqual(reports['cup_exp1'].roundtrip_lost_foreground_pixels,1)
        self.assertTrue(reports['disc_exp1'].vanished)
        self.assertEqual(reports['disc_exp1'].roundtrip_lost_foreground_pixels,448)
        self.assertEqual(reports['cup_exp1'].roundtrip_dice,0)

    def test_roundtrip_loss_is_in_original_units_not_area_difference(self):
        image,masks=fixture(448,448); masks['cup_exp1'][100:120,100:120]=1
        r=register_expert_masks(image,masks); report=r.mask_reports[1]
        self.assertEqual((report.original_foreground_pixels,report.target_foreground_pixels),(400,100))
        self.assertEqual((report.roundtrip_lost_foreground_pixels,report.roundtrip_added_foreground_pixels),(0,0))
        self.assertEqual(report.roundtrip_dice,1)

    def test_empty_masks_report_undefined_dice_without_vanishing(self):
        r=register_expert_masks(*fixture(19,31))
        for report in r.mask_reports:
            self.assertTrue(report.empty_original); self.assertFalse(report.vanished)
            self.assertIsNone(report.roundtrip_dice)

    def test_bool_masks_and_binary_integrity(self):
        image,masks=fixture(31,53)
        masks={n:m.astype(bool) for n,m in masks.items()}; masks['disc_exp1'][4:12,7:20]=True
        r=register_expert_masks(image,masks)
        for m in r.masks.values():
            self.assertEqual(m.dtype,np.uint8); self.assertTrue(set(np.unique(m))<={0,1})

    def test_inputs_not_mutated_or_aliased(self):
        image,masks=fixture(); masks['disc_exp1'][10,10]=1
        before=image.copy(); before_masks={k:v.copy() for k,v in masks.items()}
        r=register_expert_masks(image,masks); r.masks['disc_exp1'][10,10]=0
        np.testing.assert_array_equal(image,before)
        for k in masks: np.testing.assert_array_equal(masks[k],before_masks[k])

    def test_inverse_coordinate_formula_and_roundtrip(self):
        m=register_expert_masks(*fixture(4,7)).mapping
        self.assertEqual(m.original_to_network(0,0),(15.5,47.5))
        for x,y in ((0,0),(6,3),(2.25,1.75),(-.5,-.5)):
            xx,yy=m.network_to_original(*m.original_to_network(x,y))
            self.assertAlmostEqual(xx,x,places=12); self.assertAlmostEqual(yy,y,places=12)

    def test_inverse_probability_geometry_for_224_and_512(self):
        m=register_expert_masks(*fixture(100,224)).mapping
        for size in (224,512):
            p=np.stack([np.full((size,size),.25,np.float32),np.full((size,size),.75,np.float32)])
            result=inverse_probability_maps(p,m)
            self.assertEqual(result.shape,(2,100,224));self.assertEqual(result.dtype,np.float32)
            np.testing.assert_array_equal(result[:,0,0],[.25,.75])

    def test_inverse_binary_exact_at_unit_scale(self):
        image,masks=fixture(101,224); masks['cup_exp2'][3:19,1:24]=1
        r=register_expert_masks(image,masks)
        np.testing.assert_array_equal(inverse_binary_mask(r.masks['cup_exp2'],r.mapping),masks['cup_exp2'])

    def test_existing_loss_interface_and_independent_expected_value(self):
        image,masks=fixture(); masks={n:np.ones_like(m) for n,m in masks.items()}
        r=register_expert_masks(image,masks)
        loss=segmentation_loss(torch.zeros(1,2,224,224),r.targets[None],r.weights[None])
        n=224*224; expected=math.log(2)+1-(n+1)/(1.5*n+1)
        self.assertAlmostEqual(loss.item(),expected,places=6)

    def test_invalid_image_contract(self):
        image,masks=fixture()
        for x in (None,image.astype(float),image[:,:,0],image[:0],image[:,:,:2]):
            with self.assertRaises(RegistrationError): register_expert_masks(x,masks)

    def test_invalid_masks_fail_before_preprocessing(self):
        image,masks=fixture()
        bad=[None,{},dict(masks,extra=masks['disc_exp1'])]
        for value in (np.zeros((223,224),np.uint8),np.ones((224,224),np.float32),
                      np.full((224,224),2,np.uint8),np.full((224,224),np.nan),None):
            bad.append(dict(masks,cup_exp1=value))
        with patch('data.retfound_segmentation.preprocess_retfound',side_effect=AssertionError('preprocessed')):
            for maskset in bad:
                with self.assertRaises(RegistrationError): register_expert_masks(image,maskset)

    def test_invalid_issue_records(self):
        for issues in ([],('repair',),None):
            with self.assertRaises(RegistrationError): register_expert_masks(*fixture(),annotation_issues=issues)

    def test_invalid_inverse_mapping_and_probabilities(self):
        r=register_expert_masks(*fixture(4,7)); p=np.zeros((2,224,224),np.float32)
        for m in (None,replace(r.mapping,pad_top=2),replace(r.mapping,source_width=-1),replace(r.mapping,output_size=512)):
            with self.assertRaises(RegistrationError): inverse_probability_maps(p,m)
        for bad in (p.astype(float),np.zeros((2,112,112),np.float32),p+2,p+np.nan):
            with self.assertRaises(RegistrationError): inverse_probability_maps(bad,r.mapping)
        with self.assertRaises(RegistrationError): inverse_binary_mask(np.zeros((512,512),np.uint8),r.mapping)


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'split.csv'; self.rows=[]; patient=0
        for fold,count in enumerate((24,24,23,22,22)):
            for _ in range(count):
                patient+=1
                for side in ('OD','OS'):
                    self.rows.append(dict(dataset='papila',image_id=f'RET{patient:03d}{side}',
                        patient_group=str(patient),partition='classifier_development',cv_fold=str(fold),
                        laterality=side,duplicate_group='',included_in_classifier_development='true',clinical_diagnosis='healthy'))
        self.selected=[r['image_id'] for r in self.rows[:6]]

    def validate(self, selected=None):
        with self.path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=self.rows[0]);writer.writeheader();writer.writerows(self.rows)
        sha=hashlib.sha256(self.path.read_bytes()).hexdigest()
        with (patch.object(verifier,'SPLIT_SHA256',sha),
              patch.object(verifier,'validate_selection',side_effect=lambda p,s: cache.validate_selection(p,s,expected_sha=sha)),
              patch.object(verifier.Image,'open',side_effect=AssertionError('Image accessed'))):
            return verifier.validate_six(self.path,self.selected if selected is None else selected)

    def test_exact_six_sorted_paired_eyes_validated_without_decoding(self):
        result=self.validate(self.selected[::-1])
        self.assertEqual([r['image_id'] for r in result],self.selected)

    def test_forbidden_partitions_rejected_before_image_access(self):
        for partition in ('calibration','threshold_selection','final_test','segmentation_only','chaksu_auxiliary'):
            self.rows[0]['partition']=self.rows[1]['partition']=partition
            with self.assertRaises(ValueError): self.validate()

    def test_count_duplicates_traversal_and_unpaired_selection_rejected(self):
        for selected in ([],self.selected[:5],self.selected+[self.selected[0]],self.selected[:5]+['../image'],
                         self.selected[:5]+[self.selected[0]],self.selected[:5]+[self.rows[6]['image_id']]):
            with self.assertRaises(ValueError): self.validate(selected)

    def test_patient_fold_and_total_coverage_rejected(self):
        self.rows[0]['cv_fold']='1'
        with self.assertRaises(ValueError): self.validate()
        self.rows[1]['cv_fold']='1'
        with self.assertRaises(ValueError): self.validate()
