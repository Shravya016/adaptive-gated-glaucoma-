"""Exactly six explicitly selected development eyes; local visual checks only.

Selection JSON contains six eye identifiers and stays Git-ignored. Validate the
frozen split and all selected roles before opening any image or annotation.
No checkpoint, inference, optimizer or network access. No default eye selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import gc
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import psutil
from skimage.measure import find_contours

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from cache_retfound_embeddings import validate_selection, coverage, SPLIT_SHA256, EXPECTED_FOLD_PATIENTS
from data.mask_utils import masks_for_eye
from data.papila import Contour, EyeRecord, validate_contour_points
from data.retfound_preprocess import IMAGENET_MEAN, IMAGENET_STD
from data.retfound_segmentation import MASK_NAMES, register_expert_masks, inverse_binary_mask


def validate_six(split_path, selected):
    if (not isinstance(selected,list) or len(selected)!=6
            or any(not isinstance(s,str) for s in selected) or len(set(selected))!=6):
        raise ValueError('Exactly six distinct explicit development eyes are required')
    # Reuse the existing read-only validator without expanding its three-eye
    # extraction scope. Both batches validate BEFORE this function returns.
    chosen = validate_selection(split_path,selected[:3])+validate_selection(split_path,selected[3:])
    raw=Path(split_path).read_bytes()
    if hashlib.sha256(raw).hexdigest()!=SPLIT_SHA256: raise ValueError('Split changed')
    rows=list(csv.DictReader(raw.decode('utf-8').splitlines()))
    development=[r for r in rows if r['dataset']=='papila' and r['partition']=='classifier_development']
    expected={'eyes':230,'patients':115,'eyes_by_fold':{k:2*v for k,v in EXPECTED_FOLD_PATIENTS.items()},
              'patients_by_fold':EXPECTED_FOLD_PATIENTS}
    if coverage(development)!=expected: raise ValueError('Frozen development coverage differs')
    patients=Counter(r['patient_group'] for r in chosen)
    if len(patients)!=3 or set(patients.values())!={2}: raise ValueError('Select both eyes of three patients')
    return sorted(chosen,key=lambda r:r['image_id'])


def private_directory(path):
    resolved=Path(path).resolve()
    if not resolved.is_relative_to((ROOT/'results/local/retfound_geometry').resolve()):
        raise ValueError('Visual output must be under results/local/retfound_geometry')
    if resolved.exists(): raise ValueError('Choose a new directory; preserve earlier visual evidence')
    if subprocess.run(['git','check-ignore','-q',str(resolved/'probe.png')],cwd=ROOT).returncode:
        raise ValueError('Output is not Git-ignored')
    return resolved


def read_eye(root,row):
    image_id=row['image_id']; image_path=root/'FundusImages'/f'{image_id}.jpg'
    expected=[image_path]+[root/'ExpertsSegmentations'/'Contours'/f'{image_id}_{n}.txt' for n in MASK_NAMES]
    for path in expected:
        if not path.is_file() or not path.resolve().is_relative_to(root.resolve()) or path.resolve().name!=path.name:
            raise ValueError('Selected source file missing or outside its declared dataset root')
    with Image.open(image_path) as opened:
        if opened.mode!='RGB': raise ValueError('Expected RGB development image')
        image=np.asarray(opened).copy()
    h,w=image.shape[:2]; contours=[]
    for name,path in zip(MASK_NAMES,expected[1:]):
        structure,expert=name.split('_')
        points=validate_contour_points(np.loadtxt(path),w,h,source='selected annotation')
        contours.append(Contour(structure,expert,points,path.name))
    # Diagnosis is unused by mask rasterization; do not invent a clinical label.
    record=EyeRecord(int(row['patient_group']),row['laterality'],image_path,w,h,-1,tuple(contours))
    masks=masks_for_eye(record)
    return image,masks


def draw(image, original, registered, path):
    transformed=registered.image.numpy().transpose(1,2,0)*np.array(IMAGENET_STD)+np.array(IMAGENET_MEAN)
    fig,axes=plt.subplots(2,3,figsize=(14,9))
    for e in (1,2):
        original_pair=[getattr(original,f'{s}_exp{e}') for s in ('disc','cup')]
        target_pair=[registered.masks[f'{s}_exp{e}'] for s in ('disc','cup')]
        inverse_pair=[inverse_binary_mask(m,registered.mapping) for m in target_pair]
        for col,(background,pair,title) in enumerate(zip((image,np.clip(transformed,0,1),image),
                (original_pair,target_pair,inverse_pair),('Original','RETFound 224','Inverse-mapped 224 masks'))):
            ax=axes[e-1,col]; ax.imshow(background)
            for mask,color in zip(pair,('lime','cyan')):
                # Explicit polylines avoid retaining full-resolution matplotlib
                # contour grids for every panel/eye. Pixel-center coordinates.
                for line in find_contours(mask, .5):
                    ax.plot(line[:,1],line[:,0],color=color,linewidth=1)
            ax.set_title(f'Expert {e}: {title}'); ax.axis('off')
    fig.suptitle('Local development geometry only: green disc / cyan cup; no model prediction')
    fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)
    del fig, axes
    gc.collect()  # release matplotlib cycles before the next full-size eye


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--selection',type=Path,required=True)
    parser.add_argument('--split',type=Path,default=ROOT/'results/local/unified_splits.csv')
    parser.add_argument('--papila-root',type=Path,default=os.environ.get('PAPILA_ROOT'))
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    selected=json.loads(args.selection.read_text())
    rows=validate_six(args.split,selected)
    output=private_directory(args.output_dir)
    if args.papila_root is None or not (args.papila_root/'FundusImages').is_dir():
        parser.error('Existing PAPILA_ROOT containing FundusImages is required')
    output.mkdir(parents=True)
    (output/'selection.json').write_text(json.dumps(rows,indent=2)+'\n')
    start=time.perf_counter(); reports=[]; reference_mismatches=0; triggers=0
    for index,row in enumerate(rows,1):
        # Recheck all six immediately before each decode, not just the current row.
        validate_six(args.split,selected)
        image,original=read_eye(args.papila_root,row)
        masks={n:getattr(original,n) for n in MASK_NAMES}
        result=register_expert_masks(image,masks,clinical_laterality=row['laterality'],annotation_issues=original.issues)
        m=result.mapping
        indices=np.floor((np.arange(224)+.5)*m.square_size/224).astype(int)
        yy=indices-m.pad_top; xx=indices-m.pad_left
        for name,mask in masks.items():
            reference=np.zeros((224,224),np.uint8)
            valid_y=(yy>=0)&(yy<image.shape[0]); valid_x=(xx>=0)&(xx<image.shape[1])
            reference[np.ix_(valid_y,valid_x)]=mask[np.ix_(yy[valid_y],xx[valid_x])]
            reference_mismatches+=int(np.count_nonzero(reference!=result.masks[name]))
        trigger=reference_mismatches>0 or any(r.vanished or (r.roundtrip_dice is not None and r.roundtrip_dice<.90) for r in result.mask_reports)
        triggers+=int(trigger)
        draw(image,original,result,output/f'eye_{index:02d}.png')
        local={'image_id':row['image_id'],'mapping':asdict(m),'laterality':result.clinical_laterality,
               'reports':[asdict(r) for r in result.mask_reports],
               'annotation_issues':[asdict(i) for i in result.annotation_issues],
               'cup_outside_original':result.cup_outside_disc_original,'cup_outside_target':result.cup_outside_disc_target,
               'disagreement_original':result.expert_disagreement_original,'disagreement_target':result.expert_disagreement_target}
        reports.append(local)
        (output/f'eye_{index:02d}.json').write_text(json.dumps(local,indent=2)+'\n')
        print(f'Geometry eye {index}/6: reference mismatches={reference_mismatches}, review trigger={trigger}',flush=True)
        if trigger: break  # material loss or mismatch requires visual review before further eyes
    all_masks=[m for eye in reports for m in eye['reports']]
    aggregate={'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        'split_sha256':SPLIT_SHA256,'eyes_checked':len(reports),'patients_selected':3,'permitted_eyes':6,
        'selected_fold_counts':dict(Counter(r['cv_fold'] for r in rows)),
        'masks_checked':len(all_masks),'reference_mismatched_pixels':reference_mismatches,
        'vanished_structures':sum(m['vanished'] for m in all_masks),'review_triggers':triggers,
        'original_foreground_pixels':sum(m['original_foreground_pixels'] for m in all_masks),
        'roundtrip_lost_foreground_pixels':sum(m['roundtrip_lost_foreground_pixels'] for m in all_masks),
        'roundtrip_added_foreground_pixels':sum(m['roundtrip_added_foreground_pixels'] for m in all_masks),
        'minimum_roundtrip_dice':min((m['roundtrip_dice'] for m in all_masks if m['roundtrip_dice'] is not None),default=None),
        'annotation_issue_count':sum(len(r['annotation_issues']) for r in reports),
        'original_cup_outside_disc_pixels':sum(sum(r['cup_outside_original']) for r in reports),
        'target_cup_outside_disc_pixels':sum(sum(r['cup_outside_target']) for r in reports),
        'seconds':time.perf_counter()-start,'peak_rss_bytes':getattr(psutil.Process().memory_info(),'peak_wset',None),
        'medical_data_uploaded':False,'model_inference_calls':0,'optimizer_updates':0,
        'visual_review_completed':False,'source_sha256':{p:hashlib.sha256((ROOT/p).read_bytes().replace(b'\r\n',b'\n')).hexdigest()
        for p in ('src/data/retfound_segmentation.py','scripts/verify_retfound_geometry.py')}}
    aggregate['local_artifact_bytes_before_summary']=sum(p.stat().st_size for p in output.iterdir() if p.is_file())
    (output/'aggregate.json').write_text(json.dumps(aggregate,indent=2)+'\n')
    print(json.dumps(aggregate,indent=2))
    return 0 if len(reports)==6 and not triggers else 2


if __name__=='__main__':
    raise SystemExit(main())
