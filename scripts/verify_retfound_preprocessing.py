"""Local-only PAPILA comparisons: original versus denormalized encoder input.

Uses development partitions only. No labels, IDs or source paths in figures.
Run with PAPILA_ROOT set; output is restricted to the gitignored outputs tree.
"""
import argparse
import csv
from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from data.retfound_preprocess import preprocess_retfound, IMAGENET_MEAN, IMAGENET_STD


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=os.environ.get('PAPILA_ROOT'))
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'outputs/retfound_preprocessing_check')
    args = parser.parse_args()
    if args.dataset_root is None:
        parser.error('set PAPILA_ROOT or pass --dataset-root; nothing will be downloaded')
    for name in ('FundusImages','ClinicalData','ExpertsSegmentations'):
        if not (args.dataset_root / name).is_dir():
            parser.error(f'dataset directory missing: {name}')
        print(f'{name}: present')
    output = args.output_dir.resolve()
    if not output.is_relative_to((ROOT / 'outputs').resolve()):
        parser.error('outputs must remain under the gitignored repository outputs directory')
    probe = output / 'preview_01.png'
    ignored = subprocess.run(['git','check-ignore','-q',str(probe)], cwd=ROOT)
    if ignored.returncode != 0:
        parser.error('output directory is not ignored by Git')
    with (ROOT / 'results/local/unified_splits.csv').open(encoding='utf-8',newline='') as f:
        rows = list(csv.DictReader(f))
    allowed = [r for r in rows if r['dataset']=='papila' and
               r['partition'] in {'classifier_development','segmentation_only'}]
    chosen = []
    for diagnosis in ('healthy','glaucoma','suspect'):
        for side in ('OD','OS'):
            candidates = sorted((r for r in allowed if r['clinical_diagnosis']==diagnosis
                                 and r['laterality']==side), key=lambda r:r['image_id'])
            if not candidates:
                parser.error('missing development preview category')
            chosen.append(candidates[0])
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for index,row in enumerate(chosen,1):
        path = args.dataset_root / 'FundusImages' / (row['image_id']+'.jpg')
        result = preprocess_retfound(path, row['laterality'], return_metadata=True)
        # Clamp only this display copy; no normalized model values are changed.
        restored = (result.image * torch.tensor(IMAGENET_STD)[:,None,None]
                    + torch.tensor(IMAGENET_MEAN)[:,None,None]).clamp(0,1)
        displayed = Image.fromarray(np.rint(restored.permute(1,2,0).numpy()*255).astype(np.uint8))
        with Image.open(path) as original:
            original.load()
            left = original.copy()
        left.thumbnail((520,520),Image.Resampling.BICUBIC)
        figure = Image.new('RGB',(1120,580),'#eeeeee')
        figure.paste(left,(20+(520-left.width)//2,45+(520-left.height)//2))
        # Nearest display magnification makes the actual 224 raster visible.
        figure.paste(displayed.resize((448,448),Image.Resampling.NEAREST),(616,81))
        draw = ImageDraw.Draw(figure)
        draw.text((20,15),'Original (display scaled)',fill='black')
        draw.text((590,15),'224 x 224 input (normalization reversed for display)',fill='black')
        destination = output / f'preview_{index:02d}.png'
        figure.save(destination)
        records.append({'preview':destination.name,'mapping':asdict(result.mapping),
                        'finite':bool(torch.isfinite(result.image).all()),
                        'shape':list(result.image.shape)})
        print(destination)
    report = {'n_images':len(records),'selection':'six development-only PAPILA eyes; both lateralities and three diagnoses',
              'pipeline':'full frame -> square black pad -> Pillow bicubic 224 -> ImageNet normalization',
              'pillow':Image.__version__, 'torch':torch.__version__,
              'human_visual_review':'pending','records':records}
    (output/'visual_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('previews=6; human_visual_review=pending')


if __name__ == '__main__':
    main()
