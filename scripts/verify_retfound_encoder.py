"""Small local-only official-checkpoint smoke check; no training or feature cache.

Run from the repo with PAPILA_ROOT set. Produces aggregate JSON and a plot under
ignored outputs/. Reads exactly three deterministically selected development eyes.
"""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import torch
import torchvision
import timm

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from data.retfound_preprocess import preprocess_retfound
from models.retfound import FrozenRETFoundEncoder


def memory():
    # psutil is optional reporting only, already available through local Jupyter.
    try:
        import psutil
        info=psutil.Process().memory_info()
        return {'rss_bytes':info.rss,'peak_rss_bytes':getattr(info,'peak_wset',None),
                'available_ram_bytes':psutil.virtual_memory().available,
                'total_ram_bytes':psutil.virtual_memory().total}
    except ImportError:
        return {'unavailable':'psutil not installed; no dependency installed for reporting'}


def summary(embedding):
    return {'shape':list(embedding.shape),'finite':bool(torch.isfinite(embedding).all()),
            'norms':embedding.norm(dim=1).tolist(),'mean':embedding.mean().item(),
            'std_population':embedding.std(unbiased=False).item(),
            'min':embedding.min().item(),'max':embedding.max().item()}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,default=ROOT/'checkpoints/retfound/RETFound_mae_natureCFP.pth')
    parser.add_argument('--dataset-root',type=Path,default=os.environ.get('PAPILA_ROOT'))
    parser.add_argument('--threads',type=int,default=4)
    args=parser.parse_args()
    if args.dataset_root is None: parser.error('set PAPILA_ROOT or pass --dataset-root')
    if args.threads<1: parser.error('--threads must be positive')
    for name in ('FundusImages','ClinicalData','ExpertsSegmentations'):
        if not (args.dataset_root/name).is_dir(): parser.error(f'missing dataset directory: {name}')
    output=ROOT/'outputs/retfound_encoder_check'
    if subprocess.run(['git','check-ignore','-q',str(output/'smoke_report.json')],cwd=ROOT).returncode:
        parser.error('smoke report output must be ignored by Git')
    output.mkdir(parents=True,exist_ok=True)
    split_path=ROOT/'results/local/unified_splits.csv'
    with split_path.open(encoding='utf-8',newline='') as f: rows=list(csv.DictReader(f))
    rows=sorted((r for r in rows if r['dataset']=='papila' and
                 r['partition']=='classifier_development'),key=lambda r:r['image_id'])[:3]
    if len(rows)!=3: parser.error('need three classifier-development PAPILA eyes')
    torch.manual_seed(20261202)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    with args.checkpoint.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    report={'seed':20261202,'threads':args.threads,'device':'cpu','batch_size_initial':1,
            'torch':torch.__version__,'torchvision':torchvision.__version__,'timm':timm.__version__,
            'python':platform.python_version(),'platform':platform.platform(),
            'cpu':platform.processor(),'logical_cpus':os.cpu_count(),
            'checkpoint_sha256':sha,'checkpoint_bytes':args.checkpoint.stat().st_size,
            'split_sha256':hashlib.sha256(split_path.read_bytes()).hexdigest(),
            'selection':'first three image_id-sorted PAPILA classifier_development rows',
            'preprocessing':'approved full frame square black pad; bicubic224; ImageNet normalization',
            'memory_before':memory(),'tolerance':{'rtol':1e-5,'atol':1e-6}}
    started=time.perf_counter()
    encoder=FrozenRETFoundEncoder(args.checkpoint)
    report['load_seconds']=time.perf_counter()-started
    report['coverage']=asdict(encoder.loading_report)
    report['total_parameters']=sum(p.numel() for p in encoder.parameters())
    report['trainable_parameters']=sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    assert report['trainable_parameters']==0
    print('LOAD',json.dumps({k:report[k] for k in ('load_seconds','total_parameters','trainable_parameters')}),flush=True)
    report['memory_after_load']=memory()
    timings=[]
    def infer(x,label):
        start=time.perf_counter()
        y=encoder(x)
        elapsed=time.perf_counter()-start
        assert tuple(y.shape)==(len(x),1024) and torch.isfinite(y).all()
        timings.append({'label':label,'batch':len(x),'seconds':elapsed})
        print(label,summary(y),'seconds',elapsed,flush=True)
        return y
    zero=torch.zeros(1,3,224,224)
    first=infer(zero,'synthetic_zero')
    nn_parent=torch.nn.Sequential(encoder)
    nn_parent.train()
    assert not any(m.training for m in encoder.modules())
    repeated=infer(zero,'synthetic_zero_repeat_after_parent_train')
    torch.testing.assert_close(first,repeated,rtol=1e-5,atol=1e-6)
    second=infer(torch.ones_like(zero),'synthetic_one')
    assert not torch.equal(first,second)
    report['synthetic']={'zero':summary(first),'one':summary(second),
                         'repeat_max_abs':(first-repeated).abs().max().item()}
    inputs=[preprocess_retfound(args.dataset_root/'FundusImages'/(r['image_id']+'.jpg'),r['laterality']).unsqueeze(0) for r in rows]
    embeddings=[infer(x,f'development_{i+1}') for i,x in enumerate(inputs)]
    repeated=infer(inputs[0],'development_1_repeat')
    torch.testing.assert_close(embeddings[0],repeated,rtol=1e-5,atol=1e-6)
    batched=infer(torch.cat(inputs[:2]),'development_batch2')
    singles=torch.cat(embeddings[:2])
    torch.testing.assert_close(singles,batched,rtol=1e-5,atol=1e-6)
    joined=torch.cat(embeddings)
    differences=[(joined[i]-joined[j]).abs().max().item() for i in range(3) for j in range(i+1,3)]
    assert all(value>0 for value in differences)
    report['development']={'summary':summary(joined),'pairwise_max_abs_differences':differences,
                           'repeat_max_abs':(embeddings[0]-repeated).abs().max().item(),
                           'batch_vs_single_max_abs':(singles-batched).abs().max().item()}
    report['timings']=timings
    report['memory_after_inference']=memory()
    report['status']='passed'
    # Generic sample labels; no medical images, identifiers or raw embeddings saved.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(12,4))
    for i,row in enumerate(joined): ax.plot(row.numpy(),label=f'Development sample {i+1}',alpha=.65,linewidth=.7)
    ax.set(xlabel='Embedding component',ylabel='Normalized CLS value',
           title='Frozen RETFound smoke check (not a clinical performance result)')
    ax.legend()
    fig.tight_layout()
    fig.savefig(output/'embedding_check.png',dpi=120)
    plt.close(fig)
    (output/'smoke_report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('PASS',json.dumps(report['development']),flush=True)


if __name__=='__main__': main()
