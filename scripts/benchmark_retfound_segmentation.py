"""Prepared synthetic benchmark: environment check by default, no optimizer.

Explicit --run-synthetic enables bounded forward/backward probes. No dataset
arguments, training loop, checkpoint saves, uploads or implicit model downloads.
RETFound stays FP32 even under an AMP probe; report effective output precision.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import psutil
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from data.retfound_preprocess import preprocess_retfound
from models.unet import UNet
from models.retfound import FrozenRETFoundEncoder, DEFAULT_CHECKPOINT
from models.retfound_spatial import FrozenRETFoundSpatialAdapter
from models.retfound_segmentation import RETFoundSegmentationDecoder, FrozenRETFoundSegmenter
from training.loop import set_seed
from training.losses import segmentation_loss
from verify_retfound_segmentation import EXPECTED_SHA256

REQUIRED_VERSIONS={'torch':'2.15.0','torchvision':'0.29.2','timm':'1.0.31',
                   'numpy':'2.4.6','Pillow':'13.0.0'}
KAGGLE_VERSIONS={'torch':'2.11.0+cu130','torchvision':'0.26.0+cu130','timm':'1.0.30',
                 'numpy':'2.1.3','Pillow':'13.0.0'}
ENVIRONMENT_PROFILES=('local-cpu','kaggle-gpu-candidate')


def validate_environment_profile(profile, versions, python_version, cuda_runtime):
    """Version acceptance is not evidence that project CUDA kernels passed."""
    if profile not in ENVIRONMENT_PROFILES:
        raise ValueError('Unknown environment profile')
    required=REQUIRED_VERSIONS if profile=='local-cpu' else KAGGLE_VERSIONS
    mismatches=[]
    for package,expected in required.items():
        actual=versions.get(package)
        # Preserve the original local profile's base-version comparison.
        compared=actual.split('+')[0] if profile=='local-cpu' and isinstance(actual,str) else actual
        if compared!=expected:mismatches.append(package)
    if profile=='kaggle-gpu-candidate':
        if python_version!='3.13.16':mismatches.append('python')
        if cuda_runtime!='13.0':mismatches.append('cuda_runtime')
    return mismatches


def validate_config(model, device, precision, batch_size, iterations, warmup, max_memory_gib):
    if model not in ('retfound','unet') or device not in ('cpu','cuda'):
        raise ValueError('Unsupported model/device')
    if precision not in ('fp32','amp-probe') or (precision=='amp-probe' and device!='cuda'):
        raise ValueError('AMP probing requires CUDA; FP32 is the default')
    for value,minimum,maximum in ((batch_size,1,2),(iterations,1,10),(warmup,0,3)):
        if type(value) is not int or not minimum<=value<=maximum:
            raise ValueError('Batch/iteration bounds exceeded')
    if not isinstance(max_memory_gib,(int,float)) or not 1<=max_memory_gib<=12:
        raise ValueError('Memory ceiling must be 1 through 12 GiB')


def environment_report(profile='local-cpu'):
    versions={}
    for package in REQUIRED_VERSIONS:
        try:versions[package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:versions[package]=None
    mismatches=validate_environment_profile(profile,versions,sys.version.split()[0],torch.version.cuda)
    available=torch.cuda.is_available()
    result={'versions':versions,'required_base_versions':REQUIRED_VERSIONS,
            'environment_profile':profile,'profile_status':'candidate' if profile=='kaggle-gpu-candidate' else 'local_cpu_verified',
            'required_versions':REQUIRED_VERSIONS if profile=='local-cpu' else KAGGLE_VERSIONS,
            'version_mismatches':mismatches,
            'version_match':not mismatches,'cuda_available':available,'cuda_runtime':torch.version.cuda,
            'python':sys.version.split()[0],'host_available_ram_bytes':psutil.virtual_memory().available}
    if available:
        props=torch.cuda.get_device_properties(0)
        result.update(gpu_name=props.name,gpu_total_bytes=props.total_memory,
                      gpu_free_bytes=torch.cuda.mem_get_info(0)[0],gpu_device_count=torch.cuda.device_count())
    return result


def synthetic_batch(model,batch_size,device):
    # Same full-frame geometry and synthetic expert masks for both models;
    # model-specific normalization is explicit. No disk image access.
    rng=np.random.default_rng(20261204)
    images=[]
    for _ in range(batch_size):
        rgb=rng.integers(0,256,(224,224,3),dtype=np.uint8)
        images.append(preprocess_retfound(rgb,color_order='RGB') if model=='retfound'
                      else torch.from_numpy(rgb.transpose(2,0,1).copy()).float()/255)
    targets=torch.zeros(batch_size,2,2,224,224,device=device)
    targets[:,0,0,64:164,64:164]=1;targets[:,0,1,96:132,96:132]=1
    targets[:,1,0,66:166,64:164]=1;targets[:,1,1,98:134,96:132]=1
    return torch.stack(images).to(device),targets,torch.full((batch_size,2),.5,device=device)


def backward_probe(model,images,targets,weights,*,amp=False):
    """No optimizer and eval mode avoids updating U-Net batchnorm statistics."""
    model.eval();model.zero_grad(set_to_none=True)
    with torch.autocast(device_type=images.device.type,enabled=amp,dtype=torch.float16):
        logits=model(images)
    if not torch.isfinite(logits).all().item(): raise ValueError('Nonfinite synthetic logits')
    with torch.autocast(device_type=images.device.type,enabled=False):
        loss=segmentation_loss(logits.float(),targets.float(),weights.float())
    if not torch.isfinite(loss).item(): raise ValueError('Nonfinite synthetic loss')
    loss.backward()
    trainable=[p for p in model.parameters() if p.requires_grad]
    if not trainable or any(p.grad is None or not torch.isfinite(p.grad).all().item() for p in trainable):
        raise ValueError('Missing or nonfinite trainable gradients')
    if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
        raise ValueError('Frozen parameter received a gradient')
    return {'loss':loss.item(),'logit_dtype':str(logits.dtype),'logit_shape':list(logits.shape),
            'finite_outputs':True,'finite_loss':True,
            'finite_gradients':True,'nonzero_gradient_tensors':sum(bool(p.grad.abs().max().item()) for p in trainable)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-synthetic',action='store_true')
    parser.add_argument('--model',choices=('retfound','unet'),default='retfound')
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--environment-profile',choices=ENVIRONMENT_PROFILES,default='local-cpu')
    parser.add_argument('--precision',choices=('fp32','amp-probe'),default='fp32')
    parser.add_argument('--batch-size',type=int,default=1)
    parser.add_argument('--iterations',type=int,default=10)
    parser.add_argument('--warmup',type=int,default=3)
    parser.add_argument('--max-memory-gib',type=float,default=12)
    parser.add_argument('--checkpoint',type=Path,default=DEFAULT_CHECKPOINT)
    parser.add_argument('--expected-commit',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.environment_profile=='kaggle-gpu-candidate' and args.device!='cuda':
        parser.error('The Kaggle candidate profile requires CUDA execution')
    validate_config(args.model,args.device,args.precision,args.batch_size,args.iterations,args.warmup,args.max_memory_gib)
    commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    if len(args.expected_commit)!=40 or commit!=args.expected_commit:
        parser.error('The exact reviewed Git commit must match')
    # Permit reviewed source overlay, but record it rather than claiming clean Git.
    status=subprocess.check_output(['git','status','--porcelain'],cwd=ROOT,text=True)
    if args.output.exists(): parser.error('Evidence exists; choose a new output path')
    env=environment_report(args.environment_profile)
    report={'base_commit':commit,'working_tree_dirty':bool(status),'environment':env,
        'config':{k:getattr(args,k) for k in ('environment_profile','model','device','precision','batch_size','iterations','warmup','max_memory_gib')},
        'seed':20261204,'optimizer_updates':0,'medical_images_accessed':0,'benchmark_executed':False,
        'source_sha256':{str(p.relative_to(ROOT)).replace('\\','/'):hashlib.sha256(p.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
          for p in [Path(__file__).resolve(),ROOT/'src/models/retfound.py',ROOT/'src/models/retfound_spatial.py',
                    ROOT/'src/models/retfound_segmentation.py',ROOT/'src/models/unet.py',ROOT/'src/training/losses.py',
                    ROOT/'src/data/retfound_preprocess.py',ROOT/'src/training/loop.py']}}
    success=env['version_match'] and (args.device!='cuda' or env['cuda_available'])
    try:
        if not success: raise ValueError('Environment does not meet the requested version/CUDA contract')
        if args.run_synthetic:
            set_seed(20261204);torch.set_num_threads(4)
            torch.use_deterministic_algorithms(True)
            if args.device=='cuda':
                torch.backends.cudnn.benchmark=False
                torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            device=torch.device(args.device)
            start=time.perf_counter(); encoder=None
            if args.model=='retfound':
                if psutil.virtual_memory().available<1536*1024**2: raise MemoryError('Insufficient host RAM')
                digest=hashlib.sha256()
                with args.checkpoint.open('rb') as handle:
                    for chunk in iter(lambda:handle.read(4*1024**2),b''):digest.update(chunk)
                if digest.hexdigest()!=EXPECTED_SHA256:raise ValueError('Checkpoint identity mismatch')
                report['checkpoint_sha256']=digest.hexdigest(); report['checkpoint_hash_calls']=1
                encoder=FrozenRETFoundEncoder(args.checkpoint,device=device)
                model=FrozenRETFoundSegmenter(FrozenRETFoundSpatialAdapter(encoder),RETFoundSegmentationDecoder().to(device))
                report['encoder_instances']=1
            else:
                model=UNet().to(device)
            model.eval()
            identity=[(id(p),p._version) for p in model.parameters()]
            images,targets,weights=synthetic_batch(args.model,args.batch_size,device)
            ceiling=int(args.max_memory_gib*1024**3); timings=[]; outcomes=[]
            if device.type=='cuda':torch.cuda.reset_peak_memory_stats(device)
            for step in range(args.warmup+args.iterations):
                if time.perf_counter()-start>600:raise TimeoutError('Ten-minute benchmark cap reached')
                if psutil.virtual_memory().available<256*1024**2:raise MemoryError('Host memory guard')
                if device.type=='cuda':
                    if torch.cuda.memory_reserved(device)>ceiling:raise MemoryError('GPU reservation ceiling')
                    torch.cuda.synchronize(device)
                then=time.perf_counter()
                outcome=backward_probe(model,images,targets,weights,amp=args.precision=='amp-probe')
                if device.type=='cuda':
                    torch.cuda.synchronize(device)
                    if torch.cuda.max_memory_reserved(device)>ceiling:raise MemoryError('GPU peak exceeded ceiling')
                elapsed=time.perf_counter()-then
                if step>=args.warmup:timings.append(elapsed);outcomes.append(outcome)
            if identity!=[(id(p),p._version) for p in model.parameters()]:raise ValueError('Parameter mutation in no-update probe')
            if encoder is not None and (any(p.requires_grad or p.grad is not None for p in encoder.parameters())
                                        or any(m.training for m in encoder.modules())):
                raise ValueError('Backbone freeze/eval contract violated')
            report.update(benchmark_executed=True,parameter_versions_unchanged=True,
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                measured_seconds=timings,mean_seconds=float(np.mean(timings)),
                images_per_second=args.batch_size/float(np.mean(timings)),outcomes=outcomes,
                total_seconds=time.perf_counter()-start,peak_rss_bytes=getattr(psutil.Process().memory_info(),'peak_wset',None))
            if device.type=='cuda':report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                                                peak_reserved_bytes=torch.cuda.max_memory_reserved(device))
    except (ValueError,RuntimeError,MemoryError,OSError,TimeoutError) as exc:
        success=False;report['failure_type']=type(exc).__name__
    report['success']=success
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8') as handle:json.dump(report,handle,indent=2);handle.write('\n')
    print(json.dumps(report,indent=2))
    return 0 if success else 1


if __name__=='__main__':
    raise SystemExit(main())
