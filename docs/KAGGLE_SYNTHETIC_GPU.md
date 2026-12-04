# Task 2.7D Part 1 — ordered Kaggle Python cells

Prepared 2026-12-04. Paste each numbered code block into a separate Python
notebook cell and execute in order. Create a private Kaggle notebook, select a
GPU accelerator, enable Internet for the source clone only, and attach **no
medical data, patient metadata, embeddings or checkpoint**. Stop on any exception;
do not run later cells after a failure. No pip install, optimizer or update is
included. The user reports successful basic FP32/FP16 CUDA arithmetic and imports
on two Tesla T4 GPUs; project-specific GPU tests remain pending. Use only device
0; the two GPUs' memory is not pooled. This revision supports the explicitly
selected Kaggle candidate profile, not a globally relaxed version check.

Use the exact compatibility commit supplied in the finalization report directly
from GitHub; no patch upload is required. Restart the Python session before
running these cells if torch or project modules were previously imported. A Git
checkout does not reload imported Python modules or reset CUDA state. Preserve
previous aggregate outputs; the new output directory must not already exist.
Cell 1 prompts for the exact 40-character commit from the finalization report
(a document cannot embed its own commit hash). Never substitute a moving branch.

The prior benchmark and existing training implementation were inspected in
RETFOUND_GPU_PREPARATION.md. Historical U-Net results used torch 2.11/cu130,
512 inputs, batch four and optimizer steps. This no-update verification uses
224, batch one and eval-mode backward to preserve BatchNorm state; it does not
claim to reproduce the historical speed or learning curve.

## 1. Pin source before importing project code

```python
import os, sys, pathlib, subprocess, json, hashlib, time, gc
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
COMMIT = input('Exact approved compatibility commit (40 hex characters): ').strip()
assert len(COMMIT)==40 and all(c in '0123456789abcdef' for c in COMMIT)
repo = pathlib.Path('/kaggle/working/adaptive-gated-glaucoma-')
if not repo.exists():
    subprocess.run(['git','clone','--no-checkout',
        'https://github.com/Shravya016/adaptive-gated-glaucoma-.git',str(repo)],check=True)
else:
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=repo,text=True).strip(), 'STOP: preserve/review local changes first'
subprocess.run(['git','fetch','origin',COMMIT],cwd=repo,check=True)
subprocess.run(['git','checkout','--detach',COMMIT],cwd=repo,check=True)
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==COMMIT
os.chdir(repo)
out = repo/'results/local'/('task27d_gpu_'+COMMIT[:12])
out.mkdir(parents=True,exist_ok=False)
print('Pinned source:', COMMIT)
```

## 2. Inspect before any dependency change

```python
import importlib.metadata as metadata
subprocess.run(['nvidia-smi'],check=True)
print('Python:',sys.version)
for name in ('torch','torchvision','timm','numpy','Pillow','psutil'):
    try: print(name,metadata.version(name))
    except metadata.PackageNotFoundError: print(name,'MISSING')
subprocess.run([sys.executable,'-m','pip','check'],check=True)
sys.path[:0] = [str(repo/'scripts'),str(repo/'src'),str(repo/'tests')]
import benchmark_retfound_segmentation as bench
PROFILE='kaggle-gpu-candidate'
env = bench.environment_report(PROFILE)
(out/'environment.json').write_text(json.dumps(env,indent=2))
print(json.dumps(env,indent=2))
assert env['version_match'], 'STOP: review a compatible environment; do not install or weaken checks automatically'
assert env['cuda_available'], 'STOP: select a working GPU session; no CPU substitution'
```

The exact candidate tuple is Python 3.13.16, torch 2.11.0+cu130, torchvision
0.26.0+cu130, timm 1.0.30, NumPy 2.1.3, Pillow 13.0.0 and CUDA runtime 13.0.
CUDA wheel suffixes are mandatory here. The original strict local CPU profile
remains the script default; selecting this candidate does not establish GPU
verification. The actual hosted image may differ on a later session. Missing
packages or mismatches require a separately reviewed compatible version plan;
never install requirements-cpu.txt here. Save the error and environment report
and return them for review. No package installation is authorized by these cells.

## 3. CUDA arithmetic and resource preflight

```python
import torch, psutil, shutil
torch.manual_seed(20261204)
torch.cuda.manual_seed_all(20261204)
torch.use_deterministic_algorithms(True)
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
assert torch.cuda.mem_get_info()[0] >= 4*1024**3, 'STOP: insufficient free VRAM'
assert psutil.virtual_memory().available >= 8*1024**3, 'STOP: insufficient host RAM'
assert shutil.disk_usage('/kaggle/working').free >= 10*1024**3, 'STOP: insufficient disk'
x = torch.arange(16,dtype=torch.float32,device='cuda').reshape(4,4)
torch.testing.assert_close(x@torch.eye(4,device='cuda'),x,atol=0,rtol=0)
del x
torch.cuda.synchronize()
print('CUDA arithmetic passed; single device, 12 GiB reservation ceiling')
```

## 4. Existing U-Net FP32 and AMP no-update benchmarks

Each subprocess releases its GPU allocations on exit. The pinned entry point
checks finite loss/gradients and unchanged parameter versions, synchronizes CUDA
timing and records peak allocated/reserved bytes. Nonzero exit stops this cell.

```python
def run_benchmark(model, precision, filename, checkpoint=None):
    command=[sys.executable,'scripts/benchmark_retfound_segmentation.py',
        '--environment-profile',PROFILE,
        '--run-synthetic','--model',model,'--device','cuda','--precision',precision,
        '--batch-size','1','--warmup','3','--iterations','10',
        '--max-memory-gib','12','--expected-commit',COMMIT,'--output',str(out/filename)]
    if checkpoint is not None: command += ['--checkpoint',str(checkpoint)]
    subprocess.run(command,check=True)
    result=json.loads((out/filename).read_text())
    assert result['success'] and result['optimizer_updates']==0
    assert result['parameter_versions_unchanged']
    return result
unet_fp32=run_benchmark('unet','fp32','unet_fp32.json')
unet_amp=run_benchmark('unet','amp-probe','unet_amp.json')
assert all(r['logit_dtype']=='torch.float32' for r in unet_fp32['outcomes'])
assert all(r['logit_dtype']=='torch.float16' for r in unet_amp['outcomes'])
```

## 5. Lightweight synthetic RETFound interface and decoder on CUDA

This uses the clearly labeled deterministic **mock backbone** from tests, with
the real spatial adapter and decoder. It does not instantiate ViT-Large, load
official weights or establish pretrained-model GPU correctness. No substitution
is made in an official-checkpoint result. Outputs remain FP32 under outer AMP.

```python
from test_retfound_spatial import synthetic_encoder
from models.retfound_spatial import FrozenRETFoundSpatialAdapter
from models.retfound_segmentation import RETFoundSegmentationDecoder, FrozenRETFoundSegmenter
encoder=synthetic_encoder().to('cuda')
adapter=FrozenRETFoundSpatialAdapter(encoder)
decoder=RETFoundSegmentationDecoder().to('cuda')
model=FrozenRETFoundSegmenter(adapter,decoder).eval()
images,targets,weights=bench.synthetic_batch('retfound',1,torch.device('cuda'))
before={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
report={'kind':'lightweight_mock_backbone_not_pretrained','base_commit':COMMIT,
        'environment':env,
        'source_sha256':dict(unet_fp32['source_sha256']),
        'seed':20261204,'optimizer_updates':0,'medical_images':0,'results':[]}
fixture=repo/'tests/test_retfound_spatial.py'
report['source_sha256']['tests/test_retfound_spatial.py']=hashlib.sha256(fixture.read_bytes().replace(b'\r\n',b'\n')).hexdigest()
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    tokens=adapter.patch_tokens(images);grid=adapter(images)
    assert tokens.shape==(1,196,1024) and grid.shape==(1,1024,14,14)
    assert not grid.requires_grad
    assert torch.isfinite(tokens).all() and torch.isfinite(grid).all()
    fp32=model(images)
    with torch.autocast('cuda',dtype=torch.float16): amp_output=model(images)
    assert amp_output.dtype==torch.float32
    assert torch.isfinite(fp32).all() and torch.isfinite(amp_output).all()
    torch.testing.assert_close(fp32,amp_output,atol=0,rtol=0)
for amp in (False,True):
    torch.cuda.synchronize();start=time.perf_counter()
    outcome=bench.backward_probe(model,images,targets,weights,amp=amp)
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    assert outcome['logit_dtype']=='torch.float32' and outcome['nonzero_gradient_tensors']>0
    assert all(p.grad is None and not p.requires_grad for p in encoder.parameters())
    assert not any(m.training for m in encoder.modules())
    report['results'].append(dict(outcome,outer_amp=amp,seconds=elapsed,images_per_second=1/elapsed))
for key,value in model.state_dict().items():
    torch.testing.assert_close(value.cpu(),before[key],atol=0,rtol=0)
report.update(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
              peak_reserved_bytes=torch.cuda.max_memory_reserved(),weights_unchanged=True)
assert report['peak_reserved_bytes']<=12*1024**3, 'STOP: memory ceiling exceeded'
(out/'lightweight_ret_found.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
del model,encoder,adapter,decoder,images,targets,weights,before,tokens,grid,fp32,amp_output,value
gc.collect();torch.cuda.empty_cache()
```

One-pass lightweight timings are diagnostics, not stable throughput estimates.
U-Net/RETFound results must retain their distinct kinds, input sizes and precision.
AMP gradients here are unscaled; failure is a stop condition, not permission to
introduce optimizer/scaler updates. GPU kernel nondeterminism, OOM, nonfinite
values or version errors must be reported rather than bypassed.

## 6. Full-size official-checkpoint stage — disabled pending permission

The [official Nature CFP checkpoint page](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP)
was checked on 2026-12-04: it lists CC BY-NC 4.0 and requires acceptance of gated
access conditions. Its visible card heading says MAE_MEH despite the Nature CFP
repository name; retain the accepted Nature CFP hash and resolve ambiguity with
the provider if needed. The [code license](https://github.com/rmaphoh/RETFound/blob/main/LICENSE)
does not replace the checkpoint's conditions. Account-specific accepted conditions
and permission to transfer this existing file to Kaggle have **not** been verified.
No checkpoint upload/download is included or authorized. Obtain the applicable
conditions, verify noncommercial research/attribution and third-party storage/use,
then obtain explicit user transfer approval before enabling this stage.

```python
CHECKPOINT_USE_AND_TRANSFER_APPROVED = False
if CHECKPOINT_USE_AND_TRANSFER_APPROVED:
    # Set only after reviewed permission and explicit transfer approval.
    checkpoint = pathlib.Path(approved_existing_checkpoint_path)
    assert checkpoint.is_file(), 'No automatic download or random replacement'
    official_fp32=run_benchmark('retfound','fp32','official_ret_found_fp32.json',checkpoint)
    official_amp=run_benchmark('retfound','amp-probe','official_ret_found_amp_boundary.json',checkpoint)
    for result in (official_fp32,official_amp):
        assert result['encoder_instances']==1 and result['checkpoint_hash_calls']==1
        assert result['checkpoint_sha256']=='e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485'
        assert all(r['logit_dtype']=='torch.float32' for r in result['outcomes'])
else:
    print('NOT EXECUTED: official-checkpoint GPU verification; permission unresolved')
```

Each official subprocess constructs one frozen backbone, shares it with the
decoder and exits before the next run; no simultaneous duplicate ViT-Large.
Strict complete-loading validation is reused. These FP32/AMP-boundary runs do
not enable mixed-precision RETFound computation or train the decoder.

## 7. Export aggregates only and stop

```python
files=sorted(p.name for p in out.glob('*.json'))
summary={'commit':COMMIT,'aggregate_files':files,'optimizer_updates':0,
         'environment_profile':PROFILE,'profile_status':'candidate',
         'medical_images':0,'official_checkpoint_stage_enabled':CHECKPOINT_USE_AND_TRANSFER_APPROVED}
(out/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
print('STOP: no real-image training is authorized by this notebook')
```

Review the JSON files in Kaggle's output pane and return those aggregates only.
Do not export checkpoints, arrays, environment secrets or dataset directories.
Failures need the failing cell number and concise error; do not publish credentials.
No results in this document are fabricated GPU execution results. These cells
are locally syntax-checked; actual CUDA execution and compatibility are unverified.

## Subsequent six-eye training checklist — not authorized for execution

- Verify exact PAPILA archive/annotation license and institutional permission for
  Kaggle processing, region, collaborators, retention and deletion. The dataset
  deposit's GPL 3.0+ is distinct from the paper's CC BY license. No medical upload
  until explicit approval; private notebook and private dataset controls are
  separate and both must be checked, with output sharing disabled.
- Resolve official checkpoint access/use/transfer conditions above separately.
- Validate frozen split hash and local six-eye permit before decoding; four eyes
  from two patients fit, the remaining paired patient validates. Reserve outer
  fold 4 untouched; selected patients in folds 0/1 fit and fold 2 validates.
  No calibration, threshold-selection, final-test, auxiliary or segmentation-only
  inputs. Never rewrite splits or upload the permit without approval.
- Use registered separate experts, disc/cup logits, BCEWithLogits plus soft Dice,
  .5/.5 expert weighting. Decoder-only AdamW is a proposed configuration:
  learning rate 1e-4, weight decay .01, batch one, seed 20261204, FP32 first.
  It has not been instantiated or run here.
- Cap execution at 20 optimizer steps or five minutes. Verify finite losses and
  gradients, actual decoder-weight updates, exact unchanged backbone parameters,
  no backbone gradients, persistent eval mode and unchanged preprocessing.
- Before real updates, test safe versioned checkpoint/resume on synthetic fixtures.
  Save decoder/config, optimizer/scaler, RNG/sampler/step and provenance atomically;
  validate identities and use weights_only=True. Compare restart at step 10 with
  uninterrupted trajectory; do not reuse the legacy arbitrary-pickle loader.
- Keep inverse-mapped overlays local/private; report separate disc/cup and expert
  Dice/IoU plus empty/vanished/containment counts. These tiny-sample sanity metrics
  are not generalization or clinical performance. No tuning on held-out patients.
- Return results for review; no full training, fine-tuning or wider experiments.
