# Task 2.7C — reproducible GPU experiment preparation

## Update 2026-12-04 - Task 2.7D candidate environment

The historical preparation below is preserved. The user reports basic CUDA
FP32/FP16 and imports passed on Kaggle; project-specific tests have not yet passed.
Select `--environment-profile kaggle-gpu-candidate` for the exact reported tuple:
Python 3.13.16, torch 2.11.0+cu130, torchvision 0.26.0+cu130, timm 1.0.30,
NumPy 2.1.3, Pillow 13.0.0, CUDA runtime 13.0. The strict local base-version
profile remains the default. No install/upgrade or global version bypass.
[Updated ordered cells](KAGGLE_SYNTHETIC_GPU.md) fetch directly from GitHub
at the finalized compatibility commit supplied in the
finalization report; no code patch upload is needed. Two T4s are reported;
use only device 0. Candidate acceptance is not pretrained-model GPU verification.
85 local synthetic tests passed; actual GPU memory/runtime/AMP remain pending.

## Historical Task 2.7C preparation

Prepared 2026-12-04. No GPU session, cloud transfer, optimizer update or training
was executed. Task 2.7B is pinned at
`531ad06ed8e54423fbf011c06fdbe66810a076b6`; this task's new script remains
uncommitted and is identified by its source SHA in the aggregate reports.

## Existing work inspected and reused

The 2026-11-30 Kaggle U-Net benchmark in EXPERIMENTS.md/PROGRESS.md used source
`d52260a65723edf8e838ad29de952ea0c112814a`, torch 2.11.0+cu130, one T4 (14.56
GiB), synthetic 512 inputs, AMP batch four, five warmups and ten measured steps:
0.163 s/step and 2.11 GiB allocated. Those are historical U-Net measurements,
not RETFound performance or evidence for a new software environment. No archived
notebook file was found in the repository; the recorded procedure was inspected.

Inspected `training/loop.py`, `losses.py`, `metrics.py` and `train_unet.py`.
Reuse set_seed and the existing expert loss. Do not call run_epoch with an
optimizer: it performs updates and enables CUDA autocast automatically. The new
entry point uses a bounded explicit backward probe in eval mode, which also
prevents U-Net BatchNorm running-statistic changes. No optimizer is constructed.
The historical checkpoint loader uses weights_only=False for trusted training
payloads; it is unchanged and is not used by this new entry point.

## Entry point and environment specification

`scripts/benchmark_retfound_segmentation.py` defaults to environment inspection;
`--run-synthetic` is necessary for computation. There are no dataset arguments,
download commands or training/update switches. Exact `--expected-commit` is
required. Source digests and whether the worktree is dirty are recorded, so a
reviewed source overlay is not falsely described as committed source.

Target base versions, matching the verified local tuple:

| Component | Required base version | Verified here |
|---|---|---|
| Python | 3.11.5 reference | local CPU |
| PyTorch | 2.15.0 | CPU wheel only |
| torchvision | 0.29.2 | CPU wheel only |
| timm | 1.0.31 | local CPU |
| NumPy | 2.4.6 | local |
| Pillow | 13.0.0 | local |
| psutil | 7.2.2 existing monitoring dependency | local |

Version comparison permits CUDA wheel suffixes but never assumes that suitable
CUDA wheels or a compatible Kaggle image are available. The entry point rejects
a mismatch before constructing a model. Use a compatible CUDA torch/torchvision
pair and driver/runtime; inspect `nvidia-smi`, torch.version.cuda,
torch.cuda.is_available(), device properties and `python -m pip check`. Save
those environment outputs privately and aggregate versions/device name publicly.
No install was performed. Do not install `requirements-cpu.txt` on Kaggle. If
Kaggle differs, stop and propose a reviewed compatible environment instead of
silently replacing packages or weakening version checks. The old torch 2.11
benchmark does not validate timm/torchvision with the new frozen adapter.

Current preflight: requested CUDA rejected with exit 1 because CUDA is unavailable
(`cuda_runtime=null`); base versions match. This is an expected capability block,
not a passed GPU test. `results/metrics/retfound_gpu_environment.json` preserves it.
Seven CPU unit tests cover configuration bounds, version mismatch/missing CUDA,
generated expert targets, finite gradients, freeze and no parameter/buffer updates.
A one-pass CPU U-Net CLI check used the real default 1,948,322-parameter U-Net:
0.958342 s forward/backward, 1.024624 s total after setup, peak 591,773,696 bytes;
finite loss 1.509063 and 44 nonzero-gradient tensors, unchanged parameter versions.
No optimizer or BatchNorm update. This is not a GPU speed or training result.

## Frozen backbone, precision, resources and measurements

RETFound construction loads/hashes the checkpoint once, then shares that encoder
with the unchanged spatial adapter and trainable decoder. Only decoder parameters
require gradients. Both RETFound modules enforce FP32 and disable nested autocast.
`--precision amp-probe` on CUDA records effective logits: expected FP32 for
RETFound, typically FP16 for U-Net. It is a boundary test, not evidence of an AMP
speedup for RETFound. Loss reduction is explicitly FP32 for both. AMP backward
probing here is unscaled, without an optimizer; any nonfinite gradient fails.
A real mixed-precision training strategy needs a separately approved decoder-only
AMP boundary and FP16 GradScaler where appropriate, verified against FP32. Do
not modify the frozen adapter/global embedding precision to obtain a speedup.

Batch one default, batch two maximum; 0–3 warmups and 1–10 measured passes;
10-minute timeout and configurable 1–12 GiB reservation ceiling. One device only.
No automatic batch growth, CPU fallback, repeated OOM retry or model duplication.
Use seed 20261204, deterministic algorithms, disabled cuDNN benchmarking/TF32.
Before launching CUDA Python, set `CUBLAS_WORKSPACE_CONFIG=:4096:8`; PyTorch's
deterministic CUDA matrix operations can otherwise reject execution. Preserve
this environment setting with the experiment record. A different runtime may
still reject an operation; record that failure instead of disabling determinism.
Record exact config, synchronized CUDA timing, allocated/reserved peaks, host peak
working set, losses, output dtype/shape, finite/nonzero gradients and unchanged
parameter versions. Frozen backbone eval/no-grad status is checked after the run.
Memory checks are best effort at pass boundaries and after each probe; a native
allocation can fail before the next check. OOM/nonfinite/ceiling/time failures
produce an aggregate failure class and nonzero exit, with no sensitive traceback
written to the public evidence file. No output file is overwritten.

Estimated batch-one planning: backbone FP32 weights 1,213,206,528 bytes (1.13 GiB),
decoder weights 507,912 bytes and map 802,816 bytes/image. Decoder gradients and
future Adam moments add about 1.45 MiB beyond its weights. Start with one T4-class
or larger GPU and a 12 GiB ceiling, at least 8 GiB free host RAM and 10 GiB disk;
actual GPU peak is unmeasured. Do not combine two T4 memories into one budget.
Initial 2–4 GiB VRAM expectation is a planning estimate, not a guarantee.

## Practical Kaggle notebook instructions — future approved execution only

These cells have **not been executed** or uploaded. First obtain GPU/source-code
execution approval. A synthetic pretrained run also needs permission to use the
checkpoint in that environment; no weight-upload command is provided here.

For a reproducible preparation snapshot, pin the existing public base commit and
overlay only the reviewed new benchmark source (not datasets/weights/outputs).
This explicitly handles the fact that Task 2.7C is not yet on GitHub. After its
approved finalization, prefer cloning its exact new commit directly and remove
the overlay. Never substitute `main` silently.

```python
import pathlib, subprocess, shutil, hashlib, os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
base = '531ad06ed8e54423fbf011c06fdbe66810a076b6'
repo = pathlib.Path('/kaggle/working/adaptive-gated-glaucoma-')
assert not repo.exists(), 'Use a fresh session; preserve prior experiment files'
subprocess.run(['git','clone','--no-checkout',
    'https://github.com/Shravya016/adaptive-gated-glaucoma-.git',str(repo)],check=True)
subprocess.run(['git','checkout','--detach',base],cwd=repo,check=True)
assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()==base
# A separately approved source-only artifact containing this ONE reviewed file:
source = pathlib.Path('/kaggle/input/task27c-reviewed-source/benchmark_retfound_segmentation.py')
expected = '717eb0e6a03e991e171db56c4263009722fdf777788b7ea9ce97acde27588afe'
assert hashlib.sha256(source.read_bytes().replace(b'\r\n',b'\n')).hexdigest()==expected
shutil.copy2(source,repo/'scripts/benchmark_retfound_segmentation.py')
subprocess.run(['python','-m','pip','check'],check=True)
subprocess.run(['nvidia-smi'],check=True)
subprocess.run(['python','scripts/benchmark_retfound_segmentation.py',
    '--expected-commit',base,'--output','results/local/gpu_environment.json'],cwd=repo,check=True)
```

Environment-only inspection reads no checkpoint. If it fails, stop. Do not run
the next cell until separately approved, including availability of licensed
weights in an authorized local session path. Do not place credentials in cells.

```python
subprocess.run(['python','scripts/benchmark_retfound_segmentation.py',
    '--run-synthetic','--model','retfound','--device','cuda',
    '--batch-size','1','--precision','fp32','--warmup','3','--iterations','10',
    '--expected-commit',base,'--checkpoint',str(approved_existing_checkpoint),
    '--output','results/local/retfound_gpu_fp32.json'],cwd=repo,check=True)
```

`approved_existing_checkpoint` must be explicitly supplied after permissions are
resolved. It is not downloaded or assumed here. Repeat the same bounded config
with `--model unet` for comparison; no checkpoint argument is needed for U-Net.
Only after FP32 passes, propose `--precision amp-probe` and then batch two if
within memory limits. Inspect outputs before sharing; public evidence is aggregate
only. No Kaggle notebook, source artifact, weight or dataset was uploaded by us.

## Patient isolation, fair evaluation and checkpoint/resume strategy

This benchmark is synthetic and has no dataset reader. A subsequent real-data
runner must validate the frozen split hash, exact six-eye permit list, paired
patients, outer/inner fold roles and duplicates before pixels. Current six visual
eyes span three patients, one each in folds 0/1/2. Proposed smoke: outer fold 4
reserved and untouched; folds 0/1 selected patients provide four training eyes,
the selected fold-2 patient supplies two inner-validation eyes. No split edits;
store the additional permit/role record locally. Calibration, threshold-selection,
final-test and all other datasets remain excluded. No training loader is built here.

Use separate experts, mean disc/cup BCEWithLogits+soft Dice per expert, and .5/.5
expert weights per eye. Log per-expert and aggregate Dice/IoU; empty/vanished masks,
cup-outside-disc and preprocessing quantization remain separate counts. Fair
U-Net/RETFound research needs identical patient roles, target geometry, seeds,
selection rules and compute/search budgets. Model-specific normalization is
explicit. The old cropped-512 U-Net pipeline remains unchanged; it is not directly
comparable to full-frame 224 without a separately reviewed input adapter.

No training/resume implementation is added now. For the next approved bounded
runner, save decoder-only state/config with backbone SHA, split/permit identity,
geometry version, environment, optimizer/scaler state, step, RNG and sampler
position. Serialize safe tensor/primitive state, load with weights_only=True,
validate schema/provenance before restoring, and publish atomically from a sibling
temporary file. Never reload arbitrary legacy pickle or duplicate backbone weights.
At step 10 save/restart and compare with an uninterrupted reference trajectory.
Preserve all real checkpoints/identifiers outside Git. A real training smoke
requires its own approval and checkpoint/resume tests before optimizer updates.

## Permissions and exact proposed next task

Kaggle notebook and dataset sharing controls are separate; private storage alone
does not establish dataset, checkpoint or institutional cloud-processing permission.
Confirm exact PAPILA archive terms, expert-annotation use, provider/region,
collaborators, retention/deletion and publication scope. The PAPILA deposit lists
GPL 3.0+; the paper's CC BY license is not a substitute. Confirm RETFound weight
access/transfer terms independently of code licensing. Existing local access is
not blanket cloud-upload authorization. No Chaksu or auxiliary data is proposed.
Sources: [Kaggle notebooks](https://www.kaggle.com/docs/notebooks),
[Kaggle datasets](https://www.kaggle.com/docs/datasets),
[PAPILA deposit](https://figshare.com/articles/dataset/PAPILA/14798004),
[official RETFound](https://github.com/rmaphoh/RETFound),
[PyTorch AMP](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html).

Propose Task 2.7D after this review: (1) environment and synthetic GPU FP32/AMP
boundary probes, no updates, with memory ceilings; (2) only after data/weight
permissions and explicit training approval, the six-eye patient-isolated decoder
smoke above, maximum **20 optimizer steps or five minutes**, whichever first.
Require finite loss/gradients, actual decoder changes, unchanged backbone weights
and eval state, step-10 resume equivalence, local overlays and fixed-threshold
sanity Dice/IoU (not a performance claim). Stop on integrity/resource/nonfinite
failures. No threshold tuning, outer-fold access, fine-tuning or full training.
Task 2.7C prepares this work; it does not execute or authorize it.
