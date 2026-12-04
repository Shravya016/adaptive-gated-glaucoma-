# Frozen RETFound encoder — Task 2.6A Part 2

## Current result — complete, 2026-12-02

Finalization verification on 2026-12-04 passed 93 regression and 17 encoder
tests, with all protected source hashes unchanged. Checkpoint size, SHA-256
and archive CRC were rechecked. See `RETFOUND_FINALIZATION.md` for the exact
exclusions and Git review. The run described below remains the 2026-12-02
experiment; its then-uncommitted status is historical.

**Task 2.6A Part 2 is implemented and verified using the actual user-downloaded
official Nature CFP checkpoint.** No training, feature fusion, dataset-wide
extraction, commit or push occurred. Earlier blocked attempts are retained below
as history. Experiment identifier: `retfound_cpu_smoke_20261202`. Code was an
uncommitted working tree based on `a60810fcaa6af2ca73674dd1649aa952cf102dfb`.

### Checkpoint integrity and provenance

- Source: [official Nature CFP repository](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP).
  The user obtained access and downloaded the file through their browser. No
  second download or CLI authentication was required or attempted.
- Local default: `checkpoints/retfound/RETFound_mae_natureCFP.pth` (configurable).
  Git ignores it; no weight files are tracked or staged.
- Size: **3,952,489,221 bytes**, equal to the official public tree metadata.
- Local SHA-256: `e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485`.
- ZIP archive: 1,192 entries; full `ZipFile.testzip()` returned `None` (no CRC
  failure). Safe deserialization and subsequent backbone inference succeeded.
  These checks support file completeness and internal integrity.
- **Independent official checksum verification is unavailable:** the official
  API masks its LFS SHA-256 and Xet hash. The public Git blob OID is not a model
  SHA-256. Do not describe the local digest as an independently verified official
  checksum. Provenance relies on the user's official download and size match.
- Format: PyTorch ZIP training archive; top-level `model` (OrderedDict),
  `optimizer`, `epoch`, `scaler`, `args`. No optimizer/training state is restored.
  Default safe loading initially rejected `argparse.Namespace`. Inspection found
  that as the only extra global. The loader now uses `weights_only=True` with
  **only the standard-library argparse.Namespace** contextually allowlisted.
  No unsafe pickle fallback exists. Memory mapping avoids allocating optimizer
  storage; model construction on the meta device avoids a second full backbone.

### Architecture and complete loading

`src/models/retfound.py` constructs timm's ViT with explicit settings matching
[official models_vit.py](https://raw.githubusercontent.com/rmaphoh/RETFound_MAE/main/models_vit.py)
(read 2026-12-02; upstream main is mutable and no immutable revision was obtained).
Input is RGB 224 x 224, patches 16 x 16, width 1024, depth 24, heads 16, MLP
ratio 4, QKV bias enabled, LayerNorm epsilon 1e-6. Checkpoint tensors confirm
patch projection [1024,3,16,16], QKV [3072,1024], MLP [4096,1024]/[1024,4096],
24 block indices, CLS [1,1,1024] and position embedding [1,197,1024]. Head count
and epsilon come from official code; weight shapes alone do not establish them.

The checkpoint has 398 model tensors containing 329,541,888 scalar entries.
The required backbone has **294 tensors / 303,301,632 parameters**, all loaded:
**100% tensor coverage and 100% parameter coverage**. Missing required keys: 0.
Unexpected non-allowlisted keys: 0. There is no classifier or pretrained fc_norm.

Exactly **104 unused MAE tensors** are explicitly permitted: mask token, decoder
position embedding, decoder projection/norm/prediction weight and bias, and the
12 named fields for each decoder block 0–7. Their exact names are recorded in
the smoke report and `ALLOWED_UNUSED_KEYS`; arbitrary decoder prefixes or head
keys are rejected. Required tensors must have exact shapes, dense float32 dtype,
and finite values. After validation, only required keys enter a strict load.
No missing-key allowlist or uninitialized frozen parameter is used.

Independent count: embedding parameters = 990,208; each block = 12,596,224;
final LayerNorm = 2,048. Thus 990,208 + 24 x 12,596,224 + 2,048 = 303,301,632,
matching the constructed model. Total trainable parameters: **0**.

### Pooling and frozen behavior

Selected option A: **pretrained normalized CLS**. For transformer sequence H,
the embedding is `LayerNorm_pretrained(H)[:, 0, :]`. This uses the checkpoint's
`norm.weight` and `norm.bias`, retaining the official non-global-pooling path.
No randomly initialized `fc_norm` is frozen into the model. This is a compatible
baseline, not evidence that CLS pooling gives the best glaucoma representation.

Option B, mean of pretrained-normalized spatial tokens excluding CLS, remains a
development-only ablation. Option C, mean before post-pooling normalization,
is a different computation: `LN(mean(H_patch)) != mean(LN(H_patch))` generally.
The checkpoint has no fc_norm weights; a justified reuse/adaptation of token
norm would need an explicit experimental rationale, not a fresh frozen layer.
No pooling choice used held-out labels or classification performance.

The wrapper accepts finite float32 [B,3,224,224], B >= 1, and returns detached
finite float32 [B,1024] on the input/model device. Inputs must already use the
unchanged approved preprocessing; normalization cannot be inferred from tensor
values. Wrong shape/dtype/device and nonfinite inputs/outputs fail clearly.
Dropout, patch dropout and stochastic depth are zero. Parent `.train()` cannot
enable encoder training; forward also restores child eval mode. Inference uses
no-grad and disables enclosing autocast. CPU is verified; CUDA is supported by
the interface but untested here. Callers must move inputs explicitly.

### Dependencies and verification

Before: torch 2.15.0+cpu, torchvision/timm absent. After: **torch 2.15.0+cpu**,
**torchvision 0.29.2+cpu**, **timm 1.0.31**, Python 3.11.5. Torch was not
reinstalled or changed. Torchvision came from the official CPU index. Pinned
dry runs succeeded before installation, using the exact torch constraint;
no conflicts or CUDA packages were proposed. Imports succeeded and `pip check`
reported `No broken requirements found.` Necessary new transitive packages:
huggingface_hub 2.5.0, safetensors 0.8.0, hf-xet 1.8.0, click 8.5.1,
httpcore2/httpx2 2.17.0, tqdm 4.70.1, truststore 0.10.5.
Direct pins are in requirements.txt and requirements-cpu.txt; full installed
inventory is recorded locally in `environment_regression.json`.

Actual terminal results:

```text
Dedicated encoder: Ran 17 tests in 0.415s — OK
Existing regressions including preprocessing: Ran 93 tests in 4.975s — OK
Protected original source/test files: 32 checked, 0 changed
Actual checkpoint: 294/294 tensors, 303301632/303301632 parameters
Trainable parameters: 0
```

Both suites: 0 failures, 0 errors, 0 skips. Dedicated tests excluded 0;
regression excluded 17 (13 real-data and four training/checkpoint tests).
Hand-calculated fixture CLS values 2 and 6 matched exactly; patch averaging
would fail that fixture. Tests also cover architecture, full coverage, malformed
or unsafe archives, missing/wrong-shaped/nonfinite weights, unknown unused keys,
batching, device/dtype errors, no-grad, parent eval and deterministic output.
Approved preprocessing hash stayed
`6e696c4b15f475a266740806fe455602f2592461ea4657dd7911fbd5da1f7ee4`.

### Actual checkpoint CPU smoke results

One full model, seed 20261202, four CPU threads, deterministic algorithms,
initial batch 1. Exactly three image-ID-sorted PAPILA classifier-development
eyes were read; no calibration, threshold-selection or final-test eyes were used.
Selection and split digest are saved with the results; no full embedding cache
or raw embeddings were saved. Synthetic zeros/ones are input-contract checks,
not retinal photographs. All outputs were finite.

| Input | Embedding shape | L2 norm | CPU forward seconds |
|---|---|---|---|
| Synthetic zero | [1,1024] | 20.559225 | 2.436283 |
| Synthetic one | [1,1024] | 23.105053 | 1.347988 |

The three development-eye single forwards took 1.248289–2.144638 seconds;
the two-image batch took 3.088060 seconds. Individual development norms and
timings are retained in the ignored original smoke report and documentation,
not published as ordered per-eye records.

Repeated synthetic and real-image inference had maximum absolute difference 0.
Batch-versus-single maximum difference was 5.722046e-6; elementwise comparison
passed `rtol=1e-5, atol=1e-6`. Distinct real-image pair differences ranged from
1.145015 to 2.687438 (maximum absolute component difference). Combined real embeddings: mean
0.01853789, population std 1.037604, min -12.519526, max 12.694840.
Different embeddings alone are not evidence of authentic loading; the separate
complete-key, shape and parameter checks above provide that loading evidence.

Load/validation took 5.649476 s. Windows reported 8 logical CPUs and
16,952,647,680 total RAM bytes. Process peak working set through inference was
1,591,885,824 bytes (about 1.48 GiB); RSS afterward was 1,550,499,840 bytes.
System available RAM was only 34,988,032 bytes immediately after loading and
529,129,472 after inference: this was a memory-constrained machine with potential
paging. Timing is one local smoke run, not a stable throughput benchmark or a
dataset-wide runtime estimate. GPU compatibility/performance is unverified.

### Reproduce and inspect

Run from the repository with the existing checkpoint and PAPILA_ROOT set locally:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_retfound.py -v
.\.venv\Scripts\python.exe -B scripts/verify_retfound_encoder.py --dataset-root $env:PAPILA_ROOT --threads 4
.\.venv\Scripts\python.exe -m pip check
```

The smoke script accepts `--checkpoint`, uses one model and eight forward calls,
and saves `outputs/retfound_encoder_check/smoke_report.json` plus
`embedding_check.png`. The plot was visually inspected: three finite component
traces with generic labels, no medical images or identifiers. It illustrates
output variation, not anatomical localization or diagnostic performance.
Aggregate numerical results are also in `results/metrics/retfound_encoder_smoke.json`.

Limitations: official checksum comparison remains unavailable; source reference
is a mutable branch; local CPU only; three development eyes are not a performance
evaluation; the accepted full-frame padding differs from official crop evaluation.
Later preprocessing and pooling sensitivity experiments must stay within
development data. No classification, segmentation, calibration or clinical
benefit has been measured here.

**Next after the authorized Task 2.6A finalization:** review the proposed
versioned, development-only embedding-cache
interface with image/checkpoint/preprocessing/split identity and leakage guards.
Do not begin that task, dataset-wide extraction or fusion without fresh approval.

## Historical prerequisite attempts (superseded by the completed result above)

## Latest prerequisite check — 2026-12-02

The user subsequently authorized the official checkpoint download and compatible
dependency installation, preserving the existing CPU PyTorch build. Approval is
no longer the blocker. **No Hugging Face authentication was found**, so download
and implementation are stopped under the user's explicit missing-authentication
condition. No token was printed or recorded and no alternate source was used.

- Checked standard token environment variables and current/legacy cached login
  locations. No nonempty token was found; server-side access was not attempted.
- No filename-matching Nature CFP checkpoint was found in repository checkpoints,
  the model's standard Hugging Face cache, or the previously supplied local project
  directory. This is a scoped search, not a claim about every disk location.
- Free disk space before download: 32,096,530,432 bytes (29.89 GiB).
- Created `checkpoints/retfound/`. Added `*.bin` to the existing weight exclusions;
  `checkpoints/`, `*.pth`, `*.pt`, and `*.safetensors` were already excluded.
  `git check-ignore -v checkpoints/retfound/RETFound_mae_natureCFP.pth`
  confirms the target is ignored by the `checkpoints/` rule.
- No checkpoint bytes were downloaded. File size, official SHA-256, checkpoint
  contents, required-key coverage, pooling, and inference remain unverified.

### Dependency resolution (dry run only)

Explicit interpreter: `.\.venv\Scripts\python.exe`. PyTorch before checks:
`2.15.0+cpu`; CUDA unavailable. Neither torchvision nor timm was installed.
The resolver was constrained to `torch==2.15.0+cpu`.

The torchvision dry run used only `https://download.pytorch.org/whl/cpu` and
selected `torchvision==0.29.2+cpu` (metadata requires `torch>=2.14.0`). The joint
dry run used that exact official CPU wheel URL with timm from PyPI. It proposed:

```text
torchvision 0.29.2+cpu   timm 1.0.31
huggingface_hub 2.5.0   safetensors 0.8.0   hf-xet 1.8.0
click 8.5.1            httpcore2 2.17.0    httpx2 2.17.0
tqdm 4.70.1           truststore 0.10.5
```

Both dry runs succeeded with no reported dependency conflict, proposed PyTorch
replacement, or CUDA package. Pip reported cache deserialization warnings and
ignored those entries; these were not resolver conflicts. Dry runs fetched
package metadata and the 1.4 MB torchvision wheel, but installed nothing.
Reports and the exact torch constraint are ignored under
`outputs/retfound_encoder_check/`. `pip check` reported no broken requirements
in the unchanged environment. Resolver success does not verify runtime imports
or operator compatibility. Installation, post-install imports and post-install
regression remain pending. Requirements pins are unchanged until installation
and runtime verification succeed; the proposed dependency versions are recorded
here rather than represented as installed.

### Actual regression results in the unchanged environment

The audit-safe suite including Part 1 preprocessing ran **93 tests in 4.885 s**:
93 passed, 0 failed, 0 errors, 0 skipped. Seventeen tests were deliberately
excluded: 13 real-data tests and four training/checkpoint tests. The 93 consist
of 77 existing regressions and 16 preprocessing tests. No dedicated encoder
tests exist yet and no real-checkpoint inference ran. All 32 protected files
in the saved baseline hash manifest matched. PyTorch after all checks remained
`2.15.0+cpu`; no installation occurred, so this is a before/after-check comparison,
not a post-install verification. Approved preprocessing was not modified.

**Next action:** establish a local Hugging Face login/token with access to the
official repository, then verify authenticated access and official metadata,
download only the approved checkpoint, validate size/hash, install the verified
dependency plan with the exact PyTorch constraint, and check imports/regressions.
Only after both prerequisites verify may checkpoint inspection determine model
construction and pooling. No new installation/download approval is needed;
the existing authorization remains applicable. Never paste tokens into chat.

## Earlier local prerequisite inspection (superseded where noted above)

The user-specified local checkpoint directory was not found. The same read-only
directory listing failed outside the sandbox, so this is not being attributed
solely to sandbox access. Nearby supplied project directories were listed without
finding that directory. No checkpoint or dataset was downloaded. The correct
existing checkpoint path has been requested; absolute local paths will remain
runtime arguments/environment settings, not tracked implementation defaults.

Existing virtual environment inspection returned:

```text
torch 2.15.0+cpu
timm NOT INSTALLED
torchvision NOT INSTALLED
CUDA available: False
```

The official implementation depends on timm. Approval has been requested to
prepare and install compatible pinned dependencies only if the existing PyTorch
and scientific package versions are preserved. No installation or upgrade has
occurred. Dependency versions must be checked for actual compatibility before
installation; the latest package must not be assumed compatible.

## Official sources and architecture evidence

- Required checkpoint source:
  [YukunZhou/RETFound_mae_natureCFP](https://huggingface.co/YukunZhou/RETFound_mae_natureCFP).
  Its model card identifies official Nature-paper weights, with gated file
  access and CC BY-NC 4.0. No authentication bypass or download was attempted.
- [Official models_vit.py](https://raw.githubusercontent.com/rmaphoh/RETFound_MAE/main/models_vit.py),
  inspected 2026-12-02. `RETFound_mae` specifies patch size 16, embedding width
  1024, depth 24, heads 16, MLP ratio 4, QKV bias, LayerNorm epsilon 1e-6.
  Pin the source revision for the eventual implementation/verification record.

For an approved 224 RGB input, the expected spatial sequence is 14 x 14 = 196
patches plus a CLS token, with positional embedding shape [1,197,1024]. These
are expected architecture dimensions, **not observed checkpoint shapes yet**.

## Checkpoint and pooling decision: pending actual local inspection

Filename, byte size, SHA-256, serialization format, top-level/nested `model`
structure, encoder/decoder keys, classifier keys, normalization keys and actual
tensor dimensions are all unverified until the local checkpoint is located.
Use `torch.load(..., weights_only=True)` if appropriate to its format; do not
fall back to unsafe pickle loading silently. Loading is authorized only for
the trusted supplied official local checkpoint.

The official class has two distinct paths: CLS extraction after `norm`, or
global mean of non-CLS patch tokens followed by `fc_norm`. In global-pooling
mode its constructor creates `fc_norm` and deletes `norm`. This makes checkpoint
normalization-key inspection essential for frozen extraction.

Candidates to evaluate from weights, not from validation/test performance:

1. CLS after the pretrained token normalization, if corresponding weights exist.
2. Mean of spatial patch representations (excluding CLS), with the precise
   normalization order specified and no added untrained frozen parameters.
3. Official post-pooling `fc_norm`, only with justified compatible pretrained
   normalization weights; never silently leave a fresh frozen normalization layer.

No pooling strategy has been selected. Alternatives will be recorded as future
development-only ablations alongside the existing preprocessing sensitivity plan.

## Required verification before completion

Implement only after prerequisite evidence supports construction and pooling.
Enforce complete required backbone coverage by tensor and parameter count,
shape checks and explicit unused-decoder/head allowlists. Freeze all parameters,
enforce eval mode even under parent `.train()`, disable stochastic inference,
validate finite float inputs [B,3,224,224], and return finite [B,1024] embeddings.
Keep CPU support and optional compatible CUDA; do not substitute a smaller model.

Run lightweight dedicated tests separately from a single full-model checkpoint
smoke check: synthetic inputs then two or three development-only PAPILA images,
initial batch 1, repeated-inference tolerance, distinct-image comparison,
embedding norms/statistics, timing and practical memory reporting. Different
embeddings alone do not establish authentic weight loading. Run the existing
audit-safe regressions including approved preprocessing tests and verify protected
files remain unchanged.

No encoder tests or inference have run for Part 2. Coverage, missing/unexpected
keys, model parameter counts, embedding statistics and full-model memory/runtime
remain unverified. Part 1's earlier test results are not Part 2 verification.
No encoder code, weights, generated embeddings, training, commit or push was
introduced during this prerequisite inspection. Next action is resolving the
checkpoint path and dependency approval, then continuing the approved Part 2.
