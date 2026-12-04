# Task 2.7B — frozen spatial verification and minimal decoder

Subsequent status: finalized/pushed at `531ad06ed8e54423fbf011c06fdbe66810a076b6`.
Task 2.7C subsequently implements and verifies the expert-mask geometry interface
described in RETFOUND_GEOMETRY.md. Earlier references below to pending registration
and uncommitted Task 2.7B describe that milestone's historical evidence boundary.
Training data-loader integration and all actual training remain pending.

## Approved scope and architecture decision (before implementation)

Task 2.7A was finalized at `0fe88f3616332035ef0d8087e18a99974640c2f3`, pushed
and verified against origin/main with a clean tree. Task 2.7B permits synthetic
RGB only, one shared actual checkpoint, a modular decoder, synthetic backward
checks without optimizer updates, and a proposal for later GPU experiments.

Inspected `src/training/losses.py`, `src/models/unet.py`,
`src/data/segmentation_dataset.py`, and both existing preprocessors. Preserve
disc channel 0, cup channel 1, independent logits and weighted expert BCE plus
soft Dice. Neither masks nor experts are merged. No containment repair.

Chosen decoder: 1x1 projection 1024->64 at 14x14, GroupNorm(8 groups), ReLU;
four bilinear upsampling (align_corners=False) and 3x3 convolution/GroupNorm/ReLU
stages, widths 64/32/16/8 at 28/56/112/224. A 1x1 head produces two logits.
Convolutions before GroupNorm have no bias; GroupNorm has affine parameters.
GroupNorm avoids batch-statistic dependence at batch one. Fixed small widths
keep the decoder simple; no skips, stochastic layers or intermediate ViT outputs.
Expected trainable parameters by arithmetic: 126,978. The encoder remains frozen.

`output_size` explicitly permits only the native 224 canvas (default) or existing
512 segmentation canvas. The latter resizes the **two logits only**, after the
224 decoder; it does not run a 512 encoder or interpolate positional embeddings.
These are square output grids, not automatic coordinate registration. No other
output size is supported. Upsampling cannot restore lost optic cup detail.

Geometry limitation: RETFound pads the full original frame and resizes; the
existing U-Net preprocessor detects/crops the retinal field then resizes/pads.
Their masks are not interchangeable even at the same output size. Decoder output
coordinates follow the RETFound full-frame square, optionally scaled to 512.
A later separately reviewed data integration must transform each expert mask
using that exact mapping (nearest-neighbor labels), or explicitly register logits
to the segmentation canvas via both recorded inverse mappings. This task does
not modify either transform, silently pair mismatched masks, or claim real-data
loader compatibility. Tensor/loss compatibility is tested synthetically only.

CPU float32 is the verification contract. The module accepts float32 CPU/CUDA
features and parameters on the same device and disables enclosing autocast.
CUDA and mixed precision need separate benchmarking; they are not claimed tested.
Logits and caller-applied independent sigmoid maps expose the future uncertainty
interface. No uncertainty calibration, prediction repair or clinical performance
is provided by an untrained decoder.

## Implementation and independent checks

Source: `src/models/retfound_segmentation.py`; tests:
`tests/test_retfound_segmentation.py`. Compose an existing
`FrozenRETFoundSpatialAdapter` and `RETFoundSegmentationDecoder` through
`FrozenRETFoundSegmenter`. No constructor loads a checkpoint. Parent train()
activates the decoder while the adapter/backbone remain in eval. The adapter
detaches features; only decoder gradients are computed. A standalone decoder
allows input gradients, leaving freezing at that explicit adapter boundary.
Validate shape, dtype, device and finiteness before convolution and reject
nonfinite output. No silent input movement, dtype conversion or mask repair.

Independent parameter arithmetic:
`1024*64+2*64 + 9*64*64+2*64 + 9*64*32+2*32 + 9*32*16+2*16 + 9*16*8+2*8 + 8*2+2`
= **126,978**, matching enumeration. Configuration belongs alongside the decoder
state_dict: weights alone do not encode output geometry. Serialization tests use
weights_only=True and strict state loading. There is no new checkpoint format.

Independent loss: zero logits give p=.5 and BCE=ln(2). For N=224*224 pixels,
one all-one expert and one all-zero expert at equal weight give
`ln(2) + .5*((1-(N+1)/(1.5*N+1)) + (1-1/(.5*N+1)))`.
The existing segmentation_loss agrees to six decimal places. A [1,0] expert
weight drops the unused expert. Neither loss code nor U-Net was modified.
Synthetic backward passes give finite decoder gradients and no backbone/input
image gradients; every state_dict tensor remains unchanged. No optimizer update.

A controlled-head visual (zero weights, biases [-2,3]) gives independent sigmoid
probabilities **0.1192029193** for disc and **0.9525741339** for cup. All cup
pixels lie outside disc at threshold .5 and remain so. The generated and visually
inspected `outputs/retfound_segmentation_review/channel_contract.png` is 41,829
bytes, synthetic only and Git-ignored. It demonstrates channel ordering and no
containment repair, not anatomical segmentation.

## Actual verification — 2026-12-04

Initial decoder run: 20 tests in 0.921 s, OK. Repeated selections:

| Selection | Tests | Time (s) | Failures/errors/skips |
|---|---:|---:|---|
| Decoder | 20 | 0.659 | 0/0/0 |
| Spatial | 26 | 0.202 | 0/0/0 |
| Regression | 93 | 2.036 | 0/0/0 |
| Encoder | 17 | 0.169 | 0/0/0 |
| Cache | 57 | 15.103 | 0/0/0 |

**213 passed**, 17 regression exclusions; all other selections exclude none.
Exclusions are not passes/skips. All 12 bounded NumPy correction tests are in
the unchanged 57-test cache suite. New tests cover shapes/batches, input/type/
dtype/device/NaN/Inf errors, progressive geometry, 512 logit resize, channel
ordering, expert losses, gradients without updates, frozen parent behavior,
parameter count, serialization, determinism and disabled autocast. Existing
synthetic encoder architecture checks use meta tensors, without real weights.
Combined unit-suite peak working set: **564,178,944 bytes (538.04 MiB)**.

Exact regression exclusions (13 real-data, four optimizer/checkpoint tests):

- `test_chaksu.RealChaksuSampleTests.test_index_matches_the_published_counts`
- `test_chaksu.RealChaksuSampleTests.test_sample_images_and_masks_decode`
- `test_chaksu.RealChaksuSampleTests.test_saved_full_validation_matches_the_index`
- `test_gating.GateTests.test_backward_updates_parameters_and_checkpoint_reloads`
- `test_manifest.RealManifestTests.test_no_records_are_dropped_and_labels_stay_separate`
- `test_mask_utils.RealPapilaMaskTests.test_all_eyes_produce_four_full_resolution_masks`
- `test_mask_utils.RealPapilaMaskTests.test_wrapper_matches_a_direct_polygon_call_for_one_contour`
- `test_papila.RealPapilaTests.test_experts_are_not_the_same_array`
- `test_papila.RealPapilaTests.test_fundus_file_count_matches_without_using_the_loader_index`
- `test_papila.RealPapilaTests.test_labels_match_an_independent_read_of_both_workbooks`
- `test_papila.RealPapilaTests.test_one_contour_matches_a_direct_loadtxt`
- `test_papila.RealPapilaTests.test_published_counts`
- `test_preprocess.RealDevelopmentImageTests.test_one_papila_and_one_chaksu_development_image`
- `test_segmentation_dataset.RealSmokeShapeTests.test_two_development_images_keep_separate_targets`
- `test_unet.UNetTests.test_checkpoint_restores_rng_history_and_early_stopping`
- `test_unet.UNetTests.test_one_backward_step_changes_a_parameter`
- `test_unet.UNetTests.test_resume_payload_keeps_the_best_weights`

### One actual checkpoint, synthetic input only

`results/metrics/retfound_segmentation_checkpoint.json` records the CPU check:
batch one, four threads, seed 20261204, generated uint8 RGB ramps/checkerboard
through approved preprocessing. One SHA pass and one encoder construction.
Accepted local checkpoint SHA:
`e1e4f66a1b792eeb6e2efaf158f33be35c8255f36b3d17ed67cd5129da246485`,
3,952,489,221 bytes. This matches prior local identity; the publisher's independent
full checksum was unavailable in acquisition evidence. No new claim of independent
publisher authentication is made.

Strict loading: **294/294 tensors, 303,301,632/303,301,632 backbone parameters**,
zero missing/unexpected keys; 104 explicitly allowed unused MAE decoder tensors.
A final-norm hook confirmed the direct sequence is the pretrained normalization
output. Adapter tokens [1,196,1024] match after CLS removal; every map coordinate
[1,1024,14,14] matches independently indexed raster positions. Maximum absolute
errors are **0** (limits atol=1e-6, rtol=1e-5). Repeated maps are bitwise identical.
Global CLS before/after adapter and decoder use is identical, also matching the
reference CLS. One integrated forward gives finite float32 [1,2,224,224] logits.
Shared storage/parameter versions, frozen/eval status and detached outputs passed.
Random decoder outputs are not meaningful medical predictions.

Seven backbone calls: global before, direct reference, adapter tokens, adapter
grid, repeated grid, integrated model, global after. Only one integrated forward.
No actual-checkpoint backward, medical images or parameter updates. Hash time
5.231924 s; load 3.218762 s; total verification **14.092683 s** (excluding Python/
import startup and final report serialization). Integrated forward **0.733228 s**;
other forwards 0.696–0.808 s.

Peak working set **1,652,346,880 bytes (1.54 GiB)**; start available RAM
2,247,266,304 bytes; minimum available **1,281,380,352 bytes (1.19 GiB)**.
No resource guard triggered. The runner requires 1.5 GiB available at start,
samples every .1 s, and stops between calls/transformer blocks below 256 MiB.
It also checks during hashing and after loading. This is best-effort protection;
it cannot cancel an in-progress native allocation or prevent another process
exhausting RAM between samples. Low-memory termination was not intentionally
induced with the actual checkpoint.

Storage: backbone FP32 parameters 1,213,206,528 bytes in memory; decoder weights
507,912 bytes (not saved); spatial map 802,816 bytes; 224 two-logit tensor 401,408
bytes. No new model checkpoint or embedding cache. Only aggregate JSON and local
synthetic visualization were saved. Final artifact sizes/audit are recorded in
`retfound_segmentation_synthetic.json`. Existing dependencies were reused,
including already-installed psutil 7.2.2; no installation or pin change.

## Reproduction from repository root

Dedicated synthetic tests:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_retfound_segmentation.py -v
```

Repeat exact selections without medical-image access:

```powershell
@'
import json, unittest, torch
from pathlib import Path
torch.set_num_threads(4); torch.manual_seed(20261204)
def flatten(suite):
    for t in suite:
        if isinstance(t, unittest.TestSuite): yield from flatten(t)
        else: yield t
tests=list(flatten(unittest.defaultTestLoader.discover('tests')))
modules=['test_retfound_segmentation','test_retfound_spatial','test_retfound','test_retfound_cache']
groups=[[t for t in tests if type(t).__module__==m] for m in modules]
excluded_ids=json.loads(Path('results/metrics/retfound_segmentation_synthetic.json').read_text())['excluded']
rest=[t for t in tests if type(t).__module__ not in modules]
excluded=[t for t in rest if t.id() in excluded_ids]
regression=[t for t in rest if t.id() not in excluded_ids]
assert [len(g) for g in groups]==[20,26,17,57]
assert len(regression)==93 and sorted(t.id() for t in excluded)==sorted(excluded_ids)
for t in excluded: print('EXCLUDED:',t.id())
for group in (groups[0],groups[1],regression,groups[2],groups[3]):
    r=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(group))
    if not r.wasSuccessful() or r.skipped: raise SystemExit(1)
'@ | .\.venv\Scripts\python.exe -B -
```

Bounded actual-checkpoint check, generated RGB only (already executed once):

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_retfound_segmentation.py --output results/local/task27b_checkpoint_repeat.json
```

Default checkpoint is the existing repository-relative ignored file. Output must
not already exist, preserving earlier evidence. Failure writes exception class
and aggregates, not private paths; exit code is nonzero. Do not repeat expensive
inference for documentation-only edits.

## Limitations and next approval

No actual-checkpoint batch>1 or 512 output run; these decoder shapes are tested
synthetically. No GPU, mixed precision, medical image, annotation registration,
augmentation, trained segmentation, fine-tuning, OOF or clinical evaluation.
No spatial features/predictions uploaded. Numerical equivalence on one generated
input verifies this path, not generalization or anatomical usefulness. The
full-frame/cropped-target geometry gap must be resolved before real training.
Upsampling/extraction does not establish segmentation accuracy or clinical
validity. This is an own RETFound-based adapter/decoder, not an official
FunduSegmenter reproduction.

Next proposal: `TASK_2_7_GPU_PROPOSAL.md`, separately approved synthetic GPU
benchmarking, then only after geometry/privacy approval a six-eye, 20-step
maximum decoder-training smoke test. No next task executed here. Task 2.7B
remains unstaged/uncommitted for user review.
