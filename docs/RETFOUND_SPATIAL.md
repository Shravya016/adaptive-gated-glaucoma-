# Task 2.7A — frozen native-resolution spatial feature adapter

Subsequent status, 2026-12-04: Task 2.7A finalized/pushed at
`0fe88f3616332035ef0d8087e18a99974640c2f3`, remote/clean tree verified.
The unchanged adapter then passed actual-checkpoint synthetic verification in
Task 2.7B; see `RETFOUND_SEGMENTATION.md`. Earlier statements below about
unverified actual-checkpoint behavior and proposed decoder work describe the
Task 2.7A evidence boundary, retained as historical context.

Implemented and synthetically verified on 2026-12-04; accepted for finalization.
Extraction evidence was finalized separately at
`0147e63c479c5eadb46e85b1ab035b19ba6900cf`, pushed to origin/main and verified
against the remote with a clean tree before this task. No medical images or
actual pretrained checkpoint were read for the adapter. Historical checkpoint
loading/inference evidence remains in `RETFOUND_ENCODER.md`; it is not a test of
this new adapter. No decoder, optimizer updates, training or fine-tuning occurred.

## API, ownership and input/output contract

Implementation: `src/models/retfound_spatial.py`; tests:
`tests/test_retfound_spatial.py`. `FrozenRETFoundSpatialAdapter(encoder)` accepts
an existing `FrozenRETFoundEncoder` by reference. It neither loads nor constructs
another backbone, copies pretrained weights, nor adds parameters. Callers retain
the existing verified loading report on `adapter.encoder.loading_report`.
Construction with a path or arbitrary backbone is rejected. Existing loading,
global CLS encoder and cache code are unchanged.

Input: finite dense float32 RGB `[B,3,224,224]`, B >= 1, already processed using
the approved RETFound transform, on the encoder's CPU/CUDA device. The adapter
does not preprocess, infer color order or silently move inputs. CUDA is an
interface contract only and is untested. It requires all encoder parameters to
remain float32 on the input device. Other input sizes, dtypes/devices and invalid
values fail with `RetFoundError`; there is no interpolation or dynamic padding.

`adapter.patch_tokens(x)` returns detached contiguous `[B,196,1024]` tokens.
`adapter(x)` returns detached contiguous `[B,1024,14,14]` maps. The public helper
`patch_tokens_to_grid(tokens)` validates the spatial-token contract and performs
the same conversion, including for noncontiguous token inputs.

Sharing is explicit: moving the adapter also moves its shared encoder. Coordinate
device ownership when the same encoder is used for global and spatial outputs.
The adapter is not a fine-tuning interface. Parent `.train()` and adapter
`.requires_grad_(True)` cannot enable its training/gradients. Before each forward,
it restores eval/frozen state even after direct child toggles. Backbone work uses
`no_grad`, disables enclosing autocast and returns detached tensors. Ordinary
no-grad tensors, rather than inference-mode-only tensors, allow a future trainable
decoder to consume these constants and calculate its own parameter gradients.
Direct weight mutation or replacement of arbitrary implementation methods is
outside this contract; freezing is not an adversarial-mutation security boundary.

## Verified backbone/token contract

The installed timm 1.0.31 implementation was inspected directly. Its
`VisionTransformer.forward_features` calls:

`patch_embed -> _pos_embed -> patch_drop -> norm_pre -> blocks -> norm`.

It returns the complete sequence, not a pooled classification output. The approved
backbone has 24 blocks and the existing pretrained final token LayerNorm, width
1024 and epsilon 1e-6. Therefore spatial features are **after the last block and
after the existing pretrained per-token LayerNorm**. The adapter does not apply
LayerNorm a second time, add `fc_norm`, or average tokens. The inspected installed
source-method digests are recorded in `retfound_spatial_synthetic.json`.

`PatchEmbed.forward` flattens the convolution's H/W axes and transposes NCHW to
NLC; width varies fastest. `_pos_embed` prepends CLS, then any register tokens,
before adding positional embeddings in this configuration. This adapter requires
exactly one prefix token, an existing `[1,1,1024]` CLS tensor, zero register tokens,
no register/distillation tensors, and `[1,197,1024]` positional embeddings. Extra
or missing special tokens are rejected, not guessed or silently stripped.
It also checks fixed 224 image size, 16-pixel patches, 14-by-14 grid, 196 patches,
flattening and strict image size, with dynamic image sizing/padding disabled.

For the complete normalized sequence Z:

`P = Z[:,1:,:]`, then `F[b,c,r,s] = P[b,14*r+s,c]`.

Thus `224/16=14` and `14*14=196`; no spatial information is reconstructed from the
CLS vector. Output sequence shape, dtype, device and all values (including CLS)
are validated before slicing. This follows the actual installed timm contract
and existing approved backbone configuration, rather than assuming that every
model's method named `forward_features` returns the same layout.

## Independent synthetic verification

The deterministic mock emits CLS `2*mean(image)` and spatial features
`P[b,i,c] = 1,000,000*(2*mean(image_b)) + 1000*i + c`.
For zero input, feature channel 7 at patch 14 is **14007**, and patch 195/channel
1023 is **196023**. For constant-one and constant-three images, grid location
`[channel=7,row=2,column=3]` is **2031007** and **6031007** respectively. All
matched exactly. Every row/column in the channel-7 grid was checked independently.
The same global encoder still returned CLS values **2 and 6**, unchanged before
and after using the adapter.

A second fixture uses the actual installed timm patch embedding, position/token
assembly and final normalization, with depth zero and one controlled synthetic
block; it does not allocate or run ViT-Large's 24 attention blocks. For patch index
i, controlled pre-normalization channels are `[5+i,3,0,...,0]`. With synthetic norm
weight 2 and bias 3, independently calculate
`mu=(8+i)/1024`, `var=((5+i)^2+9)/1024-mu^2`, and
`y_c=2*(x_c-mu)/sqrt(var+1e-6)+3`.
Selected corners and row transitions matched at atol=rtol=1e-5, confirming patch
order and **post-block** normalization in the real timm path. These synthetic
affine values are not represented as pretrained weights.

The test-only decoder-facing check is a single 1x1 convolution consuming the map.
A backward gradient probe gives that consumer gradients while leaving backbone
and image gradients absent; it performs no optimizer step or weight update.
No reusable segmentation decoder was implemented.

The synthetic patch-grid plot at `outputs/retfound_spatial_review/patch_grid.png`
was generated from actual adapter output and visually inspected. It shows rows
0–13 through 182–195, with corners **0,13,182,195** and no row/column swap. It is
155,838 bytes, contains no medical image and remains Git-ignored. This confirms
grid layout, not anatomical localization or cup visibility.

## Actual tests and resource measurements

Initial dedicated run: `Ran 26 tests in 0.436s — OK`, zero failures/errors/skips.
Discovery plus execution took 5.055475 s; peak working set 358,637,568 bytes
(342 MiB), including Python/torch/timm. The final repeated selections were:

```text
Spatial:    Ran 26 tests in 1.108s — OK
Regression: Ran 93 tests in 3.283s — OK
Encoder:    Ran 17 tests in 0.188s — OK
Cache:      Ran 57 tests in 28.233s — OK
```

**193 passed; zero failures, errors or skips.** Spatial, encoder and cache suites
exclude none. The unchanged regression selection excludes 17 tests: 13 real-data
tests and four optimizer/checkpoint tests, all individually listed in
`results/metrics/retfound_spatial_synthetic.json`. Exclusions are not counted as
passes or skips. The existing encoder suite's ViT-Large architecture check uses
meta tensors, without allocating full weights. Other encoder checkpoints are
tiny synthetic temporary fixtures. No actual-checkpoint inference was performed.

Tests cover CLS handling, raster and batch ordering, fixed geometry, unsupported
prefixes, type/shape/count/device/dtype errors, NaN/Inf, final normalization,
noncontiguous conversion, eval/gradient protections, autocast, determinism, shared
parameters, unchanged global output, and the minimal decoder-facing interface.
All 57 cache tests, including the 12 bounded-NumPy correction tests, passed.

The combined runner used four CPU threads. Its peak working set was 521,891,840
bytes (498 MiB); after the spatial selection its peak was 487,931,904 bytes.
These are process/test-suite measurements, not production pretrained-adapter
inference requirements. The map payload is exactly `196*1024*4 = 802816` bytes
(784 KiB) per image; temporary token/map copies and backbone activations add memory.
No dependency was installed. Source hashes, dependency versions and measurements
are in the aggregate JSON. No clinical-performance metric is claimed.

Final audit confirmed all tracked pre-existing source, tests and dependency files
unchanged. All **485 existing cache files**, including their provenance, matched
the byte inventory taken before Task 2.7A; the frozen split digest also matched.
The audit confirmed 488 private artifacts ignored, including the checkpoint,
split and synthetic visual, with nothing staged. New adapter source is 6,687 bytes;
new tests are 14,473 bytes. This task adds no medical or embedding artifacts.

## Reproduction

Run the dedicated synthetic selection from the repository root:

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_retfound_spatial.py -v
```

Repeat the exact four selections and exclusions without opening real data:

```powershell
@'
import json, unittest, torch
from pathlib import Path
torch.set_num_threads(4)
def flatten(suite):
    for t in suite:
        if isinstance(t,unittest.TestSuite): yield from flatten(t)
        else: yield t
tests=list(flatten(unittest.defaultTestLoader.discover('tests')))
excluded_ids=json.loads(Path('results/metrics/retfound_cache_scalable_tests.json').read_text())['excluded']
modules=['test_retfound_spatial','test_retfound','test_retfound_cache']
groups=[[t for t in tests if type(t).__module__==m] for m in modules]
rest=[t for t in tests if type(t).__module__ not in modules]
excluded=[t for t in rest if t.id() in excluded_ids]
regression=[t for t in rest if t.id() not in excluded_ids]
assert [len(g) for g in groups]==[26,17,57]
assert len(regression)==93 and sorted(t.id() for t in excluded)==sorted(excluded_ids)
for t in excluded: print('EXCLUDED:',t.id())
for selection in [groups[0],regression,groups[1],groups[2]]:
    r=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(selection))
    if not r.wasSuccessful() or r.skipped: raise SystemExit(1)
'@ | .\.venv\Scripts\python.exe -B -
```

The recorded runner used the same selections and order, also sampling process
memory and recording installed source digests. Actual checkpoint use is explicitly
deferred; no reproduction command here loads the real model or medical images.

## Scientific design review and limitations

- **Global versus spatial:** a single CLS vector has no indexed patch grid.
  It cannot be reshaped into a spatial segmentation representation. Patch tokens
  retain raster positions but their attention context spans the image; they are
  not per-pixel masks or independent local descriptors.
- **Cup detail:** 224 full-frame input and a 14-by-14 lattice may discard small
  cup detail. Upsampling alone cannot restore lost anatomy. This task does not
  support 512, interpolate positions, change crop geometry or implement a disc ROI.
  Higher resolution or image-predicted ROI needs separate approval and validation;
  ground-truth masks must not select an inference crop.
- **Intermediate features:** earlier block tokens may help boundaries; several
  layers may offer different semantic depths. Plain ViT blocks have the same
  spatial lattice, so collecting them is not inherently a multiresolution pyramid.
  Defer intermediate/multi-scale fusion until a simple decoder establishes a
  development-only baseline and memory/accuracy evidence justifies complexity.
- **Decoder candidates:** first consider a 1x1 channel projection plus bilinear
  upsampling and small convolution/GroupNorm stages, ending in two logits. A more
  elaborate skip/pyramid decoder is an ablation, not part of this implementation.
  Separate sigmoid disc/cup channels preserve their anatomical overlap.
- **Frozen versus trainable:** begin decoder experiments with this frozen backbone;
  later selective/full fine-tuning requires a separate trainable adapter strategy,
  lower-rate experiment, gradient/memory checks and approval. This class must not
  silently become trainable. Cache/global-encoder behavior stays unchanged.
- **Fair U-Net comparison:** use identical patient roles, expert targets, spatial
  transforms, losses, augmentations, selection rules and evaluation resolution.
  Record model-specific normalization. Average expert losses per eye, report disc
  and cup Dice/IoU and failure counts separately, preserve patient OOF isolation
  with inner selection. A 224 RETFound versus 512 U-Net comparison is resolution
  confounded; report it explicitly or obtain approval for matched-resolution
  experiments. No U-Net clinical baseline result exists yet.
- **GPU planning:** the known 303,301,632-parameter backbone alone uses 1.13 GiB
  in FP32; decoder/activation/temporary allocations are additional. Start a future
  separately approved synthetic benchmark on one 16-GiB GPU, batch one at 224,
  measuring allocated/reserved memory and elapsed time, with a conservative
  12-GiB ceiling. Actual feasibility is untested. 512 would increase sequence length
  from 197 to 1025 and quadratic attention cost by about 27.1x. Full FP32 Adam
  weights/gradients/two moments alone would be about 4.52 GiB before activations.
  No GPU allocation, installation, transfer, benchmark or training is authorized
  by these estimates. Dataset/institutional cloud permissions remain unresolved.

Synthetic correctness does not establish that pretrained spatial features capture
the optic disc/cup adequately, nor does it establish segmentation or clinical
performance. CPU actual-checkpoint adapter equivalence and GPU behavior remain
unverified. Existing global encoder evidence does not close that gap.

## Proposed Task 2.7B — separately approved verification and decoder integration

1. **Actual-checkpoint spatial verification:** subject to a fresh RAM check,
   load one verified encoder once and share it with the adapter. Start with one
   or two deterministic synthetic 224 tensors, CPU batch one, no medical images.
   Compare adapter tokens/grid against the same backbone's direct normalized
   sequence after CLS exclusion; verify the global CLS output is unchanged,
   weights remain frozen/eval and parameter/storage identity is shared. Record
   numerical tolerances, peak memory and timing. If medical visualization is later
   needed, request a separately bounded permitted-eye selection and privacy scope.
2. **Minimal decoder integration:** propose a small projection/upsampling decoder
   in `src/models/retfound_segmentation.py`, tests and configuration. Native 14x14
   features can be upsampled through 28/56/112/224; output two `[B,2,224,224]`
   logits, with masks/geometry matched to that resolution. Verify only synthetic
   interface, loss arithmetic, geometry and gradients initially. No optimizer
   training, new input resolution or change to existing encoder/cache behavior.
3. **Separate GPU benchmark authorization:** synthetic batch-one FP32 forward and
   decoder-backward memory/time checks before larger batches or mixed precision.
   Confirm actual hardware, dependencies, permissions and resource ceiling. No
   medical upload is implied. Training requires a later explicit authorization,
   bounded step/time budget and patient/fold-isolated data selection.

Approval of Task 2.7A does not authorize any of these next steps. Review and
finalize this milestone first; retain the existing full-cache evidence unchanged.
