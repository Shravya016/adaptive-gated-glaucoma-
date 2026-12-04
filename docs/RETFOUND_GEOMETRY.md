# Task 2.7C — expert-mask registration and bounded visual verification

Implemented/verified 2026-12-04; uncommitted for review. Task 2.7B finalized at
`531ad06ed8e54423fbf011c06fdbe66810a076b6`, exact origin/main and clean tree
verified before this task. Scope: registered expert targets, exactly six selected
development eyes for local visual checks, and GPU preparation. No model training,
optimizer updates, held-out images, cloud upload or higher-resolution backbone.

## Method and contracts

`src/data/retfound_segmentation.py` introduces `register_expert_masks`, consuming
RGB uint8 [H,W,3] and exactly four binary uint8/bool [H,W] arrays:
disc_exp1, cup_exp1, disc_exp2, cup_exp2. Float/probability/nonbinary masks,
mismatched shapes, missing experts and invalid RGB inputs are rejected. There
is no filesystem access in this pure registration interface.

Reuse `preprocess_retfound(..., return_metadata=True)` unchanged. Its returned
mapping, rather than a second image-geometry implementation, determines all mask
padding. For side S=max(W,H), left=floor((S-W)/2), top=floor((S-H)/2), remaining
odd padding on right/bottom. Images retain the approved bicubic resize and fixed
ImageNet normalization; masks receive identical zero-padding and Pillow nearest-
neighbor resize to 224. No crop, flip, mask-driven geometry or augmentation.

Pixel-center coordinate mapping is inherited unchanged:
`u=(x+left+.5)*224/S-.5`, `v=(y+top+.5)*224/S-.5`.
Inverse coordinates are `x=(u+.5)*S/224-.5-left`, similarly for y. Independent
nearest-neighbor sampling checks use original source indices
`floor((u+.5)*S/224)-left` and `floor((v+.5)*S/224)-top`, zero outside the source.
For a 7x4 image, top/bottom padding is 1/2 and original (0,0) maps to
**(15.5,47.5)**; tests confirm this exact hand-calculated result and round trips.

Output `RegisteredSegmentation` includes:

- image float32 [3,224,224], exactly matching the approved preprocessor;
- targets float32 [2 experts,2 channels,224,224], disc then cup;
- expert weights [.5,.5], unchanged laterality and geometry version;
- each separate binary target, source size/padding/output mapping;
- original MaskIssue records intact, pre/post cup-outside-disc counts, separate
  disc/cup expert-disagreement pixel counts and per-mask loss reports.

No expert masks are fused, no disagreement/containment issue is removed, no
anatomy is repaired. Unknown laterality stays unknown. Original arrays are not
modified. Empty source masks stay explicit; empty-empty Dice is undefined, not
invented as a perfect result. Self-intersection/other upstream issues are passed
through without assuming that rasterized masks can rediscover every contour issue.

`inverse_binary_mask` upsamples a registered 224 mask with nearest-neighbor then
removes exactly the stored padding. `inverse_probability_maps` accepts separate
float32 [2,224,224] or [2,512,512] probabilities, bilinearly maps them to the
original square and unpads. It rejects invalid/nonfinite/out-of-range values;
there is no thresholding, clipping or containment repair. The mapping must belong
to that same input image. 512 is only the existing optional decoder output grid,
not a new encoder input or restoration of lost detail.

These methods invert **coordinates**. Image intensities and mask structures
discarded by downsampling cannot be recovered. The existing retinal-field-crop
U-Net preprocessing remains byte-for-byte unchanged. Registered RETFound targets
must not be paired with that old cropped image by matching tensor shape alone.
This task adds the registration interface, not a new training data loader.

## Loss accounting and independent verification

Raw target foreground area cannot be subtracted from original pixel area to
measure loss because the pixel sizes differ. Reports retain both counts, then
compare the nearest-neighbor round trip in **original-image pixel units**:
lost=|original AND NOT restored|, added=|restored AND NOT original|, and
Dice=2|intersection|/(|original|+|restored|). A nonempty original with zero target
area is flagged vanished. Boundary quantization can produce both lost and added
pixels; these are resampling diagnostics, not trained segmentation metrics.

Independent synthetic fixtures show a 20x20 block at aligned 448 coordinates
becomes 10x10 at 224: 400 original pixels, 100 target pixels, **zero** round-trip
lost/added pixels, Dice 1. A one-pixel cup and a one-pixel thin row at unsampled
448 coordinates disappear: lost counts **1** and **448**, both flagged. Expected
values were not changed to fit results. Zero-logit expert loss agrees with
`ln(2)+1-(N+1)/(1.5*N+1)` for all-one targets, N=224*224.

24 geometry tests cover exact image reuse, image/mask alignment, odd/even and
portrait/landscape padding, independently indexed nearest sampling, experts,
channels/weights, original flags, laterality, thin structures, empty/binary masks,
immutability, inverse coordinates/probabilities, loss compatibility and invalid
inputs. Selection tests validate six distinct paired eyes, frozen total coverage,
patient/fold isolation and forbidden partitions before any image access.

## Actual selected tests

| Selection | Passed | Seconds |
|---|---:|---:|
| Geometry/selection | 24 | 0.548 |
| GPU preparation (CPU fixtures) | 7 | 0.162 |
| Decoder | 20 | 0.852 |
| Spatial adapter | 26 | 0.204 |
| Regression | 93 | 2.269 |
| Encoder | 17 | 0.625 |
| Cache | 57 | 26.861 |

**244 passed; zero failures/errors/skips.** The same 17 regression exclusions
(13 real-data tests and four optimizer/checkpoint tests) are individually listed
in `results/metrics/retfound_geometry_tests.json`. All other selections exclude
none. The 12 bounded-NumPy correction tests remain intact. Peak selected-suite
working set 573,796,352 bytes. No actual checkpoint was loaded by these suites;
encoder architecture tests use meta tensors and other weights are synthetic.

## Exactly six development eyes: actual visual results

Selection was fixed locally before image access: both eyes of the lowest-numbered
eligible development patient in each of folds 0,1,2. No selection by image
appearance or geometry outcome. Six unique eyes/three patients, two eyes per
selected fold. Validate frozen split SHA
`8e7e82e08975a12b5a96dc2616ba350aedac699a0626105f03fbb1dd580d53f0`, full 230-eye/
115-patient metadata coverage, paired patient folds and all six eligibility records
before any pixels/annotations, then recheck before each decode. Reuse the cache's
read-only three-eye validator in two batches without expanding cache scope.
Only the six selected images and their four canonical contours were opened;
no clinical workbook, auxiliary or held-out image was read.

Local permit: `results/local/retfound_geometry_selection.json`; per-eye records,
source identifiers, mappings and figures stay under ignored
`results/local/retfound_geometry/`. Public evidence contains aggregates only.

All **24 expert masks** matched independently calculated target sampling at
every pixel. **Zero mismatched pixels, vanished structures, containment issues,
upstream annotation issues or review triggers.** Six final figures were visually
inspected: original, registered and inverse-mapped outlines align; experts remain
separate; stair-step edges and visibly reduced small-cup detail remain evident.
No material shift or unexplained anatomical loss was observed. This does not
assert diagnostic validity of expert annotations or adequacy of 224 for research.

| Resampling diagnostic | Disc (12 masks) | Cup (12 masks) |
|---|---:|---:|
| Original foreground pixels | 2,120,315 | 678,577 |
| Registered foreground pixels | 16,018 | 5,133 |
| Round-trip lost pixels | 26,431 | 13,627 |
| Round-trip added pixels | 24,566 | 13,996 |
| Minimum round-trip Dice | 0.985909 | 0.939966 |
| Target area range, pixels | 1,026–1,682 | 70–949 |

Combined: 2,798,892 original foreground pixels; **40,058 lost (1.4312%)** and
38,562 added after the round trip. Minimum Dice 0.939966. The smallest cup has
only 70 target pixels; higher displayed output size cannot recreate the omitted
boundary detail. These numbers describe resampling alone, not model Dice.

The first plotting run took 62.554114 s and peaked at 4,401,266,688 bytes because
full-resolution Matplotlib contour grids/cycles accumulated. It is preserved.
Replace retained contour grids with explicit skimage contour polylines and collect
closed-figure cycles. Repeated on the **same six eyes only**: all per-eye geometry
records are identical; time **56.876636 s**, peak **754,679,808 bytes (~720 MiB)**.
There were two passes/12 image decodes, but exactly six unique permitted eyes.
No model inference or training. Final directory 9,349,997 bytes; both runs plus
preserved first verifier total 18,710,048 bytes. No evidence was deleted.

Review gate: stop on any reference mismatch or vanished structure, or any
round-trip Dice below .90, and review unexplained losses visually. The .90 gate
is a conservative engineering trigger, not a clinical quality threshold.
It was fixed before real-image execution; no result-driven threshold change.

Final local comparisons (medical content, never staged/uploaded):
[eye 1](../results/local/retfound_geometry/task27c_visual_bounded/eye_01.png),
[eye 2](../results/local/retfound_geometry/task27c_visual_bounded/eye_02.png),
[eye 3](../results/local/retfound_geometry/task27c_visual_bounded/eye_03.png),
[eye 4](../results/local/retfound_geometry/task27c_visual_bounded/eye_04.png),
[eye 5](../results/local/retfound_geometry/task27c_visual_bounded/eye_05.png),
[eye 6](../results/local/retfound_geometry/task27c_visual_bounded/eye_06.png).

## Reproduction from repository root

```powershell
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_retfound_geometry.py -v
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -p test_retfound_gpu_preparation.py -v
```

With PAPILA_ROOT set for this process only to the existing local dataset, reuse
the saved explicit six-eye selection. Do not download anything or replace it
with a full dataset iterator. Choose a new output directory to preserve evidence:

```powershell
.\.venv\Scripts\python.exe -B scripts/verify_retfound_geometry.py --selection results/local/retfound_geometry_selection.json --output-dir results/local/retfound_geometry/review_repeat
```

To reconstruct the same selection from a verified local frozen split without
opening images (save only locally and do not overwrite an existing permit):

```python
import csv, json, sys
from pathlib import Path
sys.path.insert(0,'scripts')
from verify_retfound_geometry import validate_six
split=Path('results/local/unified_splits.csv')
rows=list(csv.DictReader(split.open()))
selected=[]
for fold in ('0','1','2'):
    eligible=[r for r in rows if r['dataset']=='papila'
              and r['partition']=='classifier_development' and r['cv_fold']==fold]
    patient=min(int(r['patient_group']) for r in eligible)
    selected.extend(r['image_id'] for r in eligible if int(r['patient_group'])==patient)
validate_six(split,selected)
with Path('results/local/retfound_geometry_selection.json').open('x') as handle:
    json.dump(sorted(selected),handle,indent=2)
```

Repeat the full selected suite without medical-image access:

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
modules=['test_retfound_geometry','test_retfound_gpu_preparation',
         'test_retfound_segmentation','test_retfound_spatial','test_retfound','test_retfound_cache']
groups=[[t for t in tests if type(t).__module__==m] for m in modules]
excluded_ids=json.loads(Path('results/metrics/retfound_geometry_tests.json').read_text())['excluded']
rest=[t for t in tests if type(t).__module__ not in modules]
excluded=[t for t in rest if t.id() in excluded_ids]
regression=[t for t in rest if t.id() not in excluded_ids]
assert [len(g) for g in groups]==[24,7,20,26,17,57]
assert len(regression)==93 and sorted(t.id() for t in excluded)==sorted(excluded_ids)
for t in excluded: print('EXCLUDED:',t.id())
for group in (*groups[:4],regression,*groups[4:]):
    r=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(group))
    if not r.wasSuccessful() or r.skipped: raise SystemExit(1)
'@ | .\.venv\Scripts\python.exe -B -
```

The report records every source digest, group count, time and exclusion.

## Remaining limits and GPU preparation

No larger real-data scan, medical-image model inference, actual-checkpoint
inference, training, OOF predictions, GPU or AMP execution. Six eyes cannot
establish behavior across all patients or tiny cups.
Nearest-neighbor masks can lose small structures; inverse masks are approximate.
No adaptive resolution, ROI, containment repair or mask merging was introduced.
Original source files and both older preprocessors remain unchanged.

`RETFOUND_GPU_PREPARATION.md` contains the prepared entry point, exact environment
specification, pinned-commit Kaggle instructions, patient-isolated future role
plan, safe checkpoint/resume strategy and permissions. CUDA preflight was correctly
rejected locally; one CPU synthetic no-update U-Net CLI pass succeeded. No GPU
compatibility/performance claim is made. Next proposed Task 2.7D requires separate
approval before GPU execution, data/weight transfer or a maximum-20-step six-eye
decoder training smoke. Task 2.7C remains uncommitted for review.
