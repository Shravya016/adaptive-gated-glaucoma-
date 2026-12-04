# Progress

## 2026-12-04 - Compatibility finalization

Accepted 85-test milestone reviewed for authorized commit/push. Preserve exact
candidate versions and default strict local profile. Notebook execution now uses
the finalized Git revision directly, without patch upload, and requires a Python
restart after prior imports. Protected source, split and 485 cache hashes remain
unchanged. Revised seven cells syntax-check; project GPU results remain pending.

## 2026-12-04 - Task 2.7D explicit Kaggle candidate profile

Added the user-approved exact Kaggle dependency/Python/CUDA tuple as an explicit
candidate profile; preserved the original default local-version gate. Tests
cover exact matches, each package mismatch, wrong CUDA wheel suffix, Python and
runtime mismatch, missing packages, unknown profiles and CPU rejection before
model creation. 85 synthetic tests passed, zero failures/errors/skips; eight new
tests. Seven notebook cells syntax-checked and code-only patch roundtrip verified.
Source hashes and user-reported hardware/basic CUDA success are recorded in
retfound_gpu_profile_tests.json; actual project GPU timings/memory remain null.
The notebook records finite outputs/loss/gradients, source hashes, environment,
GPU allocated/reserved peaks and timing without optimizer updates. Official
checkpoint execution remains disabled. No dependencies or model/data code changed.

## 2026-12-04 - Task 2.7C finalized; Task 2.7D Part 1 notebook cells

Committed/pushed `6a5e233a5190c3c453369f0b422449262f24f530`; verified exact
remote commit and clean tree before preparing [ordered Kaggle cells](KAGGLE_SYNTHETIC_GPU.md).
Final review preserved accepted source/evidence, protected implementations,
frozen split and all 485 cache files. No repeated checkpoint inference.
The cells inspect versions, gate CUDA compatibility, benchmark synthetic U-Net
and mock-backbone RETFound interfaces without optimizer updates, and save only
aggregates. Official-checkpoint execution is disabled pending permission.
Actual GPU execution, AMP behavior and GPU resource measurements are unverified.
The subsequent real-training checklist does not authorize uploads or training.

## 2026-12-04 — Task 2.7B finalized; Task 2.7C geometry and GPU preparation

Task 2.7B committed/pushed at `531ad06ed8e54423fbf011c06fdbe66810a076b6`, exact
remote hash and clean tree verified. New geometry interface reuses approved
full-frame image mapping for four nearest-neighbor expert masks, preserves
laterality/issues, returns existing loss targets/weights and inverse mappings.

244 tests passed (24 geometry, 7 GPU preparation, 20 decoder, 26 spatial, 93
regression, 17 encoder, 57 cache), zero failures/errors/skips, 17 unchanged named
exclusions. Six development eyes/three paired patients/24 masks passed independent
sampling and visual review with zero mismatch or vanished structures. Lost/added
original-coordinate pixels 40,058/38,562; minimum resampling Dice 0.939966.
The same six eyes were rerun after plotting-memory reduction: initial 4.10 GiB
peak versus 754,679,808 bytes and 56.876636 s, identical geometry metrics. Both
runs retained; no additional selected eyes. All visual/identifier artifacts ignored.

Prepared a bounded no-optimizer GPU entry point and pinned-commit Kaggle procedure.
Seven CPU preparation tests and one full-default U-Net CPU backward probe passed,
without parameter/BatchNorm updates. CUDA preflight exits 1 as expected because
the local environment is CPU-only; no GPU benchmark or new checkpoint inference.
No training, held-out images, uploads, split/dependency changes. See
RETFOUND_GEOMETRY.md and RETFOUND_GPU_PREPARATION.md. Task 2.7C is uncommitted.

## 2026-12-04 — Task 2.7A finalized; Task 2.7B verified

Committed/pushed Task 2.7A at `0fe88f3616332035ef0d8087e18a99974640c2f3`, exact
remote hash and clean tree verified. Existing global encoder, preprocessing,
split and 485 cache files remained unchanged; privacy/staged-content audit passed.

Task 2.7B implements a 126,978-parameter trainable decoder with a shared frozen
adapter. Default [B,2,224,224] disc/cup logits; optional 512 logit resize. No
encoder resizing, new preprocessing or data-loader wiring. Existing crop/full-frame
target geometry mismatch is explicitly documented for the next integration task.

One actual checkpoint, one generated RGB input: all 294 tensors/303,301,632
parameters loaded; patch/grid/global maximum errors zero; exact repeated maps,
frozen/eval/detached features and finite integrated logits verified. Seven backbone
calls, one integrated forward. Total 14.092683 s; integrated 0.733228 s; peak
working set 1,652,346,880 bytes; minimum available RAM 1,281,380,352 bytes.

20 decoder/26 spatial/93 regression/17 encoder/57 cache tests passed (213), zero
failures/errors/skips, 17 unchanged regression exclusions. Synthetic gradient
checks did not update weights. Local controlled-head visualization inspected.
No medical images, optimizer training, GPU, uploads, dependency/split changes.
See RETFOUND_SEGMENTATION.md and two retfound_segmentation metrics JSON files.
Task 2.7B remains uncommitted for review; next bounded GPU proposal is separate.

## 2026-12-04 — Extraction evidence finalized; Task 2.7A synthetic verification

Evidence commit `0147e63c479c5eadb46e85b1ab035b19ba6900cf` was pushed and matched
the exact origin/main hash; the tree was clean before the bounded adapter task.
A read-only cache audit again passed all 230 eyes/115 patients and expected folds,
with zero missing, duplicate, corrupt, unexpected or forbidden entries. No actual
inference or image access was repeated for evidence finalization.

Added `src/models/retfound_spatial.py` and 26 synthetic tests. The adapter shares
the approved encoder, selects its final normalized spatial tokens after CLS,
and maps the 196 raster patches to [B,1024,14,14]. Fixed 224 input, explicit
special-token/normalization checks, detached float32 output and persistent
eval/frozen behavior preserve the global encoder and cache implementation.

Actual repeat: 26 spatial in 1.108 s, 93 regression in 3.283 s, 17 encoder in
0.188 s, 57 cache in 28.233 s, all OK; zero failures/errors/skips; same 17 named
regression exclusions. Independent raster/normalization arithmetic passed, global
mock CLS remained 2/6, and the tiny consumer received gradients without input or
backbone gradients and without optimizer updates. A synthetic plot showed the
expected 0–195 raster order and was visually inspected. Initial spatial-only peak
working set 342 MiB; combined selected suites 498 MiB. No full allocated ViT-Large
or actual checkpoint inference was used by the new tests.

Documentation/aggregate evidence: `RETFOUND_SPATIAL.md`,
`results/metrics/retfound_spatial_synthetic.json`. No medical images, decoder
implementation, training, fine-tuning, cloud upload, dependency or split change.
Task 2.7A remains uncommitted for review; Task 2.7B checkpoint verification and
minimal decoder integration are proposals with separate GPU/training permissions.

## 2026-12-04 — Task 2.6C finalized; full development extraction verified

Committed and pushed `57fc5ae7c967ebf9c4fb2b2574b2b6146f9d8173`; remote hash and
clean tree verified before the separately authorized full run. Review preserved
the accepted implementation, corrected loader and 12 correction tests, preprocessing,
encoder and frozen split. Source/test hashes matched the accepted 57 cache,
93 regression and 17 encoder passes; 17 regression exclusions remain explicit.
No unit suite or expensive bounded inference was repeated for finalization.

Preflight checked frozen 230-eye/115-patient/five-fold metadata, checkpoint SHA,
computational identity, original five entries and resource headroom. Extraction
created 225 and reused five, using one encoder and 113 forwards (one size-one,
112 size-two). Actual cache time 288.948484 s; total script 307.327838 s;
0.778686 new eyes/cache-operation second; peak working set 1,718,755,328 bytes.
System available RAM briefly sampled 127.39 MiB; no sustained guard trip/failure.

Independent fixed-payload audits before/after resume validated all 230 finite
float32[1024] vectors, checksums, exact selection/file correspondence and 115
paired patients. Eye folds: 48/48/46/44/44; patient folds: 24/24/23/22/22.
Zero missing, duplicate, unexpected, corrupted or forbidden entries. Resume
revalidated 230 development inputs, reused 230, constructed zero encoders and
made zero forwards in 28.776751 s cache time (33.095773 s total). All entry bytes,
including the original five, stayed unchanged. Final cache/report bytes 1,153,126.

No held-out, auxiliary or segmentation-only images; no training, fine-tuning,
cloud transfer or source/split change. New aggregate results and documentation
remain uncommitted pending review. See `RETFOUND_FULL_EXTRACTION.md` and
`results/metrics/retfound_full_development.json`. `TASK_2_7_PROPOSAL.md` is a
staged spatial-segmentation proposal only; await approval before implementation.

## 2026-12-04 — Task 2.6B finalized; bounded Task 2.6C verified

Task 2.6B commit `81b534036270811cac734ef4b1b8f40b528655f8` was pushed and
verified against `origin/main`; tree clean before beginning the separately
authorized Task 2.6C implementation. Approved 2.6B source/evidence and all 12
additional bounded-loader tests were preserved.

Extended the cache driver with explicit full-development authorization, retained
three-eye default, deterministic selection, frozen 230-eye/115-patient and fold
checks before pixels, bounded batches, progress, atomic per-eye persistence and
complete-selection validation. Fresh v2 cache avoids automatic old-version
adoption. Checkpoint hashing/model construction occur once per extraction process;
resume needs no model if all entries validate. Preprocessing, encoder and splits
are unchanged; patient-level outputs stay ignored and local.

Actual final tests: 57 cache in 33.085 s, 93 regression in 4.311 s, 17 encoder
in 0.421 s, all OK; zero failures/errors/skips; same 17 named regression exclusions.
Five permitted development eyes passed CPU [2,2,1] batch extraction versus
batch-one references at atol=1e-6/rtol=1e-5. Maximum absolute difference
5.7220458984375e-6; last partial batch exactly equal. One encoder instance;
resume reused five with zero calls. Total 54.758034 s, peak 1,723,416,576 bytes,
cache/report 30,238 bytes. Synthetic interrupted/completeness checks passed;
the original real three-eye cache was not damaged or changed.

See `RETFOUND_SCALABLE_CACHE.md` for exact commands, aggregate evidence and
unexecuted checks. Full extraction, GPU and medical-performance evaluation were
not performed. Task 2.6C remains unstaged/uncommitted awaiting review; separate
approval is required for its commit/push and any full-development execution.

Only completed checks are listed. Implementation reaches Task 2.6B, verified
2026-12-04 and awaiting user review before commit/push. Phase 1 acquisition is
historical and closed. Earlier optimizer smoke steps and the synthetic GPU
benchmark are preserved below; no trained clinical-performance result exists.

## 2026-11-29 — Environment

Python 3.11.5 virtual environment created with `py -3.11 -m venv .venv`.
Direct packages pinned in `requirements.txt`. `pip check` reported no
conflicts. `.venv` is gitignored. scikit-image 0.26.0 was added later for
mask rasterization without changing the earlier pins (NumPy 2.4.6, Pillow
13.0.0).

## 2026-11-29 — Task 1.2, PAPILA inspection

Read-only inspection of the local PAPILAv1.1 tree. The directory that
contains `FundusImages`, `ClinicalData`, and `ExpertsSegmentations` is the
dataset root. Counts, label coding, contour format, and mismatches with
Kovalyk et al., *Scientific Data* 9, 291 (2022), are in `docs/DATASETS.md`.
The images were not copied into this repository.

## 2026-11-29 — Task 1.3, loader and contour drawing

`src/data/papila.py` loads one eye at a time. Diagnosis stays on that eye:
0 healthy, 1 glaucoma, 2 suspect. Both experts' disc and cup polylines are
kept. macOS ` 2.txt` contour copies are ignored. Contours are `(x, y)` in
the original image and are not closed in storage.

Command, before any mask tests existed: `python -m unittest discover -s tests -v`
with `PAPILA_ROOT` set. Result: 19 tests OK. Those tests cover filename
parsing, non-consecutive patient ids, eye-specific labels, duplicate
contour exclusion, malformed contours, and the published dataset counts:
488 eyes, 244 patients, 244 right, 244 left, 333 / 87 / 68, 1,952
canonical contours, all 2576 × 1934.

Three contour figures were inspected and accepted: `RET002OD` (suspect),
`RET004OD` (glaucoma), `RET027OD` (healthy). That acceptance is for those
three photographs.

## 2026-11-29 — Task 1.4, contour-to-mask conversion

`src/data/mask_utils.py` fills each contour with scikit-image 0.26
`draw.polygon(y, x, shape=(height, width))`. Four binary masks per eye.
Experts are not merged. Cup pixels outside the same expert's disc are
counted and not removed.

Synthetic rectangles matched hand-counted areas 12, 4, and 12, including
the swapped-axis check `mask[1, 6] = 1` and `mask[6, 1] = 0`. Dice of two
area-12 rectangles with intersection 9 was 0.75.

Command after the mask tests were added: `python -m unittest discover -s tests -v`
with `PAPILA_ROOT` set. Result: 30 tests OK in 112.136 seconds. The 30
include the original 19 loader tests plus the geometric mask tests and the
check that all 488 eyes yield 1,952 binary masks.

All 488 eyes produced 1,952 non-empty masks in 117.58 seconds. Four
contours self-intersect. Two expert-1 right-eye cups extend outside the
disc (`RET044OD`, 28 pixels; `RET119OD`, 255 pixels). Disc Dice mean was
0.9351 and cup Dice mean was 0.8231. Those Dice values measure
disagreement between the two annotators. They are not model performance.
Details are in `docs/DATASETS.md` and `docs/RESULTS.md`.

Six mask figures, both eyes and all three classes, were inspected and
accepted: `RET027OD`, `RET028OS`, `RET004OD`, `RET004OS`, `RET002OD`, and
`RET002OS`. The preview files stay outside the repository. Task 1.4 is
complete for this numerical and visual check. The sample does not replace
a review of all 488 eyes.

The per-eye areas and Dice values were recomputed with the same
`masks_for_eye` function and matched the earlier aggregates. The aggregate
JSON and the distribution figures are in `results/`. The per-eye CSV is
kept locally and is not part of the Git history. The recompute took 88.67
seconds.

## 2026-11-29 — Task 1.6, Chákṣu loader

`src/data/chaksu.py` reads the nine local Parquet files with PyArrow 26.0.1.
Images and masks are decoded in memory. The screening strings `NORMAL` and
`GLAUCOMA SUSPECT` become `normal` and `glaucoma_suspect`. They are not
PAPILA codes. Five expert votes are kept. A patient group is stored only
for Bosch ids of the form `P<number>_Image<number>` (30 groups, 60 images).
Laterality is unknown for every row. The published train and test fields
are kept as `source_split` and are not this project's splits.

The full decode is `scripts/validate_chaksu.py`. It was run once and
completed in 734 seconds. Every JPEG decoded. Every mask matched its
image size. No mask was empty. STAPLE label maps use values 0, 1, and 2,
and every binary mask uses only 0 and 255. STAPLE discs and cups matched
the label map on every pixel. Majority fusion has one containment
violation: one cup pixel outside the disc. It was not clipped. Seven
Bosch JPEG pairs are byte-identical, and the same seven pairs match after
decoding. They were not deleted. None of the 488 PAPILA files share those
bytes. One Remidio test image is 1969 × 2166. The aggregate record, without
image identifiers, is `results/metrics/chaksu_screening_summary.json`.

All six Chákṣu preview figures were visually accepted. Some Remidio
photographs contain burned-in text and OD/OS eye markings. That is a
privacy and metadata-leakage concern. The table still has no laterality
field, and those markings were not used to fill it in.

Routine tests do not repeat the full scan. On 29 November 2026 the
routine suite executed 32 tests: 30 passed and 2 were skipped, in 7.247
seconds. The two skips are the previously completed PAPILA image-count
and mask scans, which require `PAPILA_ROOT` and had already passed (30
tests in 81.406 seconds). Repeating them was not needed for this Chákṣu
check. With `CHAKSU_ROOT` set, the routine tests check the scalar index,
decode one image from each camera plus the nonstandard-resolution image,
and compare the index with the saved summary. The full scan is run again
only by calling `scripts/validate_chaksu.py`.

## 2026-11-29 — Task 1.7, unified manifest

`src/data/manifest.py` indexes both loaders without decoding Chákṣu images
or masks and without copying files. The image-level CSV is
`results/local/unified_manifest.csv`, which Git ignores. The committed
summary is `results/metrics/unified_manifest_eligibility.json`.

1,833 indexed rows are kept. None were deleted. That number is the set of
records that can be considered, not the set that will be trained on.
Seven duplicate groups contain 14 rows and 7 extra copies, so 1,826
candidate unique image contents remain before leakage checks and quality
filtering. PAPILA contributes 488 eyes with a clinical diagnosis and known
laterality. Chákṣu contributes 1,345 images with a screening vote and
unknown laterality. Clinical diagnosis is unavailable for every Chákṣu
row. Screening label is unavailable for every PAPILA row. 68 PAPILA
suspect eyes do not meet the current binary clinical rule. 420 PAPILA eyes
do. Chákṣu does not meet that rule. All 1,833 indexed rows meet the
segmentation and vertical cup-to-disc rules. Only the 488 PAPILA eyes meet
the ISNT rule, because nasal and temporal require laterality, and only
those 488 meet the rule for uncertainty checks against separate expert
masks. Meeting a rule still does not mean the row is in a training set.
Chákṣu patient independence is not assumed for any of the 1,345 rows.
Seven verified duplicate groups flag 14 Chákṣu rows. Two of those rows have
conflicting patient prefixes. Some Remidio photographs contain burned-in
text and OD/OS markings; that text was not used to assign laterality.

`python -m unittest tests.test_manifest -v`, with both dataset roots set,
passed 3 tests in 32.536 seconds. That run reads metadata only.

## 2026-11-29 — Task 1.8, leakage-safe partitions

`src/data/splits.py` assigns PAPILA patients with seed `20261129`. Both
eyes share a partition and, where used, a cross-validation fold. The
realized assignment is 50 final-test patients, 115 classifier-development
patients, 26 calibration patients, 26 threshold-selection patients, and 27
segmentation-only patients. Final-test eyes are 68 healthy, 18 glaucoma,
and 14 suspect. Calibration and threshold eyes are 41 healthy and 11
glaucoma each. Classifier-development eyes are 183 healthy and 47
glaucoma. Segmentation-only eyes are 54 suspect. Folds 0–4 contain 24, 24,
23, 22, and 22 classifier-development patients.

Calibration, threshold-selection, and final-test patients are excluded
from every segmentation training fold and from classifier fitting. During
development, a patient's segmentation features come from the other folds.
After model selection, the frozen segmentation fit may use the 115
classifier-development patients, the 27 segmentation-only patients, and
1,331 Chákṣu images. It is not refit on calibration, thresholds, or the
final test. Only fold 0 is to be benchmarked on Kaggle before folds 1–4.

All 14 conflicting Chákṣu duplicate rows are excluded from training and
remain in the manifest. Chákṣu screening labels are not clinical labels.
Chákṣu patient independence is still not assumed.

`python -m unittest tests.test_splits -v` passed 5 tests in 0.024 seconds.
It reads the local manifest and does not decode images. The image-level
file is `results/local/unified_splits.csv` and is gitignored. Counts only
are in `results/metrics/split_assignment_summary.json`.

Later classifier cross-validation must keep the same patient folds.
Features for a held-out fold have to come from a segmentation model that
did not train on that fold. Fitting segmentation on all 115 patients and
then cross-validating the classifier would leak those patients through
the features.

## 2026-11-29 — Task 1.9, segmentation preprocessing

`src/data/preprocess.py` builds a 512 × 512 segmentation input on demand.
The retinal field is the largest bright component after internal holes are
filled. An unreliable field keeps the full frame. Ground-truth masks do
not choose the crop. Expert masks and Chákṣu fusion masks stay separate.
Chákṣu STAPLE is the proposed default target. A training horizontal flip
updates augmented laterality and leaves the recorded clinical laterality
unchanged. Division by 255 does not use held-out patients. The inverse
map records crop, separate axis scales, padding, and flip. Resizing is
not treated as lossless.

`python -m unittest tests.test_preprocess -v` passed 12 tests in 5.765
seconds. One real PAPILA development eye and one Remidio auxiliary image
were included. The locked partitions were refused and their images were
not read. A synthetic one-pixel cup, resized from 32 × 32 to 4 × 4,
disappeared and the report said so. The mask was not dilated.

Six development previews took 5.472 seconds of preprocessing. They cover
33 mask representations: both PAPILA experts and all three Chákṣu fusions.
All six figures were visually accepted. The preview report recorded zero
mask pixels outside the detected field and zero disappearing masks.
Those figures and the image-level report stay outside Git. Original
Remidio photographs can contain identifying burned-in metadata, so they
are not committed. This sample does not estimate clipping over either
full dataset. Future training should count mask clipping and
disappearance on the images it actually prepares, rather than repeating a
full-dataset scan.

## 2026-11-29 — Task 2.1, U-Net training foundation

`src/models/unet.py` is a padded U-Net with widths 32, 64, 128, and 256.
It has 1,948,322 parameters. The count matches a hand formula: two
bias-free 3 × 3 convolutions and batch-norm scale and shift in each
block, plus a 1 × 1 head with a bias. The output is two logits. Sigmoid
is only for probabilities and for hard scores.

A PAPILA eye is decoded once. The loss against expert 1 and the loss
against expert 2 are averaged. A Chákṣu image uses the STAPLE disc and
cup once. One eye therefore has the same total weight as one Chákṣu
image. Validation Dice and IoU are computed from weighted sums over the
whole loader, not from the mean of batch scores.

CPU PyTorch 2.15.0+cpu was installed from the CPU index. NumPy stayed
2.4.6. `pip check` reported no broken requirements. CUDA is not
installed. `setuptools` moved from 65.5.0 to 78.1.0 because this PyTorch
build requires `setuptools>=77`. The pinned scientific packages were not
downgraded.

`python -m unittest tests.test_unet tests.test_segmentation_dataset -v`
passed 12 tests in 6.098 seconds. A one-step CPU smoke on one
segmentation-only PAPILA eye and one Chákṣu auxiliary image took 1.851
seconds to load the batch and 8.009 seconds to compute. The loss was
1.692266. Those two images had no clipped or disappeared masks and no
empty targets. The untrained prediction had 160,790 cup pixels outside
the predicted disc. They were counted and not removed. No full epoch was
run. Medical images have not been uploaded. Permission for private
third-party processing has not been verified.

## 2026-11-30 — Kaggle synthetic GPU benchmark

Commit `d52260a65723edf8e838ad29de952ea0c112814a` was uploaded as source
only. Kaggle used PyTorch 2.11.0+cu130 and one of two Tesla T4 GPUs
(14.56 GiB each). Nine U-Net tests passed in 1.234 seconds. The network
has 1,948,322 parameters. A 512 × 512 synthetic FP32 forward and backward
pass succeeded. Mixed precision used batch size 4, seed `20261129`,
random inputs, and rectangular dummy masks. After five excluded warm-up
steps, ten steps averaged 0.163 seconds, about 24.6 images per second.
Peak allocated memory was 2.11 GiB. Outputs were `torch.float16`. The
loss stayed finite. That loss curve is not evidence of clinical learning
or segmentation performance.

Fold 0 has 1,567 training images and 48 validation images. At batch size
4 that is 392 and 12 steps. Multiplying by 0.163 seconds gives 63.9 and
2.0 seconds. Those are unmeasured extrapolations of synthetic compute.
They omit data loading. No real epoch was run.

## 2026-11-30 — Task 2.3, anatomical biomarkers

`src/biomarkers/` measures ten features from an existing disc mask and
cup mask. No segmentation model is required. vCDR uses inclusive vertical
bounding-box heights. Rim sectors use 1-degree rays from the disc
centroid. Nasal is image-right for OD and image-left for OS, checked on
development photographs. Unknown laterality returns reason
`missing_laterality` for nasal, temporal, and ISNT features.

`python -m unittest tests.test_biomarkers -v` passed 8 tests in 0.281
seconds. A concentric circle matched an independent inclusive vCDR. A
lossy sample that dropped the only cup row made vCDR unavailable, so
resized measurements are not treated as exact. Rim thickness is divided
by the mean sampled radial diameter, \(D=\mathrm{mean}(2 r_{\mathrm{disc}})\),
not by the mean bounding-box diameter.

Six development eyes from five patients were then measured, both experts
kept separate. All 12 masks had all 10 features available. None were
empty, disconnected, eccentric, or over the 0.05 containment flag, and
none had a missed cup ray. One eye had 4 and 5 rays with more than one
boundary intersection. vCDR on this sample ran from 0.343 to 0.807.
Expert differences in vCDR ran from -0.060 to +0.045. These are
sample-level observations. They do not describe the rest of PAPILA.
The six sector figures were visually accepted for disc alignment and
OD/OS direction, not for every rim number. The figures and the
image-level measurements stay gitignored under
`results/local/biomarker_previews/`.

## 2026-11-30 — Task 2.4, segmentation uncertainty

`src/uncertainty/` scores disc and cup probability maps. Normalized
entropy uses the binary formula divided by \(\log 2\). The per-image
score averages the two boundary entropies with provisional weights 0.5
and 0.5. Empty foregrounds stay unavailable. Monte Carlo dropout keeps
batch normalization in evaluation and restores module state, including
after an exception. The baseline U-Net has no dropout, so that path is
reported as unsupported and the architecture was not changed.

`python -m unittest tests.test_uncertainty -v` passed 9 tests in 0.066
seconds. Hand checks included entropy 0 at probabilities 0 and 1, entropy
1 at 0.5, population variance 0.25 for samples `{0, 1}`, and mutual
information 1 for that pair. Identical samples were not treated as
evidence of low epistemic uncertainty. No trained model was scored. This
does not show that the score tracks segmentation error.

## 2026-11-30 — Task 2.5, adaptive gate

`src/models/gating.py` implements an untrained uncertainty-aware gate
with 332 parameters. The formula is
\(\sigma(a(\mathrm{context}) - \mathrm{softplus}(w) U)\), and context
does not include uncertainty. Missing combined uncertainty sets the
effective gate to 0. Unavailable biomarkers also contribute 0.
`python -m unittest tests.test_gating -v` passed 6 tests in 2.013
seconds. On one synthetic row, raising \(U\) from 0.1 to 0.8 lowered
every raw gate. No clinical classifier was trained, and no gain in
screening performance has been measured.

## Not started as of Task 2.5 (historical)

Frozen RETFound encoder, fusion classifier, and calibration. The standalone
gate is implemented but untrained. No additional dataset will be added.
Full five-fold training has not started. Consensus masks are not being
created.

## 2026-12-02 — Task 2.6A Part 1, RETFound preprocessing

User-approved full-frame RGB padding and bicubic resize to 224, followed by
ImageNet normalization and float32 CHW tensor conversion, finalized the existing
untracked draft. Explicit NumPy RGB/BGR and uint8 validation prevent ambiguous
channel order and double normalization. No segmentation preprocessing changed.

Dedicated tests: `Ran 16 tests in 0.517s`, `OK`. Existing audit-safe regressions:
`Ran 77 tests in 3.767s`, `OK`. Both had zero failures, errors or skips; regressions
excluded 13 real-data and four training/checkpoint tests. All 32 existing tracked
source/test files retained their hashes. Six development-only PAPILA comparisons
were generated and inspected by the assistant, with no additional clipping
apparent. The user accepted all six previews on 2026-12-02. Outputs are ignored
under `outputs/retfound_preprocessing_check/`. Full reproduction commands,
scientific limitations and official preprocessing comparison are in
`RETFOUND_PREPROCESSING.md`. Part 1 is complete, including user visual acceptance.
Part 2 was subsequently approved; its prerequisite inspection is recorded in
`RETFOUND_ENCODER.md`. No weights, encoder, training or new dependencies were
used for Part 1.

## 2026-12-02 — Task 2.6A Part 2 prerequisite authorization and checks

User authorized the official Nature CFP download and compatible timm/torchvision
installation, preserving CPU PyTorch. Checkpoint target directory created;
Git exclusion verified, including addition of `*.bin`. Free space was 29.89 GiB.
No matching existing checkpoint was found in the checked locations. No existing
Hugging Face token/login was found, triggering the user's explicit stop condition.
No weights were downloaded or dependencies installed, and no encoder was added.

CPU-index torchvision and joint torchvision/timm dry runs succeeded, proposing
torchvision 0.29.2+cpu and timm 1.0.31 with no replacement of torch 2.15.0+cpu,
no CUDA packages and no dependency conflicts. Existing-environment `pip check`
was clean. Runtime imports of the proposed packages remain unverified.
Details and the authentication-dependent next action are in `RETFOUND_ENCODER.md`.

Audit-safe regression including preprocessing: 93 passed, 0 failures/errors/skips,
17 excluded (13 real-data and four training/checkpoint tests), 4.885 s. All 32
baseline source/test hashes matched. PyTorch before and after checks remained
2.15.0+cpu. No dedicated encoder tests or actual-checkpoint inference ran.

## 2026-12-02 — Task 2.6A Part 2 completed with actual checkpoint inference

The user manually obtained the official Nature CFP archive. Its 3,952,489,221
bytes match official metadata; ZIP CRC and safe deserialization passed. Local
SHA-256 is recorded in `RETFOUND_ENCODER.md`; the official hash is masked, so
independent checksum confirmation is unavailable. No checkpoint was downloaded
again. The file is ignored and no model weights are tracked/staged.

Installed approved torchvision 0.29.2+cpu from the CPU index and timm 1.0.31;
dry runs, imports and pip check passed. PyTorch remained 2.15.0+cpu.
`src/models/retfound.py` loads 294/294 tensors and 303,301,632/303,301,632
parameters, explicitly discards 104 MAE decoder tensors and returns pretrained
normalized CLS features. Zero missing/unexpected keys or trainable parameters.

Actual output: `Ran 17 tests in 0.415s`, `OK`; regression `Ran 93 tests in
4.975s`, `OK`. Both had zero failures/errors/skips. Regression excluded 17
real-data or training/checkpoint tests; dedicated excluded zero. All 32 original
file hashes and approved preprocessing stayed unchanged.

One full model passed synthetic inputs, three PAPILA classifier-development
eyes, repeated inference and batch-size-2 equivalence. Outputs were finite
[B,1024]; repeated single-image differences were exactly zero. Single-image
forward times were 1.25–2.44 seconds; peak process working set about 1.48 GiB.
System available RAM was low, so these are smoke timings, not a throughput study.
See `scripts/verify_retfound_encoder.py` and `RETFOUND_ENCODER.md` for commands,
full statistics, visual plot, limitations and future ablations. No training,
fine-tuning, full-dataset extraction, fusion, commit or push. Awaiting milestone
review; later embedding-cache work requires separate approval.

## 2026-12-04 — Task 2.6A finalization verification

User authorized finalization, commit and push. Repeated restricted regression:
`Ran 93 tests in 5.014s`, `OK`; dedicated encoder: `Ran 17 tests in 0.651s`,
`OK`. Zero failures/errors/skips. Regression excludes 13 real-data and four
optimizer/checkpoint tests; all names and reproduction are in
`RETFOUND_FINALIZATION.md`. Existing interpreter required sandbox escalation,
not environment repair. `pip check` passed. All 32 original source/test files
and all four recorded smoke-source hashes are unchanged.

Checkpoint size 3,952,489,221 bytes and local SHA-256 match the earlier record;
all 1,192 archive entries pass CRC. Official checksum comparison remains
unavailable. No new actual-model inference or medical-image scan was run.
Stale documentation was reconciled; historical evidence is retained, with
per-sample smoke details preserved locally and only aggregates published.
Task 2.6B remains a proposal. No training, fine-tuning, full extraction or fusion.

## 2026-12-04 — Task 2.6B, bounded versioned development embedding cache

Explicit task approval covered implementation and verification but excluded
commit/push. Added the cache script and synthetic tests without changing
preprocessing, encoder, dependencies or frozen splits. Computational fingerprints
include checkpoint, source/transform/split identities and the numerical environment;
Git commit metadata is separate. Entries are immutable non-pickle NumPy arrays.
Patient/fold/partition validation precedes image access. Atomic publication,
OS writer locks, checksum validation and preserved quarantine support resumption.

Actual terminal results: `Ran 31 tests in 14.898s`, `OK` (cache);
`Ran 93 tests in 3.797s`, `OK` (regression); `Ran 17 tests in 0.443s`, `OK`
(encoder). Zero failures/errors/skips. The 17 regression exclusions remain
13 real-data and four optimizer/checkpoint tests; cache and encoder exclude none.
All excluded IDs are in `results/metrics/retfound_cache_tests.json`.

Exactly three explicit development eyes from the supplied existing PAPILA root
were extracted, with process-local PAPILA_ROOT, one encoder instance and batch
one. All vectors were finite float32[1024]. Three direct comparisons matched
exactly; zero-call resume reused all three. Synthetic corruption repair quarantined
one damaged entry, recomputed one and reused two; interrupted-publication and
separate-process locks also passed. No real cache entry was deliberately damaged.

Measured total smoke work 31.558774 s, initial cache operation 16.264963 s
(including 6.200377 s model load), direct checks 5.667616 s, resume 0.826520 s.
Peak process working set 1,548,259,328 bytes. Cache/report files totaled 19,604
bytes plus 38 bytes for the local selection. Aggregate JSON and `RETFOUND_CACHE.md`
record configuration, hashes, commands, storage arithmetic and limitations.
This verifies extraction, not glaucoma classification or clinical validity.
No full extraction, training, fine-tuning, fusion, classification, calibration,
upload, commit or push. Stop for user review of this milestone.

## 2026-12-04 — Task 2.6B pre-allocation loader correction

Focused review reproduced a 128-byte synthetic NPY header reaching a request
for one billion float32 elements; allocation was intercepted. A matching
checksum alone did not enforce the shape contract before NumPy allocated.
The user approved correcting only cache loading, tests and evidence.

Implemented a capped immutable read, bounded NumPy v1/v2 header parsing, exact
(1024,) little-endian float32 and 4096-byte payload validation, followed by
pickle-disabled loading of those same bytes. Malformed parser errors preserve
CacheError and quarantine semantics. Twelve targeted tests supplement the original
31. Actual results: 43 cache tests in 12.481 s, 93 regressions in 3.307 s,
17 encoder tests in 0.283 s, all OK; zero failures/errors/skips. The same
13 real-data and four optimizer/checkpoint tests remain excluded.

The corrected loader checked all three original smoke entries and their checksums.
An independent payload decode matched exactly. Resume on an isolated ignored
copy reused three with zero encoder calls, taking 1.003118 s. Original cache
file hashes remained unchanged. No actual-checkpoint inference was repeated.
Historical source and evidence were preserved. Full details and limitations:
`RETFOUND_CACHE_CORRECTION.md`. No staging, commit, push, bulk extraction or training.
