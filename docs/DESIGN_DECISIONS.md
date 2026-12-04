# Design decisions

## 2026-12-04 - Explicit candidate GPU environment, unchanged model design

User approved compatibility with the reported Kaggle tuple without installation.
Keep the original local CPU base-version profile as default. Require explicit
candidate selection, exact CUDA wheel versions, Python 3.13.16 and CUDA 13.0;
reject mismatches instead of loosening checks globally. Version acceptance is
distinct from successful project-specific GPU execution; retain candidate status
until benchmark evidence is reviewed. Record source hashes and dirty-tree status
for a reviewed code overlay atop the exact approved commit. No architecture,
preprocessing, precision contract or dataset changes are authorized here.

## 2026-12-04 — Task 2.7C exact full-frame expert-mask registration

User approved geometry integration and six development-eye visual checks, plus
GPU preparation without training. Reuse metadata from the approved RETFound
preprocessor; no duplicate image geometry, crop or alteration to the global
pipeline. Pad each separate expert binary mask identically and resize with
nearest-neighbor. Preserve original annotation flags and disagreements; report
containment before/after without correction. Return [expert,disc/cup,H,W] targets
and [.5,.5] weights matching the existing loss. Clinical laterality is unchanged.

Report loss by nearest-neighbor round-trip comparison in original pixel units;
subtracting target area from original area would conflate scale with information
loss. Inverse probability mapping is bilinear, binary mapping nearest-neighbor;
both unpad the same original coordinates. Neither reconstructs lost detail.
512 decoder display size is not new encoder resolution. Existing cropped U-Net
preprocessing stays unchanged; fair future comparison needs matched geometry.

The six-eye verifier validates the frozen split and all selected roles before
image/annotation access, keeps identifiers/figures local, and stops for mismatch,
vanishing or a predeclared .90 round-trip Dice review trigger. This engineering
gate is not a validated clinical threshold. Initial high plotting memory was
reduced without changing registration; both runs/evidence remain preserved.

Inspect historical Kaggle benchmark and training utilities before adding the
GPU entry point. Reuse seed/loss code, but keep the no-update probe separate from
run_epoch's optimizer path and legacy trusted-pickle resume loader. Eval-mode
backward avoids U-Net BatchNorm state updates. RETFound remains FP32 under AMP;
record effective precision explicitly. Only prepare safe future resume and
patient-isolated training; no optimizer or cloud transfer in this task.

## 2026-12-04 — Task 2.7B shared frozen encoder and minimal decoder

After Task 2.7A finalization, the user approved actual-checkpoint verification
using synthetic RGB and a minimal decoder, with no medical images or training.
Inspect existing logits, experts and preprocessing contracts first. Choose
1024->64 projection, four bilinear/3x3-convolution/GroupNorm/ReLU stages with
64/32/16/8 channels and a two-logit head. GroupNorm avoids small-batch running
statistics; fixed widths keep the first decoder modest (126,978 parameters).
Compose existing shared adapter by reference; preserve its frozen/eval/no-grad
boundary and leave decoder gradients enabled. No new checkpoint loader or copy.

Explicitly validate output_size as integer 224 or 512 only; 512 is a two-logit
resize, not a 512-input model or positional interpolation. Output coordinates
follow the RETFound padded full frame. The existing retinal-field-crop targets
cannot be used merely because tensor sizes match. Keep their preprocessing and
U-Net unchanged and defer real-data geometry registration to a separate task.
The inspected loss remains independent disc/cup BCE plus soft Dice averaged
across expert targets, with no merged masks or artificial containment repair.

One actual-checkpoint CPU synthetic run verified reference equivalence and global
CLS preservation. Decoder synthetic backward/state tests perform no optimizer
updates. This is an own RETFound-based adapter/decoder, not an official
FunduSegmenter reproduction. Details and exact evidence: RETFOUND_SEGMENTATION.md.
GPU/AMP, geometry integration and real training remain separate proposals.

## 2026-12-04 — Task 2.7A frozen native-resolution spatial features

The user approved only a 224-by-224 spatial adapter with synthetic verification.
Reuse an existing `FrozenRETFoundEncoder` by reference rather than duplicating its
checkpoint loader, weights or construction path. Return its final transformer
sequence after pretrained per-token LayerNorm, exclude exactly the leading CLS
token and reshape patches using F[b,c,r,s]=P[b,14*r+s,c]. The installed timm
forward_features/patch-flattening contract was inspected directly and verified
with lightweight synthetic fixtures. No pooling, projection or additional norm.

Reject extra/missing prefix tokens, dynamic sizing/padding and non-224 inputs;
positional interpolation is not approved in this task. Enforce frozen/eval/no-grad
even under parent training or child toggles. Ordinary detached no-grad tensors
are used so a future trainable decoder can compute its own gradients. Device
moves affect the explicitly shared encoder. Existing global code and caches stay
unchanged. The test-only 1x1 gradient probe is not a decoder implementation or
optimizer training. Actual pretrained spatial inference remains unverified.

Final-token features are the simplest approved starting interface. Intermediate
features, multiple scales, decoder design, resolution changes and fine-tuning
remain evidence-driven proposals, not implemented architecture changes. See
`RETFOUND_SPATIAL.md` for independent arithmetic, tests and the updated Task 2.7B
proposal with separate checkpoint/GPU/training approval gates.

## 2026-12-04 — Task 2.6C bounded scalable extraction

After accepting Task 2.6B and its loader correction, the user approved scalable
infrastructure and a five-eye CPU batch-two verification, but no full extraction
or Task 2.6C commit/push. Retain the three-eye default; full-development execution
requires `--authorize-full-development` and frozen count/partition/fold checks.
Sort by image ID, stream bounded batches, publish per eye and mark the index
complete only after exact selection/integrity/coverage checks. Reuse one model
and one checkpoint hash per process; resume revalidates current input bytes.

Choose a fresh v2 cache rather than add cross-version adoption machinery. The
unchanged encoder/preprocessing are scientifically compatible, but storage/driver
provenance changed; preserving the old cache and conservatively starting a new
version avoids implicit migration. New five-eye v2 entries can be reused by a
matching full run. Configured batch size is fingerprinted; actual partial/resume
batch size is recorded per eye. CPU batch-one/two equivalence is tolerance-based,
not bitwise. Git metadata remains separate from computational identity.

Late streamed duplicates stop with an incomplete index while preserving earlier
valid entries. This avoids a second whole-dataset image pass. No scientific
architecture or split changes; CPU only is verified. See
`RETFOUND_SCALABLE_CACHE.md` for measured results and the future GPU contract.

## 2026-12-04 — Approved bounded immutable NPY loading

The user approved correcting shape validation occurring after numerical loading.
Use one capped immutable byte buffer for checksum, structural validation and
pickle-disabled loading. Inspect only the NPY magic/version/length prefix directly;
use NumPy's established public v1/v2 header readers after bounding header length.
Require (1024,), simple little-endian float32 and exactly 4096 payload bytes.
This preserves the existing embedding contract and avoids file-change races
between separate hash and load operations. The whole-script source fingerprint
changes conservatively; historical provenance is preserved, not silently migrated.
Tests, evidence and limits are in `RETFOUND_CACHE_CORRECTION.md`.

## 2026-12-04 — Task 2.6B, computationally versioned local development cache

The user approved a bounded cache with strict development-only access. The
implementation reuses the approved encoder and transform unchanged. Cache identity
hashes canonical computational provenance, including source digests, checkpoint,
split and numerical environment; full Git commit metadata is separate so unrelated
documentation commits do not invalidate embeddings. Safe NumPy arrays and JSON
were chosen over pickle/checkpoint serialization for cached numerical features.
OS locks and immutable per-entry directory publication provide process-level
resumption. Corrupt evidence is quarantined; valid entries are never overwritten.

The CLI requires one to three explicit permitted eyes; no bulk mode is included.
Synthetic tests inject a deterministic fake encoder, while the real smoke uses one
actual encoder and exactly three development eyes. This is storage and extraction
infrastructure, not model fitting or a change to the approved scientific pipeline.
See `RETFOUND_CACHE.md` for schema, independent arithmetic, alternatives/limits and
actual results. Larger extraction, commit and push remain separately authorized.
## 2026-12-02 — Task 2.6A Part 2, frozen checkpoint-compatible CLS extraction

The approved task required inspecting actual weights before selecting pooling.
The user-downloaded official Nature CFP MAE archive has pretrained `norm` but
no `fc_norm` or classifier head. We select the official non-global-pooling path:
normalize the complete token sequence with pretrained LayerNorm, then select CLS.
This adds no untrained frozen normalization parameters. It is a reproducible
baseline, not a claim that CLS is optimal. Mean normalized patch tokens and
post-pooling normalization are different candidate development-only ablations;
fresh random fc_norm is not accepted as pretrained extraction.

The independent frozen branch uses 294/294 required tensors and all 303,301,632
parameters. Only 104 specifically named MAE decoder tensors are unused. Strict
backbone loading follows exact key/shape/dtype/finiteness checks. Safe loading
allows only `argparse.Namespace` beyond default globals because the official
archive includes training arguments; unsafe pickle loading is never enabled.
Meta construction and memory-mapped loading reduce memory duplication.

User-approved dependencies installed without changing torch 2.15.0+cpu:
torchvision 0.29.2+cpu and timm 1.0.31. Real-checkpoint CPU inference, 17
dedicated tests and 93 regressions passed. Official size matches, but official
checksum metadata is masked. Methods, source links, counts, limitations and
actual results are in `RETFOUND_ENCODER.md`. No existing module or preprocessing
changed and no clinical performance inference follows from these checks.

## 2026-12-02 — Approved full-frame input for frozen RETFound preprocessing

Task 2.6A Part 1 approval specifies black square padding of the complete RGB
photograph before Pillow bicubic resize to 224, then /255 and ImageNet mean/std.
Odd padding places the extra pixel on the right/bottom. The separate U-Net
preprocessor remains unchanged. No field detector, crop or augmentation is used
for this frozen input. Float NumPy inputs are rejected; uint8 arrays require
explicit RGB/BGR. Paths/PIL must decode as RGB, without silent grayscale or alpha
conversion. The default output is a contiguous float32 CHW PyTorch tensor;
optional geometry metadata retains an exact pixel-center inverse.

This replaces the draft's image-derived field crop, area/bilinear interpolation,
optional flip and NumPy output. The approved aim is to retain source coverage;
it is not a claim of better classification. Official RETFound evaluation uses
resize plus center crop; this deliberate deviation may reduce effective retinal
resolution and introduce black-border distribution shift. A paired development-only
sensitivity experiment is planned, not run. See `RETFOUND_PREPROCESSING.md` for
source references, formulation, verification and limitations. No encoder or
checkpoint choice is approved by this preprocessing decision.

Decisions recorded here were approved for the work already done. Later
pipeline choices in `docs/ARCHITECTURE.md` are still open.

## 2026-11-29 — Python 3.11 for the local environment

Python 3.11.5 is the project interpreter. Python 3.12 and 3.14 are
installed on the machine but are not used. The reason is compatibility
with current medical-imaging and deep-learning packages. No deep-learning
framework was installed at that initial environment step; later Task 2.1 and
Task 2.6A entries record the subsequent approved installations.

## 2026-11-29 — PAPILA labels stay per eye, and suspect stays suspect

The clinical sheets store a diagnosis for each eye. Seven patients have
different codes in the two eyes. A patient-level label would hide that.
Suspect remains code 2. It is not mapped to healthy or glaucoma. This
matches the project data rule and Table 4 of Kovalyk et al. (2022), which
counts eyes rather than patients.

## 2026-11-29 — Contours stay expert-specific polylines until rasterized

PAPILA stores open `(x, y)` polylines, not masks. Column 0 is x and column
1 is y, which is the order in the publisher's `HelpCode/utils.py`. Both
experts are loaded. The eleven ` 2.txt` files are Finder copies and are
not a third expert. Closing a polyline is only for drawing. The three
accepted contour figures support this coordinate order for those samples.

## 2026-11-29 — Masks use scikit-image's polygon fill

The first proposal was to reimplement scikit-image's point-in-polygon test
in NumPy, to avoid a new dependency. That alternative was rejected. The
approved method is the publisher's rasterizer:

```text
rows, columns = skimage.draw.polygon(points[:, 1], points[:, 0], shape=(height, width))
mask[rows, columns] = 1
```

scikit-image 0.26.0 was installed into the existing Python 3.11 environment
after a dry run showed that NumPy 2.4.6 and Pillow 13.0.0 would not change.
`shape` is passed so the result cannot index outside the image. The
publisher's helper omits `shape`; with these in-bounds contours the tested
sample matched the direct call.

Vertices are not rounded. A pixel is filled when the integer coordinate
lies inside or on the boundary under scikit-image's even-odd test.
OpenCV `fillPoly` was not used, because it rounds coordinates first and is
a different rule.

Expert masks are not averaged, and a cup is not clipped to the disc.
Consensus masks are a separate decision and have not been made.

### Why the publisher's scikit-image method was selected

PAPILA's own `HelpCode/utils.py` fills a contour with
`skimage.draw.polygon` on column 1 as y and column 0 as x. Using that
function makes the masks comparable with the code released with the
dataset. A NumPy reimplementation of the same point-in-polygon test was
considered, so that no new package would be required. It was not used.
Two rasterizers can disagree on boundary pixels even when both claim to
implement the same test, and those pixels would then be baked into every
later Dice and biomarker number. OpenCV `fillPoly` was also rejected
because it rounds vertices to integers before filling, which is a
different rule from scikit-image 0.26. The installed version is
scikit-image 0.26.0. `shape=(height, width)` is passed so the write stays
inside the original 2576 × 1934 image. The publisher's helper does not
pass `shape`; these contours already lie inside the image.

### Why each expert is kept

The two annotators are not interchangeable. The paper reports lower
agreement for the cup than for the disc, and a later uncertainty analysis
needs that disagreement as an observation rather than as something already
removed. Averaging the masks, or keeping only expert 1, would hide the
quantity the uncertainty work is supposed to study. Each eye therefore
has four masks: disc and cup for expert 1, and disc and cup for expert 2.

### Why a cup outside the disc is reported and not repaired

A cup that is not contained in the same expert's disc is an annotation
inconsistency, not a licence to edit the ground truth. Clipping the cup
would shrink its area, raise Dice, and make the masks look cleaner than
the contours that were drawn. The rasterizer leaves those pixels set in
the cup mask and records the count. On this copy the only such masks are
expert 1 for `RET044OD` (28 pixels) and `RET119OD` (255 pixels).

### Why the 1,952 masks are not stored

One uint8 mask at 2576 × 1934 is 4,981,984 bytes. Four masks for each of
488 eyes are 9,724,832,768 bytes, about 9.06 GiB, before any compressed
copy. The scientific record needed from this step is the area, the Dice
coefficient, and the inconsistency counts, not a second copy of the
images. Those values are recomputed from the contours when required.
`results/metrics/` holds the measured numbers. The full arrays were not
written into the dataset directory or this repository.

## 2026-11-29 — Chákṣu screening labels stay separate from PAPILA

The MedOtter Parquet mirror stores `NORMAL` and `GLAUCOMA SUSPECT`. Those
are five-expert votes about the photograph. They are not PAPILA's
healthy, glaucoma, and suspect codes, and they are not a clinic diagnosis
recorded independently of the image. The loader renames them to `normal`
and `glaucoma_suspect` and does not store them as 0, 1, or 2.

PyArrow 26.0.1 reads the Parquet columns. A dry run changed no existing
package. Rows are indexed from the scalar columns, and image or mask bytes
are decoded only when requested, so the 1.614 GB file is not unpacked into
a second image tree.

Patient groups are taken only from Bosch ids that already contain a
patient prefix and an image number. Other id styles are not turned into
patient ids. There is no eye field, so laterality is unknown rather than
guessed, including when a Remidio photograph has OD or OS burned into the
image. Using that text would be an inference and a privacy leak into the
table. The published train and test columns are kept as the source split.
They are not reused as this project's splits: one Bosch patient group
has an image on each side, and Forus and Remidio ids do not identify a
person.

STAPLE, majority, and median masks are all kept. A cup pixel outside its
disc is reported. One majority mask has one such pixel, and the mask is
unchanged. Seven duplicate image pairs were kept. Their identifiers are
not written into the aggregate JSON. Individual expert segmentation masks
are not in this mirror, so expert disagreement here is disagreement among
screening votes, not a segmentation-uncertainty measurement and not
confirmed clinical glaucoma.

## 2026-11-29 — One manifest, two label fields, no copied pixels

The manifest stores a locator such as `FundusImages/RET002OD.jpg` or a
Parquet file name plus row index. It does not write image or mask files.
PAPILA's camera is recorded as Topcon TRC-NW400 because that is the only
instrument named for every image in Kovalyk et al. (2022), not because a
camera column was measured. Chákṣu's camera comes from its own column.

Eligibility is a flag, not a deletion:

- Segmentation requires disc and cup annotations. PAPILA has two expert
  contours. Chákṣu has fused masks only.
- Binary clinical classification uses PAPILA healthy and glaucoma only.
  Suspect stays in the manifest and is ineligible until a separate decision.
  Chákṣu's screening vote is never copied into the clinical field.
- Vertical cup-to-disc ratio needs both masks and does not need laterality.
  ISNT needs known laterality, so every Chákṣu row is ineligible. Burned-in
  OD/OS text is not a laterality label.
- Uncertainty against expert masks needs more than one expert segmentation.
  PAPILA has two. Chákṣu does not, in this mirror.

Every Chákṣu row has `patient_independence = not_assumed`, including the
60 rows with a Bosch patient prefix. Unknown identity is not treated as
one patient per image. The seven duplicate groups come from the completed
JPEG-byte comparison. They are flagged, including the one pair whose
patient prefixes disagree. The identifier list is not written to the
aggregate JSON.

## 2026-11-29 — Locked PAPILA patients and out-of-fold segmentation

Seed `20261129` assigns each PAPILA patient once: 50 final test, 115
classifier development, 26 calibration, 26 threshold selection, and 27
segmentation-only. Both eyes follow the patient. Mixed-diagnosis patients
keep both eye labels. Suspect-only patients are segmentation-only.

Calibration, threshold, and final-test patients are excluded from
segmentation training, classifier fitting, and model selection. During
5-fold development, segmentation features for a patient come from a model
that did not train on that patient. Segmentation-only patients and 1,331
non-duplicate Chákṣu images may sit in every development segmentation
fold. After selection, one frozen segmentation model may train on all 115
classifier-development patients, all 27 segmentation-only patients, and
those 1,331 images, then be applied without refitting. Fold 0 is the
Kaggle timing benchmark before folds 1–4.

All 14 Chákṣu duplicate rows are excluded from training because their
measurements disagree. They remain in the manifest. Chákṣu votes are not
merged into PAPILA clinical labels.

Downstream classifier cross-validation must use the same patient folds.
A fold's classifier may see only segmentation features produced by a
segmentation model that did not train on that fold. Refitting segmentation
on all 115 classifier-development patients, and then cross-validating the
classifier on those features, would leak the held-out patients through the
feature generator. The frozen segmentation model is fit only after that
selection, and it is not used to choose the classifier.

## 2026-11-29 — Segmentation preprocessing, without fusing annotations

The segmentation canvas is 512 × 512 by default and the size is an
argument. The longer side of the detected retinal field is scaled to that
length. The short side is padded. The photograph is not stretched into a
square. Area interpolation is used when the image gets smaller.
Nearest-neighbour interpolation is used for masks. Area resizing is not
invertible. The stored mapping inverts only the crop, the two resize
ratios, the padding, and a training horizontal flip.

The field is the largest connected component after a luminance threshold
and after internal holes are filled. If that component is too small, or
another component is more than one tenth of its area, the full frame is
kept. Masks do not choose the crop. Pixels a mask loses, including a cup
that nearest-neighbour resize removes, are counted and left missing.
The six visually accepted development previews, 33 mask representations,
had none of either event. Training should keep reporting both counts.
A full-dataset scan is not required to do that.

`clinical_laterality` stays as recorded. A training flip changes
`augmented_laterality` only. Unknown laterality stays unknown. There is
no vertical flip. Normalization defaults to division by 255. A supplied
mean and standard deviation can be used, but this step does not estimate
them from any patient.

PAPILA expert masks remain four separate arrays. If a later training run
uses both experts as two examples of one eye, each example must be
weighted by one half, or an equivalent sampling rule must be stated.
Otherwise that eye contributes twice the loss of one Chákṣu image.
Chákṣu's proposed default target is the STAPLE label map. Majority and
median masks are still transformed separately and are not averaged with
STAPLE. This preprocessor is not the RETFound input.

## 2026-11-29 — One PAPILA decode, averaged expert losses

The earlier note that both experts might be stored as two training
examples is not how the baseline trains. Each PAPILA photograph is read
once. Binary cross-entropy with logits and soft Dice are computed against
expert 1 and against expert 2, then those two losses are averaged. The
experts are not merged into one mask. A Chákṣu training target is the
STAPLE disc and cup only, with weight equal to that averaged PAPILA loss.
Majority and median fusions are not training targets.

Dice and IoU used for selection are ratios of sums over the whole
validation pass. Empty targets, preprocessing clips, disappeared masks,
and predicted cup pixels outside the predicted disc are separate counts.
None of those counts edits the prediction.

The U-Net is the comparative baseline. It is padded and batch-normalised,
so it is not the unpadded 2015 U-Net. RETFound segmentation is still the
primary segmenter and is not implemented. Windows uses the CPU wheel in
`requirements-cpu.txt`. A Kaggle GPU notebook must use its own CUDA
PyTorch and must not install that CPU file. No dataset will be uploaded
until private third-party processing is confirmed against the dataset
terms and the institutional rules.

## 2026-11-30 — Biomarker geometry is a computational adaptation

Vertical cup-to-disc ratio is the inclusive pixel height of the cup
bounding box divided by the inclusive pixel height of the disc bounding
box. Rim thickness is the median radial gap, sampled every degree from
the disc centroid, inside a 90-degree sector, divided by the mean
sampled radial diameter. For each degree \(\theta\) that meets the disc,

\[
D = \mathrm{mean}_{\theta}(2 r_{\mathrm{disc}}(\theta)).
\]

\(D\) is not the mean of the vertical and horizontal bounding-box sides.
This follows the anatomical ideas of vCDR and the ISNT
rule. It is not a clinical caliper protocol, and it is not claimed to be
unchanged by lossy resizing.

On the checked development photographs the macula is to the left of the
disc in OD and to the right of the disc in OS. Nasal is image-right for
OD and image-left for OS. Superior stays up. Unknown laterality leaves
nasal, temporal, and the ISNT features unavailable. Chákṣu laterality is
not inferred. A cup-outside-disc fraction above 0.05 raises a provisional
engineering flag. The masks are not repaired, and undefined ratios stay
NaN for a later network to replace with an explicit availability mask.

## 2026-11-30 — Predictive uncertainty is not anatomical failure

Normalized binary entropy is

\[
H(p) = -\frac{p \log p + (1-p)\log(1-p)}{\log 2}.
\]

The limits at 0 and 1 are 0. Probabilities outside `[0, 1]`, and NaN or
infinity, are rejected rather than clipped. Whole-image mean entropy is
kept only as a reference because background pixels dominate it. The
provisional per-image score is the mean of the disc and cup boundary
entropies, with weights 0.5 and 0.5, after padding and any supplied
retinal-field mask are excluded. The boundary is a square morphological
band whose radius is in pixels, so it is resolution dependent. An empty
foreground leaves the boundary score unavailable. It is not filled with
zero.

For several stochastic maps, expected entropy is the aleatoric proxy and
mutual information is the epistemic proxy. Population variance is at most
1/4 and is divided by 1/4 only when a unit-interval variance score is
needed. That variance is not inside the default per-image score.
Identical samples give mutual information 0 and are marked as not
estimable. That zero is not evidence of low epistemic uncertainty.

These weights and the boundary radius are engineering choices. They are
not a validated gate. Predictive uncertainty, inter-expert disagreement,
segmentation error, and biomarker error stay separate. Containment
failures do not raise the uncertainty score. The current U-Net has no
dropout, so Monte Carlo dropout is reported as unsupported until a later
model contains an active dropout layer. Shannon (1948), Gal and
Ghahramani (ICML 2016), and Kendall and Gal (NeurIPS 2017) are the
references for the entropy and the aleatoric/epistemic split.

## 2026-11-30 — Uncertainty-aware gate, untrained

The gate consumes the ten biomarkers in `FEATURE_NAMES` order. For
combined uncertainty \(U\) and a context vector that excludes every
uncertainty value,

\[
g = \sigma(a(\mathrm{context}) - \mathrm{softplus}(w)\, U).
\]

\(\mathrm{softplus}(w) > 0\) and \(\sigma\) is increasing, so a larger
\(U\) cannot increase \(g\) while context is fixed. Disc and cup
uncertainties are recorded and are not extra inputs, because a second
uncertainty path could break that statement. The contributed vector is
\(\mathrm{availability} \odot g \odot x_{\mathrm{finite}}\). Non-finite
biomarkers become 0. If \(U\) is unavailable, the effective gate is 0
rather than \(U = 0\).

The default network has one hidden layer of width 8 and 332 parameters,
chosen because classifier development has 230 eyes. Ablations with the
same ordering are ungated features, the fixed map \(1-U\), and a
trainable context gate with no \(U\). None of these has been trained.
Clinical effectiveness and novelty are experimentally unverified. A
future ablation must keep the same feature order, the same feature
scaling, the same patient partitions, and comparable classifier training
conditions. Gate outputs are not probabilities of anatomical correctness.
