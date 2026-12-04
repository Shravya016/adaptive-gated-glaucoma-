# Results

## Task 2.7C registered geometry and GPU preparation — 2026-12-04

244 selected tests passed, zero failures/errors/skips, 17 unchanged regression
exclusions. Expert targets follow the existing RETFound image mapping exactly;
independent source-index reference mismatches across six eyes/24 masks: zero.
No vanished masks, anatomical repair or material visual registration error.
Round-trip original-coordinate lost/added pixels: 40,058/38,562. Minimum Dice
0.939966 measures resampling, not a segmentation model. Smallest cup: 70 target
pixels; 224 detail limitations remain. Both expert annotations stay separate.

Final six-eye verification 56.876636 s, peak 754,679,808 bytes, local artifacts
9,349,997 bytes. Initial high-memory plotting run and identical same-eye repeat
are both retained. Exactly six unique development eyes accessed; no held-out data.
GPU preparation checks passed on CPU; actual CUDA preflight was rejected because
CUDA is absent. No GPU/AMP performance, optimizer update, training or clinical
evaluation. See RETFOUND_GEOMETRY.md and RETFOUND_GPU_PREPARATION.md.
Task 2.7B is pushed at `531ad06ed8e54423fbf011c06fdbe66810a076b6`; 2.7C awaits
review uncommitted. All medical artifacts remain local and ignored.

## Task 2.7B actual-checkpoint equivalence and decoder — 2026-12-04

213 selected tests passed (20 decoder, 26 spatial, 93 regression, 17 encoder,
57 cache); zero failures/errors/skips, 17 explicit regression exclusions.
The decoder has 126,978 trainable parameters, independent disc/cup logits and
synthetically verified loss/gradient/serialization contracts. Backbone frozen.

One actual-checkpoint CPU synthetic-image verification loaded 294/294 tensors
and 303,301,632/303,301,632 parameters. Patch/grid reference errors and global
CLS change: zero; repeated output bitwise identical. Integrated forward finite
float32 [1,2,224,224], 0.733228 s. Total check 14.092683 s, peak working set
1,652,346,880 bytes; no resource guard trip. No model update or medical image.

This establishes implementation equivalence, not anatomical localization,
segmentation accuracy or clinical validity. Geometry registration, GPU/AMP and
real-image evaluation are unexecuted. See RETFOUND_SEGMENTATION.md and aggregate
JSON evidence. Task 2.7A was finalized at
`0fe88f3616332035ef0d8087e18a99974640c2f3`; Task 2.7B awaits review uncommitted.

## Task 2.7A synthetic spatial adapter — 2026-12-04

26 new spatial, 93 regression, 17 encoder and 57 cache tests passed: 193 total,
zero failures/errors/skips; 17 named regression exclusions retained. Shared
encoder storage, CLS exclusion, final-token normalization, exact raster ordering,
batch behavior, validation, frozen/eval/no-grad behavior and a test-only consumer
gradient interface passed. Global synthetic CLS remained unchanged. Synthetic
grid corners were 0/13/182/195 with correct row/column order.

Initial dedicated-test process peak 358,637,568 bytes; combined selected-suite
peak 521,891,840 bytes. These are lightweight synthetic-test measurements, not
pretrained spatial inference estimates. No actual checkpoint inference, medical
image access, decoder implementation or training. Existing full-cache evidence
is finalized at `0147e63c479c5eadb46e85b1ab035b19ba6900cf`; new Task 2.7A evidence
remains uncommitted. See `RETFOUND_SPATIAL.md` and
`results/metrics/retfound_spatial_synthetic.json`. Clinical and segmentation
performance remain unverified.

## Full development cache — 2026-12-04

230 unique PAPILA classifier-development embeddings from 115 patients verified;
225 newly extracted and five reused with unchanged provenance. Complete fold
coverage: eyes 48/48/46/44/44, patients 24/24/23/22/22. Every bounded float32[1024]
payload was finite and checksum-valid; exact index/file correspondence; zero
missing, duplicate, unexpected, corrupted or forbidden-partition entries.

One encoder, 113 forwards, cache operation 288.948484 s, total script 307.327838 s,
peak working set 1.60 GiB. Resume reused 230 with zero encoder construction and
zero inference; all entry bytes unchanged. Final root storage with reports:
1,153,126 bytes. Transient low available RAM and other limits are documented in
`RETFOUND_FULL_EXTRACTION.md`. Aggregate evidence:
`results/metrics/retfound_full_development.json`. Source/splits unchanged; no
training, held-out image access or medical upload. These uncommitted results
await review and do not establish classification performance or clinical validity.

## Task 2.6C bounded scalable-cache verification — 2026-12-04

57 cache + 93 regression + 17 encoder tests passed, zero failures/errors/skips;
17 regression tests explicitly excluded. All original cache and loader-correction
tests remain. Synthetic 230-row streaming/completeness, batch limits, folds,
authorization, interrupted runs and zero-call resumption passed.

Exactly five permitted real development eyes produced five finite float32[1024]
vectors using one encoder and [2,2,1] batches. Batch-one reference comparisons
passed atol=1e-6/rtol=1e-5; maximum absolute difference 5.7220458984375e-6 and
partial-final-batch difference 0.0. Resume reused five with zero encoder calls.
Total verification 54.758034 s; peak working set 1.61 GiB; 30,238 cache/report
bytes. All prior v1 artifacts remain unchanged; new embeddings use v2 provenance.
Full extraction is unexecuted. Aggregate evidence:
`results/metrics/retfound_cache_scalable_smoke.json` and
`results/metrics/retfound_cache_scalable_tests.json`; interpretation/commands:
`RETFOUND_SCALABLE_CACHE.md`. These results establish neither glaucoma
classification performance nor clinical validity.

## Task 2.6B bounded-loader correction — 2026-12-04

43 cache tests, 93 regression tests and 17 encoder tests passed with zero
failures/errors/skips; 17 regression exclusions remain explicit. Malformed NPY
files, including the reproduced billion-element shape with a matching checksum,
are rejected before numerical loading. All three original smoke entries passed
checksum checks and matched independent payload decoding. Isolated-copy resume
reused three, extracted zero and made zero encoder calls. Original cache files
were unchanged; no checkpoint inference was repeated. See
`RETFOUND_CACHE_CORRECTION.md` and `results/metrics/retfound_cache_correction.json`.
These are software-correctness results, not clinical performance evidence.

## Task 2.6B cache implementation verification — 2026-12-04

31 cache tests, 93 regression tests and 17 encoder tests passed; zero failures,
errors or skips. The regression deliberately excluded the same 17 real-data or
optimizer/checkpoint tests. Exactly three development eyes produced finite
float32[1024] cached vectors; three direct comparisons had max absolute difference
0.0 at rtol=1e-5/atol=1e-6. One encoder instance was used and resume made zero
encoder calls. Synthetic fault tests verified corruption detection/recovery,
interrupted writes and concurrent-writer exclusion.

Total measured smoke work 31.558774 s; peak working set 1,548,259,328 bytes;
19,604 bytes of cache and local run reports, plus a 38-byte selection file.
Detailed evidence and limits: `RETFOUND_CACHE.md` and the two aggregate
`results/metrics/retfound_cache_*.json` files. These are software correctness
checks, not glaucoma classification performance or clinical validation.

Finalization repeat, 2026-12-04: 93 regression tests passed in 5.014 s and
17 dedicated encoder tests passed in 0.651 s; no failures/errors/skips.
The regression's 17 exclusions and unchanged-source/checkpoint checks are in
`RETFOUND_FINALIZATION.md`. These repeat implementation verification only.

## Task 2.6A Part 2 implementation verification — 2026-12-02

Actual-checkpoint loading covered all 294 backbone tensors / 303,301,632
parameters, with zero trainable parameters. Synthetic and three development-only
PAPILA eyes produced finite [B,1024] embeddings. Repeated single-image outputs
matched exactly; batch-versus-single max absolute difference 5.722046e-6 passed
rtol=1e-5/atol=1e-6. Dedicated tests: 17 passed; regression: 93 passed, 17 excluded.
These are implementation checks, not glaucoma discrimination or clinical results.
See `RETFOUND_ENCODER.md` and `results/metrics/retfound_encoder_smoke.json` for
actual measurements, source hashes, official-checksum limitation and commands.

## Earlier observations

Observed measurements only. No clinical-performance training run exists; earlier
optimizer smoke steps and synthetic benchmarks are recorded separately. No claim is
made that a method is better than another. Dice values below are
disagreement between the two PAPILA annotators after rasterization. They
are not segmentation accuracy and not a model result. Six sample mask
figures were visually accepted on 29 November 2026. The per-eye CSV used
to draw the histograms is not committed.

## PAPILA dataset and inter-expert annotation analysis

Date: 29 November 2026. Tasks 1.3 and 1.4.

### Source

Kovalyk, O., Morales-Sánchez, J., Verdú-Monedero, R., Sellés-Navarro, I.,
Palazón-Cabanes, A., and Sancho-Gómez, J.-L. PAPILA: Dataset with fundus
images and clinical data of both eyes of the same patient for glaucoma
assessment. *Scientific Data* 9, 291 (2022).
<https://doi.org/10.1038/s41597-022-01388-1>

The extracted copy's README calls it PAPILAv1.1. It was not byte-compared
with the figshare archive. Counts below were measured from that copy.

Rasterizer: `skimage.draw.polygon` from scikit-image 0.26.0, called as
`polygon(y, x, shape=(height, width))`. Library citation: van der Walt,
S., et al. scikit-image: image processing in Python. *PeerJ* 2, e453
(2014). <https://doi.org/10.7717/peerj.453>

Dice uses equation (1) of Kovalyk et al. (2022),

\[
D(A,B)=\frac{2|A\cap B|}{|A|+|B|}.
\]

Expert 1 is \(A\) and expert 2 is \(B\). Disc and cup are scored
separately. Both masks were non-empty for every eye, so no Dice value was
undefined.

### What was measured

488 eyes, 1,952 binary masks, shape 1934 × 2576, values 0 and 1. No mask
was empty. The per-eye table is
`results/metrics/papila_inter_expert_masks.csv` (488 rows, public image
ids, areas, and Dice; no clinical measurements and no file paths).
Aggregates are
`results/metrics/papila_inter_expert_masks_summary.json`.

Class counts in that table are 333 healthy, 87 glaucoma, and 68 suspect,
the same eye counts as Table 4 of the paper.

A second computation with the same function reproduced the first summary.
The first pass took 117.58 seconds. The pass that wrote these files took
88.67 seconds. The counts did not change between them.

### Annotation inconsistencies

These were counted and not edited.

| Finding | Observed |
|---|---|
| Self-intersecting contours | 4 of 1,952 |
| Expert masks with any cup pixel outside that expert's disc | 2 |
| Cup pixels outside the disc | 283 |

Self-intersections: `RET199OS` disc expert 1, `RET205OS` cup expert 1,
`RET236OD` cup expert 2, `RET291OS` cup expert 1. The test flags a
crossing or a collinear overlap of non-adjacent edges. A touch that does
not cross is not flagged.

Cup outside the disc: `RET044OD` expert 1, 28 pixels; `RET119OD` expert 1,
255 pixels. No expert-2 mask had this inconsistency.

### Areas

Pixel area of the binary mask. Full precision is in the JSON file.

| Mask | Minimum | Median | Mean | Maximum |
|---|---:|---:|---:|---:|
| Disc, expert 1 | 81,942 | 170,529 | 172,901.73 | 308,074 |
| Disc, expert 2 | 73,124 | 156,440 | 157,270.26 | 262,315 |
| Cup, expert 1 | 1,348 | 22,348 | 26,660.41 | 135,933 |
| Cup, expert 2 | 1,387 | 19,328 | 25,188.04 | 132,826 |

`results/figures/papila_mask_area_comparison.png` (and the PDF beside it)
plots expert 2 area against expert 1 area for every eye. The disc cloud
lies mostly on or below the identity line, which agrees with expert 2
having the smaller mean disc area. No paired significance test was done.

### Inter-expert Dice

| Structure | Minimum | Median | Mean | Maximum | Below the paper's annotation threshold |
|---|---:|---:|---:|---:|---:|
| Disc | 0.7797 | 0.9423 | 0.9351 | 0.9868 | 1 eye below 0.8 |
| Cup | 0.1928 | 0.8362 | 0.8231 | 0.9710 | 25 eyes below 0.7 |

The 0.8 and 0.7 values are the annotation-quality thresholds stated in the
PAPILA paper, not pass marks for this rasterizer. The paper allows the cup
threshold to be missed for very small cups. That explanation was not
re-checked eye by eye here.

`results/figures/papila_dice_disc_vs_cup.png` plots cup Dice against disc
Dice for each eye, coloured by the public diagnosis. All 488 disc scores
are high and sit to the right of the plot. Cup scores spread further
downward. `results/figures/papila_dice_distributions.png` is the histogram
of those same 488 disc scores and 488 cup scores. The histograms were not
drawn from the mean and median alone.

### What this does not show

The numbers describe agreement between two human contours after one
rasterizer. They are not segmentation accuracy, not a model result, and
not evidence that one expert is correct. The six accepted mask figures
are samples, not a review of every eye. No consensus mask was built.

## Chákṣu screening votes and fused masks

Date: 29 November 2026. Task 1.6. No model was trained.

Source: Kumar et al., *Scientific Data* 10, 70 (2023),
<https://doi.org/10.1038/s41597-023-01943-4>. The measured copy is the
MedOtter Parquet mirror, 1,345 images, read with PyArrow 26.0.1. The
dataset card states CC BY 4.0. This copy does not include the five
experts' own segmentation masks.

The stored decision is a majority of five image votes. Counts are 1,157
`normal` and 188 `glaucoma_suspect`. Calling the second class glaucoma
would mix a screening vote with a confirmed diagnosis, so that was not
done. All five experts agree on 786 of 1,345 images. Expert 2 marks
suspect on 439 images and expert 5 on 115. Those counts are vote
disagreement. They are not segmentation uncertainty.

The full validation completed in 734 seconds. All six of six preview
figures were then visually accepted. STAPLE, majority, and median masks
were decoded for every image. None is empty. STAPLE's binary masks match
its 0/1/2 label map on every pixel. Majority fusion has one containment
violation, a single cup pixel outside the disc. The mask was not edited.
Seven image pairs are byte-identical and were not removed. No Chákṣu JPEG
matches any of the 488 PAPILA files. One Remidio test image is 1969 × 2166
rather than the usual Remidio size. The aggregate counts, without image
identifiers, are in `results/metrics/chaksu_screening_summary.json`.

The published train and test columns are not a patient-safe split. Only
60 Bosch images carry a patient group, and one of those groups appears on
both sides of that published split. Laterality is unknown. Some Remidio
photographs contain burned-in text and OD/OS markings, so the pixels can
leak eye and other metadata even though the table does not record
laterality. Those markings were not copied into the metadata. The
screening label remains an image vote, not confirmed clinical glaucoma.

The routine suite on 29 November 2026 executed 32 tests: 30 passed and 2
were skipped, in 7.247 seconds. The skips are the already completed PAPILA
full scans.

## Unified manifest eligibility

Date: 29 November 2026. Task 1.7. No split was created and no model was
trained. The index uses the loaders' metadata only.

| Count | Rows | Meaning |
|---|---:|---|
| Indexed records | 1,833 | Every PAPILA eye and Chákṣu image. None removed. |
| Candidate unique image contents | 1,826 | 1,833 minus the 7 extra copies in the 7 duplicate groups. Not yet filtered for leakage or quality. |
| PAPILA / Chákṣu | 488 / 1,345 | Indexed rows by source. |
| Binary clinical rule | 420 | PAPILA healthy or glaucoma only. Not a training set. |
| Segmentation rule | 1,833 | Annotations exist. Not a training set. |
| Vertical cup-to-disc rule | 1,833 | Disc and cup annotations exist. Not a training set. |
| ISNT rule | 488 | Needs known laterality. |
| Expert-mask uncertainty rule | 488 | Needs separate expert segmentations. |
| Duplicate rows, in 7 groups | 14 | Flagged and kept. |
| Conflicting patient identifiers | 2 | Flagged and kept. |
| Chákṣu rows not assumed patient-independent | 1,345 | Includes rows with and without a patient prefix. |
| Laterality unknown | 1,345 | All Chákṣu rows. |

PAPILA suspect eyes (68) remain in the manifest and are outside the 420.
Chákṣu screening votes are not clinical diagnoses. A row that meets a rule
is only potentially eligible. It is not thereby included in training.
Counts without image identifiers are in
`results/metrics/unified_manifest_eligibility.json`. The image-level table
is local only. Manifest tests: 3 passed in 32.536 seconds.

## Realized leakage-safe partitions

Date: 29 November 2026. Task 1.8. Seed `20261129`. No model was trained.

The draw matched the approved quotas.

| Partition | Patients | Eyes by clinical label |
|---|---:|---|
| Final test | 50 | 68 healthy, 18 glaucoma, 14 suspect |
| Classifier development | 115 | 183 healthy, 47 glaucoma |
| Calibration | 26 | 41 healthy, 11 glaucoma |
| Threshold selection | 26 | 41 healthy, 11 glaucoma |
| Segmentation only | 27 | 54 suspect |

Classifier-development patients fall into folds of 24, 24, 23, 22, and 22.
Fold 0 is the only fold to be timed on Kaggle before the others run.

Chákṣu contributes 1,331 auxiliary segmentation images. Fourteen duplicate
rows with conflicting measurements stay in the manifest and out of
training. They are not used as clinical labels. The frozen segmentation
fit, after model selection, may see the 115 classifier-development
patients, the 27 segmentation-only patients, and those 1,331 images. It
may not see the calibration, threshold, or final-test patients.
`python -m unittest tests.test_splits -v` passed 5 tests in 0.024 seconds.
Aggregate counts are in `results/metrics/split_assignment_summary.json`.
Image-level assignments are local only.

Classifier cross-validation must not use features from a segmentation
model trained on the patients in the held-out fold. That would leak those
patients through feature generation even if the classifier itself never
trained on them.

## Segmentation preprocessing checks

Date: 29 November 2026. Task 1.9. No model was trained and the split files
were not changed.

Hand calculation for a 30 × 40 image with a bright rectangle at rows
`[5, 25)` and columns `[4, 34)`, requested size 10. The crop is
`(x0, y0, width, height) = (4, 5, 30, 20)`. The long side becomes 10 and
`round(20 × 10 / 30) = 7`, so the canvas is 10 × 7 content with
`pad_top = 1`. The original point `(19, 15)` maps to
`(4.666667, 4.175)` and back to `(19, 15)`. A 3 × 5 image at size 4
resizes to 4 × 2, so the axis ratios are 4/5 and 2/3. The point `(2, 1)`
maps to `(1.5, 1.5)` and back. A horizontal flip of an 8 × 8 image sends
column 0 to column 7 and returns it. Clinical laterality stays `OD` while
augmented laterality becomes `OS`.

An 8 × 8 checkerboard resized to 4 × 4 with area interpolation produced
values other than 0 and 255. The resize is not lossless. A one-pixel cup
on a 32 × 32 image, resized to 4 × 4, had output count 0. The report
marked it disappeared. The cup was not restored.

`python -m unittest tests.test_preprocess -v` passed 12 tests in 5.765
seconds.

Six development-only images were preprocessed in 5.472 seconds. They
contain 33 mask representations. Both PAPILA experts and all three Chákṣu
fusions were included. All six figures were visually accepted on 29
November 2026. The outside-repository preview report recorded zero mask
pixels outside the detected field and zero disappearing masks. The
figures and that image-level report are not in Git, because original
Remidio photographs can contain identifying burned-in metadata. These six
images do not estimate the clipping rate for either full dataset. Training
runs should count clipping and disappearance for the batches they prepare.
A full-dataset scan is not required for that check. Area resizing remains
lossy. Text that connects to the retinal field is not erased.

## U-Net baseline smoke check

Date: 29 November 2026. Task 2.1. This is not a trained model and not a
performance result.

The default network has widths 32, 64, 128, 256 and 1,948,322 parameters.
For logits \(z\) and target \(g\), with \(p=\sigma(z)\) and \(\epsilon=1\),

\[
L = L_{\mathrm{BCE}}(z, g) + 1 - \frac{2\sum pg + 1}{\sum p + \sum g + 1}.
\]

The two channels are averaged. A PAPILA eye contributes the mean of its
two expert losses. A Chákṣu image contributes the STAPLE loss once.
Whole-set Dice is \(2I/(P+G)\) from summed counts. A one-pixel hand case
with logits 0 and target 1 has loss \(\ln 2 + 0.2\). Two equal experts
produce that same loss. A global Dice example of one correct pixel and
three missed pixels is \(2/5\), which is not the mean of the two batch
scores.

CPU PyTorch 2.15.0+cpu, NumPy 2.4.6, `pip check` clean, CUDA unavailable.
Twelve tests passed in 6.098 seconds. One CPU step on one segmentation-only
PAPILA eye and one Chákṣu auxiliary image took 1.851 seconds for data
loading and 8.009 seconds for compute. Loss 1.692266. Clip pixels 0,
disappeared masks 0, empty targets 0. Containment violations 160,790.
Those pixels were counted on the untrained output and were not repaired.
No full epoch was run. Checkpoints from the tests stayed under
`results/local/`.

## Biomarkers from expert masks

Date: 30 November 2026. Task 2.3. No model was trained.

Inclusive vertical cup-to-disc ratio is

\[
\mathrm{vCDR} = \frac{y_{\mathrm{cup,max}} - y_{\mathrm{cup,min}} + 1}{y_{\mathrm{disc,max}} - y_{\mathrm{disc,min}} + 1}.
\]

Normalized rim thickness in a sector is the median of
\(r_{\mathrm{disc}} - r_{\mathrm{cup}}\) over 1-degree rays, divided by

\[
D = \mathrm{mean}_{\theta}(2 r_{\mathrm{disc}}(\theta)).
\]

\(D\) is the mean sampled radial diameter. It is not
\((W_{\mathrm{bbox}} + H_{\mathrm{bbox}}) / 2\). ISNT compliance is
\(I \ge S \ge N \ge T\). The violation count is how many of those three
comparisons fail. A zero denominator or unknown laterality stays NaN.

`python -m unittest tests.test_biomarkers -v` passed 8 tests in 0.281
seconds. The concentric-circle vCDR matched an independent bounding-box
calculation.

A later check measured six development eyes from five patients, with
expert 1 and expert 2 kept separate. Calibration, threshold-selection,
and final-test patients were not used. All 12 masks had 10 of 10 features
available. Flags were clear of empty masks, disconnected components,
eccentric cups, missed cup rays, negative rims, and containment
violations. One eye had multiple boundary intersections on 4 rays for
expert 1 and 5 rays for expert 2. The outer radius was still used.

On these 12 masks, vCDR ran from 0.343 to 0.807. The expert-2 minus
expert-1 vCDR differences were -0.005, +0.045, -0.060, -0.048, +0.043,
and -0.036. The largest rim difference in the sample was a nasal
normalized thickness of -0.131. ISNT compliance agreed on five eyes and
differed on one. This is a sample-level observation, not a dataset-wide distribution, and
it is not a model result. Resizing is not claimed to preserve the values.
The six sector figures were visually accepted on 30 November 2026 for
optic-disc alignment and OD/OS direction. That review does not confirm
every numerical rim measurement. The figures and the image-level JSON
stay in gitignored `results/local/biomarker_previews/`.

## Segmentation uncertainty on synthetic maps

Date: 30 November 2026. Task 2.4. No model was trained.

Normalized entropy matched an independent calculation: 0 at probabilities
0 and 1, 1 at 0.5, and the same value as `math.log` at 0.9. Two stochastic
samples `{0, 1}` had mean 0.5, population variance 0.25, normalized
variance 1, expected entropy 0, and mutual information 1. Two identical
samples had mutual information 0 and were marked not estimable.

`python -m unittest tests.test_uncertainty -v` passed 9 tests in 0.066
seconds. Invalid probabilities, NaN, and infinity were rejected. An empty
foreground left the combined score unavailable while the whole-image
entropy of a confident background stayed 0. A containment flag did not
change the score. Dropout ran in train mode, batch normalization stayed
in evaluation, and both states returned after a normal call and after an
exception. The baseline U-Net reported Monte Carlo dropout unsupported.

These checks use synthetic maps. They do not show that uncertainty tracks
Dice or IoU error, inter-expert disagreement, vertical cup-to-disc error,
rim-thickness error, or anatomical failures on trained predictions. They
do not show that adaptive gating works. A later check, restricted to
development patients, would compare those quantities. Calibration,
threshold selection, and the final test stay out of that comparison. The
gate itself was not implemented at Task 2.4; Task 2.5 subsequently added an
untrained standalone gate, without evidence of clinical benefit.

To repeat the synthetic check:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_uncertainty -v
```

## Adaptive gate on synthetic inputs

Date: 30 November 2026. Task 2.5. The gate is untrained. No clinical
model was fit, and no medical image was read.

The uncertainty-aware gate has 332 parameters. Its output is

\[
g = \sigma(a(\mathrm{context}) - \mathrm{softplus}(w)\, U),
\]

with \(U\) the combined boundary uncertainty. Context excludes \(U\).
The effective contribution multiplies by the biomarker availability mask.
Missing \(U\) forces that contribution to 0.

`python -m unittest tests.test_gating -v` passed 6 tests in 2.013
seconds. With seed `20261129` and the default initialization, one
synthetic row at \(U = 0.1\) had raw gates from 0.376 to 0.618. At
\(U = 0.8\) the same row had raw gates from 0.270 to 0.499, and every
feature decreased. The fixed ablation at \(U = 0.25\) returned 0.75,
which is \(1 - U\).

Planned comparisons, not yet run, are ungated features, the fixed map
\(1-U\), a trainable gate without \(U\), and this uncertainty-aware gate.
Those comparisons must use the same feature order, the same feature
scaling, the same patient partitions, and comparable classifier training.
Nothing here establishes novelty or a screening improvement.

To repeat the check:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_gating -v
```

To recompute the PAPILA table and the three figures from the extracted
dataset, without writing masks:

```powershell
.\.venv\Scripts\python.exe scripts\export_papila_mask_metrics.py `
    --dataset-root "<extracted PAPILA root>"
```
