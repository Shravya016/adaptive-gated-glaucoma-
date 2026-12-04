# Adaptive gated fusion for calibrated glaucoma screening

M.Tech research prototype. The approved design is a screening-support method
that keeps a frozen fundus encoder and an optic-disc/cup segmentation branch
separate, then lets segmentation uncertainty control how much the anatomical
biomarkers contribute. It is not a clinically validated diagnostic device.

The design summary is `docs/ARCHITECTURE.md`. What has actually been checked
is `docs/PROGRESS.md`. Dataset facts measured from files are `docs/DATASETS.md`.

## Current state

Task 2.7C, 4 December 2026: separate expert masks now use the exact approved
RETFound full-frame geometry, with inverse mapping and explicit resampling-loss
reports. **244 selected tests passed**; six permitted development eyes/24 masks
passed independent sampling and local visual checks. No vanished structures;
small-cup boundary detail remains limited at 224. [Geometry report](docs/RETFOUND_GEOMETRY.md).
A [GPU entry point and pinned-commit Kaggle instructions](docs/RETFOUND_GPU_PREPARATION.md)
are prepared; CUDA is unavailable locally and no GPU or training ran. Task 2.7B
is pushed/verified at `531ad06ed8e54423fbf011c06fdbe66810a076b6`; Task 2.7C
is now pushed/verified at `6a5e233a5190c3c453369f0b422449262f24f530`.
[Ordered Kaggle cells](docs/KAGGLE_SYNTHETIC_GPU.md) are prepared for Task 2.7D
Part 1. Basic CUDA arithmetic/import success is user-reported; an explicit exact
Kaggle candidate profile now has 85 passing local synthetic tests. Project GPU
verification is still pending. No medical data or weights
were uploaded; official-checkpoint GPU execution remains disabled.

Task 2.7B, 4 December 2026: actual-checkpoint spatial equivalence passed on one
generated RGB input, with one shared frozen encoder. A minimal disc/cup decoder
has 126,978 trainable parameters; **213 selected tests passed**, zero failures,
errors or skips, with 17 explicit regression exclusions. No medical images,
optimizer updates, GPU or uploads. [Results and commands](docs/RETFOUND_SEGMENTATION.md).
Task 2.7A was pushed and remotely verified at
`0fe88f3616332035ef0d8087e18a99974640c2f3`; Task 2.7B is uncommitted for review.
Real segmentation training requires target-geometry integration and separate
approval. [GPU and subsequent experiment proposal](docs/TASK_2_7_GPU_PROPOSAL.md).

Task 2.7A, 4 December 2026: a frozen spatial adapter shares the existing RETFound
encoder and returns final-normalized 196 patch tokens or [B,1024,14,14] maps at
224 input. Synthetic verification passed 26 spatial, 93 regression, 17 encoder
and 57 cache tests; no failures/errors/skips, with the same 17 regression exclusions.
No medical images or actual-checkpoint inference for this adapter, no decoder or
training. [Contract, scientific review and evidence](docs/RETFOUND_SPATIAL.md).
Task 2.7A is accepted for finalization. Full-extraction evidence was
committed/pushed at `0147e63c479c5eadb46e85b1ab035b19ba6900cf`.

Full development extraction, 4 December 2026: Task 2.6C is committed and remotely
verified at `57fc5ae7c967ebf9c4fb2b2574b2b6146f9d8173`. The authorized CPU run
completed 230 eligible eyes from 115 patients (225 new, five reused), with all
checksums, patient/fold coverage and index/file integrity verified independently.
Full resume constructed no encoder and made no inference calls. No held-out
images, training or medical-data upload. New extraction evidence is uncommitted
pending review: [full report](docs/RETFOUND_FULL_EXTRACTION.md).
[Task 2.7](docs/TASK_2_7_PROPOSAL.md) is a proposal for spatial RETFound segmentation,
not implemented. Earlier progress/authorization statements below are historical.

Finalization authorization, 4 December 2026: the user accepted Task 2.6C and
approved its commit/push, followed by controlled 230-eye development extraction
after finalization and preflight checks. The bounded verification below is the
accepted milestone evidence. Full-extraction results require separate review
before committing; segmentation remains a future proposal.

Task 2.6C, 4 December 2026: scalable development-cache infrastructure is implemented
and verified, awaiting review; **full extraction has not run and these changes are
not committed**. The default remains at most three explicit eyes. Full mode needs
`--authorize-full-development`, validates 230 eyes/115 patients and all folds
before image access, streams bounded sorted batches and resumes atomically.
Five permitted eyes passed CPU batch `[2,2,1]` versus batch-one comparison at
`atol=1e-6, rtol=1e-5`; resume made zero encoder calls. Tests: 57 cache + 93
regression + 17 encoder passed, zero failures/errors/skips, 17 explicit regression
exclusions. See [verification, commands and limitations](docs/RETFOUND_SCALABLE_CACHE.md).
Task 2.6B is committed and remotely verified at
`81b534036270811cac734ef4b1b8f40b528655f8`. Earlier status statements below are
historical; their experimental evidence is preserved.

Task 2.6B loader correction, 4 December 2026: a focused review found and the
user approved fixing NPY allocation before shape validation. The loader now checks
bounded immutable bytes and the exact float32[1024] format before numerical loading.
43 cache, 93 regression and 17 encoder tests passed; zero failures/errors/skips,
with the same 17 regression exclusions. All three original cache entries remain
compatible; isolated-copy resume made zero encoder calls. No checkpoint inference
was repeated. See `docs/RETFOUND_CACHE_CORRECTION.md`. Awaiting review; nothing
has been staged, committed or pushed for Task 2.6B.

Initial Task 2.6B result (before the bounded-loader correction):

Task 2.6B, 4 December 2026: the bounded development-only RETFound cache is
implemented and verified, awaiting user review before commit/push. It validates
the frozen split and patient folds before reading selected images, fingerprints
computational provenance, and stores safe NumPy arrays locally with atomic
publication, integrity checks and writer locks. Exactly three development eyes
were cached using one frozen encoder; direct outputs matched exactly and resume
made zero encoder calls. Tests: 31 cache + 93 regression + 17 encoder passed,
with 17 explicitly excluded regression tests and no failures/errors/skips.
See `docs/RETFOUND_CACHE.md` for contracts, reproduction and limitations.
No full-dataset extraction or clinical-performance evaluation was performed.

Finalization, 4 December 2026: the approved regression selection passed 93 tests
and the dedicated encoder selection passed 17, with no failures/errors/skips.
All 17 regression exclusions, commands, artifact checks and remaining limitations
are recorded in `docs/RETFOUND_FINALIZATION.md`. Task 2.6B was a proposal
requiring separate approval at that point; the later Task 2.6B result is above.

Update, 2 December 2026: Task 2.6A Part 1 preprocessing is implemented and
automatically verified (16 dedicated tests; 77 audit-safe regression tests).
It keeps the full RGB frame, pads to square, resizes bicubically to 224, and
returns an ImageNet-normalized float32 tensor. Six local development previews
were inspected by the assistant and accepted by the user on 2 December 2026.
Task 2.6A Part 2 is also complete: the frozen ViT-L/16 loads all 303,301,632
backbone parameters and returns pretrained-normalized CLS embeddings [B,1024].
Actual official-checkpoint CPU inference passed on synthetic inputs and three
development PAPILA eyes; 17 encoder tests and 93 existing/preprocessing checks
passed. No training or clinical performance evaluation occurred. Official file
size matches; the independently unavailable official checksum remains a provenance
limitation. See `docs/RETFOUND_ENCODER.md`, `docs/RETFOUND_PREPROCESSING.md`
and `docs/PROJECT_STATUS.md` for evidence, reproduction and test exclusions.

Dataset acquisition is closed for PAPILA and Chákṣu. No further dataset
is planned. Patient splits exist. No segmentation model has been trained
to a result. The U-Net numbers below are from tests and one untrained
CPU smoke step, not from model performance. A local unified manifest
indexes both sources without copying images.

Verified so far, on 29 November 2026:

- Python 3.11.5 virtual environment in `.venv`, with the direct packages in
  `requirements.txt`.
- Read-only PAPILA loader: 488 eyes, 244 patients, per-eye diagnoses
  (333 healthy, 87 glaucoma, 68 suspect).
- Contour drawing for three right eyes, visually accepted.
- Binary disc and cup masks for both experts, using scikit-image 0.26.0
  `skimage.draw.polygon` at the original 2576 × 1934 resolution. All 1,952
  masks passed numerical checks, and six sample mask figures were visually
  accepted. Inter-expert Dice in `results/metrics/` and `results/figures/`
  measures disagreement between the two human annotators. It is not a model
  score. The per-eye CSV is not stored in Git.
- Chákṣu Parquet loader for 1,345 images. The label is an image screening
  vote, `normal` or `glaucoma_suspect`, not a PAPILA diagnosis and not a
  confirmed clinical glaucoma label. All six Chákṣu preview figures were
  visually accepted. Full validation took 734 seconds. The routine suite
  was 32 tests, 30 passed and 2 skipped, in 7.247 seconds.
- Unified manifest of 1,833 indexed rows. That is not a training set.
  After counting the seven duplicate groups once each, 1,826 candidate
  unique image contents remain, before leakage checks and quality filtering.
  Clinical diagnosis and screening labels are separate. 420 PAPILA eyes meet
  the current binary clinical rule. All 488 PAPILA eyes meet the ISNT and
  two-expert-mask rules. All 1,345 Chákṣu images meet the fused-mask and
  vertical cup-to-disc rules, and none are treated as independent patients.
  The image-level manifest stays in `results/local/` and is not committed.
  Aggregate counts are in `results/metrics/unified_manifest_eligibility.json`.
- Seeded patient split (`20261129`): 50 final-test, 115 classifier-development,
  26 calibration, 26 threshold-selection, and 27 segmentation-only patients.
  Fourteen conflicting Chákṣu duplicate rows stay in the manifest and out of
  training. Later classifier cross-validation must use features from a
  segmentation model that did not train on the held-out fold. Meeting a
  partition rule is not training inclusion. Image-level
  assignments stay in `results/local/`. Counts are in
  `results/metrics/split_assignment_summary.json`. Split tests: 5 passed
  in 0.024 seconds.
- Segmentation preprocessing to a configurable 512 × 512 canvas. Aspect
  ratio is kept by resizing the longer side and padding. Masks use
  nearest-neighbour interpolation. The crop comes from the photograph, not
  from a ground-truth mask. PAPILA experts stay separate. Chákṣu STAPLE is
  the proposed default target; majority and median stay available. This is
  not a RETFound input. Twelve preprocessing tests passed in 5.765 seconds.
  Six development-only previews, covering 33 masks, were visually accepted.
  Their preprocessing took 5.472 seconds. The preview images and the
  image-level report stay outside Git.
- Lightweight U-Net baseline, 1,948,322 parameters, widths 32, 64, 128, 256.
  PAPILA uses one decode and the mean of the two expert losses. Chákṣu uses
  STAPLE. CPU PyTorch 2.15.0+cpu is listed in `requirements-cpu.txt` and is
  not the Kaggle GPU install. Installing it upgraded `setuptools` from
  65.5.0 to 78.1.0 because PyTorch 2.15 requires `setuptools>=77`. NumPy
  stayed 2.4.6. Twelve tests passed in 6.098 seconds. One untrained CPU
  smoke step took 1.851 seconds to load and 8.009 seconds to compute.
  That timing is not trained-model performance. No full epoch was run,
  and no dataset was uploaded.
- Anatomical biomarkers from existing masks: inclusive-height vCDR, four
  normalized rim sectors, and ISNT features. Rim thickness is divided by
  the mean sampled radial diameter, not the bounding-box diameter.
  Unknown laterality leaves the nasal and ISNT features unavailable.
  Eight synthetic tests passed in 0.281 seconds. Six development eyes
  from five patients, 12 expert masks, were measured. All ten features
  were available on each of those masks. The six previews were accepted
  for disc alignment and OD/OS direction, not as a check of every rim
  number. That sample is not the whole dataset. No model produced those
  masks.
- Segmentation uncertainty from probability maps. Normalized binary
  entropy, foreground and boundary means, and a provisional disc/cup
  score. Monte Carlo dropout is available for a future model and is
  reported as unsupported on the current U-Net, which has no dropout.
  Nine synthetic tests passed in 0.066 seconds. They do not show that
  the score tracks real segmentation error. At Task 2.4 the gate was not built;
  Task 2.5 subsequently implemented the untrained standalone gate below.
- Adaptive gate for the 10 biomarker features, 332 parameters. The
  uncertainty-aware form is sigmoid of a context term minus a positive
  weight times combined uncertainty. Missing uncertainty closes the gate.
  Six synthetic tests passed in 2.013 seconds. The gate is untrained, and
  no screening benefit has been shown.

PAPILA is the dataset of Kovalyk et al., *Scientific Data* 9, 291 (2022),
<https://doi.org/10.1038/s41597-022-01388-1>. The copy used here identifies
itself as PAPILAv1.1 in its own README.

PAPILA images, clinical sheets, and contour files are not part of this
repository. Pass the extracted dataset directory at runtime.

## Checks

For the restricted Task 2.6A verification without real-image scans or optimizer
steps, use the exact selection in `docs/RETFOUND_FINALIZATION.md`. The general
discovery command below also includes training/checkpoint fixture tests.

From the repository root, with the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Extracted-dataset counts and mask statistics also run when `PAPILA_ROOT`
points at the directory that contains `FundusImages`, `ClinicalData`, and
`ExpertsSegmentations`.

```powershell
$env:PAPILA_ROOT = "<extracted PAPILA root>"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\visualize_papila_masks.py `
    --dataset-root $env:PAPILA_ROOT `
    --output-dir "<directory outside this repository>"
```

Write figures outside the repository. Do not commit fundus photographs or
masks derived from them.
