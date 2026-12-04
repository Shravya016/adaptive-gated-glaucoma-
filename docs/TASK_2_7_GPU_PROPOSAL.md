# Proposal after Task 2.7B — GPU benchmark and controlled segmentation experiments

Latest scope update: the user approved Task 2.7C as **geometry integration and GPU
preparation**, not execution of the GPU benchmark proposed below. That work is
verified in RETFOUND_GEOMETRY.md and RETFOUND_GPU_PREPARATION.md. The next proposed
execution/training milestone is Task 2.7D, with separate explicit approval and
permissions. The broader earlier staging below remains historical planning.

Proposed 2026-12-04, not implemented or executed. First review/finalize Task 2.7B.
These stages need separate approvals; this document does not authorize cloud
provisioning, weight/data transfer, optimizer updates or medical-image access.

## Task 2.7C: synthetic GPU benchmark, bounded scope

Objective: determine numerical compatibility and measured memory/time for the
existing frozen native-224 backbone plus the 126,978-parameter decoder. Inputs
are generated RGB and synthetic separate expert masks; outputs are aggregate
equivalence, timing, gradient and memory measurements, not clinical metrics.

Proposed files: `scripts/benchmark_retfound_segmentation.py`, synthetic tests,
an environment/config record and aggregate JSON. No production training loop,
new spatial resolution, fine-tuning or data-loader change in this stage.

1. Choose one available GPU with at least 16 GiB VRAM, with a 12 GiB run ceiling,
   at least 8 GiB available host RAM and 10 GiB free working storage. These are
   conservative planning limits, not measured requirements. Use one device and
   one checkpoint load/hash. Do not assume two GPU memories form one pool.
2. Record GPU name/VRAM, driver, CUDA runtime, torch/torchvision/timm/NumPy/Pillow,
   OS, deterministic settings, TF32 policy, seed and commit. Keep the native CUDA
   PyTorch environment; never install `requirements-cpu.txt` on a GPU session.
   Test imports/operators and `pip check`; select compatible pins before any
   separately approved installation. Local CPU versions are evidence, not a
   guarantee that a hosted image supports identical wheels.
3. Repeat synthetic interface suites on that environment. Compare FP32 CPU and
   GPU token/grid/logit results on identical inputs and decoder weights; disable
   TF32 initially. Predeclare atol=1e-5, rtol=1e-4 for the cross-device check,
   record maximum/mean errors, and investigate failures without relaxing limits
   merely to pass. Same-device repeated inference must be reproducible under
   the recorded deterministic policy, or document the specific failing operation.
4. Start batch one, FP32, 3 warm-up and 10 measured forward/backward passes with
   no optimizer update. Synchronize CUDA around timing; reset peak memory stats.
   Record allocated/reserved VRAM, host RSS, minimum free memory, throughput,
   finite logits/loss/decoder gradients and absent encoder gradients. Clear
   gradients between passes. Batch two is allowed only within the predeclared
   memory budget; do not automatically double batches until failure. Cap the
   entire benchmark at 10 minutes and 30 forward/backward passes.
5. Abort on nonfinite outputs/gradients, unexpected backbone gradients, OOM,
   memory ceiling or identity failures; keep a failed aggregate result. No
   silent CPU fallback or automatic repeated OOM retries. Verify checkpoint and
   frozen parameter identity and a fresh-process rerun before claiming success.

Memory arithmetic (estimates, not GPU measurements): backbone FP32 weights
`303301632*4 = 1213206528` bytes (about 1.13 GiB); decoder FP32 weights 507,912
bytes, with weights/gradients/two Adam moments about 2,031,648 bytes if a later
training run uses Adam. No encoder gradient/optimizer storage is required while
frozen. A feature map is 802,816 bytes/image; two 224 logits are 401,408 bytes.
The largest explicit upsample activation is 16x224x224 FP32 = 3,211,264 bytes;
backward retains additional decoder intermediates. A naive one-layer attention
score array is 16x197x197 FP32 = 2,483,776 bytes, but kernels/workspaces/QKV/MLPs
add allocations; frozen blocks do not retain a full training graph. Budget
roughly 2–4 GiB VRAM for batch-one initial planning and measure; reserve up to
12 GiB rather than claim an exact requirement. CPU peak 1.54 GiB does not predict
CUDA reserved memory. Full encoder fine-tuning is outside scope (about 4.52 GiB
FP32 parameters/gradients/Adam moments alone, before activations).

Mixed precision is **not enabled by the current modules**: both explicitly use
FP32 despite an enclosing autocast context. First establish FP32 GPU evidence.
A later approved decoder-only AMP change could keep encoder features and loss
reductions FP32, compare FP16/BF16 behavior against FP32, use GradScaler for FP16
where appropriate, and verify finite gradients and reproducibility. Do not claim
that wrapping the current code in autocast benchmarks AMP. Follow the installed
[PyTorch AMP guidance](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html).

## Execution options and permissions

- **Kaggle:** preferred free option if an appropriate GPU session is available.
  Availability/quota must be checked in the account at execution, not assumed.
  Notebook and dataset access controls are separate; inspect both before any
  later approved transfer. Use a private notebook and minimal approved inputs,
  disable unneeded network access after setup, and inspect saved outputs before
  sharing. See [Kaggle notebooks](https://www.kaggle.com/docs/notebooks) and
  [datasets](https://www.kaggle.com/docs/datasets). Private visibility does not
  itself confer medical-data processing permission.
- **Google Cloud:** optional fallback only with explicit paid-resource approval,
  a quoted budget, region, shutdown time and storage-retention plan. A single
  T4 or L4-class environment is a candidate, subject to quota, availability and
  driver compatibility. GPU choices vary by region; verify the selected machine
  and access policy. See [GPU machine types](https://docs.cloud.google.com/compute/docs/gpus),
  [locations](https://docs.cloud.google.com/compute/docs/regions-zones/gpu-regions-zones)
  and [pricing](https://cloud.google.com/products/compute/gpus-pricing).
  No price, quota or provisioning availability has been verified for this account.
  Avoid interruption-prone capacity for the first correctness benchmark; a later
  resumable experiment may evaluate it separately. No deployment is created here.

Before even a synthetic *pretrained* cloud run, confirm checkpoint access terms
and permission to transfer/use the existing weights in that environment. The
[official RETFound repository](https://github.com/rmaphoh/RETFound) requires
access to its pretrained models; code licensing does not automatically resolve
checkpoint redistribution rights. Retain the accepted Nature CFP checkpoint and
SHA, not a newer DINO model or a similarly named replacement.

Medical-data cloud processing needs the user's explicit permission plus dataset
and institutional clearance for the exact artifact, provider, collaborators,
location and retention. The [PAPILA dataset deposit](https://figshare.com/articles/dataset/PAPILA/14798004)
lists GPL 3.0+; do not substitute the article's CC BY license. The extracted
archive's licensing limitations remain documented in DATASETS.md. Do not upload
PAPILA, Chaksu, annotations, cached embeddings or identifying manifests based
only on this proposal. No new Chaksu/auxiliary scope is proposed for the first
smoke test. Obtain any required publisher clarification before transfer.

## Later bounded real-image smoke test: geometry first, separate approval

This is a subsequent task, not part of the synthetic GPU benchmark. Its first
implementation must resolve full-frame RETFound versus retinal-field-crop U-Net
geometry. Propose a separate adapter that preserves both existing preprocessors,
transforms each expert mask through the exact approved RETFound pad/resize map
with nearest-neighbor labels, records inverse geometry, and tests odd padding,
rectangles, crop registration, flip/laterality, empty/disappeared cups and pixel
alignment using analytic masks. Preserve existing loss and metric code. Review
synthetic overlays before authorizing any medical-image preview/training.

After those tests and permissions, propose **six explicitly selected development
eyes from three patients**, with four eyes/two patients for the smoke training
and two eyes/one separate patient for a fixed inner validation check. All must
belong to the chosen outer fold's training side; the outer validation fold stays
untouched. Verify the frozen split SHA, pair grouping, fold identity, duplicates,
file inventory and exact permit list before decoding. No calibration,
threshold-selection, final-test, segmentation-only or auxiliary images. Do not
rewrite the split: keep the additional inner smoke selection local.

Train decoder only, batch one at native 224, fixed seed and predeclared settings;
at most 20 optimizer steps or 5 minutes, whichever comes first. No hyperparameter
search or tuning on this tiny subset. Log loss/gradient finiteness, frozen
backbone identity, expert weights and output shapes. Save at step 10, restart,
and check resume against uninterrupted state under a deterministic environment.
One fixed validation pass before/after is a plumbing check, not performance
evidence. Locally inspect disc/cup overlays with inverse mapping and annotate
failures. Never repair cup-outside-disc predictions to improve scores.

## Subsequent controlled research protocol

For a fair U-Net/RETFound comparison, hold patient folds, target experts, image
geometry, output grid, augmentations, loss weights, metric aggregation, selection
rule, seeds and compute/search budget fixed. Record model-specific normalization
and parameter counts. Current baseline U-Net has 1,948,322 parameters; it remains
unchanged. Compare matched 224 geometry first after its separate adapter approval.
The historical 512 retinal-crop baseline is a distinct, resolution/geometry-
confounded comparison, not evidence of architectural superiority.

Use each frozen classifier-development patient fold only as its outer held-out
prediction fold; tune/early-stop on patient-isolated inner training-side data.
Fit a fresh decoder per outer fold, never using that fold's images or masks for
fitting/selection. Produce out-of-fold segmentation/biomarkers for any future
classifier, with training-patient manifests and checks proving exclusion. Do not
refit on all 115 patients then cross-validate a downstream classifier on those
in-sample segmentations. No final-test evaluation until a separately locked plan.

Preserve per-eye expert losses: mean of independent disc/cup BCEWithLogits plus
soft Dice for each expert, then expert weights .5/.5. Report disc/cup Dice and
IoU separately against each expert and weighted aggregates, ratios of sums over
the full validation pass, per-patient summaries and patient-bootstrap confidence
intervals when adequately sized. Count empty targets, disappeared masks, clips,
disconnected outputs and cup-outside-disc failures separately. Do not optimize
test thresholds or infer clinical validity from segmentation metrics.

Evaluate 224 cup detail explicitly: map each annotation to 224 and back, measure
cup pixel area/disappearance, boundary displacement, vCDR/biomarker error and
expert disagreement; inspect overlays stratified by development cup size. This
separates resampling loss from learned segmentation error. A 512 output resize
cannot recover missing detail. If 224 is inadequate, propose higher-resolution
or image-localized ROI work separately; no ground-truth inference crop or
positional interpolation is authorized now.

Record experiment ID, exact commit/source/config hashes, checkpoint SHA, split
identity, local permit/fold manifests, preprocessing/mapping version, decoder
config, seeds, hardware/dependencies, precision/determinism, steps/epochs,
runtime/peak memory, metrics and failed runs. Store decoder state plus config
separately from the unchanged backbone; future optimizer/scaler/RNG/sampler
resume state must be versioned and safely loaded. Use atomic checkpoints and
verify resumed trajectories. Keep weights, image-level outputs, masks, identifiers
and spatial features in private ignored storage. Public evidence is aggregate
JSON/tables only; review each upload/commit independently.

No GPU benchmark, real-data geometry integration, optimizer step, cloud transfer,
segmentation performance experiment or higher-resolution adaptation was executed
in Task 2.7B. Successful CPU synthetic equivalence is implementation evidence,
not glaucoma performance, segmentation accuracy or clinical validity.
