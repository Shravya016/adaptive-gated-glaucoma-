# Proposal: Task 2.7 — primary RETFound-based disc and cup segmentation

Task 2.7C update: Task 2.7B is finalized at
`531ad06ed8e54423fbf011c06fdbe66810a076b6`; approved expert-mask registration,
six-eye visual verification and GPU preparation are documented in
RETFOUND_GEOMETRY.md and RETFOUND_GPU_PREPARATION.md, uncommitted for review.
No training or GPU execution occurred. Next execution proposal is Task 2.7D;
earlier staging below is historical, not blanket authorization.

Latest update, 2026-12-04: Task 2.7A finalized at
`0fe88f3616332035ef0d8087e18a99974640c2f3`; subsequently authorized Task 2.7B
actual-checkpoint synthetic verification and minimal decoder are verified but
uncommitted. See `RETFOUND_SEGMENTATION.md`. The next bounded proposal is
`TASK_2_7_GPU_PROPOSAL.md`; no GPU, medical-image access, training or higher-input-
resolution adaptation has been performed or newly authorized by that proposal.
The broader roadmap below remains historical planning.

Update, 2026-12-04: the user subsequently approved Task 2.7A at native 224 only,
with synthetic verification and no positional interpolation or actual-checkpoint
inference. That bounded implementation and results are in `RETFOUND_SPATIAL.md`.
Its proposed Task 2.7B now explicitly includes actual-checkpoint spatial
verification before minimal decoder integration, with separate GPU/training
authorizations. The original broader roadmap below remains historical planning;
its 512 adaptation and training stages are not authorized by Task 2.7A approval.

Proposed 2026-12-04. No implementation, training, fine-tuning, medical-data upload
or GPU execution is authorized by this proposal. The current task only finalizes
the development embedding cache. Each bounded step below needs separate approval.

## Objective, inputs and outputs

Build a project-specific RETFound segmentation adapter as the primary segmenter,
with the existing padded U-Net retained as the comparative baseline. This would
not be an official FunduSegmenter reproduction. Input: permitted RGB images,
frozen patient/fold metadata and separate expert disc/cup masks; output: two
full-resolution logits (disc, cup), their sigmoid probabilities, geometry mapping,
validity checks and fold/model provenance. No global embedding is sufficient for
this task: the cached float32[1024] CLS vectors contain no explicit pixel grid.

## Spatial backbone and decoder

Use the already verified Nature CFP MAE checkpoint, not a newer RETFound/DINO
checkpoint. The official MAE definition uses patch size 16, width 1024 and 24
transformer blocks; its classification output reduces the token sequence. Extract
normalized patch tokens before that reduction, discard only the CLS token, and
reshape by verified raster order. This is a proposed adaptation of the
[official MAE code](https://github.com/rmaphoh/RETFound/blob/main/models_vit.py),
not a claimed existing segmentation implementation.

At 224 pixels: `[B,197,1024] -> [B,196,1024] -> [B,1024,14,14]`.
At a proposed 512 canvas: 1024 patch tokens form `[B,1024,32,32]`. Preserve the
CLS positional token and bicubically interpolate only the pretrained 14-by-14
patch positional grid to 32-by-32 with `align_corners=False`, following the
[official positional interpolation method](https://github.com/rmaphoh/RETFound/blob/main/util/pos_embed.py).
Verify every other backbone tensor against the checkpoint. Interpolation is a
documented segmentation adaptation, not unchanged 224-resolution inference.

Proposed minimal decoder: a trainable 1x1 projection from 1024 to 256 channels,
then four bilinear 2x upsampling stages with 3x3 convolutions, GroupNorm and GELU,
widths 128,64,32,16, followed by a 1x1 two-channel logits head. At 512 this maps
32 -> 64 -> 128 -> 256 -> 512. GroupNorm avoids dependence on tiny GPU batches.
Use two sigmoid channels, not an exclusive three-class softmax: cup and disc
overlap. Do not add a postprocessing constraint that hides cup-outside-disc errors.
Intermediate-block skip features or a learned image-detail branch are later
ablations only if the simple decoder's development evidence justifies them.

Start with the entire backbone frozen, eval mode and no-grad; train only the
decoder. Verify a byte-identical backbone after every training smoke. Unfreezing
the last blocks or the full encoder is a separately approved experiment with its
own learning rates, optimizer states, memory benchmark and provenance. It must
not alter the existing global-embedding encoder or invalidate its cache.

## Resolution and cup detail

224 full-frame images provide only 14-by-14 spatial features and can lose small
cup detail. Upsampling those features cannot recover discarded detail. The
proposed primary comparison uses a 512 segmentation canvas, reusing the existing
segmentation geometry: image-derived retinal-field crop, aspect-preserving resize,
padding and exact inverse coordinate mapping. Masks use nearest-neighbour resizing;
retain counts of clipped/disappearing masks and empty cups. Use the RETFound
ImageNet channel normalization in a separately versioned segmentation input
adapter, leaving the approved 224 global-cache preprocessing untouched.

U-Net and RETFound comparisons must use the same spatial transforms, eyes, masks,
patient roles, augmentations and loss/metric definitions; report each backbone's
channel normalization explicitly. Inspect original-space contours and overlays
on approved development examples. If 512 still loses cup detail, propose a
development-only resolution ablation or image-predicted disc ROI separately.
Ground-truth masks must never select an inference crop. Resource limitations must
be reported, not silently resolved by lowering resolution in only one model.

## Experts, losses and independent checks

Keep both PAPILA experts separate, consistent with the dataset's
[original description](https://www.nature.com/articles/s41597-022-01388-1).
Reuse the existing loss contract: for each eye, average the two experts' losses;
for each expert average disc/cup `BCEWithLogits + soft Dice loss`:

`L_Dice = 1 - (2*sum(p*g)+1)/(sum(p)+sum(g)+1)`.

Do not average masks into an invented consensus, count an eye twice, or overwrite
annotation inconsistencies. If auxiliary Chaksu is later explicitly permitted,
retain the approved STAPLE target and equal per-eye total weighting; this proposal
does not authorize accessing it. Its majority/median masks are not additional
independent experts. Begin bounded real checks on explicitly selected PAPILA
development eyes only; additional allowed segmentation-training partitions require
their own scope/permission check before any pixel access.

Report disc/cup Dice and IoU separately, per expert and with the existing weighted
whole-validation ratio-of-sums aggregation. Also report patient-level summaries,
bootstrap confidence intervals, empty-target handling, disconnected components,
cup-outside-disc rates and clipped/disappearing-mask counts before/after any later
approved postprocessing. Add vCDR/rim error against each expert using the existing
biomarker code once segmentation correctness is established; do not call entropy
or segmentation loss clinical accuracy. The existing U-Net has implementation and
synthetic benchmark evidence, not an already trained clinical-performance baseline.

Independent examples: on a four-pixel target with two positives and zero logits,
BCE is `ln(2)` and soft Dice loss is `1-(2*1+1)/(2+2+1)=0.4`; their sum is
approximately 1.093147. Identical hard masks give Dice=IoU=1; disjoint nonempty
masks give 0. Synthetic patch tokens encoding `(row,column)` must land at exactly
those grid coordinates after CLS removal/reshape. These are expected outputs,
not measured results from an implementation that does not exist yet.

## Patient isolation and out-of-fold predictions

Reuse the unchanged five patient folds and partition hash. For outer fold k,
train only on other classifier-development folds. Never open calibration,
threshold-selection or final-test pixels for fitting, selection or smoke checks.
Both eyes and all expert labels of a patient remain together. The existing design
allows segmentation-only PAPILA and non-duplicate auxiliary data in development
training; access is not granted by this proposal or the current extraction task.

Choose epochs/hyperparameters using an inner patient-held-out role within outer
training folds, not the outer prediction fold. Store derived role manifests locally
without modifying the frozen assignments. After choices are fixed, refit on the
outer training patients for the selected fixed schedule and predict fold k once.
Every OOF output must record its model's training patient-set digest, excluded fold,
checkpoint, transform and mask provenance. No fold-k patient may enter its model's
training or early-stopping decisions. Freeze a final all-development model only
after selection, for a later separately authorized evaluation stage.

For eventual classifier cross-validation, a single pooled OOF segmentation table
is not automatically enough: segmentation models producing classifier-training
features must also exclude that classifier's outer validation patients. Plan
nested cross-fitting or independent segmentation training at that later milestone;
do not silently reuse fold models that saw the outer validation cohort. No
classifier/fusion implementation belongs to Task 2.7.

## GPU resources and Kaggle permissions

The verified backbone has 303,301,632 parameters: FP32 weights alone require
1,213,206,528 bytes (1.13 GiB). Full FP32 Adam training needs approximately four
such copies for weights, gradients and two moments (4.52 GiB), before activations,
decoder, optimizer overhead and temporary buffers. Frozen-backbone decoder
training avoids backbone gradients/moments. At 512 versus 224, sequence lengths
including CLS are 1025 versus 197: quadratic attention work/storage can grow by
about 27.1x. Efficient attention implementation affects actual allocation.

Plan one 16-GiB GPU for the first frozen-backbone batch-one synthetic benchmark,
with a target of less than 12 GiB peak allocated/reserved memory; feasibility is
unverified. Do not assume two GPUs form one combined memory pool. Measure batch
one before trying batch two, and only use gradient accumulation or mixed precision
after separately testing numerical stability. Benchmark FP32 first. Later FP16/
BF16 depends on actual hardware support; log scaler/overflow behavior and compare
outputs/losses against FP32 within predeclared tolerances. No fixed full-training
runtime is credible before measuring the adapter/decoder.

Private Kaggle visibility is not permission to upload medical data. The
[PAPILA deposit](https://figshare.com/articles/dataset/PAPILA/14798004) currently
states GPL 3.0+; the article's CC BY licence is distinct. Confirm the specific
download's terms, institutional third-party processing approval and checkpoint
terms before asking for explicit user authorization to transfer anything.
[Kaggle's acceptable-use policy](https://www.kaggle.com/aup) prohibits violating
others' privacy/IP rights. Dataset and notebook sharing are separate controls in
[Kaggle's dataset documentation](https://www.kaggle.com/docs/datasets); inspect both,
including outputs and collaborators, before any approved data use. Current rules
forbid medical-image/embedding uploads, so real-data GPU training remains blocked
until those rules are explicitly changed and permissions resolved. An existing
third-party mirror is not automatically approved as a workaround.

For a later authorized environment: record the assigned GPU/VRAM, driver, CUDA,
cuDNN, Python, torch/torchvision/timm versions and source hashes; use the existing
CUDA runtime rather than the Windows CPU requirements file. Run dependency and
synthetic compatibility checks before data access. Pin the working environment;
approve necessary installs separately. Record quotas/session limits as observed
then, not as a guaranteed Kaggle allocation. Save resumable optimizer/scaler/RNG
state privately and publish aggregate evidence only.

## Bounded approval sequence, files and acceptance gates

1. **Task 2.7A: frozen spatial feature adapter only.** Proposed files:
   `src/models/retfound_spatial.py`, `tests/test_retfound_spatial.py`, and
   `docs/RETFOUND_SEGMENTATION.md`. Reuse verified checkpoint loading without
   changing `FrozenRETFoundEncoder`. Implement normalized patch-grid extraction
   at native 224 first; then explicitly approved 512 positional adaptation.
   Verify shape/order, finite values, checkpoint coverage, no extra pretrained
   parameters, frozen/eval/no-grad behavior, wrong inputs, CLS exclusion and
   unchanged original global outputs. No decoder, training or medical upload.
2. **Task 2.7B: minimal decoder and segmentation input adapter.** Proposed files:
   `src/models/retfound_segmentation.py`, a separate segmentation preprocessing
   adapter, synthetic decoder/geometry tests and an explicit run configuration.
   Reuse `src/training/losses.py`, metrics and expert-aware dataset logic. Test
   odd/empty/invalid masks, positional-grid mapping, inverse overlays, two-channel
   logits, independent loss arithmetic, decoder-only gradients, batch invariance
   where applicable, and partition rejection before decoding. No real training.
3. **Task 2.7C: separately approved GPU synthetic benchmark and bounded training
   smoke.** First use synthetic rings/discs only, batch one at 512, at most 20
   optimizer steps, one decoder and frozen backbone. Require finite gradients,
   changed decoder weights, unchanged backbone hashes, deterministic checkpoint
   resume and measured memory/time. Then, only after data-processing permissions
   and explicit training approval, use at most eight development training eyes
   and four distinct-patient development validation eyes from approved inner roles,
   at most 20 updates or 10 minutes, whichever occurs first. Save local/private
   overlays, expert-separated losses/metrics and aggregate timings. This smoke
   verifies the training path, not generalization; a loss decrease alone is not
   evidence of correctness or clinical performance.
4. **Controlled experiment proposal after smoke review.** Benchmark outer fold 0
   first, using an inner selection role inside its training folds. Proposed initial
   pilot budget: one predeclared seed, frozen encoder, one configuration, at most
   20 epochs and two GPU hours; stop at the first cap and report incomplete work.
   Compare U-Net on the same patient roles and target/loss/geometry protocol,
   reporting both optimization steps and wall time. Obtain approval before folds
   1–4, extra seeds, hyperparameter/resolution ablations or any encoder fine-tuning.
   Estimate each larger job from measured seconds/step, batches/epoch, epochs,
   folds and seeds, plus validation/checkpoint overhead. Save OOF outputs only
   under verified isolation; report all failures and uncertainty. No held-out
   evaluation is implied by a development training approval.

The immediate next approval requested is Task 2.7A, not the entire staged program.
No files named in this proposal have been implemented. Research efficacy,
resolution adequacy, GPU feasibility and cloud permissions remain open questions.
