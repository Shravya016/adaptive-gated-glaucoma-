# Experiments

## 2026-12-04 — retfound_geometry_synthetic_20261204 and six-eye visual check

Base commit `531ad06ed8e54423fbf011c06fdbe66810a076b6` plus recorded source digests.
244 selected CPU tests passed, no failures/errors/skips; same 17 exclusions.
24 geometry/selection tests independently verify padding, sampling, inverse
coordinates, small-structure loss and expert-loss compatibility. Seven new GPU
preparation tests use CPU small/mocked models and no optimizer updates.

Six explicitly selected development eyes from three paired patients, folds 0/1/2,
24 expert masks: zero independently indexed sampling mismatches or vanished
structures; all six figures reviewed locally. Original-coordinate round-trip
lost/added foreground 40,058/38,562, minimum Dice 0.939966. No model prediction.
Initial plot run 62.554114 s/4,401,266,688-byte peak retained. Same-eye repeat
after plotting-only memory change: 56.876636 s/754,679,808-byte peak; every local
per-eye geometry report identical. Exactly six unique eyes, two passes, 12 decodes.
Final local artifacts 9,349,997 bytes. See RETFOUND_GEOMETRY.md and aggregate JSON.

GPU environment inspection correctly failed requested CUDA (exit 1, unavailable)
without loading a model. Separate CPU U-Net CLI probe: seed 20261204, batch one,
224 input, no warmup, one eval-mode forward/backward, no optimizer; 0.958342 s,
loss 1.509063, 44 nonzero-gradient tensors, all parameter versions unchanged,
peak 591,773,696 bytes. This verifies the entry point, not GPU speed or learning.
No medical images used by the probe. RETFOUND_GPU_PREPARATION.md specifies the
unexecuted GPU environment, AMP boundary, pinned source and future approval gates.

## 2026-12-04 — retfound_segmentation_synthetic_checkpoint_20261204 / synthetic tests

Base `0fe88f3616332035ef0d8087e18a99974640c2f3` plus recorded Task 2.7B source
digests; CPU float32, four threads, seed 20261204. One generated RGB ramp/checkerboard
through unchanged approved preprocessing, one checkpoint hash/model construction.
Checkpoint identity/complete coverage passed. Normalized reference sequence versus
adapter tokens and every grid coordinate: max errors zero, atol=1e-6/rtol=1e-5.
Repeated maps/global CLS unchanged; frozen/eval/detached and storage checks passed.
Integrated random decoder output finite [1,2,224,224]; 126,978 trainable parameters.

Seven forwards, one integrated; total 14.092683 s, integrated 0.733228 s, peak
1,652,346,880 bytes, minimum available RAM 1,281,380,352 bytes. No guard trip.
Independent 20 decoder + 26 spatial + 93 regression + 17 encoder + 57 cache tests
passed; zero failures/errors/skips, 17 named exclusions; combined test peak
564,178,944 bytes. Gradient checks were synthetic only with no optimizer updates.
No medical images/labels, GPU or trained performance. Reports, exact exclusions,
geometry limitations and reproduction: RETFOUND_SEGMENTATION.md and the two
`results/metrics/retfound_segmentation_*.json` files. Both remain uncommitted.

## 2026-12-04 — retfound_spatial_synthetic_20261204 (Task 2.7A)

Base commit `0147e63c479c5eadb46e85b1ab035b19ba6900cf` plus uncommitted source
digests in `results/metrics/retfound_spatial_synthetic.json`. CPU float32, four
threads; synthetic tensors/mock backbones and a lightweight actual-timm patch/norm
fixture only. No medical image or real-checkpoint access/inference. Final-normalized
196 spatial tokens and 14x14 map ordering matched independent arithmetic. Global
mock CLS values 2/6 were unchanged; parent training, direct child toggles and
gradient attempts did not activate backbone training. No optimizer updates.

Initial 26 tests: 0.436 s, peak process working set 358,637,568 bytes. Repeat:
26 spatial 1.108 s, 93 regression 3.283 s, 17 encoder 0.188 s, 57 cache 28.233 s;
193 passed, zero failures/errors/skips, 17 explicit unchanged regression exclusions.
Combined peak 521,891,840 bytes. Local synthetic visual: patch indices 0–195,
corners 0/13/182/195; inspected, no medical data. See `RETFOUND_SPATIAL.md` for
formulae, exact reproduction, resource interpretation and unexecuted checks.
These results do not establish pretrained spatial/segmentation performance.

## 2026-12-04 — retfound_full_development_cpu_20261204

Explicitly authorized execution after Task 2.6C commit/push/remote verification
at `57fc5ae7c967ebf9c4fb2b2574b2b6146f9d8173`. Unchanged CPU float32, batch two,
four threads, seed 20261204, checkpoint/split/source/dependency provenance.
All 230 eligible development eyes from 115 patients processed in sorted order;
225 extracted and five reused. One model; 113 forwards. No training or held-out
pixel access. Cache operation 288.948484 s, load 4.693204 s, total script
307.327838 s; peak working set 1,718,755,328 bytes. System RAM briefly sampled
127.39 MiB available without sustained stop condition; no failures or repairs.

Independent audit: 230/230 finite float32[1024] vectors and checksums, complete
fold/patient/index/file correspondence, zero forbidden/missing/duplicate/corrupt
or unexpected entries. Full constructor-prohibited resume reused all 230 with
zero model construction/inference; cache time 28.776751 s, script 33.095773 s.
All entry files stayed identical. Final local cache/report storage 1,153,126 bytes.
Aggregate configuration, timing definitions and complete evidence:
`results/metrics/retfound_full_development.json`; commands and interpretation:
`RETFOUND_FULL_EXTRACTION.md`. New evidence remains uncommitted pending review.
This is extraction correctness evidence, not classification or clinical validity.

## 2026-12-04 — retfound_cache_cpu_five_20261204 (Task 2.6C verification)

Base commit `81b534036270811cac734ef4b1b8f40b528655f8` plus uncommitted source
digests recorded in `results/metrics/retfound_cache_scalable_smoke.json`.
Exactly five explicitly selected PAPILA development eyes, sorted by image ID;
CPU float32, four threads, seed 20261204, configured batch two. Full frozen
230-eye/115-patient and fold metadata validated before image access. One model,
cache batches [2,2,1], five direct batch-one comparisons. All comparisons passed
atol=1e-6/rtol=1e-5 (maximum absolute difference 5.7220458984375e-6; partial last
batch 0.0). Resume reused all five with zero encoder calls in 2.260849 s.

Total 54.758034 s; initial extraction 21.874703 s including load 5.799827 s;
direct verification 11.707481 s. Peak working set 1,723,416,576 bytes; cache
with report 30,238 bytes. Fresh schema v2; original v1 cache preserved, not
adopted. Final synthetic selections: 57 cache in 33.085 s, 93 regression in
4.311 s, 17 encoder in 0.421 s; all OK, no failures/errors/skips; 17 exact
regression exclusions retained. The new 230-row completion test uses entirely
synthetic inputs and a fake encoder. Source, tests, commands, resource estimates,
unexecuted checks and limitations: `RETFOUND_SCALABLE_CACHE.md`.
No full medical extraction, training, GPU, held-out pixels or clinical evaluation.

## 2026-12-04 — bounded cache-loader correction (verification only)

No model inference experiment was repeated. Twelve new synthetic malformed-file
tests and all approved prior selections passed (43 cache, 93 regression, 17
encoder). The three original smoke entries were validated with the corrected
loader and independent payload decoding. Resume on an isolated copy reused all
three with zero encoder construction/forward calls. Only those same three permitted
development images were revalidated; no held-out images were accessed.
`results/metrics/retfound_cache_correction.json` records the corrected source
digests, test exclusions and compatibility results. Original smoke evidence and
provenance remain unchanged. See `RETFOUND_CACHE_CORRECTION.md` for commands and
the distinction between storage compatibility and automatic version migration.

## 2026-12-04 — retfound_cache_cpu_smoke_20261204 (implementation check)

Task 2.6B, base commit `b408f4b015b819af6c79bc0be22ac0ec99ff5c91` plus
uncommitted computational sources identified by SHA-256. Exactly three explicitly
selected PAPILA classifier-development eyes; CPU float32, batch one, four threads,
seed 20261204, deterministic algorithms and one real frozen encoder instance.
Three cache extraction forwards and three direct comparisons passed; maximum
absolute difference 0.0 at rtol=1e-5/atol=1e-6. Resume made zero encoder calls.
No training or model selection occurred. Root configuration remained process-local.

Aggregate provenance, source/checkpoint/split digests, dependencies, timing,
memory and disk measurements are in `results/metrics/retfound_cache_smoke.json`.
Tests/exclusions are in `results/metrics/retfound_cache_tests.json`; exact contracts
and commands are in `RETFOUND_CACHE.md`. Private selections, patient IDs, content
fingerprints and embedding arrays stay ignored under `results/local/`.
Runtime was memory-constrained and overlapped some regression checks, so it is
not a controlled throughput benchmark. No classification or clinical result follows.

Finalization on 2026-12-04 repeated only the approved regression and dedicated
unit-test selections, plus checkpoint hash/CRC checks. No new inference or
training experiment was run. `RETFOUND_FINALIZATION.md` records these checks.
The complete original smoke report stays locally ignored; the public report
retains aggregates and provenance without ordered per-eye measurements.

## 2026-12-02 — retfound_cpu_smoke_20261202 (implementation check)

The official Nature CFP frozen encoder passed synthetic and three development-only
PAPILA image checks. This is a functional verification run, not a classification
experiment. Base commit a60810fcaa6af2ca73674dd1649aa952cf102dfb, with uncommitted
Task 2.6A code; tested source hashes, seed, split/checkpoint digests, dependency
versions, CPU/memory measurements and numerical results are recorded in
`results/metrics/retfound_encoder_smoke.json`. Reproduction and limitations:
`RETFOUND_ENCODER.md`. No training or model-performance experiment was run.

No segmentation model has been trained for a result. The notes below are
the procedure for a later run, not a completed experiment.

## Windows CPU

Local checks use Python 3.11.5 and the CPU wheel in `requirements-cpu.txt`.
That file is not a Kaggle install. The verified smoke command is:

```powershell
.\.venv\Scripts\python.exe scripts\train_unet.py `
    --papila-root "<extracted PAPILA root>" `
    --chaksu-root "<Chaksu parquet directory>" `
    --output-dir "results\local\unet_smoke"
```

On 29 November 2026 this ran one step on an untrained network, not an
epoch and not a performance evaluation. Data loading took 1.851 seconds
and compute took 8.009 seconds. The smoke loss was 1.692266. The 160,790
containment violations were counted on that untrained output. They are
not a trained segmentation result.
Repeat the unit checks with:

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_unet tests.test_segmentation_dataset -v
```

Twelve tests passed in 6.098 seconds when `PAPILA_ROOT` and `CHAKSU_ROOT`
were set. Without those variables the two-image shape test is skipped.

## Kaggle GPU

Medical images have not been uploaded. Permission for private third-party
processing has not been verified. The figshare deposit states GPL 3.0 or
later, but the extracted folder has no licence file and a direct licence
page request previously returned HTTP 403. The Chákṣu dataset card states
CC BY 4.0, and these local files have no licence of their own. Remidio
photographs can contain burned-in metadata. A Kaggle dataset of those
images, even a private one, would place medical images on a third-party
service. That upload waits for confirmation of the dataset terms and the
institutional rules.

### Synthetic compatibility benchmark

Date: 30 November 2026. The source archive was commit
`d52260a65723edf8e838ad29de952ea0c112814a`. No medical image was in that
archive. Kaggle supplied PyTorch 2.11.0+cu130. The machine had two Tesla
T4 GPUs, 14.56 GiB each. The benchmark used one GPU. It did not install
`requirements-cpu.txt`.

Nine U-Net tests passed in 1.234 seconds. The model had 1,948,322
parameters. Inputs were 512 × 512. The seed was `20261129`. Inputs were
synthetic random tensors and rectangular dummy masks, not fundus
photographs. An FP32 forward and backward pass succeeded. The timed run
used mixed precision with batch size 4. Five warm-up steps were excluded.
Ten steady-state steps averaged 0.163 seconds, about 24.6 images per
second. Peak allocated GPU memory was 2.11 GiB. The autocast output dtype
was `torch.float16`. The loss stayed finite.

A decline in that synthetic loss is not clinically meaningful learning
and is not segmentation performance. The targets were rectangles drawn
on random noise.

Fold 0, when real training is later approved, has 1,567 training images
and 48 validation images. The following durations were not measured.
They only multiply the synthetic step time by the number of steps at
batch size 4. A last incomplete batch is counted as a full step.
Data loading is not included.

| Pass | Steps | Unmeasured compute extrapolation |
|---|---:|---:|
| Training | 392 | 63.9 s |
| Validation | 12 | 2.0 s |

392 × 0.163 = 63.896 seconds. 12 × 0.163 = 1.956 seconds. The CPU smoke
on two real images spent 1.851 seconds loading and 8.009 seconds
computing, so a real epoch can be much slower than this GPU arithmetic.
Folds 1–4 have not been run. Checkpoints stay outside Git.
