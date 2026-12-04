# Experiments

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
