# Experiments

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

Do not upload PAPILA or Chákṣu yet. Permission for private third-party
processing has not been verified. The figshare deposit states GPL 3.0 or
later, but the extracted folder has no licence file and a direct licence
page request previously returned HTTP 403. The Chákṣu dataset card states
CC BY 4.0, and these local files have no licence of their own. Remidio
photographs can contain burned-in metadata. A Kaggle dataset, even a
private one, would place medical images on a third-party service. Upload
waits for confirmation of the dataset terms and the institutional rules.

When that confirmation exists, the notebook should use the CUDA PyTorch
already installed on Kaggle. It must not install `requirements-cpu.txt`.
The first run is one batch. The second is a fixed number of Fold 0
batches, with data-loading time and compute time recorded separately,
plus peak GPU memory. Folds 1–4 wait for another approval. Checkpoints
stay outside Git.
