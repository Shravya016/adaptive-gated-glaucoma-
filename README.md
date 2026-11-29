# Adaptive gated fusion for calibrated glaucoma screening

M.Tech research prototype. The approved design is a screening-support method
that keeps a frozen fundus encoder and an optic-disc/cup segmentation branch
separate, then lets segmentation uncertainty control how much the anatomical
biomarkers contribute. It is not a clinically validated diagnostic device.

The design summary is `docs/ARCHITECTURE.md`. What has actually been checked
is `docs/PROGRESS.md`. Dataset facts measured from files are `docs/DATASETS.md`.

## Current state

Phase 1, dataset acquisition and exploration, is in progress. No model has
been trained, and no data split has been created.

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

PAPILA is the dataset of Kovalyk et al., *Scientific Data* 9, 291 (2022),
<https://doi.org/10.1038/s41597-022-01388-1>. The copy used here identifies
itself as PAPILAv1.1 in its own README.

PAPILA images, clinical sheets, and contour files are not part of this
repository. Pass the extracted dataset directory at runtime.

## Checks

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
