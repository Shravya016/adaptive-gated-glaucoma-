# RETFound preprocessing: Task 2.6A Part 1

Approved and implemented 2026-12-02. Implementation and automated verification
are complete. Six local PAPILA comparisons were inspected by the assistant;
the user accepted all six on 2026-12-02. Part 1 is complete. No encoder or weights were
loaded and no training or performance evaluation was performed.

## Pipeline and API

`src/data/retfound_preprocess.py::preprocess_retfound` accepts a file path
(`str` or `pathlib.Path`), a PIL image whose decoded mode is exactly `RGB`, or
a NumPy array. Arrays must be `uint8`, nonempty, shape `(H,W,3)`, and accompanied
by an explicit `color_order="RGB"` or `"BGR"`. BGR reverses the channel axis
before any spatial transform. Paths and PIL images do not accept `color_order`:
their RGB mode determines the interpretation. No grayscale, palette, RGBA,
float, signed-integer, boolean, tensor or already-normalized input is converted
silently. Float inputs containing NaN/Inf are rejected by the dtype check.
Missing and corrupt files raise `RetFoundPreprocessError` with a clear message.

RGB PNG, JPEG, BMP and TIFF file handling was tested. Other formats supported
by Pillow may work if they decode as RGB, but are not verified here. JPEG is
lossy; path/PIL equivalence is compared against the same decoded pixels, not
the pre-encoding source. No EXIF orientation correction, color-profile
conversion, alpha compositing, or automatic grayscale conversion is performed.
Caller-supplied RGB must already have the intended orientation/color space.

1. Decode and validate RGB; copy without changing the source file/image/array.
2. For original width `W`, height `H`, set `S=max(W,H)`. Create an `S x S`
   uint8 RGB black canvas and paste every original pixel without cropping.
3. `left=floor((S-W)/2)`, `right=S-W-left`, `top=floor((S-H)/2)`,
   `bottom=S-H-top`. An odd extra pixel is always on the right or bottom.
4. Resize the square canvas directly to 224 x 224 with
   `PIL.Image.Resampling.BICUBIC`. Both axes have the same scale `224/S`.
5. Convert to float32, divide by 255, and normalize each channel:

   `z[c] = (pixel[c]/255 - mean[c]) / std[c]`

   Mean = `(0.485, 0.456, 0.406)`; standard deviation = `(0.229, 0.224, 0.225)`.
6. Return a contiguous CPU `torch.float32` tensor `[3,224,224]` without
   gradients. `torch.stack` produces `[B,3,224,224]`; the preprocessor itself
   neither adds a batch axis nor runs a model.

Normalization does not leave the tensor in [0,1]. RGB black becomes approximately
`(-2.117904,-2.035714,-1.804444)`. Black padding is applied before normalization,
not inserted as normalized zeros. Pillow's uint8 RGB resize output stays in
0–255; no separate post-normalization clamp is applied to model inputs.
No CLAHE, sharpening, field detection, crop, horizontal flip or other augmentation
is offered. The fixed config rejects alternative sizes/normalization constants.

```python
from data.retfound_preprocess import preprocess_retfound
tensor = preprocess_retfound(image_path)
tensor_from_rgb = preprocess_retfound(rgb_uint8, color_order="RGB")
record = preprocess_retfound(pil_rgb, clinical_laterality="OD", return_metadata=True)
batch = torch.stack([tensor, tensor_from_rgb])
```

`return_metadata=True` retains the draft's result-record pattern: `.image` is
now the normalized tensor, `.mapping` records source size and all four padding
widths, and clinical/augmented laterality remain equal (OD, OS, or unknown).
The default return changed from the unused draft's record to the requested
tensor. No existing callers of the draft were found. The legacy-named
`to_nchw_tensor` helper now actually returns a CHW PyTorch tensor from finite
normalized HWC float32; its name does not imply a batch dimension.

## Inverse geometry and independent checks

Coordinates denote pixel centers. With `s=224/S`, a source point maps to
`u=(x+left+0.5)*s-0.5`, `v=(y+top+0.5)*s-0.5`. The inverse is
`x=(u+0.5)/s-0.5-left`, `y=(v+0.5)/s-0.5-top`. Coordinates in padding can map
outside the original image; they are not clamped or presented as retinal pixels.
The map is geometrically invertible; interpolation and quantization are not.

Independent expected examples exercised by the tests:

- Constant RGB `(255,128,0)` at 224 square gives
  `((1-.485)/.229, (128/255-.456)/.224, -.406/.225)` in every output pixel,
  checked to absolute tolerance `3e-7`.
- An 8 x 4 image receives two black rows on top and bottom; scale is 28.
  Source center `(0,0)` maps to `(13.5,69.5)` and returns exactly to `(0,0)`.
- A 224 x 111 image receives 56 rows above and 57 below. At this identity
  resize, all original pixels and four colored boundary strips are checked
  against a manually placed expected canvas. Transposed, even and square
  cases are also checked.
- A hand-built striped padded canvas is independently resized with Pillow
  bicubic. Its expected pixels match; bilinear pixels differ. This verifies
  interpolation selection, not an independent reimplementation of bicubic.

## Scientific rationale and reference deviation

The user's approved full-frame policy avoids disc/retinal anatomy being removed
by a center crop or imperfect field detector. It preserves the full rectangular
source coverage and aspect ratio. It cannot restore anatomy already outside
the original photograph, or preserve small details lost at 224 resolution.
It is a methodological choice, not a demonstrated improvement in screening.

Official reference code, inspected 2026-12-02, uses for evaluation at input size
224: bicubic resize with size 256, center crop to 224, tensor conversion and
ImageNet normalization. Its resize takes a scalar size (the shorter edge),
so the subsequent square crop discards peripheral content. Our deliberate
deviation is **square padding of the full source followed by direct 224 resize**.
Training augmentation in the official code is not used for this frozen input.

References:

- [Official RETFound evaluation transform, util/datasets.py](https://raw.githubusercontent.com/rmaphoh/RETFound_MAE/main/util/datasets.py),
  `build_transform`, evaluation branch (lines 48–57 when inspected).
  This is a moving main-branch reference; pin the model/code revision before
  any future experiment.
- [Author-posted original transform, v1.0 source listing](https://huggingface.co/open-eye/RETFound_MAE/blob/main/util/datasets.py),
  same resize/center-crop evaluation convention.
- Zhou et al., *A foundation model for generalizable disease detection from
  retinal images*, Nature 622, 156–163 (2023),
  [DOI 10.1038/s41586-023-06555-x](https://doi.org/10.1038/s41586-023-06555-x).
  The code is the preprocessing specification used for this comparison; the
  article page was inaccessible in this session and was not independently
  reread. [Official repository](https://github.com/rmaphoh/RETFound) identifies
  the Nature RETFound model and links the publication.

Potential limitations include black-border distribution shift, retention of
unwanted source borders/text, bicubic smoothing and edge ringing, uint8 resize
quantization, and reduced effective retinal resolution. For a wide image the
retinal content occupies fewer than 224 rows. Determinism is verified within
the current Pillow/NumPy/PyTorch environment, not promised bit-for-bit across
future library versions. No dataset-derived normalization statistics are fit.

## Planned sensitivity experiment — not executed

After separate model/experiment approval, compare (A) this full-frame padding
with (B) the official 256-short-edge resize / 224-center-crop baseline. Use the
same authenticated frozen fundus checkpoint and explicit pooling, patient folds,
seeds, downstream classifier budget, and development-only selection protocol.
Keep the segmentation branch fixed to isolate encoder preprocessing. Tag feature
caches by image, checkpoint hash, transform/version and degradation parameters.
Compare representation changes and paired development AUROC/AUPRC, sensitivity
and calibration metrics with patient-level uncertainty intervals; inspect
peripheral coverage and effective disc resolution. Report negative results.
Choose neither transform nor thresholds on calibration/final-test data. Final
evaluation follows only after freezing selection; no performance advantage is
claimed now. Do not fit the classifier on in-fold segmentation features.

## Executed verification and reproducibility

Existing Windows environment: Python 3.11.5, NumPy 2.4.6, Pillow 13.0.0,
PyTorch 2.15.0+cpu. No dependency changed. Commands from repository root:

```powershell
.\.venv\Scripts\python.exe -B -m unittest tests.test_retfound_preprocess -v
# Set PAPILA_ROOT to the existing dataset root in the current shell.
.\.venv\Scripts\python.exe -B scripts/verify_retfound_preprocessing.py
```

Actual dedicated output: `Ran 16 tests in 0.517s`, `OK`.
Passed 16, failures 0, errors 0, skipped 0, excluded 0. Coverage includes all
requested validation cases, deterministic output, RGB/BGR equivalence, file/PIL
consistency, batch stacking, normalization, boundaries and geometry.

Existing audit-safe regression output: `77 selected; 17 excluded`,
`Ran 77 tests in 3.767s`, `OK`; passed 77, failures 0, errors 0, skipped 0.
The 17 exclusions match the migration audit: 13 real-data tests (including
full scans and Chaksu-dependent checks) and four optimizer/checkpoint-writing
tests. The new 16 tests were run separately, not counted again as regressions.
For the exact selection see the migration command in `PROJECT_STATUS.md`,
filtering out module `test_retfound_preprocess` before selecting old tests.

The supplied PAPILA root's `FundusImages`, `ClinicalData` and
`ExpertsSegmentations` directories were verified. Six existing development-only
eyes were selected from the frozen split CSV, covering both lateralities and
three diagnoses. Original files were only read. No clinical sheets were opened.
No names, diagnoses, patient IDs, source paths or image IDs are printed on the
figures. Original images still require local/private handling.

Outputs under the gitignored `outputs/retfound_preprocessing_check/`:
`preview_01.png` through `preview_06.png`, and `visual_report.json` (aggregate
selection description, shape, finite checks, geometry and runtime versions).
For visualization only, normalized values are reversed by `z*std+mean`, then
clamped to [0,1]. Display magnification uses nearest-neighbour on the 224 raster.

Assistant inspection of all six comparisons found the same retinal field
coverage, visible optic disc and surrounding vessels, with added top/bottom
padding and no additional anatomical cropping apparent. Some source photographs
already meet the top/bottom frame boundary; the method does not recover that
missing anatomy. Fine detail is visibly reduced. This is a limited sample
inspection, not a full-dataset or clinical validation. **The user accepted all
six previews on 2026-12-02**, confirming no apparent additional cropping,
preserved disc/major vessels and aspect ratio, correct black padding, expected
fine-detail loss and no apparent channel-order reversal. The local report's
review status was updated to record this acceptance; reproducible generation
still defaults new reports to pending review.

The original draft is backed up locally as `original_draft.py.txt` in the same
ignored directory. ImageNet constants, the named entry point, the result/config
concepts, explicit laterality and inverse-mapping capability were preserved.
Field cropping, shared segmentation helpers, area/bilinear resize, augmentation
and HWC NumPy default output were replaced because they contradicted this approval.

Final regression protection: SHA-256 checks of all 32 existing tracked source/test
files found zero changes. `git check-ignore -v` matched all six previews and the
JSON report to `.gitignore:274` (`outputs/`); `git ls-files outputs` was empty.

## Completion boundary

Part 1 implementation, mandatory automated checks and user visual acceptance
are complete. No encoder, checkpoint loading, additional dataset, training,
dependency install, commit or push occurred in Part 1. The user subsequently
approved Part 2 (frozen RETFound encoder integration); see `RETFOUND_ENCODER.md`
for the completed integration and its historical prerequisite findings.
Preprocessing limitations and the planned sensitivity
experiment remain unchanged.
