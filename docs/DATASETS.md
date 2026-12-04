# Datasets

## 2026-12-04 — bounded RETFound registration verification

Task 2.7C accessed exactly six explicitly selected PAPILA classifier-development
eyes from three paired patients after frozen split/role/fold validation. Four
expert masks per eye stayed separate. Independent nearest-neighbor registration
and local visual review passed; no vanished masks or held-out image access.
The same selection was decoded twice to verify a plotting-memory improvement,
not expanded. All identifiers, annotations and figures remain local/Git-ignored.
Aggregate resampling evidence is in RETFOUND_GEOMETRY.md. No model training,
new acquisition, split change or cloud transfer; licensing/processing permissions
for any future cloud experiment remain unresolved.

Full development extraction, 2026-12-04: after explicit user approval, all 230
PAPILA classifier-development eyes from 115 patients were read locally using
the unchanged frozen split. Five compatible entries were reused and 225 created.
Independent audit confirmed 230 distinct input-byte/pixel fingerprints and full
fold coverage; full resume revalidated these same inputs with zero model calls.
No calibration, threshold, final-test, segmentation-only or auxiliary image was
accessed. Identities, image hashes and embeddings remain local and ignored;
only aggregate counts/evidence are public. No new dataset or cloud transfer.
See `RETFOUND_FULL_EXTRACTION.md` for the observed results and remaining
near-duplicate/cross-partition overlap limitations.

Task 2.6C, 2026-12-04: frozen metadata revalidated 230 PAPILA classifier-development
eyes from 115 patients; patient counts by folds 0–4 were 24,24,23,22,22. Exactly
five permitted eyes (three patients, folds 1/2/4) were selected in image-ID order
for CPU batching verification. No split was modified or dataset acquired. No
held-out, segmentation-only or auxiliary image was opened. All generated vectors,
patient identities and image hashes remain local and ignored. Full development
extraction has not run; see `RETFOUND_SCALABLE_CACHE.md` for aggregate evidence.

Task 2.6B, 2026-12-04: exactly three explicitly selected existing PAPILA
classifier-development eyes were read for local caching and direct comparison.
The frozen assignment digest and patient/fold consistency were validated before
image access. No held-out, segmentation-only or auxiliary image was opened, no
dataset was downloaded, and no split was modified. Cached vectors, image-level
fingerprints and patient records stay Git-ignored. See `RETFOUND_CACHE.md`.

Task 2.6A Part 2 check, 2026-12-02: exactly three existing PAPILA
classifier-development eyes (first three by image ID in the frozen split file)
were used for frozen-encoder inference. No dataset was downloaded or modified;
no calibration, threshold-selection or final-test data were read. No raw images
or embeddings were saved by this check. Aggregate results and the split digest
are documented in `RETFOUND_ENCODER.md`; this is not a diagnostic evaluation.

Update, 2026-12-02: the existing PAPILAv1.1 root was supplied by the user for
Task 2.6A Part 1. Its three expected directories were verified, and six
development-only RGB photographs were read for RETFound preprocessing previews.
No dataset was downloaded, extracted or changed. Comparisons are local and
gitignored under `outputs/retfound_preprocessing_check/`; all six were accepted
by the user on 2026-12-02. See `RETFOUND_PREPROCESSING.md`. Later split records below supersede
the initial no-split statement retained in this historical exploration record.

This file records only what has been checked. PAPILA was the first dataset.
At initial exploration no splits existed; Task 1.8 subsequently froze the
patient partitions described below. Those partitions remain unchanged.

## PAPILA

### Citation

Kovalyk, O., Morales-Sánchez, J., Verdú-Monedero, R., Sellés-Navarro, I.,
Palazón-Cabanes, A., and Sancho-Gómez, J.-L. PAPILA: Dataset with fundus
images and clinical data of both eyes of the same patient for glaucoma
assessment. *Scientific Data* 9, 291 (2022).
<https://doi.org/10.1038/s41597-022-01388-1>

The figshare deposit asks readers to cite that article rather than the
deposit alone. Deposit: <https://doi.org/10.6084/m9.figshare.14798004>.
The article cites version 1 of the deposit,
<https://doi.org/10.6084/m9.figshare.14798004.v1>.

An author correction published on 17 April 2024
(<https://doi.org/10.1038/s41597-024-03175-6>) changes the funding sentence
in the acknowledgements. It does not change the image counts or the
diagnosis table.

### Version of the local copy

The extracted folder's `README.md` titles the copy **PAPILAv1.1**. The
figshare record also has a Version 2, posted on 6 May 2022
(<https://doi.org/10.6084/m9.figshare.14798004.v2>). The local files were
not hashed against either figshare zip, so this document does not claim
that PAPILAv1.1 is the same byte archive as figshare v1 or v2. The counts
below were measured on the extracted PAPILAv1.1 tree.

### How to obtain it

1. Read the Scientific Data article and the figshare record, including the
   licence line on figshare.
2. Download the archive from <https://doi.org/10.6084/m9.figshare.14798004>.
   The article points at version 1. The figshare item page also offers
   version 2. Keep a note of which file you downloaded.
3. Extract it. The loader root is the directory that directly contains
   `FundusImages`, `ClinicalData`, and `ExpertsSegmentations`.
4. Pass that directory as `--dataset-root` or as the `PAPILA_ROOT`
   environment variable. Do not commit the photographs, workbooks, or
   contour files.

The figshare v1 page lists a zip of 563.48 MB. The extracted PAPILAv1.1
tree measured here is 618,217,486 bytes (589.58 MiB). A zip is smaller
than the extracted tree, so those two numbers can both be true. They are
not a checksum match.

### Licence and use

Two different licences apply, and they are not interchangeable.

| Item | Licence | How it was checked |
|---|---|---|
| Scientific Data article, including the 2024 correction | Creative Commons Attribution 4.0 | Stated on the article pages (PMC text for the original article; correction page states CC BY 4.0) |
| Figshare dataset deposit | GPL 3.0+ | Stated on the public figshare item and on the version-1 file page, and repeated by the Universidad Politécnica de Cartagena catalogue entry for this deposit. Checked 29 November 2026. A direct download of the figshare HTML from this session returned HTTP 403, and the extracted folder has no licence file |

The local `README.md` does not state a licence. Until a licence file is
present inside a given download, the figshare statement is the record of
the dataset licence. This repository does not redistribute PAPILA images
or clinical tables. Cite Kovalyk et al. (2022) when the data are used.
The paper's usage notes describe the release as a research resource for
glaucoma assessment, optic-disc and optic-cup segmentation, and related
method work. It is not a clinically validated diagnostic device.

### Verified contents

Measured with the project loader and, before that, with a read-only
inspection. Both agree.

| Item | Count |
|---|---:|
| Patients | 244 |
| Fundus images | 488 JPEG, one per eye |
| Right eyes (`OD`) | 244 |
| Left eyes (`OS`) | 244 |
| Resolution | 2576 × 1934 for every fundus image |
| Colour mode | RGB |
| Canonical contour files | 1,952 |
| Contours per eye | 4: disc and cup, from expert 1 and expert 2 |

`OD` means right eye and `OS` means left eye, as defined in the paper.
Patient numbers run from 2 to 293 and are not the consecutive range
1…244. There are 48 unused numbers in between. Image names look like
`RET002OD.jpg`.

Class counts are per eye. They match Table 4 of the paper, whose total
row is right eye then left eye:

| Class | Code | Right | Left | Eyes |
|---|---:|---:|---:|---:|
| Healthy | 0 | 170 | 163 | 333 |
| Glaucoma | 1 | 40 | 47 | 87 |
| Suspect | 2 | 34 | 34 | 68 |

Table 1's "155 glaucoma or suspect" is 87 + 68. Seven patients do not
have the same code in both eyes. In all seven, the right eye is healthy
and the left eye is glaucoma. A patient-level label would hide that.
Suspect is not mapped to healthy or glaucoma.

Gender on the sheets is 93 male (code 0) and 151 female (code 1), the
same value on both eyes. That matches Table 4's gender totals: 186 male
eyes and 302 female eyes.

### Annotation structure

There are no optic-disc or optic-cup mask images.

Each canonical contour is a text file
`RET<id><OD or OS>_<disc or cup>_<exp1 or exp2>.txt`. Each line is one
point. Column 0 is x and column 1 is y, in the original photograph's
pixel coordinates. The publisher's `HelpCode/utils.py` uses that order
when it calls `skimage.draw.polygon`. This repository uses that same call,
as described under Binary masks below.

Checked on the 1,952 canonical files:

- every file is an N×2 numeric array
- point counts range from 5 to 75 (median 16)
- no coordinate is non-finite
- no coordinate falls outside `[0, 2576) × [0, 1934)`
- none of the files repeats the first point at the end

The x-then-y column order follows the publisher's code. It was visually
accepted on three contour figures: `RET002OD`, `RET004OD`, and `RET027OD`.
That check does not cover the other 485 eyes.

`ImagesWithContours` contains 488 JPEG files named
`Opht_cont_` plus the fundus filename, at the same 2576 × 1934 resolution.
They are the publisher's drawings of both experts. They are not original
photographs and they are not masks. The visualization script shows one
beside our polyline drawing. That comparison is qualitative.

### Clinical sheets

`ClinicalData/patient_data_od.xlsx` and `patient_data_os.xlsx` each have
244 patient rows. The first three rows are not patients: two header rows,
then a row whose first cell is the text `ID`. Diagnosis is column 4 of
the sheet (index 3). Patient ids look like `#002`.

Columns after that header correction:

`patient_id`, `Age`, `Gender`, `Diagnosis`, `dioptre_1`, `dioptre_2`,
`astigmatism`, `Phakic/Pseudophakic`, `Pneumatic`, `Perkins`,
`Pachymetry`, `Axial_Length`, `VF_MD`.

The paper describes refractive error and intraocular pressure as one field
each. The workbook stores three refractive columns and two IOP methods
(Pneumatic and Perkins). The paper says a refractive error can be sphere,
cylinder, and axis. The column titles do not say which of `dioptre_1`,
`dioptre_2`, and `astigmatism` is which, so that mapping is not verified.
The current loader reads the patient id and the diagnosis only.

The paper says `Phakic/Pseudophakic` is 1 when the lens has been removed
and 0 when it remains. The sheets contain 0, 1, and blanks. The meaning
was not re-derived here.

### Inconsistencies with the paper

Headline counts, resolution, and Table 4's eye-wise diagnosis totals
match. The following do not match the paper's text exactly.

Table 5 lists patients with missing clinical values. On this copy, those
published ids are missing the stated field, and these further blanks are
present:

| Field | Extra or different relative to Table 5 |
|---|---|
| Pachymetry | Also blank for patient 7, both eyes (7 eyes per sheet, not 6) |
| Axial length | Also blank for patient 9. Patient 64 is blank on the right eye, as the table says, but the left eye has a value |
| Intraocular pressure | Both methods blank for patients 213 and 218. The right eye of patient 157 is also blank for both methods. The left eye matches Table 5 |
| Refractive error | All three columns blank for patient 213 and also for patient 72, both eyes. Fifteen eyes in each sheet are missing at least one of the three components |
| Visual-field mean defect | Present for every glaucoma eye and every suspect eye. Missing for 162 of 170 healthy right eyes and 162 of 163 healthy left eyes, so 8 healthy right eyes and 1 healthy left eye still have a value |

The paper says the mean-defect test was retrieved only for glaucoma
patients. This copy also has it for every suspect eye and for a few
healthy eyes.

Perkins IOP is blank for 180 of 244 eyes in each sheet. That is a second
measurement method, not by itself a missing IOP. Pneumatic IOP is blank
for 47 right eyes and 45 left eyes.

Eleven extra contour files are macOS Finder copies, named with a space
and `2` before `.txt`:

- `RET062OD_cup_exp2 2.txt`
- `RET073OS_cup_exp2 2.txt`
- `RET127OS_cup_exp2 2.txt`
- `RET129OS_cup_exp2 2.txt`
- `RET143OS_cup_exp2 2.txt`
- `RET160OD_cup_exp2 2.txt`
- `RET168OD_cup_exp2 2.txt`
- `RET172OS_cup_exp2 2.txt`
- `RET191OD_cup_exp2 2.txt`
- `RET276OD_cup_exp2 2.txt`
- `RET292OS_cup_exp1 2.txt`

On inspection, each copy had the same coordinates as its canonical twin
(maximum absolute difference 0) but not the same bytes. The loader ignores
a file only when the name matches that pattern. It does not read the copy,
and it does not substitute the copy when the canonical file is absent.
The paper's count of 1,952 contour files is the canonical count.

`HelpCode/kfold` contains the authors' cross-validation index workbooks.
They are not this project's splits, and they have not been adopted.

### Contour figures

Three right-eye contour figures were inspected and accepted: `RET002OD`
(suspect), `RET004OD` (glaucoma), and `RET027OD` (healthy). On those
samples both experts' polylines sit on the optic nerve head and agree
qualitatively with the publisher's `Opht_cont_` panels. That acceptance
covers those three photographs, not every eye in the dataset.

### Binary masks

`src/data/mask_utils.py` fills each canonical contour with scikit-image
0.26:

```text
rows, columns = skimage.draw.polygon(points[:, 1], points[:, 0], shape=(height, width))
mask[rows, columns] = 1
```

Column 0 is x and column 1 is y. The mask shape is `(height, width)`,
here `(1934, 2576)`, dtype `uint8`, values 0 and 1. Vertices are not
rounded. An integer pixel coordinate is filled when scikit-image's
even-odd test says it is inside the polygon or on its boundary. The
stored contour is left open; the polygon routine already closes the last
edge. Passing `shape` clips the result to the image. The publisher's
helper omits `shape`. On these contours the coordinates are inside the
photograph, and one direct comparison (`RET002OD` cup, expert 1) matched
the same call.

Expert 1 and expert 2 are stored separately. No consensus mask is built.
A cup pixel outside that expert's disc is counted and left in the cup mask.

Hand-counted synthetic polygons, confirmed by the tests:

| Polygon in (x, y) | Pixels set to 1 | Area |
|---|---|---:|
| (2, 2), (5, 2), (5, 4), (2, 4) | rows 2–4, columns 2–5 | 12 |
| (1.2, 1.2) to (3.8, 3.2) | (2, 2), (3, 2), (2, 3), (3, 3) only | 4 |
| (1, 1), (6, 1), (6, 2), (1, 2) | rows 1–2, columns 1–6; `mask[1, 6] = 1`, `mask[6, 1] = 0` | 12 |

The fractional case shows that 1.2 does not turn on pixel 1 and 3.8 does
not turn on pixel 4.

The dataset citation is Kovalyk et al., *Scientific Data* 9, 291 (2022),
<https://doi.org/10.1038/s41597-022-01388-1>. The local README identifies
the extracted tree as PAPILAv1.1. Rasterization used scikit-image 0.26.0
(`skimage.draw.polygon`). The library paper is van der Walt et al.,
*PeerJ* 2, e453 (2014), <https://doi.org/10.7717/peerj.453>.

The first full pass took 117.58 seconds. A second pass, which wrote the
tables below, took 88.67 seconds and reproduced the same counts, areas,
Dice summaries, containment cases, and self-intersections. The masks were
not written to disk. Saving all 1,952 masks as uncompressed 8-bit images
would be 9,724,832,768 bytes (about 9.06 GiB). The measured numbers are
in `results/metrics/papila_inter_expert_masks_summary.json` and
`results/metrics/papila_inter_expert_masks.csv`. The CSV has one row per
public image id, with mask area and Dice only. It has no age, sex,
pressure, or file path.

| Check | Result |
|---|---|
| Eyes | 488 |
| Masks | 1,952 |
| Empty masks | 0 |
| Masks that failed to rasterize | 0 |
| Self-intersecting contours | 4 |
| Expert masks with any cup pixel outside the disc | 2 |
| Cup pixels outside the disc | 283 |

Self-intersections, reported and not repaired: `RET199OS` disc expert 1,
`RET205OS` cup expert 1, `RET236OD` cup expert 2, `RET291OS` cup expert 1.
The detector flags a proper crossing or a collinear overlap of two
non-adjacent edges. A touch that does not cross is not flagged.

Cup outside the same expert's disc, not clipped: `RET044OD` expert 1,
28 pixels; `RET119OD` expert 1, 255 pixels.

Mask area in pixels (minimum, median, mean, maximum):

| Mask | Minimum | Median | Mean | Maximum |
|---|---:|---:|---:|---:|
| Disc, expert 1 | 81,942 | 170,529 | 172,901.7 | 308,074 |
| Disc, expert 2 | 73,124 | 156,440 | 157,270.3 | 262,315 |
| Cup, expert 1 | 1,348 | 22,348 | 26,660.4 | 135,933 |
| Cup, expert 2 | 1,387 | 19,328 | 25,188.0 | 132,826 |

Dice between experts, \(D=2|A\cap B|/(|A|+|B|)\), was defined for all
488 eyes. Disc: minimum 0.7797, median 0.9423, mean 0.9351, maximum
0.9868. One disc is below the paper's 0.8 annotation threshold. Cup:
minimum 0.1928, median 0.8362, mean 0.8231, maximum 0.9710. Twenty-five
cups are below the paper's 0.7 threshold. The paper allows that exception
for very small cups. These numbers describe expert disagreement. They are
not a statement that the rasterizer failed.

Six mask figures, one right eye and one left eye for each class, were
inspected and accepted: `RET027OD` and `RET028OS` (healthy), `RET004OD`
and `RET004OS` (glaucoma), and `RET002OD` and `RET002OS` (suspect). The
preview images stay outside this repository. The per-eye CSV is produced
locally and is not committed. The committed numerical record is the JSON
summary and the aggregate figures.

### Known limitations

- The x, y order and the filled masks were accepted on the sampled
  figures listed above, not on all 488 eyes.
- Labels belong to an eye. Seven patients are not one class.
- Suspect remains code 2.
- Patient ids are not consecutive.
- Other clinical columns are not returned by the current loader. Blank
  cells must not later be treated as zeros.
- `dioptre_1`, `dioptre_2`, and `astigmatism` are not yet tied to sphere,
  cylinder, and axis.
- The local bundle was not byte-matched to a figshare version.
- The image-level split assignment is written under `results/local/` and is gitignored. The unified manifest does not add a dataset.
It only indexes PAPILA and Chákṣu: 1,833 rows, of which 1,826 are candidate
unique image contents before leakage checks and quality filtering.
Eligibility is not training inclusion. The seeded assignment keeps 50
PAPILA patients locked for final test and excludes them, with the
calibration and threshold patients, from segmentation and classifier
fitting. Image-level rows and split assignments stay in `results/local/`
and are gitignored. Aggregate counts are in
`results/metrics/unified_manifest_eligibility.json` and
`results/metrics/split_assignment_summary.json`.

### Segmentation preprocessing

The segmentation input is built in memory at 512 × 512 by default.
`src/data/preprocess.py` does not write resized copies and does not read
RETFound's input size. The crop is a retinal-field box from the
photograph. Six development previews, covering 33 mask representations,
were visually accepted. Their outside-repository report recorded zero
pixels outside the field and zero disappearing masks. That is not a count
over all 1,833 rows. Training should keep the per-mask report. A mask
that disappears is not filled back in, and a full-dataset scan is not
required to watch for it.

PAPILA still has four masks per eye. The U-Net baseline reads each eye
once and averages the loss against the two experts. It does not make two
copies of the photograph.
Chákṣu's proposed training target is STAPLE. Majority and median remain
separate. Preview figures and image-level reports stay outside Git.
Original Remidio photographs can contain identifying burned-in metadata.

### Loader and checks

`src/data/papila.py` reads one eye at a time. `scripts/visualize_papila_contours.py`
draws expert polylines for the first healthy eye, the first glaucoma eye,
and the first suspect eye in patient-id order, with the right eye before
the left eye. Figures are written outside this repository.

From the repository root, synthetic tests always run. The extracted-dataset
counts run when `PAPILA_ROOT` is set to the PAPILA root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```powershell
$env:PAPILA_ROOT = "<extracted PAPILA root>"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

```powershell
.\.venv\Scripts\python.exe scripts\visualize_papila_contours.py `
    --dataset-root "<extracted PAPILA root>" `
    --output-dir "<directory outside this repository>"
```

```powershell
.\.venv\Scripts\python.exe scripts\visualize_papila_masks.py `
    --dataset-root "<extracted PAPILA root>" `
    --output-dir "<directory outside this repository>"
```

## Chákṣu

### Citation and what this copy is

Kumar, J. R. H., Seelamantula, C. S., Gagan, J. H., Kamath, Y. S.,
Kuzhuppilly, N. I. R., Vivekanand, U., Gupta, P., and Patil, S. Chákṣu: A
glaucoma specific fundus image database. *Scientific Data* 10, 70 (2023).
<https://doi.org/10.1038/s41597-023-01943-4>

The paper's full image deposit is Figshare
<https://doi.org/10.6084/m9.figshare.20123135>. The files used here are the
smaller MedOtter/Chaksu Parquet mirror: nine files, 1,614,373,126 bytes.
The public dataset card states licence CC BY 4.0. These local files do not
contain a licence of their own. The card also says this mirror omits the
per-expert segmentation masks. That omission matches the columns present
in the Parquet files. The stated size of the omitted material was not
remeasured.

### Verified contents

| Item | Count |
|---|---:|
| Images | 1,345 unique ids |
| Train / test, as published | 1,009 / 336 |
| Bosch, all 1920 × 1440 | 145 (train 104, test 41) |
| Forus, all 2048 × 1536 | 126 (train 95, test 31) |
| Remidio, 2448 × 3264 | 1,073 |
| Remidio, 1969 × 2166 | 1 test image |
| `normal` | 1,157 |
| `glaucoma_suspect` | 188 |

The file strings are `NORMAL` and `GLAUCOMA SUSPECT`. The loader stores
`normal` and `glaucoma_suspect`. This is a five-expert vote about the
photograph. It is not a PAPILA diagnosis code and not a confirmed clinical
glaucoma label. Every stored majority matches at least three of the five
votes. All five experts agree on 786 images. Expert 2 marks suspect on 439
images and expert 5 on 115. That disagreement is between screening votes.
It is not a segmentation-uncertainty score, because this copy has no
per-expert disc or cup masks.

Camera totals match the paper, including the train and test counts for
each camera. One Remidio test image is 1969 × 2166 rather than 2448 × 3264.

### Masks

STAPLE, majority, and median disc and cup masks are present for every
image, plus a STAPLE label map. On all 1,345 images the label map contains
the values 0, 1, and 2, and every binary mask contains only 0 and 255.
Decoded mask shapes match the photographs. No disc or cup mask is empty.
STAPLE's binary disc matches label values greater than 0, and its binary
cup matches label value 2, on every pixel. Majority fusion has one mask
with one cup pixel outside the disc. Median and STAPLE have none. That
pixel was not removed.

One Bosch JPEG opened in memory was RGB, 1920 × 1440, and its masks were
PNG files of the same size.

### Patients, eyes, and duplicates

Laterality is unknown for all 1,345 rows. A patient group is stored for
60 Bosch images in 30 groups, and for nobody else. One of those groups
has an image on each side of the published split. Forus and Remidio ids
do not support a patient-level split. The published split is kept only
as `source_split`.

Screening labels are image votes. They are not confirmed clinical
glaucoma and they are not PAPILA diagnosis codes. Some Remidio photographs
contain burned-in text and eye markings (OD/OS). That is a privacy and
metadata-leakage concern: the pixels themselves can reveal laterality or
other identifying text even though the table has no laterality column.
Those photographs were not altered.

Seven Bosch pairs have identical JPEG bytes, and the same seven pairs
match after decoding. They were kept. The identifier pairs are not stored
in the aggregate JSON. None of the 488 PAPILA photographs has the same
file bytes.

### Loader

`src/data/chaksu.py` reads scalar columns first and decodes image or mask
bytes only when asked. Routine tests, with `CHAKSU_ROOT` set, check the
index and a few decoded images. They reuse
`results/metrics/chaksu_screening_summary.json` instead of decoding every
file again. The full scan is:

```powershell
.\.venv\Scripts\python.exe scripts\validate_chaksu.py `
    --dataset-root "<Chaksu parquet directory>" `
    --papila-root "<extracted PAPILA root>"
```

Preview figures are written outside the repository:

```powershell
$env:CHAKSU_ROOT = "<Chaksu parquet directory>"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts\visualize_chaksu_masks.py `
    --dataset-root $env:CHAKSU_ROOT `
    --output-dir "<directory outside this repository>"
```
