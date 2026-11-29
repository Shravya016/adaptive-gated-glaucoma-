"""Read-only loader for the PAPILA fundus dataset.

The dataset root is the directory that contains ``FundusImages``,
``ClinicalData``, and ``ExpertsSegmentations``. Pass that path in. This
module does not contain a machine-specific default path, and it does not
write into the dataset.

What one record represents
--------------------------
One record is one eye, not one patient. PAPILA stores a separate diagnosis
for the right eye (``OD``, oculus dexter) and the left eye (``OS``, oculus
sinister). The codes are the ones printed in the clinical sheets and in
Kovalyk et al., Scientific Data 9, 291 (2022), Table 4:

- 0 healthy
- 1 glaucoma
- 2 suspect

Suspect stays a third class. This loader does not collapse it into healthy
or glaucoma.

Contour geometry
----------------
Each expert annotation is a polyline of pixel coordinates, not a mask.
``HelpCode/utils.py`` in the dataset reads the text file with
``numpy.loadtxt`` and passes column 0 as x and column 1 as y
(``skimage.draw.polygon(rows=y, cols=x)``). The same column order is used
here. The published files do not repeat the first point at the end.
``closed_polyline`` returns a new array for drawing; it does not change the
stored contour and it does not fill a mask.

A point is inside the image when ``0 <= x < width`` and ``0 <= y < height``.
Width and height come from that eye's fundus file, not from an assumed
2576 x 1934 size.

Files that are not loaded
--------------------------
Finder-style copies named ``RET###OD_cup_exp1 2.txt`` (a space, then 2,
before the extension) are ignored. They are not a third expert. If the
canonical file is missing, the copy is not used as a substitute.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DIAGNOSIS_NAMES = {0: "healthy", 1: "glaucoma", 2: "suspect"}
LATERALITY_SIDE = {"OD": "right", "OS": "left"}
STRUCTURES = ("disc", "cup")
EXPERTS = ("exp1", "exp2")

_FUNDUS_NAME = re.compile(r"RET(\d+)(OD|OS)\.jpg\Z")
_CONTOUR_NAME = re.compile(r"RET(\d+)(OD|OS)_(disc|cup)_(exp1|exp2)\.txt\Z")
_DUPLICATE_CONTOUR_NAME = re.compile(
    r"RET(\d+)(OD|OS)_(disc|cup)_(exp1|exp2) 2\.txt\Z"
)
_IGNORED_FILE_NAMES = {".DS_Store"}

# Verified workbook layout. Rows 0 and 1 are headers. Row 2 is the index
# label "ID" and is not a patient. Patient rows start at row 3.
# Column 0 is the patient id ("#002"). Column 3 is Diagnosis.
_HEADER_ROWS = 3
_PATIENT_ID_COLUMN = 0
_DIAGNOSIS_COLUMN = 3
_CLINICAL_FILE = {"OD": "patient_data_od.xlsx", "OS": "patient_data_os.xlsx"}


class PapilaError(Exception):
    """A PAPILA file could not be read as the published format requires."""


class PapilaFilenameError(PapilaError):
    """A file name is not a canonical PAPILA fundus or contour name."""


class PapilaClinicalError(PapilaError):
    """A clinical workbook does not match the verified header layout."""


class PapilaContourError(PapilaError):
    """A contour file is missing, unreadable, or outside the image."""


class PapilaDatasetError(PapilaError):
    """Images, clinical rows, and contours do not join one-to-one."""


@dataclass(frozen=True)
class Contour:
    """One expert polyline for one structure of one eye.

    ``points`` has shape ``(N, 2)`` and is not writable. Column 0 is x and
    column 1 is y, in the original image coordinate system. The first point
    is not repeated at the end.
    """

    structure: str
    expert: str
    points: np.ndarray
    source_name: str


@dataclass(frozen=True)
class EyeRecord:
    """One fundus photograph and the annotations that belong to that eye."""

    patient_id: int
    laterality: str
    image_path: Path
    width: int
    height: int
    diagnosis_code: int
    contours: tuple[Contour, ...]

    @property
    def image_id(self) -> str:
        return f"RET{self.patient_id:03d}{self.laterality}"

    @property
    def diagnosis_name(self) -> str:
        return DIAGNOSIS_NAMES[self.diagnosis_code]

    @property
    def eye_side(self) -> str:
        return LATERALITY_SIDE[self.laterality]

    def contour(self, structure: str, expert: str) -> np.ndarray:
        """Return the stored polyline for this structure and expert.

        Expert 1 and expert 2 are separate arrays. This does not average
        them and does not choose one as the ground truth.
        """
        if structure not in STRUCTURES:
            raise PapilaContourError(
                f"{self.image_id}: structure must be 'disc' or 'cup', got {structure!r}"
            )
        if expert not in EXPERTS:
            raise PapilaContourError(
                f"{self.image_id}: expert must be 'exp1' or 'exp2', got {expert!r}"
            )
        for item in self.contours:
            if item.structure == structure and item.expert == expert:
                return item.points
        raise PapilaContourError(
            f"{self.image_id}: no {structure} contour from {expert}"
        )


@dataclass(frozen=True)
class PapilaDataset:
    """All eye records from one extracted PAPILA root."""

    root: Path
    records: tuple[EyeRecord, ...]
    ignored_contour_files: tuple[str, ...]

    def record(self, patient_id: int, laterality: str) -> EyeRecord:
        for item in self.records:
            if item.patient_id == patient_id and item.laterality == laterality:
                return item
        raise PapilaDatasetError(
            f"no record for patient {patient_id} laterality {laterality}"
        )


def parse_fundus_filename(name: str) -> tuple[int, str]:
    """Return ``(patient_id, laterality)`` for a canonical fundus name.

    Canonical form is ``RET`` + digits + ``OD`` or ``OS`` + ``.jpg``,
    for example ``RET002OD.jpg`` or ``RET010OS.jpg``. The patient number
    is an integer, so ``RET002`` and a non-consecutive ``RET010`` are both
    valid. Names that only differ by case are rejected.
    """
    match = _FUNDUS_NAME.fullmatch(name)
    if match is None:
        raise PapilaFilenameError(
            f"{name!r} is not a canonical PAPILA fundus name "
            "(expected RET<digits>OD.jpg or RET<digits>OS.jpg)"
        )
    return int(match.group(1)), match.group(2)


def parse_contour_filename(name: str) -> tuple[int, str, str, str]:
    """Return ``(patient_id, laterality, structure, expert)``.

    Canonical form is ``RET002OD_cup_exp1.txt``. The macOS copy
    ``RET002OD_cup_exp1 2.txt`` is not canonical; use
    ``is_duplicate_contour_filename`` for that pattern.
    """
    match = _CONTOUR_NAME.fullmatch(name)
    if match is None:
        raise PapilaFilenameError(
            f"{name!r} is not a canonical PAPILA contour name "
            "(expected RET<digits>OD/OS_disc/cup_exp1/exp2.txt)"
        )
    return int(match.group(1)), match.group(2), match.group(3), match.group(4)


def is_duplicate_contour_filename(name: str) -> bool:
    """True for a Finder duplicate such as ``RET062OD_cup_exp2 2.txt``."""
    return _DUPLICATE_CONTOUR_NAME.fullmatch(name) is not None


def closed_polyline(points: np.ndarray) -> np.ndarray:
    """Return a copy of ``points`` with the first vertex repeated at the end.

    PAPILA contours are stored open. Drawing code calls this so the plotted
    line forms a loop. The input array is not modified. This does not decide
    which pixels are inside the contour.
    """
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2 or array.shape[0] < 3:
        raise PapilaContourError(
            "a display polyline needs shape (N, 2) with N >= 3, "
            f"got {array.shape}"
        )
    if np.allclose(array[0], array[-1]):
        closed = np.array(array, dtype=np.float64, copy=True)
    else:
        closed = np.vstack([array, array[0]])
    closed.flags.writeable = False
    return closed


def validate_contour_points(
    points: np.ndarray,
    width: int,
    height: int,
    source: str,
) -> np.ndarray:
    """Check a contour and return a read-only ``(N, 2)`` float array.

    The half-open bounds are ``[0, width)`` and ``[0, height)``. A point
    with ``x == width`` is outside the image, because the last valid pixel
    column is ``width - 1``.
    """
    if width <= 0 or height <= 0:
        raise PapilaContourError(f"{source}: image size {width}x{height} is invalid")
    array = np.asarray(points, dtype=np.float64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise PapilaContourError(
            f"{source}: expected a numeric array of shape (N, 2), got {array.shape}"
        )
    if array.shape[0] < 3:
        raise PapilaContourError(
            f"{source}: expected at least 3 contour points, found {array.shape[0]}"
        )
    if not np.isfinite(array).all():
        raise PapilaContourError(f"{source}: contour has non-finite coordinates")
    outside = (
        (array[:, 0] < 0)
        | (array[:, 0] >= width)
        | (array[:, 1] < 0)
        | (array[:, 1] >= height)
    )
    if bool(outside.any()):
        raise PapilaContourError(
            f"{source}: {int(outside.sum())} point(s) outside image bounds "
            f"[0, {width}) x [0, {height}); "
            f"x range [{array[:, 0].min()}, {array[:, 0].max()}], "
            f"y range [{array[:, 1].min()}, {array[:, 1].max()}]"
        )
    checked = np.array(array, dtype=np.float64, copy=True)
    checked.flags.writeable = False
    return checked


def load_papila(root: str | Path) -> PapilaDataset:
    """Load every eye from an extracted PAPILA directory.

    Parameters
    ----------
    root:
        Directory containing ``FundusImages``, ``ClinicalData``, and
        ``ExpertsSegmentations``. The original files are only read.

    Returns
    -------
    PapilaDataset
        Records sorted by patient id, with the right eye before the left
        eye. Patient ids are not required to be consecutive.
    """
    dataset_root = Path(root)
    _require_layout(dataset_root)
    images = _load_fundus_index(dataset_root / "FundusImages")
    diagnoses = _load_diagnoses(dataset_root / "ClinicalData")
    contours, ignored = _load_contours(dataset_root / "ExpertsSegmentations" / "Contours")
    records = _join_records(images, diagnoses, contours)
    return PapilaDataset(
        root=dataset_root,
        records=tuple(records),
        ignored_contour_files=tuple(sorted(ignored)),
    )


def _require_layout(root: Path) -> None:
    required = (
        root / "FundusImages",
        root / "ClinicalData" / "patient_data_od.xlsx",
        root / "ClinicalData" / "patient_data_os.xlsx",
        root / "ExpertsSegmentations" / "Contours",
    )
    missing = [str(path.relative_to(root)) for path in required if not path.exists()]
    if missing:
        raise PapilaDatasetError(
            f"{root} is not a PAPILA dataset root. Missing: {', '.join(missing)}. "
            "Use the directory that directly contains FundusImages, ClinicalData, "
            "and ExpertsSegmentations."
        )


def _load_fundus_index(directory: Path) -> dict[tuple[int, str], tuple[Path, int, int]]:
    found: dict[tuple[int, str], tuple[Path, int, int]] = {}
    for path in _top_level_files(directory):
        if path.name in _IGNORED_FILE_NAMES:
            continue
        if path.suffix != ".jpg":
            raise PapilaDatasetError(
                f"unexpected file in FundusImages: {path.name}. "
                "Only original RET*.jpg photographs are loaded from this folder."
            )
        patient_id, laterality = parse_fundus_filename(path.name)
        key = (patient_id, laterality)
        if key in found:
            raise PapilaDatasetError(
                f"duplicate fundus record for patient {patient_id} {laterality}: "
                f"{found[key][0].name} and {path.name}"
            )
        width, height = _image_size(path)
        found[key] = (path, width, height)
    if not found:
        raise PapilaDatasetError(f"no fundus images found in {directory}")
    return found


def _image_size(path: Path) -> tuple[int, int]:
    try:
        with Image.open(path) as image:
            width, height = image.size
    except Exception as exc:
        raise PapilaDatasetError(f"could not read fundus image {path.name}: {exc}") from exc
    if width <= 0 or height <= 0:
        raise PapilaDatasetError(f"{path.name} has invalid size {width}x{height}")
    return int(width), int(height)


def _load_diagnoses(clinical_dir: Path) -> dict[tuple[int, str], int]:
    diagnoses: dict[tuple[int, str], int] = {}
    for laterality, filename in _CLINICAL_FILE.items():
        table = _read_diagnosis_table(clinical_dir / filename, laterality)
        for patient_id, code in table.items():
            key = (patient_id, laterality)
            if key in diagnoses:
                raise PapilaClinicalError(
                    f"duplicate {laterality} clinical row for patient {patient_id}"
                )
            diagnoses[key] = code
    return diagnoses


def _read_diagnosis_table(path: Path, laterality: str) -> dict[int, int]:
    try:
        raw = pd.read_excel(path, header=None)
    except Exception as exc:
        raise PapilaClinicalError(f"could not read {path.name}: {exc}") from exc
    if raw.shape[1] < _DIAGNOSIS_COLUMN + 1 or raw.shape[0] <= _HEADER_ROWS:
        raise PapilaClinicalError(
            f"{path.name}: expected the two-row PAPILA header plus an ID label "
            f"row and at least one patient, got shape {raw.shape}"
        )
    top = _cell_text(raw.iat[0, _DIAGNOSIS_COLUMN])
    second = _cell_text(raw.iat[1, _DIAGNOSIS_COLUMN])
    id_label = _cell_text(raw.iat[2, _PATIENT_ID_COLUMN])
    if top != "Diagnosis" or second != "Diagnosis" or id_label != "ID":
        raise PapilaClinicalError(
            f"{path.name}: unexpected header. Column 3 rows 0 and 1 should be "
            f"'Diagnosis' and cell (2, 0) should be 'ID'; found "
            f"{top!r}, {second!r}, {id_label!r}. The first patient is on row 4 "
            "of the sheet (row index 3)."
        )
    table: dict[int, int] = {}
    body = raw.iloc[_HEADER_ROWS:].to_numpy()
    for row_number, row in enumerate(body, start=4):
        patient_cell = row[_PATIENT_ID_COLUMN]
        if _is_blank(patient_cell):
            continue
        patient_id = _parse_patient_id(patient_cell, path.name, row_number)
        if patient_id in table:
            raise PapilaClinicalError(
                f"{path.name}: duplicate patient id {patient_id} on row {row_number}"
            )
        table[patient_id] = _parse_diagnosis(
            row[_DIAGNOSIS_COLUMN], patient_id, laterality, path.name, row_number
        )
    if not table:
        raise PapilaClinicalError(f"{path.name} has no patient rows")
    return table


def _load_contours(
    directory: Path,
) -> tuple[dict[tuple[int, str, str, str], Contour], list[str]]:
    loaded: dict[tuple[int, str, str, str], Contour] = {}
    ignored: list[str] = []
    for path in _top_level_files(directory):
        if path.name in _IGNORED_FILE_NAMES:
            continue
        if is_duplicate_contour_filename(path.name):
            ignored.append(path.name)
            continue
        if path.suffix != ".txt":
            raise PapilaContourError(
                f"unexpected file in Contours: {path.name}"
            )
        patient_id, laterality, structure, expert = parse_contour_filename(path.name)
        key = (patient_id, laterality, structure, expert)
        if key in loaded:
            raise PapilaContourError(
                f"duplicate canonical contour for {path.name}"
            )
        points = _read_contour_file(path)
        loaded[key] = Contour(
            structure=structure,
            expert=expert,
            points=points,
            source_name=path.name,
        )
    return loaded, ignored


def _read_contour_file(path: Path) -> np.ndarray:
    """Read coordinates without applying the image-size check yet.

    The image size is known only after the contour is joined to its fundus
    file. ``_join_records`` runs ``validate_contour_points``.
    """
    try:
        points = np.loadtxt(path, dtype=np.float64, ndmin=2)
    except Exception as exc:
        raise PapilaContourError(
            f"{path.name}: contour file is not a numeric x y table ({exc})"
        ) from exc
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 3:
        raise PapilaContourError(
            f"{path.name}: expected at least 3 rows and exactly 2 columns, "
            f"got shape {points.shape}"
        )
    if not np.isfinite(points).all():
        raise PapilaContourError(f"{path.name}: contour has non-finite coordinates")
    return points


def _join_records(
    images: dict[tuple[int, str], tuple[Path, int, int]],
    diagnoses: dict[tuple[int, str], int],
    contours: dict[tuple[int, str, str, str], Contour],
) -> list[EyeRecord]:
    image_keys = set(images)
    diagnosis_keys = set(diagnoses)
    if image_keys != diagnosis_keys:
        missing_diagnosis = sorted(image_keys - diagnosis_keys)
        missing_image = sorted(diagnosis_keys - image_keys)
        raise PapilaDatasetError(
            "fundus images and clinical rows do not match. "
            f"Images without a diagnosis: {_format_eye_keys(missing_diagnosis)}. "
            f"Diagnoses without an image: {_format_eye_keys(missing_image)}."
        )
    contour_eyes = {(patient_id, laterality) for patient_id, laterality, _, _ in contours}
    extra_contours = sorted(contour_eyes - image_keys)
    if extra_contours:
        raise PapilaDatasetError(
            "contour files have no matching fundus image: "
            + _format_eye_keys(extra_contours)
        )
    records: list[EyeRecord] = []
    missing_names: list[str] = []
    for patient_id, laterality in image_keys:
        image_path, width, height = images[(patient_id, laterality)]
        eye_contours: list[Contour] = []
        for structure in STRUCTURES:
            for expert in EXPERTS:
                key = (patient_id, laterality, structure, expert)
                item = contours.get(key)
                if item is None:
                    missing_names.append(
                        f"RET{patient_id:03d}{laterality}_{structure}_{expert}.txt"
                    )
                    continue
                checked = validate_contour_points(
                    item.points, width, height, item.source_name
                )
                eye_contours.append(
                    Contour(
                        structure=item.structure,
                        expert=item.expert,
                        points=checked,
                        source_name=item.source_name,
                    )
                )
        if missing_names:
            continue
        records.append(
            EyeRecord(
                patient_id=patient_id,
                laterality=laterality,
                image_path=image_path,
                width=width,
                height=height,
                diagnosis_code=diagnoses[(patient_id, laterality)],
                contours=tuple(eye_contours),
            )
        )
    if missing_names:
        preview = ", ".join(missing_names[:8])
        extra = len(missing_names) - 8
        suffix = f" (+{extra} more)" if extra > 0 else ""
        raise PapilaDatasetError(
            "missing canonical contour file(s): "
            f"{preview}{suffix}. Files whose names end in ' 2.txt' are "
            "duplicate copies and are not used as substitutes."
        )
    records.sort(key=lambda item: (item.patient_id, 0 if item.laterality == "OD" else 1))
    return records


def _top_level_files(directory: Path) -> list[Path]:
    return sorted(
        (path for path in directory.iterdir() if path.is_file()),
        key=lambda path: path.name,
    )


def _cell_text(value: object) -> str:
    if _is_blank(value):
        return ""
    return str(value).strip()


def _is_blank(value: object) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except TypeError:
        return False


def _parse_patient_id(value: object, filename: str, row_number: int) -> int:
    text = str(value).strip().replace("#", "")
    if text.endswith(".0"):
        text = text[:-2]
    if not text.isdigit():
        raise PapilaClinicalError(
            f"{filename} row {row_number}: patient identifier {value!r} "
            "is not a PAPILA id such as '#002'"
        )
    return int(text)


def _parse_diagnosis(
    value: object,
    patient_id: int,
    laterality: str,
    filename: str,
    row_number: int,
) -> int:
    if _is_blank(value):
        raise PapilaClinicalError(
            f"{filename} row {row_number}: patient {patient_id} {laterality} "
            "has no diagnosis"
        )
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise PapilaClinicalError(
            f"{filename} row {row_number}: patient {patient_id} {laterality} "
            f"diagnosis {value!r} is not numeric"
        ) from exc
    if not number.is_integer():
        raise PapilaClinicalError(
            f"{filename} row {row_number}: patient {patient_id} {laterality} "
            f"diagnosis {value!r} is not an integer code"
        )
    code = int(number)
    if code not in DIAGNOSIS_NAMES:
        raise PapilaClinicalError(
            f"{filename} row {row_number}: patient {patient_id} {laterality} "
            f"diagnosis code {code} is not 0 (healthy), 1 (glaucoma), or 2 (suspect)"
        )
    return code


def _format_eye_keys(keys: list[tuple[int, str]]) -> str:
    if not keys:
        return "none"
    preview = ", ".join(f"RET{patient_id:03d}{laterality}" for patient_id, laterality in keys[:8])
    extra = len(keys) - 8
    if extra > 0:
        preview = f"{preview} (+{extra} more)"
    return preview
