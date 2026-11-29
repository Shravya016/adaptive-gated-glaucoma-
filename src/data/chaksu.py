"""Read-only loader for the MedOtter/Chaksu Parquet mirror.

This is not the PAPILA loader. Chákṣu labels here are image screening
votes, not PAPILA diagnosis codes and not a hospital glaucoma diagnosis.

The positive string in the files is ``GLAUCOMA SUSPECT``. It is stored as
``glaucoma_suspect``. It is not mapped to normal, and it is not mapped to
PAPILA's glaucoma code.

Patient groups are recorded only when the image id has the Bosch form
``P<number>_Image<number>``. Other ids do not identify a person. Eye
laterality is not in the files and is left unknown. Masks are returned as
decoded, including any cup pixel that falls outside the disc.

Images and masks stay inside the Parquet files. Callers decode the rows
they need in memory.
"""

from __future__ import annotations

import hashlib
import io
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SCREENING_FROM_RAW = {
    "NORMAL": "normal",
    "GLAUCOMA SUSPECT": "glaucoma_suspect",
}
RAW_FROM_SCREENING = {value: key for key, value in SCREENING_FROM_RAW.items()}

SCALAR_COLUMNS = (
    "image_id",
    "camera",
    "split",
    "height",
    "width",
    "glaucoma_decision",
    "decision_expert_1",
    "decision_expert_2",
    "decision_expert_3",
    "decision_expert_4",
    "decision_expert_5",
    "disc_area",
    "cup_area",
    "rim_area",
    "acdr",
    "vcdr",
    "hcdr",
)
IMAGE_COLUMN = "image"
MASK_COLUMNS = {
    "staple_label": "mask",
    "staple_disc": "disc_mask",
    "staple_cup": "cup_mask",
    "majority_disc": "disc_mask_majority",
    "majority_cup": "cup_mask_majority",
    "median_disc": "disc_mask_median",
    "median_cup": "cup_mask_median",
}
FUSIONS = ("staple", "majority", "median")
EXPERT_COLUMNS = tuple(f"decision_expert_{index}" for index in range(1, 6))


class ChaksuError(Exception):
    """A Chákṣu file or field could not be read as this loader expects."""


class ChaksuLabelError(ChaksuError):
    """A screening string is not NORMAL or GLAUCOMA SUSPECT."""


class ChaksuPayloadError(ChaksuError):
    """An image or mask payload is missing or cannot be decoded."""


@dataclass(frozen=True)
class ChaksuRecord:
    """One Chákṣu photograph and its screening metadata.

    ``source_split`` is the split published with this mirror. It is not a
    patient-safe split for this project. ``laterality`` is always ``None``.
    """

    image_id: str
    camera: str
    source_split: str
    width: int
    height: int
    screening_label: str
    expert_votes: tuple[str, str, str, str, str]
    patient_group: str | None
    laterality: None
    source_file: str
    row_index: int
    disc_area: int | None
    cup_area: int | None
    rim_area: int | None
    acdr: float | None
    vcdr: float | None
    hcdr: float | None

    @property
    def eye_side(self) -> str:
        return "unknown"


@dataclass(frozen=True)
class ChaksuDataset:
    """Index of one local Chákṣu Parquet directory. Payloads are not loaded yet."""

    root: Path
    records: tuple[ChaksuRecord, ...]

    def record(self, image_id: str) -> ChaksuRecord:
        for item in self.records:
            if item.image_id == image_id:
                return item
        raise ChaksuError(f"no Chákṣu record with image id {image_id!r}")


def map_screening_label(raw: str) -> str:
    """Map a file string to this project's screening name.

    The result is ``normal`` or ``glaucoma_suspect``. It is not an integer
    PAPILA diagnosis code.
    """
    if not isinstance(raw, str) or raw not in SCREENING_FROM_RAW:
        raise ChaksuLabelError(
            f"screening label {raw!r} is not 'NORMAL' or 'GLAUCOMA SUSPECT'. "
            "This is an image vote, not a PAPILA diagnosis code."
        )
    return SCREENING_FROM_RAW[raw]


def patient_group_from_image_id(image_id: str) -> str | None:
    """Return a Bosch ``P<number>`` group, or ``None`` when the id has none.

    ``Image101``, ``IMG_3983``, and bare numbers are not treated as patients.
    """
    if not isinstance(image_id, str) or "_Image" not in image_id:
        return None
    prefix, _, suffix = image_id.partition("_")
    if prefix.startswith("P") and prefix[1:].isdigit() and suffix.startswith("Image") and suffix[5:].isdigit():
        return prefix
    return None


def majority_screening_label(votes: tuple[str, ...] | list[str]) -> str | None:
    """Return the screening label shared by at least three votes, or ``None``."""
    if len(votes) != 5:
        raise ChaksuLabelError(f"expected 5 expert votes, found {len(votes)}")
    counts = Counter(votes)
    label, count = counts.most_common(1)[0]
    if count < 3:
        return None
    return label


def load_chaksu(root: str | Path) -> ChaksuDataset:
    """Index every Parquet row. Image and mask bytes are not read."""
    dataset_root = Path(root)
    files = sorted(dataset_root.glob("*.parquet"))
    if not files:
        raise ChaksuError(
            f"{dataset_root} has no Parquet files. Pass the directory that "
            "contains the Chákṣu train-*.parquet and test-*.parquet files."
        )
    records: list[ChaksuRecord] = []
    seen: dict[str, str] = {}
    for path in files:
        table = pq.read_table(path, columns=list(SCALAR_COLUMNS))
        columns = {name: table.column(name).to_pylist() for name in SCALAR_COLUMNS}
        count = table.num_rows
        for index in range(count):
            image_id = columns["image_id"][index]
            if not isinstance(image_id, str) or not image_id:
                raise ChaksuError(f"{path.name} row {index} has no image id")
            if image_id in seen:
                raise ChaksuError(
                    f"duplicate image id {image_id!r} in {seen[image_id]} and {path.name}"
                )
            seen[image_id] = path.name
            raw_decision = columns["glaucoma_decision"][index]
            votes = tuple(map_screening_label(columns[name][index]) for name in EXPERT_COLUMNS)
            screening = map_screening_label(raw_decision)
            records.append(
                ChaksuRecord(
                    image_id=image_id,
                    camera=str(columns["camera"][index]),
                    source_split=str(columns["split"][index]),
                    width=int(columns["width"][index]),
                    height=int(columns["height"][index]),
                    screening_label=screening,
                    expert_votes=votes,  # type: ignore[arg-type]
                    patient_group=patient_group_from_image_id(image_id),
                    laterality=None,
                    source_file=path.name,
                    row_index=index,
                    disc_area=_optional_int(columns["disc_area"][index]),
                    cup_area=_optional_int(columns["cup_area"][index]),
                    rim_area=_optional_int(columns["rim_area"][index]),
                    acdr=_optional_float(columns["acdr"][index]),
                    vcdr=_optional_float(columns["vcdr"][index]),
                    hcdr=_optional_float(columns["hcdr"][index]),
                )
            )
    records.sort(key=lambda item: item.image_id)
    return ChaksuDataset(root=dataset_root, records=tuple(records))


def read_image(dataset: ChaksuDataset, image_id: str) -> np.ndarray:
    """Decode one fundus image to RGB without writing it to disk."""
    blob = _read_payload(dataset, image_id, IMAGE_COLUMN)
    return decode_image_bytes(blob, image_id)


def read_masks(dataset: ChaksuDataset, image_id: str) -> dict[str, np.ndarray]:
    """Decode every stored mask fusion for one image.

    Keys are ``staple_label``, ``staple_disc``, ``staple_cup``,
    ``majority_disc``, ``majority_cup``, ``median_disc``, and ``median_cup``.
    Arrays are the decoded grey values. Nothing is clipped or relabelled.
    """
    record = dataset.record(image_id)
    columns = list(MASK_COLUMNS.values())
    table = pq.read_table(dataset.root / record.source_file, columns=columns)
    decoded = {}
    for key, column in MASK_COLUMNS.items():
        blob = _cell_bytes(table.column(column)[record.row_index].as_py(), column, image_id)
        decoded[key] = decode_mask_bytes(blob, image_id, key)
    return decoded


def decode_image_bytes(blob: bytes, image_id: str) -> np.ndarray:
    if not blob:
        raise ChaksuPayloadError(f"{image_id} has an empty image payload")
    try:
        with Image.open(io.BytesIO(blob)) as image:
            rgb = image.convert("RGB")
            array = np.asarray(rgb)
    except Exception as exc:
        raise ChaksuPayloadError(f"{image_id} image bytes could not be decoded: {exc}") from exc
    if array.ndim != 3 or array.shape[2] != 3:
        raise ChaksuPayloadError(f"{image_id} decoded to shape {array.shape}, expected RGB")
    return array


def decode_mask_bytes(blob: bytes, image_id: str, name: str) -> np.ndarray:
    if not blob:
        raise ChaksuPayloadError(f"{image_id} has an empty {name} payload")
    try:
        with Image.open(io.BytesIO(blob)) as image:
            grey = np.asarray(image.convert("L"))
    except Exception as exc:
        raise ChaksuPayloadError(f"{image_id} {name} could not be decoded: {exc}") from exc
    if grey.ndim != 2:
        raise ChaksuPayloadError(f"{image_id} {name} decoded to shape {grey.shape}")
    return grey


def _present_values(array: np.ndarray) -> str:
    """Return the sorted grey values that occur at least once.

    ``bincount`` is one pass over a uint8 mask. It replaces ``np.unique``,
    which sorts every pixel.
    """
    flat = np.asarray(array, dtype=np.uint8).ravel()
    present = np.flatnonzero(np.bincount(flat, minlength=256))
    return ",".join(str(int(value)) for value in present)


def validate_chaksu(
    dataset: ChaksuDataset,
    papila_root: str | Path | None = None,
    progress: bool = True,
) -> dict:
    """Decode every image and mask once. Discrepancies are counted, not repaired.

    This is the full-dataset check. Routine tests do not call it. Run
    ``scripts/validate_chaksu.py`` when the mirror changes.
    """
    byte_hashes: dict[str, list[str]] = {}
    pixel_hashes: dict[str, list[str]] = {}
    problems: list[dict] = []
    label_values: Counter[str] = Counter()
    disc_value_sets: Counter[str] = Counter()
    cup_value_sets: Counter[str] = Counter()
    empty = {fusion: {"disc": 0, "cup": 0} for fusion in FUSIONS}
    outside = {fusion: {"masks": 0, "pixels": 0, "image_ids": []} for fusion in FUSIONS}
    staple_mismatch = {"disc_pixels": 0, "cup_pixels": 0, "images": 0}
    decoded = 0
    by_file: dict[str, list[ChaksuRecord]] = {}
    for record in dataset.records:
        by_file.setdefault(record.source_file, []).append(record)
    columns = [IMAGE_COLUMN, *MASK_COLUMNS.values()]
    done = 0
    total = len(dataset.records)
    for filename, records in by_file.items():
        if progress:
            print(f"validating {filename}: {len(records)} rows", flush=True)
        table = pq.read_table(dataset.root / filename, columns=columns)
        for record in records:
            image_blob = _cell_bytes(
                table.column(IMAGE_COLUMN)[record.row_index].as_py(),
                IMAGE_COLUMN,
                record.image_id,
            )
            byte_hashes.setdefault(hashlib.md5(image_blob).hexdigest(), []).append(record.image_id)
            try:
                image = decode_image_bytes(image_blob, record.image_id)
            except ChaksuPayloadError as exc:
                problems.append({"image_id": record.image_id, "problem": str(exc)})
                continue
            decoded += 1
            if image.shape[1] != record.width or image.shape[0] != record.height:
                problems.append(
                    {
                        "image_id": record.image_id,
                        "problem": "decoded size differs from the width and height columns",
                        "decoded": [int(image.shape[1]), int(image.shape[0])],
                        "columns": [record.width, record.height],
                    }
                )
            pixel_hashes.setdefault(hashlib.md5(image.tobytes()).hexdigest(), []).append(record.image_id)
            masks = {}
            for key, column in MASK_COLUMNS.items():
                blob = _cell_bytes(
                    table.column(column)[record.row_index].as_py(),
                    column,
                    record.image_id,
                )
                mask = decode_mask_bytes(blob, record.image_id, key)
                if mask.shape != (record.height, record.width):
                    problems.append(
                        {
                            "image_id": record.image_id,
                            "problem": f"{key} shape {mask.shape} != image {(record.height, record.width)}",
                        }
                    )
                masks[key] = mask
            label = masks["staple_label"]
            for value in _present_values(label).split(","):
                if value:
                    label_values[value] += 1
            _compare_fusion(record.image_id, "staple", masks["staple_disc"], masks["staple_cup"], empty, outside, disc_value_sets, cup_value_sets)
            _compare_fusion(record.image_id, "majority", masks["majority_disc"], masks["majority_cup"], empty, outside, disc_value_sets, cup_value_sets)
            _compare_fusion(record.image_id, "median", masks["median_disc"], masks["median_cup"], empty, outside, disc_value_sets, cup_value_sets)
            disc_fg = masks["staple_disc"] > 127
            cup_fg = masks["staple_cup"] > 127
            label_disc = label > 0
            label_cup = label == 2
            disc_bad = int(np.count_nonzero(disc_fg != label_disc))
            cup_bad = int(np.count_nonzero(cup_fg != label_cup))
            staple_mismatch["disc_pixels"] += disc_bad
            staple_mismatch["cup_pixels"] += cup_bad
            if disc_bad or cup_bad:
                staple_mismatch["images"] += 1
            done += 1
            if progress and (done % 100 == 0 or done == total):
                print(f"  checked {done}/{total}", flush=True)
    duplicate_bytes = {key: ids for key, ids in byte_hashes.items() if len(ids) > 1}
    duplicate_pixels = {key: ids for key, ids in pixel_hashes.items() if len(ids) > 1}
    papila_overlap = _papila_byte_overlap(byte_hashes, papila_root) if papila_root else None
    odd = dataset.record("IMG_4439") if any(item.image_id == "IMG_4439" for item in dataset.records) else None
    majority_breaks = []
    for record in dataset.records:
        voted = majority_screening_label(record.expert_votes)
        if voted != record.screening_label:
            majority_breaks.append(record.image_id)
    return {
        "n_records": len(dataset.records),
        "unique_image_ids": len({item.image_id for item in dataset.records}),
        "decoded_images": decoded,
        "payload_problems": problems,
        "screening_counts": dict(Counter(item.screening_label for item in dataset.records)),
        "camera_counts": dict(Counter(item.camera for item in dataset.records)),
        "source_split_counts": dict(Counter(item.source_split for item in dataset.records)),
        "majority_mismatches": majority_breaks,
        "patient_groups": len({item.patient_group for item in dataset.records if item.patient_group}),
        "records_with_patient_group": sum(item.patient_group is not None for item in dataset.records),
        "laterality_known": sum(item.laterality is not None for item in dataset.records),
        "img_4439": None
        if odd is None
        else {"width": odd.width, "height": odd.height, "camera": odd.camera, "source_split": odd.source_split},
        "duplicate_byte_groups": len(duplicate_bytes),
        "duplicate_byte_id_groups": [sorted(ids) for ids in duplicate_bytes.values()],
        "duplicate_pixel_groups": len(duplicate_pixels),
        "duplicate_pixel_id_groups": [sorted(ids) for ids in duplicate_pixels.values()],
        "papila_byte_overlap": papila_overlap,
        "empty_masks": empty,
        "cup_outside_disc": outside,
        "staple_versus_binary": staple_mismatch,
        "label_map_values_seen": dict(label_values),
        "disc_value_sets": dict(disc_value_sets),
        "cup_value_sets": dict(cup_value_sets),
    }


def _compare_fusion(image_id, fusion, disc, cup, empty, outside, disc_sets, cup_sets):
    disc_fg = disc > 127
    cup_fg = cup > 127
    disc_sets[f"{fusion}:" + _present_values(disc)] += 1
    cup_sets[f"{fusion}:" + _present_values(cup)] += 1
    if int(disc_fg.sum()) == 0:
        empty[fusion]["disc"] += 1
    if int(cup_fg.sum()) == 0:
        empty[fusion]["cup"] += 1
    outside_pixels = int(np.count_nonzero(cup_fg & ~disc_fg))
    if outside_pixels:
        outside[fusion]["masks"] += 1
        outside[fusion]["pixels"] += outside_pixels
        outside[fusion]["image_ids"].append(image_id)


def _papila_byte_overlap(chaksu_hashes: dict[str, list[str]], papila_root: str | Path) -> dict:
    root = Path(papila_root)
    folder = root / "FundusImages"
    overlap = []
    papila_files = 0
    if not folder.is_dir():
        return {"papila_files": 0, "overlapping_ids": overlap, "note": "FundusImages was not found"}
    for path in folder.glob("*.jpg"):
        papila_files += 1
        digest = hashlib.md5(path.read_bytes()).hexdigest()
        if digest in chaksu_hashes:
            overlap.append({"papila_file": path.name, "chaksu_ids": chaksu_hashes[digest]})
    return {"papila_files": papila_files, "overlapping_ids": overlap}


def _read_payload(dataset: ChaksuDataset, image_id: str, column: str) -> bytes:
    record = dataset.record(image_id)
    table = pq.read_table(dataset.root / record.source_file, columns=[column])
    return _cell_bytes(table.column(column)[record.row_index].as_py(), column, image_id)


def _cell_bytes(cell, column: str, image_id: str) -> bytes:
    if not isinstance(cell, dict) or not cell.get("bytes"):
        raise ChaksuPayloadError(f"{image_id} column {column} has no bytes")
    return cell["bytes"]


def _optional_int(value) -> int | None:
    if value is None:
        return None
    return int(value)


def _optional_float(value) -> float | None:
    if value is None:
        return None
    return float(value)
