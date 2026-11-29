"""Unified manifest for PAPILA and Chákṣu.

Each row points at an original record. It does not copy images or masks.
PAPILA's clinical diagnosis and Chákṣu's screening vote stay in different
fields. A Chákṣu row is never treated as an independent patient just
because no patient id was published.

The seven duplicate groups are the byte-identical JPEG pairs found by the
completed Chákṣu validation. They are flagged here and not removed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from .chaksu import ChaksuRecord, load_chaksu
from .papila import DIAGNOSIS_NAMES, EyeRecord, load_papila

# Completed JPEG-byte comparison. Not recomputed during manifest builds.
VERIFIED_CHAKSU_DUPLICATE_GROUPS: tuple[tuple[str, str], ...] = (
    ("P16_Image1", "P29_Image2"),
    ("Image102", "Image120"),
    ("Image107", "Image128"),
    ("Image108", "Image144"),
    ("Image109", "Image145"),
    ("Image156", "Image157"),
    ("Image168", "Image169"),
)

PAPILA_CAMERA = "Topcon TRC-NW400"
PAPILA_CAMERA_SOURCE = "publication_kovalyk_2022"


@dataclass(frozen=True)
class ManifestRow:
    dataset: str
    image_id: str
    locator: str
    width: int
    height: int
    camera: str
    camera_source: str
    patient_group: str | None
    patient_identity: str
    patient_independence: str
    laterality: str
    clinical_diagnosis: str
    clinical_diagnosis_code: int | None
    screening_label: str
    annotation_availability: str
    duplicate_group: str | None
    conflicting_patient_identifiers: bool
    eligible_segmentation: bool
    eligible_clinical_classification: bool
    eligible_vertical_cdr: bool
    eligible_isnt: bool
    eligible_uncertainty_vs_expert_masks: bool
    published_split: str | None


def build_manifest(papila_root: str | Path, chaksu_root: str | Path) -> tuple[ManifestRow, ...]:
    """Index both datasets. Image and mask payloads are not decoded."""
    papila = load_papila(papila_root)
    chaksu = load_chaksu(chaksu_root)
    rows = [_from_papila(record) for record in papila.records]
    rows.extend(_from_chaksu(record) for record in chaksu.records)
    rows.sort(key=lambda row: (row.dataset, row.image_id))
    return tuple(rows)


def summarize_manifest(rows: tuple[ManifestRow, ...] | list[ManifestRow]) -> dict:
    """Aggregate counts only. No image identifiers."""
    return {
        "n_rows": len(rows),
        "by_dataset": dict(Counter(row.dataset for row in rows)),
        "clinical_diagnosis": dict(Counter(row.clinical_diagnosis for row in rows)),
        "screening_label": dict(Counter(row.screening_label for row in rows)),
        "laterality": dict(Counter(row.laterality for row in rows)),
        "patient_identity": dict(Counter(row.patient_identity for row in rows)),
        "patient_independence": dict(Counter(row.patient_independence for row in rows)),
        "duplicate_rows": sum(row.duplicate_group is not None for row in rows),
        "duplicate_groups": len({row.duplicate_group for row in rows if row.duplicate_group}),
        "conflicting_patient_identifier_rows": sum(row.conflicting_patient_identifiers for row in rows),
        "eligible_segmentation": sum(row.eligible_segmentation for row in rows),
        "eligible_clinical_classification": sum(row.eligible_clinical_classification for row in rows),
        "eligible_vertical_cdr": sum(row.eligible_vertical_cdr for row in rows),
        "eligible_isnt": sum(row.eligible_isnt for row in rows),
        "eligible_uncertainty_vs_expert_masks": sum(
            row.eligible_uncertainty_vs_expert_masks for row in rows
        ),
        "rows_removed": 0,
        "candidate_unique_image_contents": (
            len(rows)
            - sum(row.duplicate_group is not None for row in rows)
            + len({row.duplicate_group for row in rows if row.duplicate_group})
        ),
        "eligibility_note": (
            "Eligibility counts indexed rows that meet a methodological "
            "requirement. They are not a training set. Duplicate copies "
            "are still included in n_rows."
        ),
    }


def duplicate_flags(dataset: str, image_id: str, patient_group: str | None) -> tuple[str | None, bool]:
    """Return ``(group_key, conflicting_patient_identifiers)``."""
    if dataset != "chaksu":
        return None, False
    for index, pair in enumerate(VERIFIED_CHAKSU_DUPLICATE_GROUPS, start=1):
        if image_id not in pair:
            continue
        groups = []
        for member in pair:
            if member.startswith("P") and "_Image" in member:
                groups.append(member.split("_", 1)[0])
        conflict = len(set(groups)) > 1
        if patient_group is not None and groups and patient_group not in groups and image_id.startswith("P"):
            conflict = True
        return f"chaksu-byte-{index}", conflict
    return None, False


def _from_papila(record: EyeRecord) -> ManifestRow:
    structures = {(item.structure, item.expert) for item in record.contours}
    expected = {("disc", "exp1"), ("disc", "exp2"), ("cup", "exp1"), ("cup", "exp2")}
    if structures != expected:
        annotation = "incomplete_expert_contours"
        segmentation = False
        vertical = False
        uncertainty = False
    else:
        annotation = "disc_cup_contours_exp1_exp2"
        segmentation = True
        vertical = True
        uncertainty = True
    laterality = record.laterality if record.laterality in {"OD", "OS"} else "unknown"
    return ManifestRow(
        dataset="papila",
        image_id=record.image_id,
        locator=f"FundusImages/{record.image_id}.jpg",
        width=record.width,
        height=record.height,
        camera=PAPILA_CAMERA,
        camera_source=PAPILA_CAMERA_SOURCE,
        patient_group=str(record.patient_id),
        patient_identity="known",
        patient_independence="grouped_by_verified_id",
        laterality=laterality,
        clinical_diagnosis=DIAGNOSIS_NAMES[record.diagnosis_code],
        clinical_diagnosis_code=record.diagnosis_code,
        screening_label="unavailable",
        annotation_availability=annotation,
        duplicate_group=None,
        conflicting_patient_identifiers=False,
        eligible_segmentation=segmentation,
        eligible_clinical_classification=record.diagnosis_code in {0, 1},
        eligible_vertical_cdr=vertical,
        eligible_isnt=vertical and laterality in {"OD", "OS"},
        eligible_uncertainty_vs_expert_masks=uncertainty,
        published_split=None,
    )


def _from_chaksu(record: ChaksuRecord) -> ManifestRow:
    group, conflict = duplicate_flags("chaksu", record.image_id, record.patient_group)
    identity = "known" if record.patient_group else "unknown"
    return ManifestRow(
        dataset="chaksu",
        image_id=record.image_id,
        locator=f"{record.source_file}#row={record.row_index}",
        width=record.width,
        height=record.height,
        camera=record.camera,
        camera_source="chaksu_column",
        patient_group=record.patient_group,
        patient_identity=identity,
        patient_independence="not_assumed",
        laterality="unknown",
        clinical_diagnosis="unavailable",
        clinical_diagnosis_code=None,
        screening_label=record.screening_label,
        annotation_availability="fused_disc_cup_masks_staple_majority_median; per_expert_masks_absent",
        duplicate_group=group,
        conflicting_patient_identifiers=conflict,
        eligible_segmentation=True,
        eligible_clinical_classification=False,
        eligible_vertical_cdr=True,
        eligible_isnt=False,
        eligible_uncertainty_vs_expert_masks=False,
        published_split=record.source_split,
    )


def row_dict(row: ManifestRow) -> dict:
    payload = asdict(row)
    payload["conflicting_patient_identifiers"] = bool(row.conflicting_patient_identifiers)
    for key in (
        "eligible_segmentation",
        "eligible_clinical_classification",
        "eligible_vertical_cdr",
        "eligible_isnt",
        "eligible_uncertainty_vs_expert_masks",
    ):
        payload[key] = bool(payload[key])
    return payload
