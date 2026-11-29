"""Dataset readers.

PAPILA is the first source used in this project. Importing this package
does not read any image files.
"""

from .papila import (
    DIAGNOSIS_NAMES,
    Contour,
    EyeRecord,
    PapilaContourError,
    PapilaClinicalError,
    PapilaDataset,
    PapilaDatasetError,
    PapilaError,
    PapilaFilenameError,
    closed_polyline,
    load_papila,
    parse_contour_filename,
    parse_fundus_filename,
)

__all__ = [
    "DIAGNOSIS_NAMES",
    "Contour",
    "EyeRecord",
    "PapilaClinicalError",
    "PapilaContourError",
    "PapilaDataset",
    "PapilaDatasetError",
    "PapilaError",
    "PapilaFilenameError",
    "closed_polyline",
    "load_papila",
    "parse_contour_filename",
    "parse_fundus_filename",
]
