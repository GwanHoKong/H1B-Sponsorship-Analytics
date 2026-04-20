from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREFERRED_RAW_DIR = PROJECT_ROOT / "data" / "raw"
LEGACY_RAW_DIR = PROJECT_ROOT / "data" / "raw data"

UNIFIED_COLUMNS = [
    "fiscal_year",
    "employer_name",
    "naics",
    "state",
    "city",
    "zip",
    "initial_approval",
    "initial_denial",
    "continuing_approval",
    "continuing_denial",
]


@dataclass(frozen=True)
class SourceFile:
    fiscal_year: int
    filename: str


SOURCE_FILES = [
    SourceFile(2021, "H1B Employer Data 2021.csv"),
    SourceFile(2022, "H1B Employer Data 2022.csv"),
    SourceFile(2023, "H1B Employer Data 2023.csv"),
    SourceFile(2024, "H1B Employer Data 2024.csv"),
    SourceFile(2025, "H1B Employer Data 2025.csv"),
    SourceFile(2026, "H1B Employer Data 2026.csv"),
]


def resolve_raw_dir() -> Path:
    if PREFERRED_RAW_DIR.exists() and any(
        (PREFERRED_RAW_DIR / source_file.filename).exists() for source_file in SOURCE_FILES
    ):
        return PREFERRED_RAW_DIR
    if LEGACY_RAW_DIR.exists() and any(
        (LEGACY_RAW_DIR / source_file.filename).exists() for source_file in SOURCE_FILES
    ):
        return LEGACY_RAW_DIR
    raise FileNotFoundError("No raw data directory found under data/raw or data/raw data.")


def _snake_case(column_name: str) -> str:
    cleaned = re.sub(r"[^0-9a-zA-Z]+", "_", column_name.strip().lower())
    return cleaned.strip("_")


def _extract_naics(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    match = re.match(r"^\s*(\d{2})", str(value))
    if match:
        return int(match.group(1))
    return pd.NA


def detect_source_format(path: Path) -> str:
    with path.open("rb") as file_handle:
        first_bytes = file_handle.read(2)

    if first_bytes == b"\xff\xfe":
        return "expanded"
    return "legacy"


def _load_legacy_file(path: Path, fiscal_year: int) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    df.columns = [_snake_case(column) for column in df.columns]
    renamed = df.rename(
        columns={
            "employer": "employer_name",
            "state": "state",
            "city": "city",
            "zip": "zip",
            "naics": "naics",
            "initial_approval": "initial_approval",
            "initial_denial": "initial_denial",
            "continuing_approval": "continuing_approval",
            "continuing_denial": "continuing_denial",
        }
    )
    renamed["fiscal_year"] = fiscal_year
    return renamed[UNIFIED_COLUMNS].copy()


def _load_expanded_file(path: Path, fiscal_year: int) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", encoding="utf-16", dtype=str)
    df.columns = [_snake_case(column) for column in df.columns]

    renamed = df.rename(
        columns={
            "employer_petitioner_name": "employer_name",
            "industry_naics_code": "naics_raw",
            "petitioner_state": "state",
            "petitioner_city": "city",
            "petitioner_zip_code": "zip",
            "new_employment_approval": "new_employment_approval",
            "new_employment_denial": "new_employment_denial",
            "continuation_approval": "continuation_approval",
            "continuation_denial": "continuation_denial",
            "change_with_same_employer_approval": "change_same_employer_approval",
            "change_with_same_employer_denial": "change_same_employer_denial",
            "new_concurrent_approval": "new_concurrent_approval",
            "new_concurrent_denial": "new_concurrent_denial",
            "change_of_employer_approval": "change_employer_approval",
            "change_of_employer_denial": "change_employer_denial",
            "amended_approval": "amended_approval",
            "amended_denial": "amended_denial",
        }
    )

    expanded_count_columns = [
        "new_employment_approval",
        "new_employment_denial",
        "continuation_approval",
        "continuation_denial",
        "change_same_employer_approval",
        "change_same_employer_denial",
        "new_concurrent_approval",
        "new_concurrent_denial",
        "change_employer_approval",
        "change_employer_denial",
        "amended_approval",
        "amended_denial",
    ]
    for column in expanded_count_columns:
        renamed[column] = pd.to_numeric(renamed[column], errors="coerce").fillna(0).astype("Int64")

    renamed["fiscal_year"] = fiscal_year
    renamed["naics"] = renamed["naics_raw"].map(_extract_naics)
    renamed["initial_approval"] = (
        renamed["new_employment_approval"]
        + renamed["change_employer_approval"]
        + renamed["amended_approval"]
    )
    renamed["initial_denial"] = (
        renamed["new_employment_denial"]
        + renamed["change_employer_denial"]
        + renamed["amended_denial"]
    )
    renamed["continuing_approval"] = (
        renamed["continuation_approval"]
        + renamed["change_same_employer_approval"]
        + renamed["new_concurrent_approval"]
    )
    renamed["continuing_denial"] = (
        renamed["continuation_denial"]
        + renamed["change_same_employer_denial"]
        + renamed["new_concurrent_denial"]
    )
    return renamed[UNIFIED_COLUMNS].copy()


def load_raw_h1b_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_dir = resolve_raw_dir()
    yearly_frames: list[pd.DataFrame] = []
    load_summary: list[dict[str, object]] = []

    for source_file in SOURCE_FILES:
        file_path = raw_dir / source_file.filename
        if not file_path.exists():
            raise FileNotFoundError(f"Missing raw file: {file_path}")

        source_format = detect_source_format(file_path)

        if source_format == "legacy":
            frame = _load_legacy_file(file_path, source_file.fiscal_year)
        else:
            frame = _load_expanded_file(file_path, source_file.fiscal_year)

        yearly_frames.append(frame)
        load_summary.append(
            {
                "fiscal_year": source_file.fiscal_year,
                "source_format": source_format,
                "rows_loaded": len(frame),
                "source_file": str(file_path),
            }
        )

    merged = pd.concat(yearly_frames, ignore_index=True)
    summary = pd.DataFrame(load_summary)
    return merged, summary
