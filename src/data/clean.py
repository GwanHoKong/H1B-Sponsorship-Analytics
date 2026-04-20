from __future__ import annotations

from pathlib import Path

import pandas as pd

from .load import PROJECT_ROOT, UNIFIED_COLUMNS, load_raw_h1b_data


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
PROCESSED_PATH = PROCESSED_DIR / "h1b_merged_clean.csv"
AUDIT_PATH = REPORTS_DIR / "phase1_data_audit.md"

COUNT_COLUMNS = [
    "initial_approval",
    "initial_denial",
    "continuing_approval",
    "continuing_denial",
]

TEXT_COLUMNS = ["employer_name", "state", "city", "zip"]


def _clean_text(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    stripped = str(value).strip()
    return stripped if stripped else pd.NA


def clean_merged_h1b_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    cleaned = df.copy()

    for column in TEXT_COLUMNS:
        cleaned[column] = cleaned[column].map(_clean_text)

    for column in COUNT_COLUMNS + ["fiscal_year", "naics"]:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce").astype("Int64")

    duplicate_count = int(cleaned.duplicated().sum())
    if duplicate_count:
        cleaned = cleaned.drop_duplicates().copy()

    cleaned["total_cases"] = cleaned[COUNT_COLUMNS].sum(axis=1)
    zero_case_count = int((cleaned["total_cases"] == 0).sum())
    cleaned = cleaned.loc[cleaned["total_cases"] > 0].copy()
    cleaned = cleaned.drop(columns=["total_cases"])

    missing_summary = cleaned[UNIFIED_COLUMNS].isna().sum().to_dict()
    summary = {
        "rows_after_cleaning": len(cleaned),
        "duplicates_removed": duplicate_count,
        "zero_case_rows_removed": zero_case_count,
        "missing_values": missing_summary,
        "fiscal_year_counts": cleaned["fiscal_year"].value_counts().sort_index().to_dict(),
    }
    return cleaned, summary


def write_audit_report(load_summary: pd.DataFrame, clean_summary: dict[str, object]) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    expected_total_rows = int(load_summary["rows_loaded"].sum())
    lines = [
        "# Phase 1 Data Audit",
        "",
        "## Load Summary",
        "",
        "| Fiscal Year | Source Format | Rows Loaded |",
        "|---|---:|---:|",
    ]

    for record in load_summary.to_dict(orient="records"):
        lines.append(
            f"| {record['fiscal_year']} | {record['source_format']} | {record['rows_loaded']:,} |"
        )

    lines.extend(
        [
            "",
            f"Total rows loaded: **{expected_total_rows:,}**",
            "",
            "## Cleaning Summary",
            "",
            f"- Rows after cleaning: **{clean_summary['rows_after_cleaning']:,}**",
            f"- Exact duplicates removed: **{clean_summary['duplicates_removed']:,}**",
            f"- Zero-case rows removed: **{clean_summary['zero_case_rows_removed']:,}**",
            "",
            "## Missing Values",
            "",
            "| Column | Missing Rows |",
            "|---|---:|",
        ]
    )

    for column, missing_count in clean_summary["missing_values"].items():
        lines.append(f"| {column} | {missing_count:,} |")

    lines.extend(
        [
            "",
            "## Fiscal Year Distribution After Cleaning",
            "",
            "| Fiscal Year | Rows |",
            "|---|---:|",
        ]
    )

    for fiscal_year, row_count in clean_summary["fiscal_year_counts"].items():
        lines.append(f"| {fiscal_year} | {row_count:,} |")

    AUDIT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    merged_df, load_summary = load_raw_h1b_data()
    cleaned_df, clean_summary = clean_merged_h1b_data(merged_df)

    cleaned_df.to_csv(PROCESSED_PATH, index=False)
    write_audit_report(load_summary, clean_summary)

    print(f"Saved cleaned dataset to: {PROCESSED_PATH}")
    print(f"Saved audit report to: {AUDIT_PATH}")
    print(f"Rows written: {len(cleaned_df):,}")


if __name__ == "__main__":
    main()

