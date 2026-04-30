# Raw Data

Place the six USCIS H-1B Employer Data Hub source files here before running the cleaning pipeline.

The loader expects these exact filenames:

- `H1B Employer Data 2021.csv`
- `H1B Employer Data 2022.csv`
- `H1B Employer Data 2023.csv`
- `H1B Employer Data 2024.csv`
- `H1B Employer Data 2025.csv`
- `H1B Employer Data 2026.csv`

Raw CSV files are intentionally ignored by git. The pipeline also supports the legacy local folder name `data/raw data/`, but `data/raw/` is the preferred location.
