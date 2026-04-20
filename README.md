# H-1B Sponsorship Analytics

Phase 1 repository scaffold and data pipeline for the H-1B sponsorship analytics project defined in [MD/H1B_Portfolio_PRD.md](/C:/Users/gwanh/OneDrive/Vibe%20Coding%20Practice/Data198%20Decal%20Project/MD/H1B_Portfolio_PRD.md).

## Phase 1

- Create the repository structure
- Load all six raw USCIS employer files
- Standardize and merge the two source schemas
- Clean the merged dataset and save `data/processed/h1b_merged_clean.csv`

## Run

```bash
python -m src.data.clean
```

