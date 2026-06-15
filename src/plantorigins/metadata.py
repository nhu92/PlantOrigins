from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = {
    "sample_id",
    "read1",
    "read2",
    "population",
    "role",
}


def load_and_validate_samples(path: Path, check_files: bool = True) -> pd.DataFrame:
    samples = pd.read_csv(path, sep="\t", dtype=str).fillna("")
    missing_columns = REQUIRED_COLUMNS.difference(samples.columns)
    if missing_columns:
        raise ValueError(
            "Missing sample columns: " + ", ".join(sorted(missing_columns))
        )
    if samples.empty:
        raise ValueError("Sample sheet is empty")
    if samples["sample_id"].duplicated().any():
        duplicates = samples.loc[
            samples["sample_id"].duplicated(), "sample_id"
        ].tolist()
        raise ValueError("Duplicate sample IDs: " + ", ".join(duplicates))
    if not samples["role"].isin({"reference", "unknown"}).all():
        raise ValueError("role must be either 'reference' or 'unknown'")
    if (samples["population"] == "").any():
        raise ValueError("population cannot be empty")

    if check_files:
        for column in ("read1", "read2"):
            absent = [
                value
                for value in samples[column]
                if value and not Path(value).exists()
            ]
            if absent:
                raise FileNotFoundError(
                    f"Missing files in {column}: " + ", ".join(absent[:5])
                )
    return samples.set_index("sample_id", drop=False)

