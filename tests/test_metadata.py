from pathlib import Path

import pytest

from plantorigins.metadata import load_and_validate_samples


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    sample_sheet = tmp_path / "samples.tsv"
    sample_sheet.write_text(
        "sample_id\tread1\tread2\tpopulation\trole\n"
        "S1\ta.fq\tb.fq\tP1\treference\n"
        "S1\tc.fq\td.fq\tP1\treference\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate"):
        load_and_validate_samples(sample_sheet, check_files=False)

