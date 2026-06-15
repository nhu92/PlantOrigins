from __future__ import annotations

import argparse
import csv
import io
import urllib.parse
import urllib.request
from pathlib import Path


FIELDS = [
    "study_accession",
    "sample_accession",
    "run_accession",
    "scientific_name",
    "sample_title",
    "collection_date",
    "country",
    "location",
    "fastq_ftp",
    "fastq_md5",
    "fastq_bytes",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download an ENA run manifest for a BioProject"
    )
    parser.add_argument("accession")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    query = urllib.parse.urlencode(
        {
            "result": "read_run",
            "query": (
                f'study_accession="{args.accession}" OR '
                f'secondary_study_accession="{args.accession}"'
            ),
            "fields": ",".join(FIELDS),
            "format": "tsv",
            "limit": 0,
        }
    )
    url = "https://www.ebi.ac.uk/ena/portal/api/search?" + query
    with urllib.request.urlopen(url) as response:
        text = response.read().decode("utf-8")

    rows = list(csv.DictReader(io.StringIO(text), delimiter="\t"))
    if not rows:
        raise SystemExit(f"No ENA runs found for {args.accession}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print(f"Wrote {len(rows)} runs to {args.output}")


if __name__ == "__main__":
    main()
