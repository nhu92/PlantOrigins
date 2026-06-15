from __future__ import annotations

import argparse
from pathlib import Path


def parse_fasta(path: Path) -> tuple[str, str]:
    header = ""
    sequence: list[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if not header:
                header = line[1:].split()[0]
        else:
            sequence.append(line.strip())
    return header, "".join(sequence).upper()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    supercontigs = sorted(args.sample_dir.rglob("*supercontig*.fasta"))
    candidates = supercontigs or sorted(
        args.sample_dir.rglob("sequences/FNA/*.FNA")
    )
    if not candidates:
        raise SystemExit(f"No HybPiper FNA files found below {args.sample_dir}")

    records: dict[str, str] = {}
    for fasta in candidates:
        gene = fasta.stem.replace("_supercontig", "").replace(".supercontig", "")
        _, sequence = parse_fasta(fasta)
        sequence = sequence.replace("-", "")
        if sequence and len(sequence) > len(records.get(gene, "")):
            records[gene] = sequence

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for gene, sequence in sorted(records.items()):
            handle.write(f">{gene}\n")
            for start in range(0, len(sequence), 80):
                handle.write(sequence[start : start + 80] + "\n")

    if len(records) < 50:
        raise SystemExit(
            f"Only {len(records)} loci recovered; choose a better reference sample"
        )


if __name__ == "__main__":
    main()
