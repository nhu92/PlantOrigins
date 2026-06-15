from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .analysis import leave_one_out_accuracy, nearest_centroid_assignments
from .demo import run_demo
from .metadata import load_and_validate_samples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plantorigins",
        description="Angiosperms353 population SNP and provenance workflow helpers",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    demo = subparsers.add_parser("demo", help="run the synthetic PCA demo")
    demo.add_argument("--output", type=Path, default=Path("results/demo"))
    demo.add_argument("--seed", type=int, default=353)

    validate = subparsers.add_parser("validate", help="validate samples.tsv")
    validate.add_argument("samples", type=Path)
    validate.add_argument(
        "--skip-file-check",
        action="store_true",
        help="only validate table fields",
    )

    assign = subparsers.add_parser(
        "assign", help="assign PLINK PCA samples to reference populations"
    )
    assign.add_argument("--scores", type=Path, required=True)
    assign.add_argument("--samples", type=Path, required=True)
    assign.add_argument("--output", type=Path, required=True)
    assign.add_argument("--cross-validation", type=Path, required=True)
    assign.add_argument("--pcs", type=int, default=5)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "demo":
        metrics = run_demo(args.output, seed=args.seed)
        print(f"Demo written to {args.output}")
        print(f"LOO assignment accuracy: {metrics['leave_one_out_accuracy']:.3f}")
    elif args.command == "validate":
        samples = load_and_validate_samples(
            args.samples, check_files=not args.skip_file_check
        )
        print(f"Validated {len(samples)} samples")
    elif args.command == "assign":
        scores = pd.read_csv(args.scores, sep=r"\s+")
        sample_column = "#IID" if "#IID" in scores.columns else "IID"
        scores = scores.set_index(sample_column).filter(regex=r"^PC")
        metadata = pd.read_csv(args.samples, sep="\t", dtype=str).set_index(
            "sample_id"
        )
        assignments = nearest_centroid_assignments(
            scores, metadata, n_pcs=args.pcs
        )
        cross_validation = leave_one_out_accuracy(
            scores, metadata, n_pcs=args.pcs
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        assignments.to_csv(args.output, sep="\t")
        cross_validation.to_csv(args.cross_validation, sep="\t")
        accuracy = cross_validation["correct"].mean()
        print(f"Reference leave-one-out accuracy: {accuracy:.3f}")


if __name__ == "__main__":
    main()
