from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .analysis import leave_one_out_accuracy, nearest_centroid_assignments
from .demo import run_demo
from .markers import MarkerSelectionConfig, run_marker_selection_from_files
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

    markers = subparsers.add_parser(
        "rank-markers",
        help="rank provenance-informative genes and SNPs",
    )
    markers.add_argument(
        "--genotypes",
        type=Path,
        required=True,
        help="PLINK 2 additive dosage file produced by --export A",
    )
    markers.add_argument(
        "--variants",
        type=Path,
        required=True,
        help="PLINK PVAR containing variant-to-gene/contig annotations",
    )
    markers.add_argument("--samples", type=Path, required=True)
    markers.add_argument("--output-dir", type=Path, required=True)
    markers.add_argument("--population-column", default="population")
    markers.add_argument(
        "--group-column",
        default="locality",
        help="held-out grouping column; use 'none' for exploratory sample CV",
    )
    markers.add_argument("--folds", type=int, default=2)
    markers.add_argument("--permutation-repeats", type=int, default=3)
    markers.add_argument("--seed", type=int, default=353)
    markers.add_argument("--min-call-rate", type=float, default=0.90)
    markers.add_argument("--min-maf", type=float, default=0.05)
    markers.add_argument("--max-heterozygosity", type=float, default=0.80)
    markers.add_argument("--top-genes", type=int, default=30)
    markers.add_argument("--snp-candidates-per-gene", type=int, default=25)
    markers.add_argument("--top-snps-per-gene", type=int, default=3)
    markers.add_argument("--max-markers", type=int, default=96)
    markers.add_argument(
        "--min-gene-selection-frequency", type=float, default=0.50
    )
    markers.add_argument(
        "--min-snp-evaluation-frequency", type=float, default=0.50
    )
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
    elif args.command == "rank-markers":
        group_column = (
            None
            if args.group_column.strip().lower() in {"", "none", "null"}
            else args.group_column
        )
        config = MarkerSelectionConfig(
            population_column=args.population_column,
            group_column=group_column,
            n_splits=args.folds,
            permutation_repeats=args.permutation_repeats,
            random_seed=args.seed,
            min_call_rate=args.min_call_rate,
            min_maf=args.min_maf,
            max_heterozygosity=args.max_heterozygosity,
            top_genes=args.top_genes,
            snp_candidates_per_gene=args.snp_candidates_per_gene,
            top_snps_per_gene=args.top_snps_per_gene,
            max_markers=args.max_markers,
            min_gene_selection_frequency=args.min_gene_selection_frequency,
            min_snp_evaluation_frequency=args.min_snp_evaluation_frequency,
        )
        result = run_marker_selection_from_files(
            genotype_path=args.genotypes,
            variant_path=args.variants,
            sample_path=args.samples,
            output_dir=args.output_dir,
            config=config,
        )
        print(
            "Marker ranking written to "
            f"{args.output_dir}: "
            f"{result.summary['genes_selected']} genes and "
            f"{result.summary['markers_selected']} SNPs selected"
        )


if __name__ == "__main__":
    main()
