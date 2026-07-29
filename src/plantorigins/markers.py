"""Cross-validated gene and SNP ranking for geographic provenance.

The functions in this module deliberately separate three questions:

1. Is a variant technically reliable enough to evaluate?
2. Does the gene containing that variant improve population discrimination?
3. Within a retained gene, which SNPs carry stable, non-redundant signal?

The resulting score is an explicit, configurable engineering rank.  It is not
presented as a published forensic likelihood ratio or as an unbiased estimate
of final assignment accuracy.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PLINK_METADATA_COLUMNS = {
    "#FID",
    "FID",
    "#IID",
    "IID",
    "SID",
    "PAT",
    "MAT",
    "SEX",
    "PHENOTYPE",
}


@dataclass(frozen=True)
class MarkerSelectionConfig:
    """Configuration for cross-validated marker ranking."""

    population_column: str = "population"
    role_column: str = "role"
    reference_role: str = "reference"
    group_column: str | None = "locality"
    n_splits: int = 2
    permutation_repeats: int = 3
    random_seed: int = 353
    min_call_rate: float = 0.90
    min_maf: float = 0.05
    max_heterozygosity: float = 0.80
    top_genes: int = 30
    snp_candidates_per_gene: int = 25
    top_snps_per_gene: int = 3
    max_markers: int = 96
    min_gene_contribution: float = 0.0
    min_gene_selection_frequency: float = 0.50
    min_snp_evaluation_frequency: float = 0.50
    classifier_c: float = 1.0
    gene_weight: float = 0.35
    snp_weight: float = 0.35
    frequency_weight: float = 0.20
    technical_weight: float = 0.10

    def validate(self) -> None:
        """Reject settings that would make the ranking ambiguous or unstable."""
        if self.n_splits < 2:
            raise ValueError("n_splits must be at least 2")
        if self.permutation_repeats < 1:
            raise ValueError("permutation_repeats must be at least 1")
        if not 0 < self.min_call_rate <= 1:
            raise ValueError("min_call_rate must be in (0, 1]")
        if not 0 <= self.min_maf <= 0.5:
            raise ValueError("min_maf must be in [0, 0.5]")
        if not 0 <= self.max_heterozygosity <= 1:
            raise ValueError("max_heterozygosity must be in [0, 1]")
        if self.top_genes < 1 or self.top_snps_per_gene < 1:
            raise ValueError("top_genes and top_snps_per_gene must be positive")
        if self.snp_candidates_per_gene < self.top_snps_per_gene:
            raise ValueError(
                "snp_candidates_per_gene cannot be smaller than "
                "top_snps_per_gene"
            )
        weights = (
            self.gene_weight,
            self.snp_weight,
            self.frequency_weight,
            self.technical_weight,
        )
        if any(weight < 0 for weight in weights):
            raise ValueError("marker score weights cannot be negative")
        if not np.isclose(sum(weights), 1.0):
            raise ValueError("marker score weights must sum to 1")


@dataclass(frozen=True)
class MarkerSelectionResult:
    """All tabular and machine-readable outputs from one ranking run."""

    variant_qc: pd.DataFrame
    fold_assignments: pd.DataFrame
    gene_scores: pd.DataFrame
    snp_scores: pd.DataFrame
    selected_markers: pd.DataFrame
    summary: dict[str, object]


def load_plink_additive_matrix(path: Path) -> pd.DataFrame:
    """Load a PLINK 2 ``--export A`` file as samples by variant dosages.

    Parameters
    ----------
    path
        PLINK ``.raw`` file.  The sample identifier must be in ``IID`` or
        ``#IID``.  Standard pedigree/phenotype columns are ignored.

    Returns
    -------
    pandas.DataFrame
        Numeric ALT/A1 dosages (0, 1, 2, or missing), indexed by sample ID.
        Column names still contain PLINK's optional allele suffix; they are
        reconciled to PVAR IDs by :func:`align_variant_annotations`.
    """
    table = pd.read_csv(path, sep=r"\s+", na_values=["NA", "nan", "."])
    sample_column = "#IID" if "#IID" in table.columns else "IID"
    if sample_column not in table.columns:
        raise ValueError("PLINK dosage file must contain IID or #IID")
    if table[sample_column].duplicated().any():
        raise ValueError("PLINK dosage file contains duplicate sample IDs")

    variant_columns = [
        column
        for column in table.columns
        if column not in PLINK_METADATA_COLUMNS
    ]
    if not variant_columns:
        raise ValueError("PLINK dosage file contains no variant columns")
    matrix = table.set_index(sample_column)[variant_columns]
    matrix = matrix.apply(pd.to_numeric, errors="coerce")
    matrix.index = matrix.index.astype(str)
    return matrix


def load_pvar(path: Path) -> pd.DataFrame:
    """Load a PLINK PVAR table while preserving the ``#CHROM`` header."""
    metadata_lines = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("##"):
                metadata_lines += 1
            else:
                break
    variants = pd.read_csv(path, sep=r"\s+", skiprows=metadata_lines, dtype=str)
    required = {"#CHROM", "POS", "ID", "REF", "ALT"}
    missing = required.difference(variants.columns)
    if missing:
        raise ValueError("PVAR is missing columns: " + ", ".join(sorted(missing)))
    if variants["ID"].duplicated().any():
        raise ValueError("PVAR variant IDs must be unique")
    variants = variants.rename(
        columns={"#CHROM": "chrom", "POS": "position", "ID": "variant_id"}
    )
    variants["gene"] = variants["chrom"]
    return variants.set_index("variant_id", drop=False)


def _resolve_plink_column(column: str, variant_ids: set[str]) -> str | None:
    if column in variant_ids:
        return column
    if "_" in column:
        candidate = column.rsplit("_", 1)[0]
        if candidate in variant_ids:
            return candidate
    return None


def align_variant_annotations(
    genotypes: pd.DataFrame,
    variants: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconcile PLINK dosage column names to exact PVAR variant IDs."""
    variant_ids = set(variants.index.astype(str))
    rename: dict[str, str] = {}
    unresolved: list[str] = []
    for column in genotypes.columns.astype(str):
        resolved = _resolve_plink_column(column, variant_ids)
        if resolved is None:
            unresolved.append(column)
        else:
            rename[column] = resolved
    if unresolved:
        preview = ", ".join(unresolved[:5])
        raise ValueError(
            f"{len(unresolved)} dosage columns could not be matched to PVAR IDs: "
            f"{preview}"
        )
    aligned = genotypes.rename(columns=rename)
    if aligned.columns.duplicated().any():
        raise ValueError("Allele suffix removal produced duplicate variant IDs")
    annotations = variants.loc[aligned.columns].copy()
    return aligned, annotations


def compute_variant_qc(
    genotypes: pd.DataFrame,
    annotations: pd.DataFrame,
    config: MarkerSelectionConfig,
) -> pd.DataFrame:
    """Compute unsupervised technical reliability metrics for each SNP."""
    called = genotypes.notna()
    call_rate = called.mean(axis=0)
    allele_frequency = genotypes.mean(axis=0, skipna=True) / 2.0
    maf = np.minimum(allele_frequency, 1.0 - allele_frequency)
    heterozygosity = genotypes.eq(1).sum(axis=0) / called.sum(axis=0).replace(0, np.nan)

    qc = annotations.loc[genotypes.columns].copy()
    if "variant_id" not in qc:
        qc["variant_id"] = qc.index.astype(str)
    qc["call_rate"] = call_rate
    qc["allele_frequency"] = allele_frequency
    qc["maf"] = maf
    qc["heterozygosity"] = heterozygosity.fillna(0.0)

    pass_call = qc["call_rate"].ge(config.min_call_rate)
    pass_maf = qc["maf"].ge(config.min_maf)
    pass_heterozygosity = qc["heterozygosity"].le(
        config.max_heterozygosity
    )
    qc["technical_pass"] = pass_call & pass_maf & pass_heterozygosity

    def reasons(row: pd.Series) -> str:
        failed: list[str] = []
        if row["call_rate"] < config.min_call_rate:
            failed.append("call_rate")
        if row["maf"] < config.min_maf:
            failed.append("maf")
        if row["heterozygosity"] > config.max_heterozygosity:
            failed.append("heterozygosity")
        return ";".join(failed)

    qc["technical_fail_reasons"] = qc.apply(reasons, axis=1)
    # A descriptive 0-1 component, not a probability.  The fourth root keeps
    # uncommon but technically sound population markers from being over-penalized.
    qc["technical_score"] = qc["call_rate"] * np.power(
        np.clip(2.0 * qc["maf"], 0.0, 1.0), 0.25
    )
    return qc


def make_selection_folds(
    metadata: pd.DataFrame,
    config: MarkerSelectionConfig,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], pd.DataFrame, int]:
    """Construct population-stratified folds with locality groups held out."""
    population = metadata[config.population_column].astype(str)
    if population.nunique() < 2:
        raise ValueError("At least two reference populations are required")

    if config.group_column:
        if config.group_column not in metadata:
            raise ValueError(
                f"Metadata is missing group column {config.group_column!r}"
            )
        groups = metadata[config.group_column].fillna("").astype(str)
        if groups.eq("").any():
            raise ValueError(
                f"{config.group_column} cannot be empty for grouped validation"
            )
        groups_per_population = (
            pd.DataFrame({"population": population, "group": groups})
            .drop_duplicates()
            .groupby("population")["group"]
            .nunique()
        )
        effective_splits = min(
            config.n_splits, int(groups_per_population.min())
        )
        if effective_splits < 2:
            raise ValueError(
                "Grouped validation requires at least two distinct groups "
                "within every population. Add more localities or explicitly "
                "run ungrouped exploratory validation."
            )
        splitter = StratifiedGroupKFold(
            n_splits=effective_splits,
            shuffle=True,
            random_state=config.random_seed,
        )
        split_iterator = splitter.split(
            np.zeros(len(metadata)), population, groups
        )
    else:
        groups = pd.Series("", index=metadata.index)
        minimum_class_size = int(population.value_counts().min())
        effective_splits = min(config.n_splits, minimum_class_size)
        if effective_splits < 2:
            raise ValueError("Every population needs at least two samples")
        splitter = StratifiedKFold(
            n_splits=effective_splits,
            shuffle=True,
            random_state=config.random_seed,
        )
        split_iterator = splitter.split(np.zeros(len(metadata)), population)

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    assignment_rows: list[dict[str, object]] = []
    for fold_number, (train_index, validation_index) in enumerate(
        split_iterator, start=1
    ):
        train_classes = set(population.iloc[train_index])
        validation_classes = set(population.iloc[validation_index])
        if not validation_classes.issubset(train_classes):
            raise ValueError(
                f"Fold {fold_number} contains a population absent from training"
            )
        if config.group_column:
            train_groups = set(groups.iloc[train_index])
            validation_groups = set(groups.iloc[validation_index])
            if train_groups.intersection(validation_groups):
                raise RuntimeError("A locality leaked between train and validation")
        folds.append((train_index, validation_index))
        for position in validation_index:
            assignment_rows.append(
                {
                    "sample_id": metadata.index[position],
                    "fold": fold_number,
                    "population": population.iloc[position],
                    "held_out_group": groups.iloc[position],
                }
            )
    assignments = pd.DataFrame(assignment_rows).set_index("sample_id")
    return folds, assignments, effective_splits


def _build_classifier(
    columns: Iterable[str],
    config: MarkerSelectionConfig,
) -> Pipeline:
    columns = list(columns)
    preprocessing = ColumnTransformer(
        [
            (
                "dosage",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="mean")),
                        ("scale", StandardScaler()),
                    ]
                ),
                columns,
            )
        ],
        remainder="drop",
    )
    return Pipeline(
        [
            ("preprocess", preprocessing),
            (
                "classifier",
                LogisticRegression(
                    C=config.classifier_c,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=config.random_seed,
                ),
            ),
        ]
    )


def _permutation_drop(
    model: Pipeline,
    validation: pd.DataFrame,
    labels: pd.Series,
    columns: list[str],
    baseline: float,
    repeats: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    drops: list[float] = []
    values = validation[columns].to_numpy(copy=True)
    for _ in range(repeats):
        permuted = validation.copy()
        order = rng.permutation(len(validation))
        # One row permutation is shared across the whole block, preserving LD
        # within a gene while breaking its association with population labels.
        permuted.loc[:, columns] = values[order]
        score = balanced_accuracy_score(labels, model.predict(permuted))
        drops.append(baseline - score)
    return float(np.mean(drops)), float(np.std(drops, ddof=0))


def _frequency_contrast(
    training: pd.DataFrame,
    population: pd.Series,
) -> pd.Series:
    """Maximum minus minimum population ALT-allele frequency."""
    frequency = training.groupby(population).mean() / 2.0
    return frequency.max(axis=0) - frequency.min(axis=0)


def _percentile_component(values: pd.Series) -> pd.Series:
    if values.empty:
        return values.astype(float)
    return values.rank(method="average", pct=True).fillna(0.0)


def select_markers(
    genotypes: pd.DataFrame,
    metadata: pd.DataFrame,
    annotations: pd.DataFrame,
    config: MarkerSelectionConfig | None = None,
) -> MarkerSelectionResult:
    """Rank genes and SNPs using repeated, fold-local permutation importance.

    Only rows whose role equals ``reference_role`` are used.  Unknown samples
    remain untouched for later provenance prediction.
    """
    config = config or MarkerSelectionConfig()
    config.validate()

    required_metadata = {
        config.population_column,
        config.role_column,
    }
    if config.group_column:
        required_metadata.add(config.group_column)
    missing_metadata = required_metadata.difference(metadata.columns)
    if missing_metadata:
        raise ValueError(
            "Metadata is missing columns: "
            + ", ".join(sorted(missing_metadata))
        )

    common = genotypes.index.intersection(metadata.index)
    if common.empty:
        raise ValueError("Genotypes and metadata contain no common samples")
    genotypes = genotypes.loc[common]
    metadata = metadata.loc[common]
    reference_mask = metadata[config.role_column].eq(config.reference_role)
    genotypes = genotypes.loc[reference_mask]
    metadata = metadata.loc[reference_mask]
    if len(metadata) < 6:
        raise ValueError("Marker ranking requires at least six reference samples")

    annotations = annotations.loc[genotypes.columns].copy()
    if "gene" not in annotations:
        raise ValueError("Variant annotations must contain a gene column")
    variant_qc = compute_variant_qc(genotypes, annotations, config)
    passed_variants = variant_qc.index[variant_qc["technical_pass"]].tolist()
    if len(passed_variants) < 2:
        raise ValueError("Fewer than two variants passed technical QC")
    genotypes = genotypes.loc[:, passed_variants]
    annotations = annotations.loc[passed_variants]

    folds, fold_assignments, effective_splits = make_selection_folds(
        metadata, config
    )
    genes = annotations["gene"].astype(str)
    gene_to_variants = {
        gene: genes.index[genes.eq(gene)].tolist()
        for gene in sorted(genes.unique())
    }

    rng = np.random.default_rng(config.random_seed)
    gene_rows: list[dict[str, object]] = []
    snp_rows: list[dict[str, object]] = []
    population = metadata[config.population_column].astype(str)

    for fold_number, (train_index, validation_index) in enumerate(
        folds, start=1
    ):
        training = genotypes.iloc[train_index]
        validation = genotypes.iloc[validation_index]
        train_labels = population.iloc[train_index]
        validation_labels = population.iloc[validation_index]
        model = _build_classifier(genotypes.columns, config)
        model.fit(training, train_labels)
        baseline = balanced_accuracy_score(
            validation_labels, model.predict(validation)
        )

        fold_gene_scores: list[tuple[str, float]] = []
        for gene, variants in gene_to_variants.items():
            mean_drop, std_drop = _permutation_drop(
                model,
                validation,
                validation_labels,
                variants,
                baseline,
                config.permutation_repeats,
                rng,
            )
            fold_gene_scores.append((gene, mean_drop))
            gene_rows.append(
                {
                    "fold": fold_number,
                    "gene": gene,
                    "n_variants": len(variants),
                    "baseline_balanced_accuracy": baseline,
                    "contribution": mean_drop,
                    "contribution_std": std_drop,
                }
            )

        ranked_genes = sorted(
            fold_gene_scores, key=lambda item: (-item[1], item[0])
        )
        retained_in_fold = {
            gene
            for gene, contribution in ranked_genes[: config.top_genes]
            if contribution > config.min_gene_contribution
        }
        for row in gene_rows:
            if row["fold"] == fold_number:
                row["selected_in_fold"] = row["gene"] in retained_in_fold

        frequency_contrast = _frequency_contrast(training, train_labels)
        for gene in sorted(retained_in_fold):
            candidates = gene_to_variants[gene]
            candidates = sorted(
                candidates,
                key=lambda variant: (
                    -float(frequency_contrast.get(variant, 0.0)),
                    variant,
                ),
            )[: config.snp_candidates_per_gene]
            for variant in candidates:
                mean_drop, std_drop = _permutation_drop(
                    model,
                    validation,
                    validation_labels,
                    [variant],
                    baseline,
                    config.permutation_repeats,
                    rng,
                )
                snp_rows.append(
                    {
                        "fold": fold_number,
                        "variant_id": variant,
                        "gene": gene,
                        "baseline_balanced_accuracy": baseline,
                        "permutation_contribution": mean_drop,
                        "permutation_contribution_std": std_drop,
                        "frequency_contrast": float(
                            frequency_contrast.get(variant, 0.0)
                        ),
                    }
                )

    gene_fold_scores = pd.DataFrame(gene_rows)
    gene_scores = (
        gene_fold_scores.groupby("gene", sort=True)
        .agg(
            n_variants=("n_variants", "first"),
            mean_contribution=("contribution", "mean"),
            median_contribution=("contribution", "median"),
            contribution_std=("contribution", "std"),
            positive_frequency=("contribution", lambda x: float((x > 0).mean())),
            selection_frequency=("selected_in_fold", "mean"),
            mean_baseline_balanced_accuracy=(
                "baseline_balanced_accuracy",
                "mean",
            ),
        )
        .fillna({"contribution_std": 0.0})
    )
    gene_scores["gene_component"] = _percentile_component(
        gene_scores["mean_contribution"]
    )
    gene_scores["_gene_sort"] = gene_scores.index.astype(str)
    gene_scores = gene_scores.sort_values(
        ["mean_contribution", "positive_frequency", "_gene_sort"],
        ascending=[False, False, True],
    ).drop(columns="_gene_sort")
    gene_scores["rank"] = np.arange(1, len(gene_scores) + 1)
    eligible_genes = gene_scores[
        gene_scores["mean_contribution"].gt(config.min_gene_contribution)
        & gene_scores["selection_frequency"].ge(
            config.min_gene_selection_frequency
        )
    ].head(config.top_genes)
    selected_genes = set(eligible_genes.index)
    gene_scores["selected"] = gene_scores.index.isin(selected_genes)

    snp_fold_scores = pd.DataFrame(snp_rows)
    if snp_fold_scores.empty:
        snp_scores = pd.DataFrame(
            columns=[
                "variant_id",
                "gene",
                "permutation_contribution",
                "frequency_contrast",
                "marker_score",
                "selected",
            ]
        ).set_index("variant_id")
    else:
        snp_scores = (
            snp_fold_scores.groupby(["variant_id", "gene"], sort=True)
            .agg(
                permutation_contribution=(
                    "permutation_contribution",
                    "mean",
                ),
                permutation_contribution_std=(
                    "permutation_contribution",
                    "std",
                ),
                positive_frequency=(
                    "permutation_contribution",
                    lambda x: float((x > 0).mean()),
                ),
                evaluated_folds=("fold", "nunique"),
                frequency_contrast=("frequency_contrast", "mean"),
            )
            .reset_index()
            .set_index("variant_id")
        )
        snp_scores["evaluation_frequency"] = (
            snp_scores["evaluated_folds"] / effective_splits
        )
        annotation_columns = [
            column
            for column in ("chrom", "position", "REF", "ALT")
            if column in annotations
        ]
        snp_scores = snp_scores.join(
            annotations[annotation_columns], how="left"
        )
        snp_scores = snp_scores.join(
            variant_qc[
                [
                    "call_rate",
                    "maf",
                    "heterozygosity",
                    "technical_score",
                ]
            ],
            how="left",
        )
        snp_scores["gene_contribution"] = snp_scores["gene"].map(
            gene_scores["mean_contribution"]
        )
        snp_scores["gene_selection_frequency"] = snp_scores["gene"].map(
            gene_scores["selection_frequency"]
        )
        snp_scores["gene_component"] = snp_scores["gene"].map(
            gene_scores["gene_component"]
        )
        snp_scores["snp_component"] = _percentile_component(
            snp_scores["permutation_contribution"]
        )
        snp_scores["frequency_component"] = _percentile_component(
            snp_scores["frequency_contrast"]
        )
        snp_scores["marker_score"] = (
            config.gene_weight * snp_scores["gene_component"]
            + config.snp_weight * snp_scores["snp_component"]
            + config.frequency_weight * snp_scores["frequency_component"]
            + config.technical_weight * snp_scores["technical_score"]
        )
        snp_scores = snp_scores.sort_values(
            [
                "marker_score",
                "permutation_contribution",
                "frequency_contrast",
            ],
            ascending=False,
        )
        snp_scores["selected"] = False

        selected_ids: list[str] = []
        for gene in gene_scores.index[gene_scores["selected"]]:
            candidates = snp_scores[
                snp_scores["gene"].eq(gene)
                & snp_scores["evaluation_frequency"].ge(
                    config.min_snp_evaluation_frequency
                )
            ]
            selected_ids.extend(
                candidates.head(config.top_snps_per_gene).index.tolist()
            )
        selected_ids = (
            snp_scores.loc[snp_scores.index.intersection(selected_ids)]
            .sort_values("marker_score", ascending=False)
            .head(config.max_markers)
            .index.tolist()
        )
        snp_scores.loc[
            snp_scores.index.intersection(selected_ids), "selected"
        ] = True

    selected_markers = snp_scores[snp_scores["selected"]].copy()
    selected_markers = selected_markers.sort_values(
        ["marker_score", "gene"], ascending=[False, True]
    )
    selected_markers.insert(
        0, "panel_rank", np.arange(1, len(selected_markers) + 1)
    )

    warnings: list[str] = [
        "Cross-validated importance is used for marker selection and is not an "
        "independent estimate of final provenance accuracy.",
        "The combined marker_score is a configurable engineering rank, not a "
        "forensic likelihood ratio.",
    ]
    if not config.group_column:
        warnings.append(
            "Validation is sample-stratified rather than locality-held-out; "
            "results are exploratory and may be geographically optimistic."
        )
    if selected_markers.empty:
        warnings.append(
            "No marker met the stability thresholds; the workflow did not force "
            "a diagnostic panel."
        )

    summary: dict[str, object] = {
        "reference_samples": int(len(metadata)),
        "input_variants": int(len(variant_qc)),
        "technical_pass_variants": int(variant_qc["technical_pass"].sum()),
        "genes_evaluated": int(len(gene_scores)),
        "genes_selected": int(gene_scores["selected"].sum()),
        "markers_selected": int(len(selected_markers)),
        "effective_folds": int(effective_splits),
        "mean_selection_fold_balanced_accuracy": float(
            gene_fold_scores.groupby("fold")[
                "baseline_balanced_accuracy"
            ].first().mean()
        ),
        "configuration": asdict(config),
        "warnings": warnings,
    }
    return MarkerSelectionResult(
        variant_qc=variant_qc,
        fold_assignments=fold_assignments,
        gene_scores=gene_scores,
        snp_scores=snp_scores,
        selected_markers=selected_markers,
        summary=summary,
    )


def write_marker_selection_outputs(
    result: MarkerSelectionResult,
    output_dir: Path,
) -> None:
    """Write the stable TSV/JSON output contract used by Snakemake."""
    output_dir.mkdir(parents=True, exist_ok=True)
    result.variant_qc.to_csv(output_dir / "variant_qc.tsv", sep="\t", index=False)
    result.fold_assignments.to_csv(
        output_dir / "fold_assignments.tsv", sep="\t"
    )
    result.gene_scores.to_csv(output_dir / "gene_scores.tsv", sep="\t")
    result.snp_scores.to_csv(output_dir / "snp_scores.tsv", sep="\t")
    result.selected_markers.to_csv(
        output_dir / "selected_markers.tsv", sep="\t"
    )
    (output_dir / "summary.json").write_text(
        json.dumps(result.summary, indent=2) + "\n",
        encoding="utf-8",
    )


def run_marker_selection_from_files(
    genotype_path: Path,
    variant_path: Path,
    sample_path: Path,
    output_dir: Path,
    config: MarkerSelectionConfig | None = None,
) -> MarkerSelectionResult:
    """Load PLINK/metadata inputs, rank markers, and write all outputs."""
    genotypes = load_plink_additive_matrix(genotype_path)
    variants = load_pvar(variant_path)
    genotypes, variants = align_variant_annotations(genotypes, variants)
    metadata = pd.read_csv(sample_path, sep="\t", dtype=str).fillna("")
    if "sample_id" not in metadata:
        raise ValueError("Sample table must contain sample_id")
    metadata = metadata.set_index("sample_id", drop=False)
    result = select_markers(genotypes, metadata, variants, config=config)
    write_marker_selection_outputs(result, output_dir)
    return result
