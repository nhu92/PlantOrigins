from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from plantorigins.markers import (
    MarkerSelectionConfig,
    align_variant_annotations,
    load_plink_additive_matrix,
    load_pvar,
    make_selection_folds,
    select_markers,
    write_marker_selection_outputs,
)


def synthetic_marker_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(353)
    populations = ["NORTH", "CENTRAL", "SOUTH"]
    sample_ids: list[str] = []
    metadata_rows: list[dict[str, str]] = []
    genotype_rows: list[np.ndarray] = []

    genes = {
        "gene_signal": np.array([0.04, 0.50, 0.96]),
        "gene_weak": np.array([0.20, 0.50, 0.80]),
        "gene_noise": np.array([0.50, 0.50, 0.50]),
    }
    variant_ids = [
        f"{gene}:{position}:A:G"
        for gene in genes
        for position in range(1, 7)
    ]

    for population_index, population in enumerate(populations):
        frequencies = np.concatenate(
            [
                np.repeat(genes[gene][population_index], 6)
                for gene in genes
            ]
        )
        for locality_index in range(3):
            locality = f"{population}_L{locality_index + 1}"
            for sample_index in range(4):
                sample_id = (
                    f"{population}_{locality_index + 1}_{sample_index + 1}"
                )
                sample_ids.append(sample_id)
                metadata_rows.append(
                    {
                        "sample_id": sample_id,
                        "population": population,
                        "role": "reference",
                        "locality": locality,
                    }
                )
                genotype_rows.append(rng.binomial(2, frequencies))

    genotypes = pd.DataFrame(
        genotype_rows, index=sample_ids, columns=variant_ids, dtype=float
    )
    metadata = pd.DataFrame(metadata_rows).set_index("sample_id", drop=False)
    annotations = pd.DataFrame(
        {
            "variant_id": variant_ids,
            "chrom": [variant.split(":", 1)[0] for variant in variant_ids],
            "position": [
                variant.split(":")[1] for variant in variant_ids
            ],
            "REF": "A",
            "ALT": "G",
            "gene": [variant.split(":", 1)[0] for variant in variant_ids],
        }
    ).set_index("variant_id", drop=False)
    return genotypes, metadata, annotations


def test_localities_do_not_leak_between_folds() -> None:
    _, metadata, _ = synthetic_marker_data()
    config = MarkerSelectionConfig(n_splits=3)
    folds, assignments, effective = make_selection_folds(metadata, config)

    assert effective == 3
    assert assignments.index.nunique() == len(metadata)
    for train_index, validation_index in folds:
        training = set(metadata.iloc[train_index]["locality"])
        validation = set(metadata.iloc[validation_index]["locality"])
        assert training.isdisjoint(validation)


def test_signal_gene_and_snps_are_ranked(tmp_path: Path) -> None:
    genotypes, metadata, annotations = synthetic_marker_data()
    config = MarkerSelectionConfig(
        n_splits=3,
        permutation_repeats=4,
        top_genes=2,
        snp_candidates_per_gene=6,
        top_snps_per_gene=2,
        max_markers=4,
        min_gene_selection_frequency=0.34,
    )
    result = select_markers(genotypes, metadata, annotations, config)

    assert result.gene_scores.index[0] == "gene_signal"
    assert result.gene_scores.loc["gene_signal", "selected"]
    assert not result.selected_markers.empty
    assert "gene_signal" in set(result.selected_markers["gene"])
    assert result.summary["effective_folds"] == 3

    write_marker_selection_outputs(result, tmp_path)
    assert (tmp_path / "gene_scores.tsv").exists()
    assert (tmp_path / "selected_markers.tsv").exists()
    assert (tmp_path / "summary.json").exists()


def test_plink_raw_and_pvar_ids_are_reconciled(tmp_path: Path) -> None:
    raw = tmp_path / "candidates.raw"
    raw.write_text(
        "#FID IID PAT MAT SEX PHENOTYPE gene1:10:A:G_G gene2:20:C:T_T\n"
        "S1 S1 0 0 0 -9 0 2\n"
        "S2 S2 0 0 0 -9 1 NA\n",
        encoding="utf-8",
    )
    pvar = tmp_path / "cohort.pvar"
    pvar.write_text(
        "##fileformat=VCFv4.2\n"
        "#CHROM\tPOS\tID\tREF\tALT\n"
        "gene1\t10\tgene1:10:A:G\tA\tG\n"
        "gene2\t20\tgene2:20:C:T\tC\tT\n",
        encoding="utf-8",
    )

    genotypes = load_plink_additive_matrix(raw)
    variants = load_pvar(pvar)
    genotypes, variants = align_variant_annotations(genotypes, variants)

    assert genotypes.columns.tolist() == ["gene1:10:A:G", "gene2:20:C:T"]
    assert variants["gene"].tolist() == ["gene1", "gene2"]
    assert np.isnan(genotypes.loc["S2", "gene2:20:C:T"])
