from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .analysis import (
    leave_one_out_accuracy,
    nearest_centroid_assignments,
    plot_pca,
    run_pca,
)


def simulate_population_data(
    seed: int = 353,
    populations: int = 3,
    reference_per_population: int = 12,
    unknown_per_population: int = 2,
    variants: int = 500,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate diploid SNP dosages with population-specific allele frequencies."""
    rng = np.random.default_rng(seed)
    ancestral = rng.beta(0.8, 0.8, size=variants)
    genotype_parts: list[np.ndarray] = []
    metadata_rows: list[dict[str, str]] = []
    sample_ids: list[str] = []

    for pop_index in range(populations):
        name = f"POP_{chr(65 + pop_index)}"
        drift = rng.normal(0, 0.15, size=variants)
        allele_frequency = np.clip(ancestral + drift, 0.02, 0.98)
        total = reference_per_population + unknown_per_population
        genotype_parts.append(
            rng.binomial(2, allele_frequency, size=(total, variants))
        )
        for sample_index in range(total):
            role = (
                "reference"
                if sample_index < reference_per_population
                else "unknown"
            )
            sample_id = f"{name}_{sample_index + 1:02d}"
            sample_ids.append(sample_id)
            metadata_rows.append(
                {
                    "sample_id": sample_id,
                    "population": name,
                    "role": role,
                    "locality": f"synthetic_{name}",
                }
            )

    matrix = np.vstack(genotype_parts).astype(float)
    missing = rng.random(matrix.shape) < 0.02
    matrix[missing] = np.nan
    genotype_columns = [f"locus_{i + 1:04d}" for i in range(variants)]
    genotypes = pd.DataFrame(matrix, index=sample_ids, columns=genotype_columns)
    metadata = pd.DataFrame(metadata_rows).set_index("sample_id")
    return genotypes, metadata


def run_demo(output_dir: Path, seed: int = 353) -> dict[str, float]:
    output_dir.mkdir(parents=True, exist_ok=True)
    genotypes, metadata = simulate_population_data(seed=seed)
    pca = run_pca(genotypes)
    assignments = nearest_centroid_assignments(pca.scores, metadata)
    cross_validation = leave_one_out_accuracy(pca.scores, metadata)

    genotypes.to_csv(output_dir / "synthetic_genotypes.tsv", sep="\t")
    metadata.to_csv(output_dir / "metadata.tsv", sep="\t")
    pca.scores.to_csv(output_dir / "pca_scores.tsv", sep="\t")
    assignments.to_csv(output_dir / "provenance_assignments.tsv", sep="\t")
    cross_validation.to_csv(output_dir / "leave_one_out.tsv", sep="\t")
    plot_pca(
        pca.scores,
        metadata,
        pca.explained_variance,
        output_dir / "pca.png",
    )

    metrics = {
        "samples": float(genotypes.shape[0]),
        "variants": float(genotypes.shape[1]),
        "pc1_variance": float(pca.explained_variance[0]),
        "pc2_variance": float(pca.explained_variance[1]),
        "leave_one_out_accuracy": float(cross_validation["correct"].mean()),
    }
    pd.Series(metrics, name="value").to_csv(
        output_dir / "demo_metrics.tsv", sep="\t", header=True
    )
    return metrics

