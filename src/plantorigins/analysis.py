from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class PCAResult:
    scores: pd.DataFrame
    loadings: pd.DataFrame
    explained_variance: np.ndarray
    transformed: np.ndarray


def run_pca(genotypes: pd.DataFrame, n_components: int = 10) -> PCAResult:
    """Run PCA on a samples-by-variants dosage matrix."""
    if genotypes.shape[0] < 3:
        raise ValueError("PCA requires at least three samples")
    if genotypes.shape[1] < 2:
        raise ValueError("PCA requires at least two variants")

    values = SimpleImputer(strategy="mean").fit_transform(genotypes)
    values = StandardScaler().fit_transform(values)
    n_components = min(n_components, values.shape[0] - 1, values.shape[1])
    model = PCA(n_components=n_components, random_state=0)
    transformed = model.fit_transform(values)

    columns = [f"PC{i + 1}" for i in range(n_components)]
    scores = pd.DataFrame(transformed, index=genotypes.index, columns=columns)
    loadings = pd.DataFrame(
        model.components_.T, index=genotypes.columns, columns=columns
    )
    return PCAResult(
        scores=scores,
        loadings=loadings,
        explained_variance=model.explained_variance_ratio_,
        transformed=transformed,
    )


def nearest_centroid_assignments(
    scores: pd.DataFrame,
    metadata: pd.DataFrame,
    population_column: str = "population",
    training_column: str = "role",
    n_pcs: int = 5,
) -> pd.DataFrame:
    """Assign samples to the nearest reference-population centroid in PCA space."""
    common = scores.index.intersection(metadata.index)
    scores = scores.loc[common]
    metadata = metadata.loc[common]
    dimensions = scores.columns[: min(n_pcs, scores.shape[1])]
    reference_mask = metadata[training_column].eq("reference")
    reference = scores.loc[reference_mask, dimensions]
    labels = metadata.loc[reference_mask, population_column]

    if reference.empty or labels.nunique() < 2:
        raise ValueError("At least two reference populations are required")

    centroids = reference.groupby(labels).mean()
    rows: list[dict[str, object]] = []
    for sample_id, point in scores[dimensions].iterrows():
        distances = np.sqrt(((centroids - point) ** 2).sum(axis=1))
        ordered = distances.sort_values()
        confidence = 1.0
        if len(ordered) > 1 and ordered.iloc[1] > 0:
            confidence = 1.0 - ordered.iloc[0] / ordered.iloc[1]
        rows.append(
            {
                "sample_id": sample_id,
                "observed_population": metadata.at[sample_id, population_column],
                "role": metadata.at[sample_id, training_column],
                "assigned_population": ordered.index[0],
                "distance": ordered.iloc[0],
                "relative_separation": confidence,
            }
        )
    return pd.DataFrame(rows).set_index("sample_id")


def leave_one_out_accuracy(
    scores: pd.DataFrame,
    metadata: pd.DataFrame,
    population_column: str = "population",
    n_pcs: int = 5,
) -> pd.DataFrame:
    """Estimate assignment accuracy among reference samples without self leakage."""
    references = metadata.index[metadata["role"].eq("reference")]
    dimensions = scores.columns[: min(n_pcs, scores.shape[1])]
    rows: list[dict[str, object]] = []

    for sample_id in references:
        train_ids = references.drop(sample_id)
        centroids = (
            scores.loc[train_ids, dimensions]
            .groupby(metadata.loc[train_ids, population_column])
            .mean()
        )
        point = scores.loc[sample_id, dimensions]
        distances = np.sqrt(((centroids - point) ** 2).sum(axis=1))
        prediction = distances.idxmin()
        observed = metadata.at[sample_id, population_column]
        rows.append(
            {
                "sample_id": sample_id,
                "observed_population": observed,
                "assigned_population": prediction,
                "correct": prediction == observed,
            }
        )
    return pd.DataFrame(rows).set_index("sample_id")


def plot_pca(
    scores: pd.DataFrame,
    metadata: pd.DataFrame,
    explained_variance: np.ndarray,
    output: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    populations = sorted(metadata["population"].dropna().unique())
    colors = plt.get_cmap("tab10")

    for index, population in enumerate(populations):
        mask = metadata["population"].eq(population)
        known = mask & metadata["role"].eq("reference")
        unknown = mask & metadata["role"].eq("unknown")
        ax.scatter(
            scores.loc[known, "PC1"],
            scores.loc[known, "PC2"],
            label=population,
            color=colors(index % 10),
            alpha=0.8,
            s=50,
        )
        if unknown.any():
            ax.scatter(
                scores.loc[unknown, "PC1"],
                scores.loc[unknown, "PC2"],
                color=colors(index % 10),
                marker="*",
                edgecolor="black",
                s=180,
            )

    ax.set_xlabel(f"PC1 ({explained_variance[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({explained_variance[1] * 100:.1f}%)")
    ax.set_title("PlantOrigins population PCA")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)

