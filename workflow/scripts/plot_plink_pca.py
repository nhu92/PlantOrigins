from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eigenvec", type=Path, required=True)
    parser.add_argument("--eigenval", type=Path, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scores = pd.read_csv(args.eigenvec, sep=r"\s+")
    sample_column = "#IID" if "#IID" in scores.columns else "IID"
    metadata = pd.read_csv(args.samples, sep="\t", dtype=str)
    merged = scores.merge(
        metadata, left_on=sample_column, right_on="sample_id", how="left"
    )
    eigenvalues = pd.read_csv(
        args.eigenval, header=None, names=["value"]
    )["value"]
    variance = eigenvalues / eigenvalues.sum()

    fig, ax = plt.subplots(figsize=(8, 6))
    for population, group in merged.groupby("population", dropna=False):
        ax.scatter(group["PC1"], group["PC2"], label=population, s=45, alpha=0.8)
    ax.set_xlabel(f"PC1 ({variance.iloc[0] * 100:.1f}%)")
    ax.set_ylabel(f"PC2 ({variance.iloc[1] * 100:.1f}%)")
    ax.set_title("Angiosperms353 SNP PCA")
    ax.legend(frameon=False)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180)


if __name__ == "__main__":
    main()

