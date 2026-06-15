from pathlib import Path

from plantorigins.analysis import nearest_centroid_assignments, run_pca
from plantorigins.demo import run_demo, simulate_population_data


def test_simulation_shape() -> None:
    genotypes, metadata = simulate_population_data(
        populations=3,
        reference_per_population=4,
        unknown_per_population=1,
        variants=20,
    )
    assert genotypes.shape == (15, 20)
    assert metadata["role"].value_counts().to_dict() == {
        "reference": 12,
        "unknown": 3,
    }


def test_demo_outputs(tmp_path: Path) -> None:
    metrics = run_demo(tmp_path)
    assert metrics["leave_one_out_accuracy"] > 0.7
    assert (tmp_path / "pca.png").exists()
    assert (tmp_path / "provenance_assignments.tsv").exists()


def test_unknown_samples_are_assigned() -> None:
    genotypes, metadata = simulate_population_data(
        populations=3,
        reference_per_population=5,
        unknown_per_population=1,
        variants=100,
    )
    pca = run_pca(genotypes)
    assignments = nearest_centroid_assignments(pca.scores, metadata)
    unknown = assignments[assignments["role"].eq("unknown")]
    assert (unknown["assigned_population"] == unknown["observed_population"]).all()
