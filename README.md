# PlantOrigins

PlantOrigins is a demo and production-oriented workflow for recovering
Angiosperms353 loci with HybPiper, jointly calling population SNPs from the
original reads, visualizing population structure with PCA, and testing
geographic provenance assignment. It also ranks the contribution of individual
Angiosperms353 genes and SNPs to provenance discrimination using
locality-held-out cross-validation.

## Scientific design

HybPiper consensus FASTA files are used for locus recovery, paralog review, and
construction of a common target-region reference. SNPs are then called by
mapping every sample's original reads back to that common reference. Calling
SNPs only from one consensus sequence per sample would discard within-sample
heterozygosity and is not suitable for population inference.

The workflow is:

```text
FASTQ -> fastp -> HybPiper -> common supercontig reference
      -> BWA/SAMtools -> joint bcftools call -> SNP QC
      -> PLINK missingness/MAF QC -> LD pruning
      -> gene/SNP contribution ranking -> candidate diagnostic panel
      -> PCA and provenance baseline
```

PCA is an exploratory visualization, not by itself a provenance classifier.
The Python demo therefore reports a separate nearest-reference-centroid
assignment and leave-one-out accuracy. A real study should also use held-out
samples, geographic cross-validation, and an explicit assignment method such
as DAPC, assignPOP, rubias, or a model trained on genotype likelihoods.

## Quick demo

Create a Python environment and install the package:

```bash
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"
plantorigins demo --output results/demo
pytest
```

The demo writes a synthetic genotype matrix, PCA scores and plot, provenance
assignments, and leave-one-out results under `results/demo/`.

## Production workflow

The full workflow is intended for Linux or WSL2 because HybPiper and the
bioinformatics command-line stack are most reliable there.

```bash
conda env create -f envs/workflow.yaml
conda activate plantorigins-workflow
snakemake -s workflow/Snakefile --cores 8
```

Before running:

1. Download a Mega353 or taxon-specific protein target file to
   `resources/mega353.fasta`.
2. Replace `config/samples.tsv` with real paired FASTQ paths and population
   labels.
3. Set `reference_sample` in `config/config.yaml` to a deeply sequenced,
   non-admixed sample with high target recovery.
4. Inspect HybPiper paralog warnings and exclude suspect loci before final SNP
   calling.
5. Dry-run with
   `snakemake -s workflow/Snakefile --cores 1 --dry-run`.

The current production branch assumes diploid samples. Polyploids require
ploidy-aware joint calling plus allele-balance and fixed-heterozygosity filters;
do not run the diploid defaults on tetraploid material.

The workflow writes PCA results under `results/pca/` and nearest-centroid
provenance assignments plus reference leave-one-out validation under
`results/provenance/`. Treat the centroid result as a transparent baseline, not
the final forensic model.

Gene and SNP screening is written under `results/markers/`. The module applies
technical reliability filters, population-stratified locality holdouts,
grouped gene permutation, and conditional SNP permutation before nominating a
compact marker panel. See
[Gene and SNP contribution ranking](docs/marker_selection.md) for the score,
functions, exact input/output contract, and interpretation limits.

## Real public data

The recommended first benchmark is the 48-sample Omani wild olive dataset
`PRJNA1368620`, with eight sampled populations across three mountain regions.
See [public_datasets.md](docs/public_datasets.md) for the current dataset audit,
alternative datasets, caveats, and ENA manifest command.

## Important interpretation limits

- Population labels must describe geographic populations, not merely species.
- A single reference individual can cause mapping bias. Compare at least two
  candidate references or build a locus-wise longest-sequence reference.
- Exons may have too little within-species variation; HybPiper supercontigs
  retain informative flanking non-coding sequence.
- PCA clusters can reflect sequencing batch, relatedness, ploidy, missingness,
  or reference bias. Check these before interpreting geography.
- Provenance accuracy must be measured on held-out individuals. Reusing the
  same samples to define and test clusters gives optimistic results.

## Primary resources

- [HybPiper](https://github.com/mossmatters/HybPiper)
- [Angiosperms353 targets](https://github.com/mossmatters/Angiosperms353)
- [PLINK 2 PCA guidance](https://www.cog-genomics.org/plink/2.0/strat)
- [HybSeq SNP extraction reference workflow](https://github.com/lindsawi/HybSeq-SNP-Extraction)
