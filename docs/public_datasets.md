# Public Angiosperms353 population datasets

Checked on 2026-06-15.

## Recommended real-data demo

**Olea europaea subsp. cuspidata, Oman**

- BioProject: `PRJNA1368620` / SRA study `SRP652557`
- Paper: Al Jabri et al. (2026), DOI
  [10.3389/fpls.2026.1813482](https://doi.org/10.3389/fpls.2026.1813482)
- Design: 48 diploid individuals, eight populations, three mountain regions.
- Data: Angiosperms353, 150-bp paired-end Illumina reads.
- Published analysis: HybPiper recovery, 56,410 filtered nuclear SNPs, PCA,
  DAPC, STRUCTURE, FST, and AMOVA.
- Why it fits: it has replicated geographic populations and a strong
  north-south structure, so known samples can be hidden and treated as
  provenance-test samples.
- Caveat: ENA sample titles are generic. The run-to-population mapping must be
  recovered from the article supplement or confirmed with the authors before
  scoring provenance accuracy.

Create the current ENA manifest:

```bash
python scripts/ena_manifest.py PRJNA1368620 \
  --output data/manifests/olea_prjna1368620.tsv
```

For the first compute-limited run, use 18 samples: three samples from each of
the three Dhofar populations and three samples from each of three pooled Hajar
population sets. After the workflow is stable, run all 48 samples and use
leave-one-out or leave-one-population-out validation.

## Workflow smoke-test dataset

**Guadalupe Mountains National Park herbarium collection**

- BioProject: `PRJNA667845`
- Dryad: [10.5061/dryad.76hdr7sv3](https://doi.org/10.5061/dryad.76hdr7sv3)
- Paper: Slimp et al. (2021), DOI
  [10.1002/aps3.11419](https://doi.org/10.1002/aps3.11419)
- Design: 95 specimens from 24 species, generally four individuals per
  species.
- Strength: raw reads, HybPiper output, species references, and VCFs are
  public, making it useful for checking assembly and SNP-call reproducibility.
- Limitation: it is not a provenance benchmark because it lacks replicated,
  geographically distinct populations within a focal species.

## Polyploid extension dataset

**Androsace cantabrica, Spain**

- Reported BioProject: `PRJEB90944`
- Paper: Liang et al. (2025), DOI
  [10.1002/ece3.71901](https://doi.org/10.1002/ece3.71901)
- Design: 33 retained individuals from six populations.
- Strength: explicit Angiosperms353 population-genomic conservation study.
- Limitations: the focal species is tetraploid, requiring ploidy-aware calling
  and fixed-heterozygosity/allelic-balance filtering. On 2026-06-15, the ENA
  Portal API returned no runs for the reported project accession, so raw-data
  availability should be rechecked before use.

## Dataset acceptance criteria

Do not call a dataset a provenance benchmark unless it has:

1. At least three reference populations or regions.
2. Preferably 8-10 individuals per population; four is a fragile minimum.
3. Raw paired-end reads and stable accession numbers.
4. Voucher/locality metadata and an unambiguous run-to-population mapping.
5. Known ploidy and no unresolved sample mixtures.
6. Reference and unknown samples processed in the same laboratory/batch, or a
   validation design that explicitly tests batch effects.

