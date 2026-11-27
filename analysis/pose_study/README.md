# Runs N’ Poses study setup

The study asks whether a method can accept, rerank, or abstain on a fixed five-pose batch and return fewer incorrect poses than native confidence filtering at the same fraction of complexes answered. Boltz-2 is the primary model. Protenix provides a paired check on the same complexes. The dataset and the exact novelty claim are documented in the [novelty audit](../JCIM_COFOLDING_NOVELTY_2026-11-21.md).

## Split and endpoint

The split uses [Runs N’ Poses v6](https://doi.org/10.5281/zenodo.18366081). It starts from structures released after 1 June 2023 with one annotated protein chain and one proper ligand, and requires complete five-seed, five-pose score metadata for both models. The scored cohort uses ligands with a nonempty Bemis–Murcko scaffold. One seed per system and model is selected by a fixed hash. Sample number breaks ties in native ranking score.

Systems share a component when they share a PDB entry, released group key, Bemis–Murcko scaffold, related protein sequences, or ligand fingerprint similarity of at least 0.85. Protein grouping includes every sequence in the archived model input. It uses BLOSUM62 local alignment with at least 40% identity across the alignment and coverage of at least 80% of the shorter sequence. These thresholds define the sequence separation and do not establish separation of all distant homologs. Ligand similarity uses radius-2, 2,048-bit Morgan fingerprints and Tanimoto similarity. Components include transitive links. The grouping also includes every candidate selected for the earlier pilot, including candidates excluded from the paired cohort. Any component connected to those candidates stays in development.

The locked manifest carries identifiers, grouping keys, seeds, and split assignments. It contains no pose-accuracy fields. `[rmsd < 2 Å] AND [lddt_pli > 0.8]` supplies the crystal-based pose label. RMSD, LDDT-PLI, pocket F1, and confidence fields calculated using reference-based chain assignment stay out of model features. Release-date filtering describes chronology and leaves structural similarity to the original co-folders’ training data as a separate question. [Benchmark methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13661253/)

The lock contains 396 paired complexes. Development has 310 complexes in 34 components. The test has 86 complexes in 52 components. The largest development component has 202 complexes and the largest test component has 10. The largest cross-split ligand fingerprint similarity was 0.6364. Grouped development folds are uneven because the 202-complex component stays intact. Use component-aware uncertainty and report the distribution of component sizes when evaluating the frozen method.

## Development baselines

Native confidence returns the highest-ranked candidate for each selected complex. The second baseline uses four native score summaries from the same five candidates and fits a logistic model to predict correctness of the native top pose. It uses five-fold cross-validation by joint component. Both baselines return the same number of complexes, rounded down from two thirds. The score-summary baseline only changes which complexes are returned. A reranker must also score individual candidates using inputs available at inference.

| Development model | Correct native top poses out of 310 | Correct alternative in the first batch after a wrong top choice | No correct pose in the batch | Wrong returns out of 206, native confidence | Wrong returns out of 206, score summaries |
| --- | ---: | ---: | ---: | ---: | ---: |
| Boltz-2 | 177 | 22 | 111 | 67 | 65 |
| Protenix | 162 | 26 | 122 | 96 | 103 |

Score summaries changed performance in opposite directions across the two models. These development figures do not establish a gain from the planned method. No test outcomes were evaluated. The starter supports archived scores and labels. It does not download predicted coordinates or implement a pose reranker.

Use the two development pose files to prototype the method. They include the native scores and evaluation labels for the selected batches. Keep development components together during tuning. When the method is ready, freeze how it chooses a pose, its abstention threshold or matched-return rule, and the comparisons before scoring the test. Treat the two models as paired observations on the same complexes. A separately curated temporal set would provide independent confirmation if the initial result warrants it.

## Reproduction

From the workspace root, run the two phases in order. The script checks source MD5s, refuses to replace a different frozen output, and checks the split SHA-256 before development evaluation. The development phase selects registered development records before reading their structural labels. The public source archive remains accessible, so preserving the test boundary also depends on the analysis using the development files until the final method is frozen.

```powershell
uv run --python 3.13.13 --no-project --with biopython==1.88 --with pandas==3.1.1 --with rdkit==2026.09.2 --with scikit-learn==1.9.1 --with numpy==2.5.5 --with scipy==1.18.1 python analysis/pose_study.py lock
uv run --python 3.13.13 --no-project --with biopython==1.88 --with pandas==3.1.1 --with rdkit==2026.09.2 --with scikit-learn==1.9.1 --with numpy==2.5.5 --with scipy==1.18.1 python analysis/pose_study.py develop
```

## Downstream Execution Status (2026-11-22)

- **Project 1 (`projects/01_cofold_mlip_refinement`):** Protocol v5 6-arm matched pilot completed on `pilot_dev40` (`40` development targets / `80` poses; see [`CURRENT_STATUS.md`](../../projects/01_cofold_mlip_refinement/CURRENT_STATUS.md)). All `86` test complexes (`52` components) remain strictly locked and untouched pending `dev_310` gate freeze.
