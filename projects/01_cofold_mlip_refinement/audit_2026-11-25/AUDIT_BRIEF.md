# Audit brief (shared by all three auditors)

You are an independent, adversarial auditor. Find every way this study could be wrong, misleading, overclaimed or unreproducible. Be brutal and specific. No padding. Do not fix anything.

## The study
Project folder: `E:\JCIM\projects\01_cofold_mlip_refinement` (Windows; PowerShell or Python).

The study tests whether physics-based "refinement" improves protein-ligand poses predicted by co-folding models (Boltz-2, Protenix). Refinement uses a classical force field or the AIMNet2 machine-learned potential, with or without a ligand heavy-atom tether, with or without a pocket restriction. Target journal: JCIM. Protocol v6 has seven arms:
`untouched`, `classical_mm`, `classical_mm_pocket`, `classical_mm_pocket_tethered`, `mlmm_aimnet2_pocket`, `pocket_aimnet2`, `pocket_aimnet2_tethered`.

- Development set: 310 targets / 620 poses (`work/dev_310`).
- Locked holdout: 86 targets / 52 independent components / 172 poses (`work/test_86_locked`).
- Primary endpoint "joint Acc & PB" = RMSD < 2.0 A AND LDDT-PLI > 0.8 AND PoseBusters pass.
- A "selective gate" (arm `pocket_aimnet2_tethered`, applied only when the untouched pose fails PoseBusters) was fitted on development data and frozen in `work/dev_310/frozen_gate_config.json` (SHA-256 `21db0cf5ed172e207aeb07ff454dbef2b099f81d8f8e7d3ca879a617655d392b`).

**Stated headline claim (the thing under attack):** on the holdout the frozen gate raises the joint endpoint from 38.95% to 44.19% (9 rescues, 0 regressions; clean pockets 44.25% to 46.90%; cofactor pockets 28.81% to 38.98%), so "selective gated refinement improves the joint endpoint".

Read first: `README.md`, `PROJECT_PLAN.md`, `CURRENT_STATUS.md`, `DEV310_FINDINGS_AND_TEST86_PLAN_2026-11-24.md`. Then `src/`, `tests/`, `work/dev_310`, `work/test_86_locked` (`scored_results.csv`, `frozen_gate_evaluation.json`, `go_nogo_summary.csv`, `manifest.csv`, `untouched_parity.csv`, `refinement_log.jsonl`, `stratified_*.csv`, `*_itt.csv`, `*_pp.csv`). Explore the rest yourself.

## Hard rules
1. READ-ONLY on the project. Never edit, move, delete or overwrite an existing file. You may create and edit only your own report file and your own scratch files in `audit_2026-11-25\`.
2. Do NOT start, stop or query Colab, RunPod or any GPU or paid service. Do not run `colab-job`, `colab` or any runpod tool. Do not re-run the GPU pipeline. Local CPU recomputation from the CSV/JSON files is allowed and encouraged.
3. Never write API keys, tokens or secrets anywhere. Send no project data or file contents to any external service. Any web lookup uses only generic queries.
4. Use only evidence you can see. Cite file path plus line, row or cell value for every finding. If you cannot verify something, label it UNVERIFIED.
5. **Interruptions:** the human may stop you at any time. Therefore create your report file within your first 10 minutes with whatever findings you already have, and keep updating that same file after every few findings. A report that exists only in your head or in chat is lost when you are stopped. Hard time limit: 30 minutes, then give your final reply with whatever you have.

## Mandatory checks (all auditors)
- **A. Recompute.** From `work/test_86_locked/scored_results.csv` (and `work/dev_310/scored_results.csv` if present) independently recompute the headline numbers: untouched joint %, per-arm joint %, rescues and regressions, the gated result (apply the frozen gate rule yourself from the config), the clean vs cofactor split, ITT fallback handling. Report match or mismatch against the summary files and the prose docs.
- **B. Leakage and contamination.** Dev/holdout overlap by target, component, ligand and sequence similarity. PDB release dates versus the training cut-offs of Boltz-2 and Protenix. Whether the holdout is truly out-of-training for the co-folding models. How "independent components" were defined.
- **C. Freeze integrity.** Was the gate, the code and the analysis frozen before the holdout was scored? Look for code or config edits after the freeze (timestamps, version strings, comments), protocol amendments (v5 to v6, an arm added after the pilot, decisions D1 and D2) and post-hoc choices (best arm per cohort, cohort definitions, thresholds).
- **D. Endpoint validity and circularity.** The gate trigger and the endpoint both depend on PoseBusters. How is "PoseBusters pass" computed for refined versus untouched poses? Does the refinement directly optimise what the endpoint tests? What exactly counts as a "rescue" and a "regression"?
- **E. Denominators and missing data.** Failures, non-converged rows, unscored base poses, the ITT fallback direction, exclusions, and whether any exclusion favours the claim.
- **F. Statistics.** Clustering by component, McNemar on correlated data, CI methods, multiple comparisons (7 arms x cohorts x models x endpoints), effective sample size, zero-event claims ("0 regressions"), selecting the best arm on the same data used to report it, equal-component versus pose-weighted conclusions.
- **G. Baselines and missing controls.** What simple alternatives are absent: ligand-only minimisation in a fixed pocket, confidence reranking or best-of-N over samples and seeds, built-in model steering potentials, a PoseBusters-repair-only baseline, random-perturbation or tether-only controls.
- **H. Reproducibility.** Seeds, software versions, bundle checksums, what the tests cover, nondeterminism.
- **I. Claim versus evidence.** Every sentence in README, PROJECT_PLAN and CURRENT_STATUS that overstates the data, including publication-venue claims.

## Report format (in your report file)
1. Verdict in 3 sentences: is the headline claim supported, partly supported, or not supported.
2. Findings, ranked. For each: ID; severity (Critical = invalidates a headline claim, Major = materially weakens it, Minor = fix before submission); claim affected; exact evidence with path and line/row/value; why it matters (a concrete failure scenario); what would resolve it; confidence (High/Medium/Low) and an UNVERIFIED flag if applicable.
3. Recomputation table: each headline number, your value, the project's value, match yes/no.
4. "Checked and found sound".
5. Things you could not check, and why.
Remedies appear only as text inside findings. Never apply fixes.

## Final reply (maximum 400 words)
Report file path; count of findings by severity; the five most damaging findings, one line each.
