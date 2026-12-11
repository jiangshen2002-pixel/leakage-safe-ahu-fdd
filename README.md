# Leakage-safe cross-domain AHU fault detection

Code, frozen configuration, result tables and audit trail for:

> Jiang, S. (2026). Leakage-safe cross-domain AHU fault detection for building operation: Adaptation reliability under limited target information. *Energy and Buildings*, 372, 118275. https://doi.org/10.1016/j.enbuild.2026.118275

The study tests **adaptation reliability** for air-handling-unit (AHU) fault detection: when a small amount of target-building information is available, does it recover performance, cause negative transfer, or make confidence-based review misleading? It does not propose a new fault-classification architecture.

## Study design in brief

- **Data:** six AHU domains, 58,484 sampling-controlled windows of 12 time steps × 110 canonical features.
- **Source development:** four internal domains (`RBC-5wk`, `G36-1wk`, `G36-5wk`, `G36-Degrad`) with chronological train / validation / test splits and 9,704 gap windows to limit temporal overlap.
- **External environments:** `G36-Cyber` and `G36-HIL`, held out and partitioned within each file into early **support**, an **embargo** gap and strictly later **query** windows.
- **Models:** LR, MLP, CNN1D and GRU source models; CORAL, MMD, DANN, class-conditional alignment (CCAlign) and a correlation-graph CORAL baseline (CorrGCN-CORAL); a limited-target representation adapter; five fixed seeds.
- **Primary condition:** 20% verified target support, fixed before results were inspected; 5–50% used only for sensitivity analysis. Review budgets of 0/10/20/30% fixed in advance.

## Key results (from the paper)

| Finding | Value |
|---|---|
| Source-only internal Macro-F1 | 0.790–0.811 |
| Best source-only external Macro-F1 | 0.436 (Cyber), 0.498 (HIL) |
| Five-seed GRU adapter, 20% support | Cyber 0.255 → 0.538; HIL 0.444 → 0.249 |
| Leave-one-group-out effects | 8/8 positive on Cyber; 5/5 negative on HIL |
| Error enrichment of confidence-based review (10–30% budgets) | Cyber 1.15–1.66×; HIL 0.38–0.86× |

## Leakage-safety rules enforced in the code

1. The input arrays must match the audited SHA-256 hashes in `code/config.json` before anything runs.
2. Scalers are fitted only on the internal-domain training split.
3. External support windows are chosen deterministically in time order by group, without looking at labels; one full group is held out as an embargo gap.
4. Unsupervised adaptation (CORAL, MMD, DANN, CCAlign) uses target-support inputs only, never target labels.
5. Only the limited-target adapter may use the declared, verified support labels.
6. Query labels are read only at final evaluation.
7. Review budgets are fixed in advance; no "best" review rate is searched on the query.
8. Confidence intervals use a group-aware cluster bootstrap, so overlapping windows are not treated as independent samples.

## Repository layout

```
code/      Pipeline scripts, shared utilities, model definitions and the frozen config.json
results/   Result tables, partition manifests, domain-shift audits, GRU checkpoints
audit/     Final freeze audit: SHA-256 hashes of data, code and results; numerical audit; run log
data/      Feature names and imputation medians; the window arrays themselves are not included
```

The files in `code/` are byte-identical to the frozen run; their hashes are listed in `audit/09_frozen_code_sha256.txt`. Paths inside the audit files refer to the original compute server.

## Running the pipeline

Requirements: Python 3.12 with the packages in `requirements.txt`; a CUDA GPU is recommended (the frozen run used an NVIDIA RTX 4090).

```bash
pip install -r requirements.txt

# Place the frozen arrays under $ENB_ROOT/04_data_processed_frozen/enb110d_revision_clean_v1_1/
export ENB_ROOT=/path/to/project_root

cd code
bash run_smoke.sh     # short check run
bash run_full.sh      # full pipeline; outputs go to $ENB_ROOT/08_results_revision/
```

Pipeline stages:

| Script | Purpose |
|---|---|
| `00_preflight_protocol.py` | Hash checks; support / gap / query manifests for every support fraction |
| `00b_external_partition_audit.py` | Audits the external partitions for overlap and class counts |
| `01_domain_shift_audit.py` | Global and class-conditional drift between internal and external domains |
| `01b_domain_shift_feature_decomposition.py` | Feature-level decomposition of the Cyber / HIL shift |
| `01c_pre_full_feature_provenance_gate.py` | Feature-provenance gate run before the full experiment |
| `02_train_core_models.py` | Source-only and adaptation models across five seeds |
| `03_support_sensitivity_ablation.py` | Support-fraction sensitivity, ablation, risk-coverage and reliability |
| `04_compute_cost_and_tables.py` | Model size, adaptation time, inference latency and final tables |

## Data

The six domains are built from the public labelled AHU datasets of Ghalamsiah et al.:

> Ghalamsiah, N., Wen, J., Li, G., Chen, Y., Lu, X., Fu, Y., Chu, M., & O'Neill, Z. (2026). Labeled datasets for air handling units operating in faulted and fault-free states. *Scientific Data*, 13, 15. https://doi.org/10.1038/s41597-025-06179-y

Feature construction and cleaning are described in Section 3 of the paper. The processed window array (about 300 MB) exceeds GitHub's file-size limit and is not included; see `data/README.md`.

## Citation

If you use this code, please cite the paper above (a `CITATION.cff` file is included).

## Licence

Code is released under the MIT Licence. The underlying datasets (Ghalamsiah et al., 2026) remain under their original terms; please cite them as well.
