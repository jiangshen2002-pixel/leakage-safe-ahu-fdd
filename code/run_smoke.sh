#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
python 00_preflight_protocol.py
python 00b_external_partition_audit.py
python 01_domain_shift_audit.py
python 01b_domain_shift_feature_decomposition.py
python 02_train_core_models.py --smoke --methods lr,mlp,cnn1d,gru,coral,mmd,dann,ccalign,corrgcn_coral
python 03_support_sensitivity_ablation.py --smoke
python 04_compute_cost_and_tables.py --smoke
echo "ENB110D V1.3 SMOKE COMPLETE"
