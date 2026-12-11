#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# This gate never permits a hard FAIL. REVIEW_REQUIRED must be scientifically
# reviewed first; after review it can be acknowledged with:
#   ENB_ALLOW_REVIEWED_WARNINGS=1 bash run_full_guarded.sh
python 00_preflight_protocol.py
python 00b_external_partition_audit.py
python 01_domain_shift_audit.py
python 01b_domain_shift_feature_decomposition.py
python 01c_pre_full_feature_provenance_gate.py --require-pass

python 02_train_core_models.py --methods lr,mlp,cnn1d,gru,coral,mmd,dann,ccalign,corrgcn_coral
python 03_support_sensitivity_ablation.py
python 04_compute_cost_and_tables.py

echo "ENB110D V1.3 GUARDED FULL COMPLETE"
