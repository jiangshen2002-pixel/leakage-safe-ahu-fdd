#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

python 00_preflight_protocol.py
python 00b_external_partition_audit.py
python 01_domain_shift_audit.py
python 01b_domain_shift_feature_decomposition.py
python 01c_pre_full_feature_provenance_gate.py

echo "ENB110D V1.3 PRE-FULL FEATURE GATE AUDIT COMPLETE"
