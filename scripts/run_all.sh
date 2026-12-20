#!/usr/bin/env bash
# Reproduce everything from a fresh clone. Stops at the first error.
# Usage: bash scripts/run_all.sh
set -e
export PARTD_BACKEND="${PARTD_BACKEND:-stub}"
export PYTHONPATH=.
mkdir -p docs logs reports experiments models

python data/generate_data.py
for script in partA_clean_and_audit partB_eta partB_cancel partB_neural partC_intelligence \
              partD_triage partD_build_index partD_retrieval partD_rag partD_guardrails partD_eval \
              partE_verify partE_drift partE_responsible_ai partE_reproduce_check; do
  echo "=== $script"
  python "scripts/$script.py"
done
echo "ALL SCRIPTS FINISHED"
