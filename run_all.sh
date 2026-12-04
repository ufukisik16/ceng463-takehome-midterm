#!/usr/bin/env bash
# Re-run every experiment in order from the project root.
set -euo pipefail
cd "$(dirname "$0")"
for m in src.env_info src.q1_data_prep src.q2_classification src.q3_regression src.q4_trees_ensembles src.q5_model_selection src.report_tables; do  # q5 WITHOUT --final-test (test run is manual, once)
  echo "=== $m ==="
  python -m "$m"
done
