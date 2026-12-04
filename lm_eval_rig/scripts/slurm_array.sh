#!/bin/bash
# Run the rig on a SLURM cluster: one array element = one (model, task) job, each on one GPU.
#
# Usage (from the tamil-rig folder):
#   export MODELS="dhir-2b dhir-5b" SUITES="tamil_knowledge tamil_translation"
#   N=$(python -m rig.run --models $MODELS --suites $SUITES --list-jobs | wc -l)
#   mkdir -p logs && sbatch --array=0-$((N-1))%8 scripts/slurm_array.sh      # %8 = at most 8 at once
#
# Every element writes to results/<model>/<task>/ (set RIG_RESULTS_DIR to shared storage if the
# working folder is not shared). Finished jobs are skipped, so resubmitting the whole array is safe.
# Then, on any node:  python -m rig.report
#
# The #SBATCH lines are generic; adapt partition / account / time to the cluster's rules.
#SBATCH --job-name=tamil-rig
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
python -m rig.run --models $MODELS --suites $SUITES --job-index "$SLURM_ARRAY_TASK_ID"
