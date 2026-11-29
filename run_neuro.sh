#!/bin/bash
#SBATCH --job-name=neurobolt
#SBATCH --partition=short
#SBATCH --gres=gpu:ampere:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=3:00:00
# Fallback only. submit_sub.sh overrides these with a dated directory:
#   logs/baseline/YYYY-MM-DD_HH:MM:SS/b001_<jobid>.out
#   logs/baseline/YYYY-MM-DD_HH:MM:SS/b001_<jobid>.err
# Slurm reads #SBATCH before bash runs, so $(date ...) here is not a timestamp.
#SBATCH --output=logs/baseline/hand_%j.out
#SBATCH --error=logs/baseline/hand_%j.err
#
# =============================================================================
# NeuroBOLT SLURM job (SHiVAi-style): one batch per allocation, no --array.
# Everything runs inside this job (no nested sbatch).
# =============================================================================
#
# Prerequisites:
#   - conda env `neurobolt` available after `source ~/.bashrc`
#   - sbatch FROM this code root (relative #SBATCH log paths)
#   - dated logs: submit_sub.sh mkdir's logs/baseline/YYYY-MM-DD_HH:MM:SS/
#     (attention: logs/attn/) and passes --output/--error.
#     Hand sbatch without those flags falls back to logs/baseline/hand_<jobid>.out.
#   - bash submit_sub.sh writes subject_batches/batch_NNN.txt and submits
#
# Usage (preferred — job name set on the CLI; #SBATCH --job-name does not
# expand bash variables at submit time):
#   sbatch --job-name=b001 run_neuro.sh subject_batches/batch_001.txt
#   sbatch --job-name=b001 run_neuro.sh batch_001
#   bash submit_sub.sh
#
# Env-only (no $1):
#   NEUROBOLT_SUBJECT=sub-001 sbatch --export=ALL run_neuro.sh
#   NEUROBOLT_SUBJECTS=sub-001,sub-002 sbatch --export=ALL run_neuro.sh
#   (unset both) → ALL subjects (~16 h; short is 3 h, so use a longer partition)
#
# $1 = batch file path OR name under subject_batches/:
#   subject_batches/batch_001.txt | batch_001.txt | batch_001
#   → reads lines, exports NEUROBOLT_SUBJECTS=sub-a,sub-b,... , runs python
#
# GPUs: ampere is the live GRES. If the job stays PENDING or fails to launch,
# check `sinfo -o '%P %G'` and switch to the name this partition advertises
# (for example gpu:turing:1).
#
# Training mode (Slurm fixes --output/--error at submit time):
#   baseline  → logs/baseline/YYYY-MM-DD_HH:MM:SS/ + checkpoints/…/log_baseline/
#   attention → logs/attn/YYYY-MM-DD_HH:MM:SS/     + checkpoints/…/log_attn/
# submit_sub.sh passes the dated paths. For a hand submit:
#   STAMP=$(date +%Y-%m-%d_%H:%M:%S)
#   mkdir -p logs/attn/$STAMP
#   NEUROBOLT_TRAINING_MODE=attention sbatch --job-name=b001 \
#     --output=logs/attn/$STAMP/b001_%j.out \
#     --error=logs/attn/$STAMP/b001_%j.err \
#     run_neuro.sh …
#
# Checkpoints / TB:
#   checkpoints/log_baseline/runs/{ts}_j{JOB}_baseline_{subject}/
#   or, when submit_sub.sh set NEUROBOLT_CAMPAIGN_DIR, under that campaign.
# TensorBoard:
#   tensorboard --logdir checkpoints/log_baseline/runs
#   tensorboard --logdir checkpoints/log_attn/runs
#
# Skip subjects that already have a checkpoint in this root:
#   NEUROBOLT_SKIP_COMPLETED=1 sbatch --export=ALL run_neuro.sh
# =============================================================================

set -euo pipefail

source ~/.bashrc
conda activate neurobolt

# Slurm copies this script into its spool, so the script path is not the repo.
# Submit from the code root (submit_sub.sh does). Fall back to the cluster copy.
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "${SLURM_SUBMIT_DIR}/main.py" ]; then
  CODE_ROOT="$SLURM_SUBMIT_DIR"
else
  CODE_ROOT="/data/p_03183/personal_workspaces/sheker/NeuroBOLT"
fi
cd "$CODE_ROOT"

# Optional $1: batch file path or name under subject_batches/
BATCH_ARG="${1:-}"
if [ -n "$BATCH_ARG" ]; then
  resolve_batch_file() {
    local arg="$1"
    local candidates=()
    if [[ "$arg" = /* ]]; then
      candidates+=("$arg")
    else
      candidates+=("$CODE_ROOT/$arg" "$arg")
    fi
    candidates+=(
      "$CODE_ROOT/subject_batches/$arg"
      "$CODE_ROOT/subject_batches/${arg}.txt"
      "subject_batches/$arg"
      "subject_batches/${arg}.txt"
    )
    local c
    for c in "${candidates[@]}"; do
      if [ -f "$c" ]; then
        # Absolute path for reliable reads
        (cd "$(dirname "$c")" && echo "$(pwd)/$(basename "$c")")
        return 0
      fi
    done
    return 1
  }

  if ! BATCH_FILE="$(resolve_batch_file "$BATCH_ARG")"; then
    echo "ERROR: batch file not found for arg: $BATCH_ARG" >&2
    echo "  Expected e.g. subject_batches/batch_001.txt (under $CODE_ROOT)" >&2
    exit 1
  fi

  BATCH_SUBJECTS=()
  while IFS= read -r line; do
    [ -n "$line" ] && BATCH_SUBJECTS+=("$line")
  done < <(
    grep -E '^[[:space:]]*sub-' "$BATCH_FILE" | sed 's/[[:space:]]*$//' | grep -v '^$'
  )
  if [ "${#BATCH_SUBJECTS[@]}" -eq 0 ]; then
    echo "ERROR: no subject ids in batch file: $BATCH_FILE" >&2
    exit 1
  fi

  # Batch file wins over any inherited NEUROBOLT_SUBJECT (select_subjects
  # checks SUBJECT before SUBJECTS).
  unset NEUROBOLT_SUBJECT || true
  export NEUROBOLT_SUBJECT=""
  export NEUROBOLT_SUBJECTS="$(IFS=,; echo "${BATCH_SUBJECTS[*]}")"
  echo "Batch file: $BATCH_FILE"
  echo "Loaded ${#BATCH_SUBJECTS[@]} subject(s) → NEUROBOLT_SUBJECTS=${NEUROBOLT_SUBJECTS}"
fi

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128

# Flip to "attention" for the experimental stack (and #SBATCH paths above).
export NEUROBOLT_TRAINING_MODE="${NEUROBOLT_TRAINING_MODE:-baseline}"

# --- CHANGE: accuracy path. Leave unset or 0 for the original 20-epoch MSE run.
# 1 -> baseline 8 epochs, attention 15 epochs, plus the main.py tweaks.
#   NEUROBOLT_ACCURACY_TWEAKS=1 sbatch --export=ALL run_neuro.sh
export NEUROBOLT_ACCURACY_TWEAKS="${NEUROBOLT_ACCURACY_TWEAKS:-0}"
# --- END CHANGE: accuracy path

if [ "$NEUROBOLT_TRAINING_MODE" = "attention" ] || [ "$NEUROBOLT_TRAINING_MODE" = "attn" ]; then
  mkdir -p logs/attn
else
  mkdir -p logs/baseline
fi

echo "NEUROBOLT_TRAINING_MODE=${NEUROBOLT_TRAINING_MODE}"
echo "NEUROBOLT_ACCURACY_TWEAKS=${NEUROBOLT_ACCURACY_TWEAKS}"  # CHANGE: accuracy path on/off
echo "NEUROBOLT_SUBJECT=${NEUROBOLT_SUBJECT:-}"
echo "NEUROBOLT_SUBJECTS=${NEUROBOLT_SUBJECTS:-}"
echo "NEUROBOLT_CAMPAIGN_DIR=${NEUROBOLT_CAMPAIGN_DIR:-}"
echo "NEUROBOLT_SKIP_COMPLETED=${NEUROBOLT_SKIP_COMPLETED:-}"
echo "CODE_ROOT=${CODE_ROOT}"
echo "SLURM_JOB_ID=${SLURM_JOB_ID:-} SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID:-}"

# Config lives in main.py (Namespace). Subjects from batch $1 /
# NEUROBOLT_SUBJECT / NEUROBOLT_SUBJECTS / optional SLURM_ARRAY_TASK_ID /
# or all if unset. Runs go under NEUROBOLT_CAMPAIGN_DIR when that is set.
python main.py
