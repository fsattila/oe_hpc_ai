#!/bin/bash
#SBATCH --job-name=inference
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:15:00
#SBATCH --output=/project/p_oe_hpc/%u/results/%x_%j/slurm.out
#SBATCH --error=/project/p_oe_hpc/%u/results/%x_%j/slurm.err

# ---------------------------------------------------------------------------
# Demo 1: single-GPU LLM inference.
# Submit with:  bash slurm/submit.sh inference
# To change the model, prompts file, etc., edit the export VAR=... defaults
# in the block below.
# ---------------------------------------------------------------------------

# Storage layout (own + shared folders), container helper, stage-out.
# PROJECT_DIR is set by slurm/submit.sh.
source "${PROJECT_DIR:?submit with: bash slurm/submit.sh <job>}/slurm/common.sh"

export MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-Qwen/Qwen3-1.7B}
export PROMPTS_FILE=${PROMPTS_FILE:-/workspace/src/prompts.txt}
export MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}
export SEED=${SEED:-42}

run_in_container \
    python3 /workspace/src/inference.py \
        --model_name_or_path "${MODEL_NAME_OR_PATH}" \
        --prompts_file "${PROMPTS_FILE}" \
        --output_dir /output \
        --max_new_tokens "${MAX_NEW_TOKENS}" \
        --seed "${SEED}"

# Copy results to /project; on success remove the scratch working dir.
stage_out $?
