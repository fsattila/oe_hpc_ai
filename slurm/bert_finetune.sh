#!/bin/bash
#SBATCH --job-name=bert_finetune
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=/project/p_oe_hpc/%u/results/%x_%j/slurm.out
#SBATCH --error=/project/p_oe_hpc/%u/results/%x_%j/slurm.err

# ---------------------------------------------------------------------------
# Demo 2 (single GPU): DistilBERT fine-tune on GLUE/SST-2.
# Submit with:  bash slurm/submit.sh bert_finetune
# ---------------------------------------------------------------------------

# Storage layout (own + shared folders), container helper, stage-out.
# PROJECT_DIR is set by slurm/submit.sh.
source "${PROJECT_DIR:?submit with: bash slurm/submit.sh <job>}/slurm/common.sh"

export MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-distilbert-base-uncased}
export DATASET_NAME=${DATASET_NAME:-glue}
export DATASET_CONFIG=${DATASET_CONFIG:-sst2}
export MAX_SEQ_LEN=${MAX_SEQ_LEN:-128}
export BATCH_SIZE=${BATCH_SIZE:-32}
export EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE:-64}
export LEARNING_RATE=${LEARNING_RATE:-5e-5}
export MAX_STEPS=${MAX_STEPS:-500}
export WARMUP_STEPS=${WARMUP_STEPS:-50}
export WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
export LOGGING_STEPS=${LOGGING_STEPS:-20}
export EVAL_STEPS=${EVAL_STEPS:-100}
export CKPT_STEPS=${CKPT_STEPS:-250}         # checkpoint every N steps (kept: last one)
export KEEP_MODEL=${KEEP_MODEL:-0}          # 1: copy the final model to /project as model.tar
export SAVE_MODEL=${SAVE_MODEL:-${KEEP_MODEL}}  # 1: save the final model (on scratch)
export SEED=${SEED:-42}

run_in_container \
    python3 /workspace/src/bert_finetune.py \
        --model_name_or_path "${MODEL_NAME_OR_PATH}" \
        --dataset_name "${DATASET_NAME}" \
        --dataset_config "${DATASET_CONFIG}" \
        --output_dir /output \
        --max_seq_len "${MAX_SEQ_LEN}" \
        --per_device_train_batch_size "${BATCH_SIZE}" \
        --per_device_eval_batch_size "${EVAL_BATCH_SIZE}" \
        --learning_rate "${LEARNING_RATE}" \
        --max_steps "${MAX_STEPS}" \
        --warmup_steps "${WARMUP_STEPS}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --logging_steps "${LOGGING_STEPS}" \
        --eval_steps "${EVAL_STEPS}" \
        --save_steps "${CKPT_STEPS}" \
        --seed "${SEED}" \
        ${RESUME_DIR:+--resume_from /resume}

# Copy results to /project; on success remove the scratch working dir.
stage_out $?
