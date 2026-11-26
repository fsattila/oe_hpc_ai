#!/bin/bash
#SBATCH --job-name=agentic_sft_ddp
#SBATCH --partition=gpu
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=00:30:00
#SBATCH --output=/project/p_oe_hpc/%u/results/%x_%j/slurm.out
#SBATCH --error=/project/p_oe_hpc/%u/results/%x_%j/slurm.err

# ---------------------------------------------------------------------------
# Demo 3 (multi-GPU DDP): full-parameter SFT of Qwen3-0.6B on xlam.
# Submit with:  bash slurm/submit.sh agentic_sft_ddp
# To scale to 4 GPUs:  bash slurm/submit.sh agentic_sft_ddp --gpus 4
# (NPROC=${SLURM_GPUS_ON_NODE} below makes torchrun follow the allocation.)
# ---------------------------------------------------------------------------

# Storage layout (own + shared folders), container helper, stage-out.
# PROJECT_DIR is set by slurm/submit.sh.
source "${PROJECT_DIR:?submit with: bash slurm/submit.sh <job>}/slurm/common.sh"

export MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-Qwen/Qwen3-0.6B}
export DATASET_NAME_OR_PATH=${DATASET_NAME_OR_PATH:-Salesforce/xlam-function-calling-60k}
export MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-1000}
export MAX_SEQ_LEN=${MAX_SEQ_LEN:-1024}
export BATCH_SIZE=${BATCH_SIZE:-4}
export GRAD_ACCUM=${GRAD_ACCUM:-4}
export LEARNING_RATE=${LEARNING_RATE:-2e-5}
export MAX_STEPS=${MAX_STEPS:-200}
export WARMUP_STEPS=${WARMUP_STEPS:-20}
export WEIGHT_DECAY=${WEIGHT_DECAY:-0.01}
export LOGGING_STEPS=${LOGGING_STEPS:-10}
export CKPT_STEPS=${CKPT_STEPS:-100}         # checkpoint every N steps (kept: last one)
export KEEP_MODEL=${KEEP_MODEL:-0}          # 1: copy the final model to /project as model.tar
export SAVE_MODEL=${SAVE_MODEL:-${KEEP_MODEL}}  # 1: save the final model (on scratch)
export SEED=${SEED:-42}

NPROC=${SLURM_GPUS_ON_NODE:-${SLURM_GPUS_PER_NODE:-2}}

run_in_container \
    torchrun --standalone --nproc_per_node="${NPROC}" \
        /workspace/src/agentic_sft.py \
        --model_name_or_path "${MODEL_NAME_OR_PATH}" \
        --dataset_name_or_path "${DATASET_NAME_OR_PATH}" \
        --output_dir /output \
        --max_train_samples "${MAX_TRAIN_SAMPLES}" \
        --max_seq_len "${MAX_SEQ_LEN}" \
        --per_device_train_batch_size "${BATCH_SIZE}" \
        --gradient_accumulation_steps "${GRAD_ACCUM}" \
        --learning_rate "${LEARNING_RATE}" \
        --max_steps "${MAX_STEPS}" \
        --warmup_steps "${WARMUP_STEPS}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --logging_steps "${LOGGING_STEPS}" \
        --save_steps "${CKPT_STEPS}" \
        --seed "${SEED}" \
        ${RESUME_DIR:+--resume_from /resume}

# Copy results to /project; on success remove the scratch working dir.
stage_out $?
