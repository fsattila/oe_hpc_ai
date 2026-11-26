# ---------------------------------------------------------------------------
# common.sh — the storage layout of the course, defined in ONE place.
#
# Sourced by every sbatch script under slurm/ (and by slurm/submit.sh).
# Not meant to be run on its own.
#
# Two storage tiers, used for different purposes:
#
#   /scratch  NVMe SSD, fast, temporary  -> everything a RUNNING job reads/writes
#   /project  HDD, slower, persistent    -> code and the results you keep
#
# Two kinds of folders:
#
#   own     /scratch/p_oe_hpc/$USER, /project/p_oe_hpc/$USER  (only you write here)
#   shared  /scratch/p_oe_hpc/transformers-gpu.sif            (container image)
#           /scratch/p_oe_hpc/hf_cache                        (models + datasets)
# ---------------------------------------------------------------------------

GROUP_SCRATCH=/scratch/p_oe_hpc
GROUP_PROJECT=/project/p_oe_hpc

# Own folders (create them once, see README step 0)
USER_SCRATCH=${USER_SCRATCH:-${GROUP_SCRATCH}/${USER}}
USER_PROJECT=${USER_PROJECT:-${GROUP_PROJECT}/${USER}}
RUNS_ROOT=${RUNS_ROOT:-${USER_SCRATCH}/runs}          # job working dirs (SSD)
RESULTS_ROOT=${RESULTS_ROOT:-${USER_PROJECT}/results}  # kept results (HDD)

# Shared, read-only for students
SIF_PATH=${SIF_PATH:-${GROUP_SCRATCH}/transformers-gpu.sif}
HF_HOME_HOST=${HF_HOME_HOST:-${GROUP_SCRATCH}/hf_cache}

# Inside a job: this job's working dir on scratch and results dir on project.
# (Slurm writes slurm.out/err straight into RESULT_DIR, see #SBATCH --output.)
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    RUN_DIR="${RUNS_ROOT}/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"
    RESULT_DIR="${RESULTS_ROOT}/${SLURM_JOB_NAME}_${SLURM_JOB_ID}"
    mkdir -p "${RUN_DIR}" "${RESULT_DIR}"
fi

# run_in_container <command...>
#   Runs a command inside the shared image with a fixed in-container layout:
#     /workspace   this repository (code)
#     /data/cache  shared HF cache
#     /output      this job's working dir on scratch
#     /resume      the run dir of an earlier job (only with --resume)
#   HF_HUB_OFFLINE / HF_DATASETS_OFFLINE: compute nodes have no internet, so
#   the job reads only from the cache and never tries to reach the HF Hub.
run_in_container() {
    local binds=(
        --bind "${PROJECT_DIR}:/workspace"
        --bind "${HF_HOME_HOST}:/data/cache"
        --bind "${RUN_DIR}:/output"
    )
    if [[ -n "${RESUME_DIR:-}" ]]; then
        binds+=( --bind "${RESUME_DIR}:/resume" )
    fi
    module load singularity/4.0
    singularity exec --nv "${binds[@]}" \
        --env HF_HOME=/data/cache \
        --env HF_HUB_OFFLINE=1 \
        --env HF_DATASETS_OFFLINE=1 \
        "${SIF_PATH}" \
        "$@"
}

# stage_out <exit code>
#   Copies the small result files (results / metrics / sanity check JSON) from scratch to project. If the run
#   succeeded, it then deletes the scratch working dir (checkpoints included)
#   and, after a --resume, the earlier run dir as well. If the run failed, the
#   scratch dir is kept. A job killed at its time limit never reaches this
#   point, so its scratch dir (and its checkpoint) is kept for --resume.
stage_out() {
    local rc=$1
    local f
    for f in results.json final_metrics.json sanity_check.json; do
        [[ -f "${RUN_DIR}/${f}" ]] && cp -p "${RUN_DIR}/${f}" "${RESULT_DIR}/"
    done

    if [[ "${KEEP_MODEL:-0}" == "1" && -f "${RUN_DIR}/model.safetensors" ]]; then
        # One tar file instead of many small files: the HDD tier prefers that.
        tar -C "${RUN_DIR}" -cf "${RESULT_DIR}/model.tar" \
            --exclude='checkpoint-*' .
        echo "[stage-out] model -> ${RESULT_DIR}/model.tar"
    fi

    if [[ "${rc}" -eq 0 && "${KEEP_SCRATCH:-0}" != "1" ]]; then
        rm -rf -- "${RUN_DIR}"
        echo "[stage-out] removed scratch dir ${RUN_DIR}"
        if [[ -n "${RESUME_DIR:-}" ]]; then
            rm -rf -- "${RESUME_DIR}"
            echo "[stage-out] removed resumed-from dir ${RESUME_DIR}"
        fi
    else
        echo "[stage-out] kept scratch dir ${RUN_DIR} (exit code ${rc})"
    fi
    echo "[stage-out] results -> ${RESULT_DIR}"
}
