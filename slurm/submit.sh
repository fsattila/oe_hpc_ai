#!/bin/bash
# ---------------------------------------------------------------------------
# Submit wrapper for the SLURM scripts under slurm/.
#
# Usage:
#   bash slurm/submit.sh <job_name> [--gpus N] [--time HH:MM:SS] [--resume JOBID]
#
#   <job_name>        inference | bert_finetune | bert_finetune_ddp
#                     | agentic_sft | agentic_sft_ddp
#   --gpus N          number of GPUs (only for the *_ddp jobs); CPUs and
#                     memory are scaled with it
#   --time HH:MM:SS   override the job's time limit
#   --resume JOBID    continue an earlier, unfinished run of the same job from
#                     its last checkpoint (training jobs only)
#
# What it does:
#   1. checks that your own folders exist (README step 0)
#   2. refuses to submit while you already have a job in the queue:
#      one job per student at a time keeps the shared quota safe
#   3. submits the job held, creates its results dir on /project (Slurm
#      opens slurm.out there BEFORE the job starts), then releases it
#
# To change the account or reservation, edit ACCOUNT / RESERVATION below.
# RESERVATION="" submits without a reservation.
# ---------------------------------------------------------------------------

set -euo pipefail

usage() {
    echo "Usage: $0 <job_name> [--gpus N] [--time HH:MM:SS] [--resume JOBID]" >&2
    exit 2
}

[[ $# -ge 1 ]] || usage
JOB_NAME=$1
shift

GPUS=""
TIME_LIMIT=""
RESUME_JOBID=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpus)   GPUS=${2:?--gpus needs a number}; shift 2 ;;
        --time)   TIME_LIMIT=${2:?--time needs HH:MM:SS}; shift 2 ;;
        --resume) RESUME_JOBID=${2:?--resume needs a job id}; shift 2 ;;
        *)        usage ;;
    esac
done

# Drop SSL/CA env vars leaked by the host shell (e.g. VS Code Remote injects
# paths under ~/.vscode-server that do not exist on compute nodes or inside
# the container). SLURM's default --export=ALL would otherwise carry them in.
unset SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE NODE_EXTRA_CA_CERTS

ACCOUNT=${ACCOUNT:-p_oe_hpc}
RESERVATION=${RESERVATION-oe_hpc_gpu}

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_DIR="$(dirname "${here}")"
# shellcheck source=common.sh
source "${here}/common.sh"

script="${here}/${JOB_NAME}.sh"
if [[ ! -f "${script}" || "${JOB_NAME}" == "common" || "${JOB_NAME}" == "submit" ]]; then
    echo "No such job: ${JOB_NAME} (see the files under ${here})" >&2
    exit 2
fi

# 1. Own folders
if [[ ! -d "${USER_SCRATCH}" || ! -d "${USER_PROJECT}" ]]; then
    echo "Your own folders are missing. Create them once with:" >&2
    echo "  mkdir -p ${USER_PROJECT} ${USER_SCRATCH}" >&2
    exit 1
fi

# 2. One job at a time
queued=$(squeue -u "${USER}" -h -o "%i %j %T")
if [[ -n "${queued}" ]]; then
    echo "You already have a job in the queue; wait until it finishes:" >&2
    echo "${queued}" >&2
    exit 1
fi

extra_args=( --account="${ACCOUNT}" )
if [[ -n "${RESERVATION}" ]]; then
    extra_args+=( --reservation="${RESERVATION}" )
fi

if [[ -n "${GPUS}" ]]; then
    if [[ "${JOB_NAME}" != *_ddp ]]; then
        echo "--gpus is only for the multi-GPU jobs (*_ddp)." >&2
        exit 2
    fi
    if ! [[ "${GPUS}" =~ ^[1-4]$ ]]; then
        echo "--gpus must be 1..4 (one node has 4 GPUs)." >&2
        exit 2
    fi
    extra_args+=( --gres="gpu:${GPUS}" --cpus-per-task=$((4 * GPUS)) --mem=$((48 * GPUS))G )
fi

if [[ -n "${TIME_LIMIT}" ]]; then
    extra_args+=( --time="${TIME_LIMIT}" )
fi

unset RESUME_DIR
if [[ -n "${RESUME_JOBID}" ]]; then
    RESUME_DIR="${RUNS_ROOT}/${JOB_NAME}_${RESUME_JOBID}"
    if ! ls -d "${RESUME_DIR}"/checkpoint-* >/dev/null 2>&1; then
        echo "No checkpoint to resume from in ${RESUME_DIR}" >&2
        echo "(--resume needs an unfinished run of the same job)" >&2
        exit 1
    fi
    export RESUME_DIR
fi

mkdir -p "${RUNS_ROOT}" "${RESULTS_ROOT}"

JOB_ID=$(sbatch --parsable --hold "${extra_args[@]}" "${script}")
mkdir -p "${RESULTS_ROOT}/${JOB_NAME}_${JOB_ID}"
scontrol release "${JOB_ID}"

echo "Submitted ${JOB_ID}"
echo "  working dir (scratch): ${RUNS_ROOT}/${JOB_NAME}_${JOB_ID}"
echo "  results     (project): ${RESULTS_ROOT}/${JOB_NAME}_${JOB_ID}"
[[ -n "${RESUME_JOBID}" ]] && echo "  resuming from:         ${RESUME_DIR}"
exit 0
