#!/bin/bash
# ---------------------------------------------------------------------------
# Check the HuggingFace cache and download only what is missing. Run on a
# Komondor LOGIN node (compute nodes have no internet access).
#
# Usage:
#   bash scripts/prefetch_hf.sh                 # check the shared cache
#   bash scripts/prefetch_hf.sh --check_only    # report only, never download
#
# By default it works on the SHARED cache (/scratch/p_oe_hpc/hf_cache). If
# everything is there it downloads nothing and needs no HF_TOKEN. To use a
# cache of your own instead (real-life setup), point HF_HOME_HOST at it:
#   export HF_TOKEN=hf_...
#   HF_HOME_HOST=/scratch/p_oe_hpc/$USER/hf_cache bash scripts/prefetch_hf.sh
#
# To change which models / datasets are used, edit DEFAULT_MODELS and
# DEFAULT_DATASETS at the top of scripts/prefetch_hf.py.
# ---------------------------------------------------------------------------

set -euo pipefail

# Drop SSL/CA env vars leaked by the host shell (e.g. VS Code Remote injects
# paths under ~/.vscode-server that do not exist inside the container).
unset SSL_CERT_FILE REQUESTS_CA_BUNDLE CURL_CA_BUNDLE NODE_EXTRA_CA_CERTS

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "${here}")"
# Shared paths (SIF_PATH, HF_HOME_HOST) come from the one place they are defined.
source "${PROJECT_DIR}/slurm/common.sh"

mkdir -p "${HF_HOME_HOST}"

module load singularity/4.0

singularity exec \
    --bind "${PROJECT_DIR}:/workspace" \
    --bind "${HF_HOME_HOST}:/data/cache" \
    --env HF_HOME=/data/cache \
    --env HF_TOKEN="${HF_TOKEN:-}" \
    "${SIF_PATH}" \
    python3 /workspace/scripts/prefetch_hf.py "$@"
