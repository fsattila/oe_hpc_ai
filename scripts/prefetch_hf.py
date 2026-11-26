"""
prefetch_hf.py — check the HF cache and download only what is missing.

Compute nodes on Komondor have no internet access, so anything used during
training/inference must already be in the cache. For the course this is a
SHARED cache (/scratch/p_oe_hpc/hf_cache) filled once by the instructor; run
this on a login node to check it. It downloads nothing if every asset is
present, and only then needs no HF_TOKEN.

Each asset is checked the way a job will use it: in a separate offline Python
process (HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1). Only the assets that fail
that check are downloaded.

Models and datasets are taken from MODELS / DATASETS env vars (comma-separated)
or the CLI flags --models / --datasets. The cache root is taken from HF_HOME.
"""

import argparse
import os
import subprocess
import sys


DEFAULT_MODELS = [
    "Qwen/Qwen3-1.7B",
    "Qwen/Qwen3-0.6B",
    "distilbert-base-uncased",
]

DEFAULT_DATASETS = [
    "glue:sst2",
    "Salesforce/xlam-function-calling-60k",
]

# Only the files transformers needs (weights, configs, tokenizer); skips the
# TF / Flax / ONNX copies some repos also carry.
MODEL_FILE_PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.jinja", "*.model"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Check HF_HOME; download what is missing.")
    p.add_argument("--models",
                   default=os.environ.get("MODELS", ",".join(DEFAULT_MODELS)),
                   help="Comma-separated model repo IDs.")
    p.add_argument("--datasets",
                   default=os.environ.get("DATASETS", ",".join(DEFAULT_DATASETS)),
                   help='Comma-separated dataset repo IDs. Use "name:config" for'
                        ' configured datasets, e.g. "glue:sst2".')
    p.add_argument("--cache_dir",
                   default=os.environ.get("HF_HOME"),
                   help="HF cache root (overrides HF_HOME for this run).")
    p.add_argument("--check_only", action="store_true",
                   help="Only report what is missing; download nothing.")
    return p.parse_args()


def split_csv(s: str) -> list[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def split_ds(spec: str) -> tuple[str, str | None]:
    name, _, config = spec.partition(":")
    return name, (config or None)


# Code run in a fresh, offline Python process: exactly what a job will do.
CHECK_MODEL = """
import sys
from transformers import AutoConfig, AutoTokenizer
from huggingface_hub import snapshot_download
path = snapshot_download(sys.argv[1], local_files_only=True)
AutoConfig.from_pretrained(path)
AutoTokenizer.from_pretrained(path)
import glob
assert glob.glob(path + "/*.safetensors"), "no weights"
"""

CHECK_DATASET = """
import sys
from datasets import load_dataset
name, config = sys.argv[1], (sys.argv[2] or None)
load_dataset(name, config)
"""


def present(code: str, *argv: str) -> bool:
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    r = subprocess.run([sys.executable, "-c", code, *argv], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return r.returncode == 0


def main() -> None:
    args = parse_args()
    if args.cache_dir:
        os.environ["HF_HOME"] = args.cache_dir
    print(f"[prefetch] HF_HOME={os.environ.get('HF_HOME')}", flush=True)

    models = split_csv(args.models)
    datasets_ = split_csv(args.datasets)

    missing_models = []
    for m in models:
        ok = present(CHECK_MODEL, m)
        print(f"[prefetch] {'present' if ok else 'MISSING'}: model {m}", flush=True)
        if not ok:
            missing_models.append(m)

    missing_ds = []
    for spec in datasets_:
        name, config = split_ds(spec)
        ok = present(CHECK_DATASET, name, config or "")
        print(f"[prefetch] {'present' if ok else 'MISSING'}: dataset {spec}", flush=True)
        if not ok:
            missing_ds.append(spec)

    n_missing = len(missing_models) + len(missing_ds)
    if n_missing == 0:
        print(f"[prefetch] all {len(models) + len(datasets_)} assets present;"
              " nothing to download", flush=True)
        return
    if args.check_only:
        print(f"[prefetch] {n_missing} asset(s) missing (--check_only: no download)",
              flush=True)
        sys.exit(1)

    token = os.environ.get("HF_TOKEN") or None
    if not token:
        print("[prefetch] HF_TOKEN not set — gated repos will fail to download",
              flush=True)

    from huggingface_hub import snapshot_download
    from datasets import load_dataset

    for model_id in missing_models:
        print(f"[prefetch] downloading model: {model_id}", flush=True)
        path = snapshot_download(repo_id=model_id, repo_type="model", token=token,
                                 allow_patterns=MODEL_FILE_PATTERNS)
        print(f"[prefetch]   -> {path}", flush=True)

    for spec in missing_ds:
        name, config = split_ds(spec)
        print(f"[prefetch] downloading dataset: {spec}", flush=True)
        ds = load_dataset(name, config, token=token)
        print(f"[prefetch]   -> splits={list(ds.keys())}", flush=True)

    print(f"[prefetch] downloaded {n_missing} asset(s)", flush=True)


if __name__ == "__main__":
    main()
