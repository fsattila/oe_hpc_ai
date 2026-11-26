# oe_hpc_ai — AI workloads on the Komondor HPC

This repository walks through an AI use case on the Komondor HPC: how to run
typical AI workloads under SLURM, inside a Singularity container, and how to
use the cluster's storage tiers the right way. Three self-contained demos are
included:

1. **Inference** — single-GPU text generation with a small instruction-tuned LLM.
2. **BERT fine-tune** — DistilBERT on GLUE/SST-2, single GPU and multi-GPU (DDP).
3. **Agentic SFT** — full-parameter supervised fine-tuning of Qwen3-0.6B on a
   function-calling dataset, single GPU and multi-GPU (DDP), with checkpoints
   and resuming an interrupted run.

The focus is the **HPC side** (SLURM, sbatch, Singularity, GPU allocation,
scaling, storage); the AI workloads are deliberately small so the demos run
in a few minutes inside the `oe_hpc_gpu` reservation.

> **Monitoring resource usage.** Every job submitted on Komondor can be
> inspected live (and after completion) on the cluster's Jobstats dashboard:
> <https://jobstats.komondor.hinfra.hu>. It shows per-GPU utilisation,
> memory, CPU, I/O and lets you spot under-utilised allocations. See the
> Komondor docs for the workflow:
> <https://docs.hpc.dkf.hu/tasks/efficiency.html#job-monitoring-with-jobstats>.

---

## 0. Create your own folders and clone the repository

Run this once on the login node:

```bash
# Your own folders on both storage tiers
mkdir -p /project/p_oe_hpc/$USER     # HDD, persistent: code + results
mkdir -p /scratch/p_oe_hpc/$USER     # SSD, temporary: running jobs

# Clone the code into your project folder and work from there
cd /project/p_oe_hpc/$USER
git clone https://github.com/fsattila/oe_hpc_ai.git
cd oe_hpc_ai
```

After your first runs, this is what you will have:

```
/project/p_oe_hpc/$USER/                  OWN, HDD, persistent
├── oe_hpc_ai/                            this repository (code)
└── results/
    ├── <job>_<jobid>/                    one folder per job: slurm.out/err, *.json
    └── summary.md                        your summary (scripts/collect_results.py)

/scratch/p_oe_hpc/$USER/                  OWN, SSD, temporary
└── runs/<job>_<jobid>/                   working dir of a job (checkpoints);
                                          removed when the job finishes successfully

/scratch/p_oe_hpc/                        SHARED, read-only for you
├── transformers-gpu.sif                  container image
└── hf_cache/                             models + datasets (prefetched)
```

Everyone works in their own `$USER` folders on both tiers. Only two things
are shared: the container image and the HuggingFace cache. Nothing is written
to your home directory.

You need a Komondor account with access to the `p_oe_hpc` project and the
`oe_hpc_gpu` reservation on the `gpu` partition.

---

## 1. Storage on Komondor: scratch vs. project

Komondor has three storage tiers. From the documentation
(<https://docs.hpc.dkf.hu/storage/overview.html>):

| Tier       | Hardware              | Meant for                                                                     |
| ---------- | --------------------- | ----------------------------------------------------------------------------- |
| `/home`    | —                     | "User data (eg. config files)" — 20 GB, not extendable                         |
| `/scratch` | NVMe SSD (Lustre)     | "Temporary workspace for input, output and checkpoint files"; "Out of the three tiers this one has the best performance." |
| `/project` | HDD (Lustre)          | "Persistent storage for projects" — "input data for your jobs, results of jobs etc."; "less performant than scratch" |

Two more facts from the docs shape how we use them:

- "Working with a lot of small files has a huge negative impact on
  performance" — on the HDD tier even more so.
- When a project expires, its data is archived for one month; "After this
  archival period, long-term data preservation is not guaranteed."

That gives one simple rule, used by every job in this repository:

> **A running job works on scratch. What you want to keep goes to project.**

Concretely, each job:

1. reads the model and data from the shared cache on **scratch**;
2. writes everything heavy (checkpoints, temporary files, the model if you
   ask for it) to its working dir on **scratch**:
   `/scratch/p_oe_hpc/$USER/runs/<job>_<jobid>/`;
3. at the end **stages out** the small result files (`*.json`) to its results
   dir on **project**: `/project/p_oe_hpc/$USER/results/<job>_<jobid>/`.
   SLURM writes `slurm.out` / `slurm.err` straight there, so the log survives
   even if the job fails;
4. if it finished successfully, **deletes its scratch working dir**,
   checkpoints included. If it failed or hit its time limit, the working dir
   is kept so you can resume from the checkpoint (section 7).

The scratch quota of the course project is shared by everyone and is much
smaller than the defaults in the docs. Check it any time with:

```bash
lfs quota -h -p $(lsattr -dp /scratch/p_oe_hpc | awk '{print $1}') /scratch
```

---

## 2. Shared assets: container image and HuggingFace cache

Compute nodes on Komondor have **no internet access**. Every model weight and
every dataset used by the jobs must already be in a cache on shared storage.
For this course the instructor has prefetched everything into the shared
cache `/scratch/p_oe_hpc/hf_cache`. The jobs run with `HF_HUB_OFFLINE=1` and
`HF_DATASETS_OFFLINE=1`, so they never try to reach the HuggingFace Hub.

Check the cache from the login node:

```bash
bash scripts/prefetch_hf.sh
```

It checks every asset the way a job will load it, and downloads only what is
missing. With everything in place it prints `all 5 assets present; nothing to
download` and needs no token. The assets:

- `Qwen/Qwen3-1.7B` — Demo 1 (inference)
- `Qwen/Qwen3-0.6B` — Demo 3 (SFT)
- `distilbert-base-uncased` — Demo 2 (fine-tune)
- `glue` (config `sst2`) — Demo 2 dataset
- `Salesforce/xlam-function-calling-60k` — Demo 3 dataset (**gated**)

To use a different set of assets, edit `DEFAULT_MODELS` and
`DEFAULT_DATASETS` near the top of `scripts/prefetch_hf.py`.

> **In real life** nobody fills the cache for you, and the gated dataset needs
> your own HuggingFace token: accept the dataset terms at
> <https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k>,
> create a read-only token at <https://huggingface.co/settings/tokens>, and
> download into a cache of your own on scratch:
>
> ```bash
> export HF_TOKEN=hf_...
> HF_HOME_HOST=/scratch/p_oe_hpc/$USER/hf_cache bash scripts/prefetch_hf.sh
> ```
>
> Then submit with the same `HF_HOME_HOST=...` in front of
> `bash slurm/submit.sh ...` so the jobs read that cache. For the course a
> shared token is also available: `source /scratch/p_oe_hpc/hf_token.sh`.
> Mind the shared scratch quota: one full cache is about 6 GB.

---

## 3. Anatomy of a job

### 3.1. The sbatch script

Open `slurm/inference.sh` and read it top-to-bottom. Every job script follows
the same template:

```bash
#SBATCH --job-name=<name>
#SBATCH --partition=gpu
#SBATCH --gres=gpu:N            # number of GPUs on the node
#SBATCH --cpus-per-task=...
#SBATCH --mem=...
#SBATCH --time=00:30:00
#SBATCH --output=/project/p_oe_hpc/%u/results/%x_%j/slurm.out
#SBATCH --error=/project/p_oe_hpc/%u/results/%x_%j/slurm.err

# Storage layout (own + shared folders), container helper, stage-out
source "${PROJECT_DIR}/slurm/common.sh"

# Demo-specific knobs (each has a default, every one overridable via env var)
export MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-...}
# ...

run_in_container \
    python3 /workspace/src/<demo>.py --model_name_or_path "${MODEL_NAME_OR_PATH}" ...

# Copy results to /project; on success remove the scratch working dir
stage_out $?
```

### 3.2. `slurm/common.sh` — the layout in one place

All paths (own and shared) are defined once, in `slurm/common.sh`, which
every job script sources. It also provides two helpers:

- `run_in_container` runs a command in the shared image with a fixed
  in-container layout:

  | Host path                                   | Container path | Purpose                              |
  | ------------------------------------------- | -------------- | ------------------------------------ |
  | `/project/p_oe_hpc/$USER/oe_hpc_ai`         | `/workspace`   | code                                 |
  | `/scratch/p_oe_hpc/hf_cache`                | `/data/cache`  | shared HF model + dataset cache      |
  | `/scratch/p_oe_hpc/$USER/runs/<job>_<id>`   | `/output`      | this job's working dir               |
  | `/scratch/p_oe_hpc/$USER/runs/<job>_<id0>`  | `/resume`      | earlier run to resume (`--resume`)   |

  `--nv` exposes the host CUDA driver to the container; `module load
  singularity/4.0` brings the `singularity` binary into the path.
- `stage_out` does step 3–4 of section 1.

### 3.3. The `submit.sh` wrapper

Always submit through the wrapper:

```bash
bash slurm/submit.sh <job_name> [--gpus N] [--time HH:MM:SS] [--resume JOBID]
```

It:

- checks that your own folders exist (step 0);
- **refuses to submit while you already have a job in the queue.** One job
  per student at a time keeps the shared GPUs and the shared scratch quota
  safe for everyone;
- submits the job held (`sbatch --hold`), creates its results dir on project
  (SLURM opens `slurm.out` **before** the job body runs, so the folder must
  exist), then releases it;
- attaches `--account=p_oe_hpc` and `--reservation=oe_hpc_gpu`.

Options: `--gpus N` sets the GPU count of a multi-GPU job (CPUs and memory
follow), `--time` overrides the time limit, `--resume` continues an earlier
run (section 7). To change the account or reservation, edit `ACCOUNT=` /
`RESERVATION=` near the top of `slurm/submit.sh` (`RESERVATION=""` submits
without a reservation).

---

## 4. Demo 1 — single-GPU LLM inference

**What it does.** Loads `Qwen/Qwen3-1.7B`, applies its chat template to each
line of `src/prompts.txt`, runs greedy generation on a single GPU, and writes
`results.json`.

**What to learn.** The minimal sbatch + Singularity recipe to run a GPU
workload, the storage layout, and what a typical decode looks like (tokens/s).

```bash
bash slurm/submit.sh inference
```

Watch the queue, then the log once it starts:

```bash
squeue -u $USER
RES=$(ls -dt /project/p_oe_hpc/$USER/results/inference_* | head -1)
tail -f "$RES/slurm.out"
```

Inspect the results:

```bash
head -40 "$RES/results.json"
```

One entry per prompt with the completion, token count, wall-clock time and
tokens/s, about 40 tokens/s on one A100. The first prompt is slower because of
CUDA / kernel warm-up; the summary value `mean_tokens_per_second_after_warmup`
leaves it out.

**Tweaking knobs.** Every parameter has a default at the top of
`slurm/inference.sh`, e.g.:

```bash
export MODEL_NAME_OR_PATH=${MODEL_NAME_OR_PATH:-Qwen/Qwen3-1.7B}
export MAX_NEW_TOKENS=${MAX_NEW_TOKENS:-256}
```

Edit the default in the sbatch file, or set it for one submission:
`MAX_NEW_TOKENS=512 bash slurm/submit.sh inference`. The same convention is
used in every demo. A different model must be in the shared cache (section 2).

> **Set a knob in front of the command, do not `export` it.** A variable
> written in front of `bash slurm/submit.sh` reaches the job (`sbatch` passes
> the environment on) and applies to that one submission only. An
> `export MAX_STEPS=50` stays in your shell and silently applies to **every**
> later submission — and several demos share names (`MAX_STEPS`,
> `BATCH_SIZE`, `LEARNING_RATE`, `MAX_SEQ_LEN`, `SEED`), so your BERT run
> would get the SFT setting too. If you did export one, `unset` it. A plain
> `MAX_STEPS=50` on its own line (without `export`) does not reach the job at
> all. The GPU count and time limit are `#SBATCH` lines, not variables: use
> `--gpus` and `--time` for those.

---

## 5. Demo 2 — DistilBERT fine-tune on SST-2

**What it does.** Fine-tunes `distilbert-base-uncased` (67M parameters) on
the GLUE/SST-2 binary sentiment task with a plain HuggingFace `Trainer`.
Trains for `MAX_STEPS=500` steps (under a minute of training on one A100; the
whole job takes about a minute) and writes the final accuracy to
`final_metrics.json`.

**What to learn.** A complete fine-tuning loop on HPC — tokenisation,
`Trainer`, evaluation, checkpointing — and the same script scaling from one
GPU to many with no code changes.

### 5.1. Single GPU

```bash
bash slurm/submit.sh bert_finetune
```

Watch loss decay and accuracy rise:

```bash
RES=$(ls -dt /project/p_oe_hpc/$USER/results/bert_finetune_* | head -1)
tail -f "$RES/slurm.out"
```

Expect an accuracy of about 0.89–0.90 on the SST-2 validation split.

### 5.2. Multi-GPU (DDP) with the same script

```bash
bash slurm/submit.sh bert_finetune_ddp
```

This is the **same Python script**. The only differences are:

- the sbatch requests `--gres=gpu:2` (and more memory / CPUs);
- the launcher is `torchrun --nproc_per_node=$SLURM_GPUS_ON_NODE` instead of
  `python3`.

`torchrun` starts one process per GPU and sets up the rendezvous. The
HuggingFace `Trainer` detects `torch.distributed` and switches to DDP.

**What changes, and what does not.** The per-GPU batch size stays the same,
so every optimiser step processes N times more samples (effective batch size
×N). For the same `MAX_STEPS`, the wall-clock time stays **about the same**
while the throughput (`samples/s`) grows about N-fold: in the same time you
train on N times more data. This is weak scaling. You only get the same work
done in less time if you also cut `MAX_STEPS` by N (or keep the global batch
fixed by shrinking the per-GPU batch). With a model as small as DistilBERT
the per-step overhead is large, so expect less than a perfect N-fold.

> **Compare accuracy, not the printed loss.** With the `transformers` version
> in the current image, the loss values the `Trainer` prints under DDP grow
> with the number of GPUs (eval loss ≈ 0.26 / 0.54 / 0.97 on 1 / 2 / 4 GPUs)
> while the accuracy stays the same (≈ 0.90). The printed number is summed
> over the GPU processes instead of averaged; the training itself is fine.

> **Check that the GPUs are actually used.** Open
> <https://jobstats.komondor.hinfra.hu> and find your job by its ID. A
> healthy DDP run shows similar utilisation on **every** allocated GPU. If
> one GPU sits idle, your launcher or script is misconfigured.

### 5.3. Scaling to 4 GPUs

```bash
bash slurm/submit.sh bert_finetune_ddp --gpus 4
```

`--gpus` overrides `#SBATCH --gres` (and scales CPUs and memory); the
`NPROC=${SLURM_GPUS_ON_NODE}` line in the script makes `torchrun` follow the
allocation. Compare your 1, 2 and 4 GPU runs with the summary in section 8.

---

## 6. Demo 3 — agentic SFT on Qwen3-0.6B

**What it does.** Full-parameter supervised fine-tuning of `Qwen/Qwen3-0.6B`
on the first 1000 rows of `Salesforce/xlam-function-calling-60k`. Each row
contains a user query and a list of tool definitions; the assistant target
is one or more `<tool_call>{...}</tool_call>` blocks formatted with the
Qwen3 native tool-calling chat template. After training, the script runs
two sanity-check prompts and writes the model outputs to `sanity_check.json`.

**Why this is the "agentic" demo.** The training loop itself is plain SFT —
nothing about it is special. What makes the resulting model agentic is
the **data format**: tool definitions + structured tool-call targets, all
rendered through `tokenizer.apply_chat_template(..., tools=..., enable_thinking=False)`.
That is the takeaway: agentic training is a data problem, not a training-loop
problem.

**Why full fine-tune and not LoRA.** At 0.6B parameters the model fits
comfortably, and dropping LoRA keeps the script as small as possible. In a
research setting you would likely use a LoRA adapter to save VRAM and disk,
especially at larger sizes — but that is orthogonal to the agentic part.

### 6.1. Single GPU

```bash
bash slurm/submit.sh agentic_sft
```

About 5 minutes of wall-clock time on one A100 with the default
`MAX_STEPS=200` (about 3.5 minutes of it is training). Watch the loss:

```bash
RES=$(ls -dt /project/p_oe_hpc/$USER/results/agentic_sft_* | head -1)
tail -f "$RES/slurm.out"
```

After training, two sanity prompts are decoded and printed; their full
outputs land in `$RES/sanity_check.json`. A successfully tuned model emits
`<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blocks instead of
free text, e.g. an `add` call followed by a `multiply` call for
"Add 17 and 25, then multiply the result by 3." Note the made-up date in the
weather call: the model fills in a required argument it cannot know.

### 6.2. Multi-GPU (DDP)

```bash
bash slurm/submit.sh agentic_sft_ddp            # 2 GPUs
bash slurm/submit.sh agentic_sft_ddp --gpus 4   # 4 GPUs
```

Same script, `torchrun --nproc_per_node=N`. Same observation as for BERT:
for the same `MAX_STEPS` the wall-clock time stays about the same while the
samples/s doubles — two GPUs see twice as much data (more epochs over the
1000 samples).

> **Reminder:** check <https://jobstats.komondor.hinfra.hu> during the run.
> SFT with `gradient_checkpointing=True` trades some throughput for memory,
> so GPU utilisation is lower than for the BERT demo, but it should be even
> across ranks.

### 6.3. Keeping the trained model

By default no final model is saved: the demo needs only the metrics and the
sanity check, and a full model is about 1.2 GB per run on the shared quota.
To keep it:

```bash
KEEP_MODEL=1 bash slurm/submit.sh agentic_sft
```

The model is saved on scratch, then staged out to project as **one**
`model.tar` file (the HDD tier handles one big file much better than many
small ones). `SAVE_MODEL=1` alone saves it on scratch only (useful with
`KEEP_SCRATCH=1`, see section 9).

---

## 7. Checkpoints and resuming a long run

A real training run often takes longer than the time limit of one job, or
gets interrupted. The answer is **checkpointing**: every `CKPT_STEPS` steps
the training writes a checkpoint — model weights **plus** optimizer and
learning-rate scheduler state — so a new job can continue exactly where the
old one stopped. The demos keep only the latest checkpoint
(`save_total_limit=1`); the SFT demo writes one every 100 steps, the BERT
demo every 250.

Checkpoints are written to the job's working dir on **scratch** (fast,
temporary). They are never copied to project: they are only needed until
the run is finished.

Try it with the SFT demo:

```bash
# 1. A run that is too short: it writes the step-100 checkpoint, then the
#    time limit kills it.
bash slurm/submit.sh agentic_sft --time 00:03:00
#    -> Submitted 1234567

# 2. Once it has stopped, the scratch working dir is still there:
ls /scratch/p_oe_hpc/$USER/runs/agentic_sft_1234567/
#    checkpoint-100

# 3. Continue from the checkpoint:
bash slurm/submit.sh agentic_sft --resume 1234567
```

The log of the second job starts with `resuming from .../checkpoint-100` and
the step counter continues from 100, not from 0. When the resumed run
finishes successfully, stage-out deletes **both** scratch working dirs (the
old one with its checkpoint and the new one). `--resume` needs the same job
name as the interrupted run.

In the summary (section 8) the interrupted job shows as `unfinished`, the
resumed one with `resumed from checkpoint-100`. Its training time covers only
the second half, so its samples/s is not comparable with a full run.

Checkpoints are big: the SFT one (weights + optimizer state of a 0.6B model)
is about 3.4 GB. That is why each student runs one job at a time and why a
successful run cleans up after itself — the scratch quota is shared.

---

## 8. Your results summary

```bash
python3 scripts/collect_results.py
```

reads your results folders on project and prints one line per job — GPUs,
status, training time, samples/s, the demo's result (tok/s, accuracy or loss)
and whether it was resumed. The same table is written to
`/project/p_oe_hpc/$USER/results/summary.md`. Use it to compare your 1, 2 and
4 GPU runs (sections 5.2 and 6.2).

Reference numbers from a test run on A100 GPUs (default settings):

| job               | GPUs | train time | samples/s | result     |
| ----------------- | ---- | ---------- | --------- | ---------- |
| inference         | 1    | —          | —         | 43 tok/s   |
| bert_finetune     | 1    | 14 s       | 1177      | acc 0.899  |
| bert_finetune_ddp | 2    | 18 s       | 1768      | acc 0.896  |
| bert_finetune_ddp | 4    | 17 s       | 3657      | acc 0.903  |
| agentic_sft       | 1    | 218 s      | 14.7      | loss 0.032 |
| agentic_sft_ddp   | 2    | 232 s      | 27.6      | loss 0.022 |

Same number of steps, about the same time, about N times the samples/s:
weak scaling. The job's wall-clock time is longer than the training time:
starting the container, loading the model and preparing the data take
20–60 s on top.

---

## 9. Cleanup

A successful job removes its own scratch working dir. Leftovers on scratch
are interrupted runs you did not resume:

```bash
ls /scratch/p_oe_hpc/$USER/runs/
rm -rf /scratch/p_oe_hpc/$USER/runs/<job>_<jobid>     # one you will not resume
```

To keep a scratch working dir after a successful run (e.g. to look at a
checkpoint), submit with `KEEP_SCRATCH=1`. Your results on project are small;
delete them when you no longer need them:

```bash
rm -rf /project/p_oe_hpc/$USER/results/
```

Never delete the shared folders (`/scratch/p_oe_hpc/hf_cache`, the `.sif`).

---

## 10. Reference — file layout

```
oe_hpc_ai/
├── README.md                       # this file
├── singularity/
│   └── transformers-gpu.def        # def file: builds the .sif from the Docker image
├── scripts/
│   ├── prefetch_hf.sh              # login-node wrapper around prefetch_hf.py
│   ├── prefetch_hf.py              # checks the HF cache, downloads only what is missing
│   └── collect_results.py          # your results summary (login node, plain python3)
├── src/
│   ├── prompts.txt                 # default prompts for Demo 1
│   ├── inference.py                # Demo 1
│   ├── bert_finetune.py            # Demo 2 (single GPU + DDP — same script)
│   └── agentic_sft.py              # Demo 3 (single GPU + DDP — same script)
└── slurm/
    ├── common.sh                   # storage layout, container helper, stage-out
    ├── submit.sh                   # wrapper: checks, one job at a time, options
    ├── inference.sh                # Demo 1 sbatch (1 GPU)
    ├── bert_finetune.sh            # Demo 2 sbatch (1 GPU)
    ├── bert_finetune_ddp.sh        # Demo 2 sbatch (2 GPUs, --gpus 4)
    ├── agentic_sft.sh              # Demo 3 sbatch (1 GPU)
    └── agentic_sft_ddp.sh          # Demo 3 sbatch (2 GPUs, --gpus 4)
```

Every Python parameter has a default at the top of the corresponding sbatch
script, written as `export VAR=${VAR:-default_value}`. To change a
hyperparameter, edit the default in the sbatch script, or set it in front of
the submit command.

---

## 11. Container image — how it was built

The `.sif` at `/scratch/p_oe_hpc/transformers-gpu.sif` was built from the
public Docker image `huggingface/transformers-all-latest-gpu` using the
definition file in `singularity/transformers-gpu.def`. To rebuild it (only
needed if the upstream image is updated), run on a login node with
`fakeroot` enabled.

> **Note.** `latest` is not a fixed version: a rebuild can bring a newer
> `transformers` / `torch` that changes behaviour. The current image has
> transformers 5.7.0.dev0, datasets 4.8.5, torch 2.11.0+cu126. Test the demos
> after any rebuild.

Before building, redirect **every** Singularity / Apptainer cache and
temporary directory onto your own scratch folder. The defaults live under
`$HOME`, where the quota is small and a multi-GB Docker layer pull will fill
it up and fail mid-build.

```bash
module load singularity/4.0

export SINGULARITY_CACHEDIR=/scratch/p_oe_hpc/${USER}/singularity_cache
export SINGULARITY_TMPDIR=/scratch/p_oe_hpc/${USER}/singularity_tmp
export APPTAINER_CACHEDIR=${SINGULARITY_CACHEDIR}
export APPTAINER_TMPDIR=${SINGULARITY_TMPDIR}
mkdir -p "${SINGULARITY_CACHEDIR}" "${SINGULARITY_TMPDIR}"

singularity build --fakeroot \
    /scratch/p_oe_hpc/transformers-gpu.sif \
    singularity/transformers-gpu.def
```

The four env vars cover both the legacy `SINGULARITY_*` names and the newer
`APPTAINER_*` ones. After the build, delete both folders: the image alone is
about 11 GB of the shared scratch quota, and the build cache is as big again.

The image already contains `torch`, `transformers`, `datasets`, `accelerate`,
`peft`, `tokenizers` and all common HF dependencies, so no `pip install` is
needed inside the jobs.
