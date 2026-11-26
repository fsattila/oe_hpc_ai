#!/usr/bin/env python3
"""
collect_results.py — summarise YOUR runs in one table.

Reads the result folders the jobs staged out to your project folder,
  /project/p_oe_hpc/$USER/results/<job>_<jobid>/
prints one line per job and writes the same table to
  /project/p_oe_hpc/$USER/results/summary.md

Runs on the login node with the system python3 (3.6), no packages needed:
  python3 scripts/collect_results.py
"""

import glob
import json
import os
import re
import sys

RESULTS_ROOT = os.environ.get(
    "RESULTS_ROOT",
    "/project/p_oe_hpc/{}/results".format(os.environ.get("USER", "")))


def load(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def fmt(x, spec):
    return format(x, spec) if isinstance(x, (int, float)) else "-"


def row_for(run_dir):
    name = os.path.basename(run_dir)
    m = re.match(r"(.+)_(\d+)$", name)
    if not m:
        return None
    job, jobid = m.group(1), m.group(2)
    row = {"job": job, "jobid": jobid, "gpus": "-", "status": "unfinished",
           "runtime": "-", "samples_s": "-", "metric": "-", "resumed": ""}

    if job == "inference":
        r = load(os.path.join(run_dir, "results.json"))
        if r:
            row.update(status="done", gpus=str(r.get("num_gpus", 1)),
                       metric="tok/s " + fmt(r.get("mean_tokens_per_second_after_warmup"), ".1f"))
        return row

    r = load(os.path.join(run_dir, "final_metrics.json"))
    if not r:
        return row
    row.update(status="done",
               gpus=str(r.get("num_gpus", "-")),
               runtime=fmt(r.get("train_runtime"), ".0f") + " s",
               samples_s=fmt(r.get("train_samples_per_second"), ".1f"),
               resumed=r.get("resumed_from") or "")
    if "eval_accuracy" in r:
        row["metric"] = "acc " + fmt(r["eval_accuracy"], ".3f")
    elif "train_loss" in r:
        row["metric"] = "loss " + fmt(r["train_loss"], ".4f")
    return row


def main():
    if not os.path.isdir(RESULTS_ROOT):
        sys.exit("No results folder yet: {}".format(RESULTS_ROOT))

    rows = [row_for(d) for d in sorted(glob.glob(os.path.join(RESULTS_ROOT, "*_*")))
            if os.path.isdir(d)]
    rows = [r for r in rows if r]
    rows.sort(key=lambda r: (r["job"], int(r["jobid"])))

    head = ["job", "job id", "GPUs", "status", "train time", "samples/s",
            "result", "resumed from"]
    keys = ["job", "jobid", "gpus", "status", "runtime", "samples_s", "metric",
            "resumed"]
    lines = ["| " + " | ".join(head) + " |",
             "|" + "|".join("---" for _ in head) + "|"]
    lines += ["| " + " | ".join(r[k] for k in keys) + " |" for r in rows]
    table = "\n".join(lines)

    print(table)
    out = os.path.join(RESULTS_ROOT, "summary.md")
    with open(out, "w") as f:
        f.write("# Results of {}\n\n{}\n".format(os.environ.get("USER", ""), table))
    print("\nwritten: {}".format(out))


if __name__ == "__main__":
    main()
