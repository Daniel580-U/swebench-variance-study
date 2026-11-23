#!/usr/bin/env python3
"""
Script 1 — Sample Dataset
==========================
Loads princeton-nlp/SWE-bench_Verified (with SWE-bench_Lite as fallback),
performs stratified sampling by repository, and saves the sample to
data/sample_instances.json.

Usage:
    python src/1_sample_dataset.py              # pilot (5 instances)
    python src/1_sample_dataset.py --phase full # full  (50 instances)
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

import yaml
from datasets import load_dataset
from rich.console import Console
from rich.table import Table

# ── Paths ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
REPO_ROOT  = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

console = Console()


# ── Helpers ────────────────────────────────────────────────────────────────────

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def stratified_sample(records: list[dict], n: int, stratify_by: str, seed: int) -> list[dict]:
    """
    Stratified sampling: distributes `n` slots proportionally across strata
    defined by `stratify_by`, then fills remaining slots round-robin.

    Parameters
    ----------
    records     : list of instance dicts
    n           : total number of instances to sample
    stratify_by : key to group by (e.g. "repo")
    seed        : random seed for reproducibility

    Returns
    -------
    list of sampled instance dicts (length == min(n, len(records)))
    """
    rng = random.Random(seed)

    if n >= len(records):
        console.print(f"[yellow]Requested {n} instances but only {len(records)} available. "
                      f"Returning all.[/yellow]")
        return list(records)

    # Group by stratum
    strata: dict[str, list[dict]] = defaultdict(list)
    for rec in records:
        key = rec.get(stratify_by, "unknown")
        strata[key].append(rec)

    # Shuffle within each stratum
    for key in strata:
        rng.shuffle(strata[key])

    n_strata  = len(strata)
    base_each = n // n_strata
    remainder = n % n_strata

    sampled: list[dict] = []
    keys_sorted = sorted(strata.keys())

    for idx, key in enumerate(keys_sorted):
        quota = base_each + (1 if idx < remainder else 0)
        take  = min(quota, len(strata[key]))
        sampled.extend(strata[key][:take])

    # If we're still short (some strata had fewer records than quota), fill up
    already_ids = {r["instance_id"] for r in sampled}
    remaining   = [r for r in records if r["instance_id"] not in already_ids]
    rng.shuffle(remaining)
    shortfall = n - len(sampled)
    if shortfall > 0:
        sampled.extend(remaining[:shortfall])

    rng.shuffle(sampled)   # final shuffle to remove ordering artifact
    return sampled[:n]


def dataset_to_records(dataset) -> list[dict]:
    """Convert a HuggingFace dataset split to a list of plain dicts with the
    fields we care about."""
    keep_fields = [
        "instance_id", "repo", "version", "base_commit",
        "problem_statement", "hints_text",
        "created_at", "patch", "test_patch",
        "FAIL_TO_PASS", "PASS_TO_PASS",
    ]
    records = []
    for row in dataset:
        rec = {}
        for field in keep_fields:
            rec[field] = row.get(field, None)
        records.append(rec)
    return records


def print_summary_table(sample: list[dict], stratify_by: str):
    table = Table(title="Sampled Instances", show_lines=True)
    table.add_column("instance_id",   style="cyan",  no_wrap=True)
    table.add_column(stratify_by,     style="magenta")
    table.add_column("version",       style="green")
    table.add_column("problem_len",   style="yellow", justify="right")

    for rec in sample:
        ps_len = str(len(rec.get("problem_statement") or ""))
        table.add_row(
            rec.get("instance_id", "?"),
            str(rec.get(stratify_by, "?")),
            str(rec.get("version", "?")),
            ps_len,
        )
    console.print(table)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Sample SWE-bench instances")
    parser.add_argument(
        "--phase", choices=["pilot", "full"], default="pilot",
        help="pilot → 5 instances, full → 50 instances (from config.yaml)"
    )
    parser.add_argument(
        "--config", default=str(CONFIG_PATH),
        help="Path to config.yaml"
    )
    args = parser.parse_args()

    cfg         = load_config(Path(args.config))
    exp_cfg     = cfg["experiment"]
    ds_cfg      = cfg["dataset"]
    seed        = exp_cfg["seed_base"]
    stratify_by = ds_cfg["stratify_by"]
    n           = ds_cfg["pilot_n"] if args.phase == "pilot" else ds_cfg["final_n"]
    out_path    = REPO_ROOT / ds_cfg["sample_file"]
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Load dataset (primary → fallback) ─────────────────────────────────────
    hf_primary  = ds_cfg["hf_repo_primary"]
    hf_fallback = ds_cfg["hf_repo_fallback"]
    split       = ds_cfg["split"]

    dataset = None
    for repo_name in [hf_primary, hf_fallback]:
        try:
            console.print(f"[bold blue]Loading dataset:[/bold blue] {repo_name} (split={split})")
            dataset = load_dataset(repo_name, split=split, trust_remote_code=True)
            console.print(f"[green]✓ Loaded {len(dataset)} instances from {repo_name}[/green]")
            break
        except Exception as exc:
            console.print(f"[yellow]⚠ Could not load {repo_name}: {exc}[/yellow]")

    if dataset is None:
        console.print("[bold red]✗ Could not load any dataset. Check your internet connection "
                      "or HuggingFace token.[/bold red]")
        sys.exit(1)

    # ── Convert & sample ──────────────────────────────────────────────────────
    records = dataset_to_records(dataset)
    console.print(f"\n[bold]Total instances in split:[/bold] {len(records)}")
    console.print(f"[bold]Sampling:[/bold] n={n}, stratify_by='{stratify_by}', seed={seed}\n")

    sample = stratified_sample(records, n=n, stratify_by=stratify_by, seed=seed)

    # ── Persist ───────────────────────────────────────────────────────────────
    meta = {
        "phase":        args.phase,
        "n":            len(sample),
        "seed":         seed,
        "stratify_by":  stratify_by,
        "source_repo":  hf_primary,
        "total_pool":   len(records),
        "instances":    sample,
    }

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False, default=str)

    console.print(f"[bold green]✓ Saved {len(sample)} instances → {out_path}[/bold green]\n")
    print_summary_table(sample, stratify_by)


if __name__ == "__main__":
    main()
