#!/usr/bin/env python3
"""
Script 2 (Full Phase — Multi-Turn Tool-Using Agent)
====================================================
Runs the multi-turn tool-using SWE-bench agent (`agent_harness.py`) on the
50 stratified instances across temperatures (0.0 and 0.7) and k=3 repetitions
with FIXED seed (`seed = seed_base = 42`) to avoid confounding server
non-determinism with random seed variation.

Supports both `gemini_native` (main study) and `ollama` (local deterministic
control via `--backend ollama --limit 15`).

Usage:
    python src/2_run_agent_full.py --workers 5
    python src/2_run_agent_full.py --backend ollama --limit 15 --workers 1
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

sys.path.insert(0, str(SCRIPT_DIR))
from agent_harness import build_agent_client, run_agent_episode  # noqa: E402
from repo_context import ensure_repo_checkout, initial_candidate_hints  # noqa: E402

console = Console()
load_dotenv(REPO_ROOT / ".env")


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description="Run multi-turn SWE-bench agent study (P1 & P2)")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--backend", default=None, choices=["gemini_native", "ollama"])
    parser.add_argument("--workers", type=int, default=4, help="Concurrent API workers")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on instances (0 = all)")
    parser.add_argument("--out-dir", default=None, help="Override output directory")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    ds_cfg = cfg["dataset"]
    exp_cfg = cfg["experiment"]
    backend = args.backend or cfg["llm"]["backend"]

    sample_file = REPO_ROOT / ds_cfg["sample_file"]
    with open(sample_file, encoding="utf-8") as f:
        meta = json.load(f)

    instances = meta["instances"][: ds_cfg["final_n"]]
    if args.limit > 0:
        instances = instances[: args.limit]

    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif backend == "ollama":
        out_dir = REPO_ROOT / cfg["paths"]["raw_traces_ollama"]
    else:
        out_dir = REPO_ROOT / cfg["paths"]["raw_traces"]
    out_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = REPO_ROOT / "data" / "repos_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold blue]Preparing repo checkouts & symbol outlines for {len(instances)} instances...[/bold blue]")
    repo_dirs: dict[str, Path] = {}
    hints_by_id: dict[str, str] = {}
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), console=console) as prog:
        t = prog.add_task("Preparing repos...", total=len(instances))
        for inst in instances:
            iid = inst["instance_id"]
            prog.update(t, description=f"Context: {iid}")
            rd = ensure_repo_checkout(inst["repo"], inst["base_commit"], cache_dir)
            if rd is None:
                raise RuntimeError(f"Failed to checkout {inst['repo']}@{inst['base_commit']}")
            repo_dirs[iid] = rd
            hints_by_id[iid] = initial_candidate_hints(inst, rd)
            prog.advance(t)

    client = build_agent_client(cfg, backend_override=backend)
    temperatures = cfg["temperatures"]
    k = exp_cfg["k_repetitions"]
    fixed_seed = int(exp_cfg["seed_base"])
    max_turns = int(exp_cfg.get("max_turns", 10))

    jobs = []
    for inst in instances:
        iid = inst["instance_id"]
        for temp in temperatures:
            for run_id in range(1, k + 1):
                trace_file = out_dir / f"{iid}__{str(temp).replace('.', 'p')}__{run_id:02d}.json"
                if not trace_file.exists():
                    # T=0.0 uses FIXED seed to isolate non-determinism; T=0.7 uses run-specific seeds for genuine stochastic sampling
                    run_seed = fixed_seed if float(temp) == 0.0 else (fixed_seed + run_id)
                    jobs.append((inst, temp, run_id, run_seed, trace_file))

    total_planned = len(instances) * len(temperatures) * k
    console.print(
        f"[bold]Agent Plan ({backend}):[/bold] {len(instances)} instances × {len(temperatures)} temps × k={k} "
        f"= {total_planned} total ({len(jobs)} pending, fixed_seed={fixed_seed}, max_turns={max_turns}, workers={args.workers})\n"
    )

    def _run_one(job):
        inst, temp, run_id, seed, trace_file = job
        iid = inst["instance_id"]
        ep = run_agent_episode(
            client=client,
            instance=inst,
            repo_dir=repo_dirs[iid],
            temperature=temp,
            seed=seed,
            max_turns=max_turns,
            candidate_hints=hints_by_id[iid],
        )
        result = {
            "instance_id": iid,
            "backend": backend,
            "run_id": run_id,
            **ep,
        }
        with open(trace_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return iid, temp, run_id, result["patch_applied_precheck"], result["error"] is None

    if jobs:
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as prog:
            task = prog.add_task("Running multi-turn agent...", total=len(jobs))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_run_one, j) for j in jobs]
                for fut in as_completed(futures):
                    iid, temp, rid, applied, ok = fut.result()
                    mark = "✓" if applied else ("~" if ok else "✗")
                    prog.update(task, description=f"[cyan]{iid}[/cyan] T={temp} r={rid} {mark}")
                    prog.advance(task)

    console.print(f"[bold green]✓ Agent traces saved in {out_dir}[/bold green]")


if __name__ == "__main__":
    main()
