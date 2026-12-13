#!/usr/bin/env python3
"""
Script 2b — Perturbation Sensitivity Experiment (P3, Multi-Turn Agent)
======================================================================
Runs the multi-turn tool-using SWE-bench agent (`agent_harness.py`) at T=0.0
with FIXED seed (`seed = seed_base = 42`) across the 3 semantically neutral
perturbations cached in `data/perturbed_instances.json`:
  - paraphrase
  - reorder
  - backtranslate

Saves traces to `results/raw_traces_agent_p3/`.

Usage:
    python src/2b_run_perturbations.py --workers 5
"""

from __future__ import annotations

import argparse
import json
import random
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


def reorder_paragraphs(text: str, seed: int) -> str:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) <= 2:
        return text
    head, rest = paras[0], paras[1:]
    rng = random.Random(seed)
    rng.shuffle(rest)
    return "\n\n".join([head] + rest)


def main():
    parser = argparse.ArgumentParser(description="Run P3 perturbation sensitivity with multi-turn agent")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    ds_cfg = cfg["dataset"]
    exp_cfg = cfg["experiment"]
    sample_file = REPO_ROOT / ds_cfg["sample_file"]

    with open(sample_file, encoding="utf-8") as f:
        meta = json.load(f)

    instances = meta["instances"][: ds_cfg["final_n"]]
    if args.limit > 0:
        instances = instances[: args.limit]

    pert_file = REPO_ROOT / "data" / "perturbed_instances.json"
    if not pert_file.exists():
        raise FileNotFoundError(f"Missing {pert_file}; generate perturbations first.")
    with open(pert_file, encoding="utf-8") as f:
        perturbed_map = json.load(f)

    cache_dir = REPO_ROOT / "data" / "repos_cache"
    repo_dirs: dict[str, Path] = {}
    hints_by_id: dict[str, str] = {}
    for inst in instances:
        iid = inst["instance_id"]
        rd = ensure_repo_checkout(inst["repo"], inst["base_commit"], cache_dir)
        if rd is None:
            raise RuntimeError(f"Failed checkout for {iid}")
        repo_dirs[iid] = rd
        hints_by_id[iid] = initial_candidate_hints(inst, rd)

    client = build_agent_client(cfg, backend_override="gemini_native")
    out_dir = REPO_ROOT / cfg["paths"]["raw_traces_p3"]
    out_dir.mkdir(parents=True, exist_ok=True)
    k = int(exp_cfg["k_repetitions"])
    fixed_seed = int(exp_cfg["seed_base"])
    max_turns = int(exp_cfg.get("max_turns", 10))
    modes = ["paraphrase", "reorder", "backtranslate"]

    jobs = []
    for inst in instances:
        iid = inst["instance_id"]
        for mode in modes:
            for run_id in range(1, k + 1):
                trace_file = out_dir / f"{iid}__{mode}__{run_id:02d}.json"
                if not trace_file.exists():
                    jobs.append((inst, mode, run_id, fixed_seed, trace_file))

    console.print(
        f"[bold]P3 Agent Plan:[/bold] {len(instances)} instances × {len(modes)} modes × k={k} (T=0.0, seed={fixed_seed}) "
        f"= {len(instances) * len(modes) * k} total ({len(jobs)} pending, workers={args.workers})\n"
    )

    def _run_one(job):
        inst, mode, run_id, seed, trace_file = job
        iid = inst["instance_id"]
        ep = run_agent_episode(
            client=client,
            instance=inst,
            repo_dir=repo_dirs[iid],
            temperature=0.0,
            seed=seed,
            max_turns=max_turns,
            problem_override=perturbed_map[iid][mode],
            candidate_hints=hints_by_id[iid],
        )
        result = {
            "instance_id": iid,
            "perturbation": mode,
            "backend": "gemini_native",
            "run_id": run_id,
            **ep,
        }
        with open(trace_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return iid, mode, run_id, result["patch_applied_precheck"], result["error"] is None

    if jobs:
        with Progress(
            SpinnerColumn(),
            TextColumn("{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as prog:
            task = prog.add_task("Running P3 agent...", total=len(jobs))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_run_one, j) for j in jobs]
                for fut in as_completed(futures):
                    iid, mode, rid, applied, ok = fut.result()
                    mark = "✓" if applied else ("~" if ok else "✗")
                    prog.update(task, description=f"[cyan]{iid}[/cyan] {mode} r={rid} {mark}")
                    prog.advance(task)

    console.print(f"[bold green]✓ P3 agent traces saved in {out_dir}[/bold green]")


if __name__ == "__main__":
    main()
