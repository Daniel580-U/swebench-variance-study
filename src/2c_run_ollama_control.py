#!/usr/bin/env python3
"""
Script 2c — Local Deterministic Control via Ollama (B3)
=======================================================
Runs a stratified subset (default 10 instances × 2 temperatures × k=3 = 60 runs)
using the local Ollama model (`qwen2.5:latest`) with FIXED `seed = 42` across
all repetitions, comparing T=0.0 vs T=0.7 to verify:
  1) That the pipeline + fixed seed produces byte-for-byte identical outputs
     locally under T=0.0 (determinism sanity check).
  2) That T=0.7 induces measurable stochastic divergence vs T=0.0.

Usage:
    python src/2c_run_ollama_control.py --limit 10
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn, TimeElapsedColumn

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

sys.path.insert(0, str(SCRIPT_DIR))
from agent_harness import OllamaNativeClient  # noqa: E402
from repo_context import (  # noqa: E402
    apply_edits_to_unified_diff,
    ensure_repo_checkout,
    grep_repo,
    read_file_lines,
)
from agent_harness import _is_valid_unified_diff  # noqa: E402

console = Console()

CTRL_SYSTEM = (
    "You are an expert Python software engineer. Given a GitHub issue and a relevant source excerpt, "
    "respond with a JSON object containing a minimal SEARCH/REPLACE fix:\n"
    '{"file": "path/to/file.py", "search": "exact lines from excerpt", "replace": "fixed lines"}\n'
    "Output ONLY valid JSON."
)


def build_focused_excerpt(inst: dict, repo_dir: Path) -> str:
    """Locate the primary source snippet for a focused single-call control prompt."""
    import re
    blob = (inst.get("problem_statement") or "") + "\n" + (inst.get("hints_text") or "")
    files = [m.lstrip("./") for m in re.findall(r"([a-zA-Z0-9_./-]+\.py)\b", blob) if "test" not in m.lower()]
    target = None
    for f in files:
        if (repo_dir / f).is_file():
            target = f
            break
    if target is None:
        idents = sorted(set(re.findall(r"\b([A-Za-z_][A-Za-z0-9_]{5,})\b", blob)), key=len, reverse=True)
        for ident in idents[:4]:
            hits = grep_repo(repo_dir, ident, max_hits=5)
            for line in hits.splitlines():
                if ":" in line and "test" not in line.split(":", 1)[0].lower():
                    cand = line.split(":", 1)[0].strip()
                    if (repo_dir / cand).is_file():
                        target = cand
                        line_no = 1
                        try:
                            line_no = int(line.split(":", 2)[1])
                        except Exception:
                            pass
                        s = max(1, line_no - 25)
                        return read_file_lines(repo_dir, cand, s, s + 90)
    if target:
        return read_file_lines(repo_dir, target, 1, 100)
    return ""


def main():
    parser = argparse.ArgumentParser(description="Run local Ollama determinism control")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args()

    cfg = yaml.safe_load(open(args.config, encoding="utf-8"))
    with open(REPO_ROOT / cfg["dataset"]["sample_file"], encoding="utf-8") as f:
        instances = json.load(f)["instances"]

    # Pick stratified across distinct repos
    seen_repos = set()
    chosen = []
    for inst in instances:
        if inst["repo"] not in seen_repos:
            chosen.append(inst)
            seen_repos.add(inst["repo"])
        if len(chosen) >= args.limit:
            break

    cache_dir = REPO_ROOT / "data" / "repos_cache"
    out_dir = REPO_ROOT / cfg["paths"]["raw_traces_ollama"]
    out_dir.mkdir(parents=True, exist_ok=True)

    ollama_cfg = dict(cfg["llm"]["ollama"])
    ollama_cfg["max_tokens"] = 512
    client = OllamaNativeClient(ollama_cfg)
    fixed_seed = int(cfg["experiment"]["seed_base"])
    k = int(cfg["experiment"]["k_repetitions"])

    contexts = {}
    repo_dirs = {}
    for inst in chosen:
        iid = inst["instance_id"]
        rd = ensure_repo_checkout(inst["repo"], inst["base_commit"], cache_dir)
        repo_dirs[iid] = rd
        contexts[iid] = build_focused_excerpt(inst, rd)

    jobs = []
    for inst in chosen:
        iid = inst["instance_id"]
        for temp in cfg["temperatures"]:
            for run_id in range(1, k + 1):
                tf = out_dir / f"{iid}__{str(temp).replace('.', 'p')}__{run_id:02d}.json"
                if not tf.exists():
                    jobs.append((inst, temp, run_id, tf))

    console.print(f"[bold]Ollama Control Plan:[/bold] {len(chosen)} instances × 2 temps × k={k} ({len(jobs)} pending, seed={fixed_seed})")

    if jobs:
        with Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), TimeElapsedColumn(), console=console) as prog:
            t = prog.add_task("Running Ollama control...", total=len(jobs))
            for inst, temp, run_id, tf in jobs:
                iid = inst["instance_id"]
                prompt = (
                    f"Repository: {inst['repo']}\n\n"
                    f"## Issue\n{(inst.get('problem_statement') or '')[:2200]}\n\n"
                    f"{contexts[iid]}\n\n"
                    "Return JSON with keys: file, search, replace."
                )
                run_seed = fixed_seed if temp == 0.0 else (fixed_seed + run_id)
                res = client.step(CTRL_SYSTEM, [{"role": "user", "content": prompt}], temperature=temp, seed=run_seed, use_tools=False)
                raw = res["text"]
                patch_diff = ""
                applied = False
                try:
                    obj = json.loads(raw)
                    if isinstance(obj, dict) and {"file", "search", "replace"} <= set(obj.keys()):
                        applied, patch_diff, _ = apply_edits_to_unified_diff(repo_dirs[iid], [obj])
                except Exception:
                    pass

                rec = {
                    "instance_id": iid,
                    "backend": "ollama",
                    "model": client.model,
                    "run_id": run_id,
                    "temperature": temp,
                    "seed": run_seed,
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "latency_sec": res["latency_sec"],
                    "finish_reason": res["finish_reason"],
                    "truncated": res["truncated"],
                    "raw_response": raw,
                    "patch_valid_syntax": _is_valid_unified_diff(patch_diff),
                    "patch_applied_precheck": applied,
                    "patch_diff": patch_diff,
                }
                tf.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")
                prog.update(t, description=f"[cyan]{iid}[/cyan] T={temp} r={run_id}")
                prog.advance(t)

    console.print(f"[bold green]✓ Ollama control traces saved in {out_dir}[/bold green]")


if __name__ == "__main__":
    main()
