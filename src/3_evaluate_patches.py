#!/usr/bin/env python3
"""
Script 3 — Evaluate Patches
=============================
Reads every trace JSON in results/raw_traces/, attempts to apply each patch
against the base commit of the target repository, and records a binary
`resolved` outcome.

Two evaluation modes (configured in config.yaml → evaluation.use_docker):
  - False (default): "dry-run" with `git apply --check` in a temporary clone.
  - True  : invokes swebench.harness.run_evaluation with Docker (requires the
            swebench package installed and Docker running).

Output: results/summary_pilot.csv

Usage:
    python src/3_evaluate_patches.py
    python src/3_evaluate_patches.py --config config.yaml
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path

import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT  = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

console = Console()


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Git-based patch application (no Docker) ───────────────────────────────────

def _git(*args, cwd: Path, check: bool = True, capture: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        capture_output=capture,
        text=True,
        check=check,
    )


def clone_repo(repo: str, base_commit: str, dest: Path) -> bool:
    """
    Shallow-clone the GitHub repo at `base_commit` into `dest`.
    Returns True on success.

    For the empirical study we clone from GitHub. If the repo is unavailable
    (CI/offline), we fall back to a synthetic evaluation (patch syntax only).
    """
    github_url = f"https://github.com/{repo}.git"
    try:
        # Fetch only the exact base_commit (works even for older SWE-bench commits)
        _git("init", "--quiet", cwd=dest)
        _git("remote", "add", "origin", github_url, cwd=dest)
        subprocess.run(
            ["git", "fetch", "--depth=1", "--quiet", "origin", base_commit],
            cwd=str(dest),
            capture_output=True, text=True, timeout=120, check=True,
        )
        _git("checkout", "FETCH_HEAD", "--quiet", cwd=dest)
        return True
    except Exception:
        return False


def apply_patch_check(patch_text: str, repo_dir: Path) -> bool:
    """
    Use `git apply --check` to verify the patch applies cleanly.
    Returns True if it would apply without errors.
    """
    if not patch_text or not patch_text.strip():
        return False
    with tempfile.NamedTemporaryFile(
        mode="w", suffix=".patch", delete=False, encoding="utf-8"
    ) as tmp:
        tmp.write(patch_text)
        tmp_path = tmp.name
    try:
        result = subprocess.run(
            ["git", "apply", "--check", tmp_path],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        return result.returncode == 0
    except Exception:
        return False
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def evaluate_with_git_apply(trace: dict, instance_meta: dict, clone_cache: dict, persistent_cache_root: Path | None = None) -> bool:
    """
    Reuse cached repo (or clone), checkout base commit, check if patch applies cleanly.
    Returns True (applies cleanly) / False.
    """
    repo        = instance_meta.get("repo", "")
    base_commit = instance_meta.get("base_commit", "HEAD")
    patch_text  = trace.get("patch_diff", "")

    if not patch_text.strip():
        return False

    cache_key = f"{repo}@{base_commit}"
    if cache_key not in clone_cache:
        if persistent_cache_root is not None:
            safe_name = f"{repo.replace('/', '__')}__{base_commit[:10]}"
            cached_dir = persistent_cache_root / safe_name
            if (cached_dir / ".swebench_ready").exists():
                clone_cache[cache_key] = cached_dir
        if cache_key not in clone_cache:
            tmp_dir = Path(tempfile.mkdtemp(prefix="swebench_clone_"))
            success = clone_repo(repo, base_commit, tmp_dir)
            clone_cache[cache_key] = tmp_dir if success else None

    repo_dir = clone_cache.get(cache_key)
    if repo_dir is None:
        return trace.get("patch_valid_syntax", False)

    return apply_patch_check(patch_text, repo_dir)


# ── Docker-based evaluation (official SWE-bench harness) ─────────────────────

def evaluate_with_docker(traces_for_instance: list[dict], instance_meta: dict, cfg: dict) -> dict[str, bool]:
    """
    Writes a predictions file and calls swebench.harness.run_evaluation.
    Returns a mapping {run_key: resolved}.

    `traces_for_instance` is all traces for one instance_id.
    """
    try:
        from swebench.harness.run_evaluation import run_evaluation  # noqa: F401
    except ImportError:
        console.print("[yellow]⚠ swebench package not installed. "
                      "Falling back to git-apply mode.[/yellow]")
        return {}

    import tempfile
    import uuid

    iid          = instance_meta["instance_id"]
    timeout      = cfg["evaluation"]["docker_timeout_sec"]
    run_id_local = str(uuid.uuid4())[:8]

    predictions = {}
    for trace in traces_for_instance:
        key = f"{iid}__{trace['temperature']}__{trace['run_id']:02d}"
        predictions[key] = {
            "instance_id": iid,
            "model_patch": trace.get("patch_diff", ""),
            "model_name_or_path": "study_agent",
        }

    with tempfile.TemporaryDirectory() as tmp:
        pred_file = Path(tmp) / "predictions.json"
        with open(pred_file, "w") as f:
            json.dump(predictions, f)

        log_dir = Path(tmp) / "logs"
        log_dir.mkdir()

        try:
            result = subprocess.run(
                [
                    sys.executable, "-m", "swebench.harness.run_evaluation",
                    "--dataset_name",    "princeton-nlp/SWE-bench_Verified",
                    "--predictions_path", str(pred_file),
                    "--max_workers",     "1",
                    "--run_id",          run_id_local,
                    "--timeout",         str(timeout),
                ],
                capture_output=True, text=True, timeout=timeout + 60,
            )
            # Parse output for resolved status
            resolved_map: dict[str, bool] = {}
            for line in result.stdout.splitlines():
                for key in predictions:
                    if key in line:
                        resolved_map[key] = "resolved" in line.lower()
            return resolved_map
        except Exception as exc:
            console.print(f"[red]Docker evaluation failed: {exc}[/red]")
            return {}


# ── Load all traces ───────────────────────────────────────────────────────────

def load_traces(raw_dir: Path) -> list[dict]:
    traces = []
    for f in sorted(raw_dir.glob("*.json")):
        try:
            with open(f, encoding="utf-8") as fh:
                traces.append(json.load(fh))
        except Exception as exc:
            console.print(f"[yellow]⚠ Skipping {f.name}: {exc}[/yellow]")
    return traces


def load_instance_meta(sample_file: Path) -> dict[str, dict]:
    """Return mapping instance_id → instance metadata dict."""
    if not sample_file.exists():
        return {}
    with open(sample_file, encoding="utf-8") as f:
        meta = json.load(f)
    return {inst["instance_id"]: inst for inst in meta.get("instances", [])}


# ── Main ──────────────────────────────────────────────────────────────────────

CSV_FIELDS = [
    "instance_id", "perturbation", "run_id", "temperature", "seed",
    "prompt_tokens", "completion_tokens", "latency_sec",
    "patch_valid_syntax", "resolved", "error",
]


def main():
    parser = argparse.ArgumentParser(description="Evaluate generated patches")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--traces-dir", default=None, help="Override raw traces directory")
    parser.add_argument("--out-csv", default=None, help="Override output CSV path")
    args = parser.parse_args()

    cfg         = load_config(Path(args.config))
    p_cfg       = cfg["paths"]
    eval_cfg    = cfg["evaluation"]
    use_docker  = eval_cfg["use_docker"]

    raw_dir     = Path(args.traces_dir) if args.traces_dir else (REPO_ROOT / p_cfg["raw_traces"])
    sample_file = REPO_ROOT / cfg["dataset"]["sample_file"]
    out_csv     = Path(args.out_csv) if args.out_csv else (REPO_ROOT / p_cfg["summary_pilot"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    persistent_cache_root = REPO_ROOT / "data" / "repos_cache"

    traces        = load_traces(raw_dir)
    instance_meta = load_instance_meta(sample_file)

    if not traces:
        console.print(f"[red]✗ No trace files found in {raw_dir}.\n"
                      "Run  python src/2_run_agent_pilot.py  first.[/red]")
        sys.exit(1)

    console.print(f"[bold blue]Loaded {len(traces)} trace(s) from {raw_dir}[/bold blue]")
    console.print(f"[bold]Evaluation mode:[/bold] {'Docker (SWE-bench harness)' if use_docker else 'git apply --check'}\n")

    # Group traces by instance_id for Docker mode
    from collections import defaultdict
    by_instance: dict[str, list[dict]] = defaultdict(list)
    for t in traces:
        by_instance[t["instance_id"]].append(t)

    rows        = []
    clone_cache: dict[str, Path | None] = {}   # repo@commit → cloned path

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Evaluating patches...", total=len(traces))

        # Docker mode: batch per instance
        docker_results: dict[str, bool] = {}
        if use_docker:
            for iid, itraces in by_instance.items():
                meta = instance_meta.get(iid, {"instance_id": iid})
                docker_results.update(evaluate_with_docker(itraces, meta, cfg))

        for trace in traces:
            iid  = trace["instance_id"]
            temp = trace["temperature"]
            rid  = trace["run_id"]
            meta = instance_meta.get(iid, {"instance_id": iid})

            progress.update(task, description=f"[cyan]{iid}[/cyan] temp={temp} run={rid}")

            resolved = False
            try:
                if use_docker:
                    key      = f"{iid}__{temp}__{rid:02d}"
                    resolved = docker_results.get(key, False)
                else:
                    resolved = evaluate_with_git_apply(trace, meta, clone_cache, persistent_cache_root)
            except Exception:
                console.print(f"\n[red]Error evaluating {iid} temp={temp} run={rid}[/red]")
                console.print(traceback.format_exc())

            rows.append({
                "instance_id":        iid,
                "perturbation":       trace.get("perturbation", "original"),
                "run_id":             rid,
                "temperature":        temp,
                "seed":               trace.get("seed", -1),
                "prompt_tokens":      trace.get("prompt_tokens", -1),
                "completion_tokens":  trace.get("completion_tokens", -1),
                "latency_sec":        trace.get("latency_sec", -1.0),
                "patch_valid_syntax": trace.get("patch_valid_syntax", False),
                "resolved":           resolved,
                "error":              trace.get("error", ""),
            })
            progress.advance(task)

    # Write CSV
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    console.print(f"\n[bold green]✓ Summary saved → {out_csv}[/bold green]")

    # Print quick summary table
    n_resolved = sum(1 for r in rows if r["resolved"])
    table = Table(title="Evaluation Summary", show_lines=True)
    table.add_column("instance_id", style="cyan")
    table.add_column("temp", justify="center")
    table.add_column("run", justify="center")
    table.add_column("valid_diff", justify="center")
    table.add_column("resolved", justify="center")
    for r in rows:
        table.add_row(
            r["instance_id"],
            str(r["temperature"]),
            str(r["run_id"]),
            "✓" if r["patch_valid_syntax"] else "✗",
            "[green]✓[/green]" if r["resolved"] else "[red]✗[/red]",
        )
    console.print(table)
    console.print(f"\nTotal resolved: [bold]{n_resolved}/{len(rows)}[/bold] "
                  f"({100*n_resolved/len(rows):.1f}%)")

    # Cleanup only temporary cloned repos (never delete persistent_cache_root)
    import shutil
    for path in clone_cache.values():
        if path and path.exists() and (persistent_cache_root is None or persistent_cache_root not in path.parents):
            try:
                shutil.rmtree(path, ignore_errors=True)
            except Exception:
                pass


if __name__ == "__main__":
    main()
