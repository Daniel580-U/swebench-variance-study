#!/usr/bin/env python3
"""
Script 3 — Evaluate Patches (git apply --check + Docker swebench tests)
=======================================================================
Evaluates all JSON traces in a trace directory (`raw_traces_agent` or
`raw_traces_agent_p3` or `raw_traces_ollama_ctrl`):
  1. Checks `patch_valid_syntax` (unidiff) and `patch_applied` (`git apply --check`
     against each instance's exact `base_commit` in `data/repos_cache/`).
  2. When `--docker` is enabled (or `evaluation.use_docker: true`), batches all
     traces with `patch_applied == True` by `(condition_tag, run_id)` and runs
     the official `swebench.harness.run_evaluation` inside Docker containers to
     verify `FAIL_TO_PASS` and `PASS_TO_PASS` (`resolved` = True/False).

Outputs a detailed CSV separating `patch_valid_syntax`, `patch_applied` (Apply@k),
and `resolved` (Pass@k), plus truncation metadata (`truncated_turns`, `any_truncated`).

Usage:
    python src/3_evaluate_patches.py
    python src/3_evaluate_patches.py --traces-dir results/raw_traces_agent_p3 --out-csv results/summary_agent_p3.csv --run-prefix p3
    python src/3_evaluate_patches.py --traces-dir results/raw_traces_ollama_ctrl --out-csv results/summary_ollama_ctrl.csv --no-docker
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import yaml
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, SpinnerColumn, TextColumn
from rich.table import Table

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

sys.path.insert(0, str(SCRIPT_DIR))
from repo_context import ensure_repo_checkout  # noqa: E402

console = Console()

CSV_FIELDS = [
    "instance_id",
    "perturbation",
    "backend",
    "model",
    "run_id",
    "temperature",
    "seed",
    "turns_used",
    "prompt_tokens",
    "completion_tokens",
    "thoughts_tokens",
    "latency_sec",
    "truncated_turns",
    "any_truncated",
    "patch_valid_syntax",
    "patch_applied",
    "resolved",
    "docker_eval_status",
    "error",
]


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def apply_patch_check(patch_text: str, repo_dir: Path | None) -> bool:
    if not patch_text or not patch_text.strip() or repo_dir is None or not repo_dir.exists():
        return False
    with tempfile.NamedTemporaryFile(mode="w", suffix=".patch", delete=False, encoding="utf-8") as tmp:
        tmp.write(patch_text)
        tmp_path = tmp.name
    try:
        res = subprocess.run(
            ["git", "apply", "--check", tmp_path],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
        )
        return res.returncode == 0
    except Exception:
        return False
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def run_swebench_docker_batch(
    run_id_tag: str,
    preds_list: list[dict],
    dataset_name: str,
    split: str,
    timeout_sec: int,
    max_workers: int,
    report_dir: Path,
) -> dict[str, tuple[bool, str]]:
    """
    Execute `swebench.harness.run_evaluation` for one batch of unique instance_ids.
    Returns {instance_id: (resolved_bool, status_str)}.
    """
    if not preds_list:
        return {}

    report_dir.mkdir(parents=True, exist_ok=True)
    pred_file = report_dir / f"preds_{run_id_tag}.json"
    pred_file.write_text(json.dumps(preds_list, indent=2), encoding="utf-8")

    instance_ids = [p["instance_id"] for p in preds_list]
    model_dir = preds_list[0]["model_name_or_path"].replace("/", "__")

    # Check already completed reports in logs/run_evaluation/<run_id_tag>/<model_dir>/<iid>/report.json
    log_root = REPO_ROOT / "logs" / "run_evaluation" / run_id_tag / model_dir
    pending_ids = []
    results: dict[str, tuple[bool, str]] = {}
    for iid in instance_ids:
        rep_path = log_root / iid / "report.json"
        if rep_path.exists():
            try:
                rep = json.loads(rep_path.read_text(encoding="utf-8"))
                resolved = bool(rep.get(iid, {}).get("resolved", False))
                results[iid] = (resolved, "resolved" if resolved else "failed")
                continue
            except Exception:
                pass
        pending_ids.append(iid)

    if pending_ids:
        # Pre-pull needed images cleanly via docker CLI without inherited proxy env vars
        clean_env = {
            k: v for k, v in os.environ.items()
            if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")
        }
        eval_ds_path = Path(dataset_name)
        if eval_ds_path.exists():
            ds_map = {r["instance_id"]: r for r in json.loads(eval_ds_path.read_text(encoding="utf-8"))}
            for iid in pending_ids:
                img = (ds_map.get(iid) or {}).get("image")
                if img:
                    chk = subprocess.run(["docker", "image", "inspect", img], env=clean_env, capture_output=True)
                    if chk.returncode != 0:
                        console.print(f"[dim]Pulling Docker image {img}...[/dim]")
                        subprocess.run(["docker", "pull", img], env=clean_env)

        # Run swebench inside a wrapper that forces LF (\n) for .sh/.diff/.patch on Windows
        runner_code = (
            "import json, sys; from pathlib import Path; "
            "_orig = Path.write_text; "
            "Path.write_text = lambda s, d, encoding=None, errors=None, newline=None: "
            "_orig(s, d, encoding=encoding or 'utf-8', errors=errors, newline=('\\n' if (newline is None and s.suffix in ('.sh','.diff','.patch')) else newline)); "
            "from swebench.harness.run_evaluation import main; "
            "main(dataset_name=sys.argv[1], split=sys.argv[2], instance_ids=json.loads(sys.argv[3]), "
            "predictions_path=sys.argv[4], max_workers=int(sys.argv[5]), open_file_limit=4096, "
            "run_id=sys.argv[6], timeout=int(sys.argv[7]), rewrite_reports=False, modal=False, report_dir=sys.argv[8])"
        )
        cmd = [
            sys.executable, "-c", runner_code,
            dataset_name, split, json.dumps(pending_ids),
            str(pred_file), str(max_workers), run_id_tag, str(timeout_sec), str(report_dir),
        ]
        console.print(f"[cyan]Docker eval batch '{run_id_tag}': {len(pending_ids)} instance(s)...[/cyan]")
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=clean_env, text=True)
        if proc.returncode != 0:
            console.print(f"[yellow]⚠ swebench batch '{run_id_tag}' exited with code {proc.returncode}[/yellow]")

        for iid in pending_ids:
            rep_path = log_root / iid / "report.json"
            if rep_path.exists():
                try:
                    rep = json.loads(rep_path.read_text(encoding="utf-8"))
                    resolved = bool(rep.get(iid, {}).get("resolved", False))
                    results[iid] = (resolved, "resolved" if resolved else "failed")
                except Exception:
                    results[iid] = (False, "report_parse_error")
            else:
                results[iid] = (False, "eval_error")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate agent patches via git apply + Docker swebench")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--traces-dir", default=None)
    parser.add_argument("--out-csv", default=None)
    parser.add_argument("--run-prefix", default="agent")
    parser.add_argument("--dataset-name", default=str(REPO_ROOT / "data" / "swebench_verified_50_eval.json"))
    parser.add_argument("--docker", dest="use_docker", action="store_true", default=None)
    parser.add_argument("--no-docker", dest="use_docker", action="store_false")
    parser.add_argument("--docker-workers", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    eval_cfg = cfg["evaluation"]
    use_docker = eval_cfg["use_docker"] if args.use_docker is None else args.use_docker
    docker_workers = args.docker_workers or int(eval_cfg.get("docker_max_workers", 2))
    docker_timeout = int(eval_cfg.get("docker_timeout_sec", 600))

    raw_dir = Path(args.traces_dir) if args.traces_dir else (REPO_ROOT / cfg["paths"]["raw_traces"])
    out_csv = Path(args.out_csv) if args.out_csv else (REPO_ROOT / cfg["paths"]["summary_final"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(REPO_ROOT / cfg["dataset"]["sample_file"], encoding="utf-8") as f:
        inst_meta = {x["instance_id"]: x for x in json.load(f)["instances"]}

    trace_files = sorted(raw_dir.glob("*.json"))
    if not trace_files:
        console.print(f"[red]No trace JSON files found in {raw_dir}[/red]")
        sys.exit(1)

    traces = [json.loads(tf.read_text(encoding="utf-8")) for tf in trace_files]
    cache_dir = REPO_ROOT / "data" / "repos_cache"
    repo_dirs: dict[str, Path | None] = {}

    console.print(f"[bold blue]Loaded {len(traces)} traces from {raw_dir}[/bold blue]")
    console.print(f"[bold]Docker SWE-bench evaluation:[/bold] {use_docker}\n")

    # Step 1: Verify git apply --check for every trace
    applied_flags: list[bool] = []
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), console=console) as prog:
        task = prog.add_task("Checking git apply --check...", total=len(traces))
        for tr in traces:
            iid = tr["instance_id"]
            if iid not in repo_dirs:
                meta = inst_meta.get(iid, {})
                repo_dirs[iid] = ensure_repo_checkout(meta["repo"], meta["base_commit"], cache_dir) if meta else None
            ok = apply_patch_check(tr.get("patch_diff", ""), repo_dirs[iid])
            applied_flags.append(ok)
            prog.update(task, description=f"[cyan]{iid}[/cyan]")
            prog.advance(task)

    # Step 2: Group applicable patches into unique-instance batches for Docker swebench
    docker_status: dict[tuple[str, str, float, int], tuple[bool, str]] = {}
    if use_docker:
        batches: dict[str, list[tuple[tuple[str, str, float, int], dict]]] = defaultdict(list)
        for tr, ok in zip(traces, applied_flags):
            iid = tr["instance_id"]
            pert = tr.get("perturbation", "original")
            temp = float(tr["temperature"])
            rid = int(tr["run_id"])
            key = (iid, pert, temp, rid)
            if not ok:
                docker_status[key] = (False, "not_applied")
                continue
            t_tag = str(temp).replace(".", "p")
            batch_id = f"{args.run_prefix}_{pert}_T{t_tag}_r{rid:02d}"
            pred = {
                "instance_id": iid,
                "model_patch": tr["patch_diff"],
                "model_name_or_path": "swebench_study_agent",
            }
            batches[batch_id].append((key, pred))

        report_dir = REPO_ROOT / "results" / "swebench_reports"
        for batch_id, items in sorted(batches.items()):
            preds_list = [p for _, p in items]
            batch_res = run_swebench_docker_batch(
                run_id_tag=batch_id,
                preds_list=preds_list,
                dataset_name=args.dataset_name,
                split=cfg["dataset"]["split"],
                timeout_sec=docker_timeout,
                max_workers=docker_workers,
                report_dir=report_dir,
            )
            for key, pred in items:
                iid = pred["instance_id"]
                docker_status[key] = batch_res.get(iid, (False, "eval_error"))

    # Step 3: Write CSV
    rows = []
    for tr, ok in zip(traces, applied_flags):
        iid = tr["instance_id"]
        pert = tr.get("perturbation", "original")
        temp = float(tr["temperature"])
        rid = int(tr["run_id"])
        key = (iid, pert, temp, rid)
        if use_docker:
            resolved, dstat = docker_status.get(key, (False, "not_evaluated"))
        else:
            resolved, dstat = False, ("docker_disabled_applied" if ok else "not_applied")

        rows.append({
            "instance_id": iid,
            "perturbation": pert,
            "backend": tr.get("backend", ""),
            "model": tr.get("model", ""),
            "run_id": rid,
            "temperature": temp,
            "seed": tr.get("seed", -1),
            "turns_used": tr.get("turns_used", 1),
            "prompt_tokens": tr.get("prompt_tokens", -1),
            "completion_tokens": tr.get("completion_tokens", -1),
            "thoughts_tokens": tr.get("thoughts_tokens", 0),
            "latency_sec": tr.get("latency_sec", -1.0),
            "truncated_turns": tr.get("truncated_turns", int(bool(tr.get("truncated", False)))),
            "any_truncated": bool(tr.get("any_truncated", tr.get("truncated", False))),
            "patch_valid_syntax": bool(tr.get("patch_valid_syntax", False)),
            "patch_applied": bool(ok),
            "resolved": bool(resolved),
            "docker_eval_status": dstat,
            "error": tr.get("error") or "",
        })

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    n_syn = sum(r["patch_valid_syntax"] for r in rows)
    n_app = sum(r["patch_applied"] for r in rows)
    n_res = sum(r["resolved"] for r in rows)
    t = Table(title=f"Evaluation Summary ({out_csv.name})")
    t.add_column("Metric")
    t.add_column("Count", justify="right")
    t.add_column("Rate", justify="right")
    t.add_row("Total runs", str(len(rows)), "100.0%")
    t.add_row("Valid syntax", str(n_syn), f"{100*n_syn/len(rows):.1f}%")
    t.add_row("Applied (git apply --check)", str(n_app), f"{100*n_app/len(rows):.1f}%")
    t.add_row("Resolved (Docker tests)", str(n_res), f"{100*n_res/len(rows):.1f}%")
    console.print(t)


if __name__ == "__main__":
    main()
