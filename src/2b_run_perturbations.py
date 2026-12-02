#!/usr/bin/env python3
"""
Script 2b — Perturbation Sensitivity Experiment (P3)
=====================================================
Generates 3 semantically neutral perturbations of each instance's
`problem_statement`:
  1. paraphrase      : lexical rewording preserving code identifiers & tracebacks
  2. reorder         : deterministic shuffling of independent paragraphs
  3. backtranslate   : English -> Spanish -> English via LLM

Caches perturbed prompts in data/perturbed_instances.json, then runs k=3
repetitions at T=0.0 for each perturbation and saves traces to
results/raw_traces_p3/.

Usage:
    python src/2b_run_perturbations.py --workers 3
"""

import argparse
import json
import random
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from rich.console import Console
from rich.progress import (BarColumn, MofNCompleteColumn, Progress,
                           SpinnerColumn, TextColumn, TimeElapsedColumn)

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

sys.path.insert(0, str(SCRIPT_DIR))
from repo_context import ensure_repo_checkout, extract_relevant_context  # noqa: E402
from importlib import import_module
run_full = import_module("2_run_agent_full")

console = Console()


def reorder_paragraphs(text: str, seed: int) -> str:
    """Reorder paragraphs deterministically while keeping the first line/title first."""
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(paras) <= 2:
        return text
    head, rest = paras[0], paras[1:]
    rng = random.Random(seed)
    rng.shuffle(rest)
    return "\n\n".join([head] + rest)


def generate_llm_perturbation(client, text: str, mode: str) -> str:
    """Use the configured LLM at T=0.0 to produce a semantically neutral perturbation."""
    if mode == "paraphrase":
        sys_msg = (
            "Rewrite the following GitHub issue description using different phrasing "
            "and sentence structures while strictly preserving ALL technical meaning, "
            "file paths, function/class names, code blocks, and stack traces verbatim. "
            "Output ONLY the rewritten issue description."
        )
        res = client.call(
            [{"role": "system", "content": sys_msg}, {"role": "user", "content": text}],
            temperature=0.0, seed=42,
        )
        return res["content"].strip() or text

    if mode == "backtranslate":
        to_es = client.call(
            [
                {"role": "system", "content": "Translate the following GitHub issue into Spanish. Preserve all code blocks, identifiers, file paths, and tracebacks verbatim. Output ONLY the translation."},
                {"role": "user", "content": text},
            ],
            temperature=0.0, seed=42,
        )["content"].strip()
        back_en = client.call(
            [
                {"role": "system", "content": "Translate the following Spanish GitHub issue back into English. Preserve all code blocks, identifiers, file paths, and tracebacks verbatim. Output ONLY the translation."},
                {"role": "user", "content": to_es or text},
            ],
            temperature=0.0, seed=42,
        )["content"].strip()
        return back_en or text

    raise ValueError(f"Unknown perturbation mode: {mode}")


def main():
    parser = argparse.ArgumentParser(description="Run P3 perturbation sensitivity experiment")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    cfg = run_full.load_config(Path(args.config))
    ds_cfg = cfg["dataset"]
    exp_cfg = cfg["experiment"]
    sample_file = REPO_ROOT / ds_cfg["sample_file"]

    with open(sample_file, encoding="utf-8") as f:
        meta = json.load(f)

    instances = meta["instances"][: ds_cfg["final_n"]]
    if args.limit > 0:
        instances = instances[: args.limit]

    client = run_full.build_client(cfg)
    pert_file = REPO_ROOT / "data" / "perturbed_instances.json"
    if pert_file.exists():
        with open(pert_file, encoding="utf-8") as f:
            perturbed_map = json.load(f)
    else:
        perturbed_map = {}

    # Step 1: Generate/load perturbations
    missing_pert = [inst for inst in instances if inst["instance_id"] not in perturbed_map]
    if missing_pert:
        console.print(f"[bold blue]Generating perturbations for {len(missing_pert)} instances...[/bold blue]")
        with Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), console=console) as prog:
            t = prog.add_task("Perturbing issues...", total=len(missing_pert))
            for inst in missing_pert:
                iid = inst["instance_id"]
                orig = (inst.get("problem_statement") or "").strip()
                prog.update(t, description=f"Perturb: {iid}")
                perturbed_map[iid] = {
                    "paraphrase": generate_llm_perturbation(client, orig, "paraphrase"),
                    "reorder": reorder_paragraphs(orig, seed=exp_cfg["seed_base"]),
                    "backtranslate": generate_llm_perturbation(client, orig, "backtranslate"),
                }
                with open(pert_file, "w", encoding="utf-8") as f:
                    json.dump(perturbed_map, f, indent=2, ensure_ascii=False)
                prog.advance(t)

    # Step 2: Build prompts with cached repo context
    cache_dir = REPO_ROOT / "data" / "repos_cache"
    ctx_by_id: dict[str, str] = {}
    for inst in instances:
        iid = inst["instance_id"]
        repo_dir = ensure_repo_checkout(inst["repo"], inst["base_commit"], cache_dir)
        ctx_by_id[iid] = extract_relevant_context(inst, repo_dir)

    out_dir = REPO_ROOT / "results" / "raw_traces_p3"
    out_dir.mkdir(parents=True, exist_ok=True)
    k = exp_cfg["k_repetitions"]
    seed_base = exp_cfg["seed_base"]
    modes = ["paraphrase", "reorder", "backtranslate"]

    jobs = []
    for inst in instances:
        iid = inst["instance_id"]
        for mode in modes:
            for run_id in range(1, k + 1):
                trace_file = out_dir / f"{iid}__{mode}__{run_id:02d}.json"
                if not trace_file.exists():
                    jobs.append((inst, mode, run_id, seed_base + run_id, trace_file))

    console.print(
        f"[bold]P3 Plan:[/bold] {len(instances)} instances × {len(modes)} perturbations × k={k} (T=0.0) "
        f"= {len(instances)*len(modes)*k} total ({len(jobs)} pending, workers={args.workers})\n"
    )

    def _run_one(job):
        inst, mode, run_id, seed, trace_file = job
        iid = inst["instance_id"]
        msgs = [
            {"role": "system", "content": run_full.SYSTEM_PROMPT},
            {"role": "user", "content": run_full.build_user_prompt(
                inst, ctx_by_id[iid], problem_override=perturbed_map[iid][mode]
            )},
        ]
        result = {
            "instance_id": iid,
            "perturbation": mode,
            "run_id": run_id,
            "temperature": 0.0,
            "seed": seed,
            "prompt_tokens": -1,
            "completion_tokens": -1,
            "latency_sec": -1.0,
            "patch_valid_syntax": False,
            "patch_diff": "",
            "error": None,
        }
        try:
            api_res = client.call(msgs, temperature=0.0, seed=seed)
            patch_text = run_full.strip_code_fences(api_res["content"])
            result.update({
                "prompt_tokens": api_res["prompt_tokens"],
                "completion_tokens": api_res["completion_tokens"],
                "latency_sec": api_res["latency_sec"],
                "patch_valid_syntax": run_full.is_valid_unified_diff(patch_text),
                "patch_diff": patch_text,
            })
        except Exception:
            result["error"] = traceback.format_exc()

        with open(trace_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return iid, mode, run_id, result["error"] is None

    if jobs:
        with Progress(
            SpinnerColumn(), TextColumn("{task.description}"), BarColumn(),
            MofNCompleteColumn(), TimeElapsedColumn(), console=console
        ) as prog:
            task = prog.add_task("Running P3 perturbations...", total=len(jobs))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_run_one, j) for j in jobs]
                for fut in as_completed(futures):
                    iid, mode, rid, ok = fut.result()
                    prog.update(task, description=f"[cyan]{iid}[/cyan] {mode} r={rid} {'✓' if ok else '✗'}")
                    prog.advance(task)

    console.print(f"[bold green]✓ P3 traces saved in {out_dir}[/bold green]")


if __name__ == "__main__":
    main()
