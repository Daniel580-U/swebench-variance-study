#!/usr/bin/env python3
"""
Script 2 (Full Phase) — Run Agent with Repository Code Context
==============================================================
Runs the LLM agent on all sampled instances (n=50) across temperatures
(0.0 and 0.7) and k=3 repetitions, injecting real repository file excerpts
from each instance's exact `base_commit` so generated patches can apply cleanly.

Saves one JSON trace per run in results/raw_traces_full/.
Supports automatic resumption and concurrent execution.

Usage:
    python src/2_run_agent_full.py --workers 3
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import (BarColumn, MofNCompleteColumn, Progress,
                           SpinnerColumn, TextColumn, TimeElapsedColumn)
from tenacity import retry, stop_after_attempt, wait_exponential

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

sys.path.insert(0, str(SCRIPT_DIR))
from repo_context import ensure_repo_checkout, extract_relevant_context  # noqa: E402

console = Console()
load_dotenv(REPO_ROOT / ".env")

SYSTEM_PROMPT = """\
You are an expert software engineer. Given a GitHub issue description and \
relevant source files from the repository (with exact 1-based line numbers), \
produce a minimal, correct patch in unified diff format that resolves the issue.

RULES:
1. Output ONLY the unified diff patch — no explanation, no markdown code fences.
2. The patch must start with `--- a/...` / `+++ b/...` headers matching the exact paths shown.
3. Use exact line numbers and verbatim context lines from the provided files.
4. Keep changes minimal and focused on fixing the issue.
"""

UNIFIED_DIFF_HEADER = re.compile(r"^---\s+\S+.*\n\+\+\+\s+\S+.*\n@@", re.MULTILINE)


def load_config(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def is_valid_unified_diff(text: str) -> bool:
    if not text or not text.strip():
        return False
    if not UNIFIED_DIFF_HEADER.search(text):
        return False
    try:
        import unidiff
        patch = unidiff.PatchSet(text)
        return len(patch) > 0
    except Exception:
        return True


def strip_code_fences(text: str) -> str:
    text = text.strip()
    m = re.compile(r"^```[a-zA-Z]*\n(.*?)\n```$", re.DOTALL).match(text)
    return m.group(1).strip() if m else text


def build_user_prompt(instance: dict, repo_context: str, problem_override: str | None = None) -> str:
    repo = instance.get("repo", "unknown/repo")
    problem = (problem_override if problem_override is not None else instance.get("problem_statement", "")).strip()
    hints = (instance.get("hints_text") or "").strip()
    fail_tests = instance.get("FAIL_TO_PASS") or []
    if isinstance(fail_tests, str):
        try:
            fail_tests = json.loads(fail_tests)
        except Exception:
            fail_tests = [fail_tests]

    fail_tests_str = "\n".join(f"  - {t}" for t in fail_tests[:10])
    prompt = f"Repository: {repo}\n\n## Issue Description\n{problem[:4500]}\n"
    if hints:
        prompt += f"\n## Hints\n{hints[:1200]}\n"
    if fail_tests_str:
        prompt += f"\n## Tests That Must Pass After Your Fix\n{fail_tests_str}\n"
    if repo_context:
        prompt += repo_context + "\n"
    prompt += "\n## Task\nProvide ONLY the unified diff patch:\n"
    return prompt


class OpenAICompatibleClient:
    def __init__(self, cfg: dict):
        from openai import OpenAI
        api_key = os.environ.get(cfg["api_key_env"], "sk-dummy")
        base_url = os.environ.get("OPENAI_BASE_URL", cfg["base_url"])
        self.base_url = base_url
        self.model = cfg["model"]
        self.max_tokens = min(cfg["max_tokens"], 1200)
        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=cfg.get("request_timeout", 180),
        )

    @retry(stop=stop_after_attempt(6), wait=wait_exponential(min=12, max=90))
    def call(self, messages: list[dict], temperature: float, seed: int) -> dict:
        t0 = time.perf_counter()
        extra_kwargs: dict = {}
        if temperature == 0.0 and "generativelanguage.googleapis.com" not in self.base_url:
            extra_kwargs["seed"] = seed

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
            **extra_kwargs,
        )
        latency = time.perf_counter() - t0
        if "generativelanguage.googleapis.com" in self.base_url:
            time.sleep(8.0)  # conservative pacing to avoid 429 Too Many Requests
        content = response.choices[0].message.content or ""
        usage = response.usage
        return {
            "content": content,
            "prompt_tokens": usage.prompt_tokens if usage else -1,
            "completion_tokens": usage.completion_tokens if usage else -1,
            "latency_sec": round(latency, 4),
        }


class OllamaClient:
    def __init__(self, cfg: dict):
        self.base_url = cfg["base_url"].rstrip("/")
        self.model = cfg["model"]
        self.max_tokens = cfg["max_tokens"]
        self.timeout = cfg["timeout_sec"]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=4, max=30))
    def call(self, messages: list[dict], temperature: float, seed: int) -> dict:
        t0 = time.perf_counter()
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": self.max_tokens,
                "seed": seed,
            },
        }
        with httpx.Client(timeout=self.timeout) as http:
            resp = http.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency = time.perf_counter() - t0
        return {
            "content": data.get("message", {}).get("content", ""),
            "prompt_tokens": data.get("prompt_eval_count", -1),
            "completion_tokens": data.get("eval_count", -1),
            "latency_sec": round(latency, 4),
        }


def build_client(cfg: dict):
    backend = cfg["llm"]["backend"]
    if backend == "openai_compatible":
        return OpenAICompatibleClient(cfg["llm"]["openai_compatible"])
    elif backend == "ollama":
        return OllamaClient(cfg["llm"]["ollama"])
    raise ValueError(f"Unknown backend: {backend}")


def main():
    parser = argparse.ArgumentParser(description="Run full SWE-bench variance study (P1 & P2)")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--workers", type=int, default=3, help="Concurrent API workers")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit on instances (0 = all)")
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

    out_dir = REPO_ROOT / "results" / "raw_traces_full"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = REPO_ROOT / "data" / "repos_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold blue]Preparing repository context for {len(instances)} instances...[/bold blue]")
    prompts_by_id: dict[str, list[dict]] = {}
    with Progress(SpinnerColumn(), TextColumn("{task.description}"), BarColumn(), MofNCompleteColumn(), console=console) as prog:
        t = prog.add_task("Checking out base commits...", total=len(instances))
        for inst in instances:
            iid = inst["instance_id"]
            prog.update(t, description=f"Context: {iid}")
            repo_dir = ensure_repo_checkout(inst["repo"], inst["base_commit"], cache_dir)
            ctx = extract_relevant_context(inst, repo_dir)
            prompts_by_id[iid] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_user_prompt(inst, ctx)},
            ]
            prog.advance(t)

    client = build_client(cfg)
    temperatures = cfg["temperatures"]
    k = exp_cfg["k_repetitions"]
    seed_base = exp_cfg["seed_base"]

    jobs = []
    for inst in instances:
        iid = inst["instance_id"]
        for temp in temperatures:
            for run_id in range(1, k + 1):
                trace_file = out_dir / f"{iid}__{str(temp).replace('.', 'p')}__{run_id:02d}.json"
                if not trace_file.exists():
                    jobs.append((iid, temp, run_id, seed_base + run_id, trace_file))

    total_planned = len(instances) * len(temperatures) * k
    console.print(
        f"[bold]Plan:[/bold] {len(instances)} instances × {len(temperatures)} temps × k={k} "
        f"= {total_planned} total ({len(jobs)} pending, workers={args.workers})\n"
    )

    def _run_one(job):
        iid, temp, run_id, seed, trace_file = job
        result = {
            "instance_id": iid,
            "run_id": run_id,
            "temperature": temp,
            "seed": seed,
            "prompt_tokens": -1,
            "completion_tokens": -1,
            "latency_sec": -1.0,
            "patch_valid_syntax": False,
            "patch_diff": "",
            "error": None,
        }
        try:
            api_res = client.call(prompts_by_id[iid], temperature=temp, seed=seed)
            patch_text = strip_code_fences(api_res["content"])
            result.update({
                "prompt_tokens": api_res["prompt_tokens"],
                "completion_tokens": api_res["completion_tokens"],
                "latency_sec": api_res["latency_sec"],
                "patch_valid_syntax": is_valid_unified_diff(patch_text),
                "patch_diff": patch_text,
            })
        except Exception:
            result["error"] = traceback.format_exc()

        with open(trace_file, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        return iid, temp, run_id, result["error"] is None

    if jobs:
        with Progress(
            SpinnerColumn(), TextColumn("{task.description}"), BarColumn(),
            MofNCompleteColumn(), TimeElapsedColumn(), console=console
        ) as prog:
            task = prog.add_task("Running full experiment...", total=len(jobs))
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_run_one, j) for j in jobs]
                for fut in as_completed(futures):
                    iid, temp, rid, ok = fut.result()
                    prog.update(task, description=f"[cyan]{iid}[/cyan] T={temp} r={rid} {'✓' if ok else '✗'}")
                    prog.advance(task)

    console.print(f"[bold green]✓ Full P1/P2 traces saved in {out_dir}[/bold green]")


if __name__ == "__main__":
    main()
