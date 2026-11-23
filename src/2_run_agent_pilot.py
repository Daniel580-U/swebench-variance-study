#!/usr/bin/env python3
"""
Script 2 — Run Agent Pilot
===========================
Iterates over the pilot instances, calls the configured LLM backend k=3 times
per temperature (0.0 and 0.7), and saves one JSON trace per run to
results/raw_traces/.

Each trace file is named:
    {instance_id}__{temperature}__{run_id}.json

Usage:
    python src/2_run_agent_pilot.py
    python src/2_run_agent_pilot.py --config config.yaml --phase pilot
    python src/2_run_agent_pilot.py --phase full   # uses all 50 instances
"""

import argparse
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

import httpx
import yaml
from dotenv import load_dotenv
from rich.console import Console
from rich.progress import (BarColumn, MofNCompleteColumn, Progress,
                           SpinnerColumn, TextColumn, TimeElapsedColumn)
from tenacity import retry, stop_after_attempt, wait_exponential

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT  = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

console = Console()
load_dotenv(REPO_ROOT / ".env")


# ── Config helpers ─────────────────────────────────────────────────────────────

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Prompt builder ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert software engineer. Given a GitHub issue description and the \
relevant repository context, produce a minimal, correct patch in unified diff \
format that resolves the issue.

RULES:
1. Output ONLY the unified diff patch — no explanation, no markdown code fences.
2. The patch must start with `--- a/...` / `+++ b/...` headers.
3. Keep changes minimal and focused on the failing test(s).
4. Do NOT include unrelated refactors.
"""

def build_user_prompt(instance: dict) -> str:
    repo             = instance.get("repo", "unknown/repo")
    problem          = instance.get("problem_statement", "").strip()
    hints            = instance.get("hints_text", "").strip()
    fail_tests       = instance.get("FAIL_TO_PASS", [])

    fail_tests_str = "\n".join(f"  - {t}" for t in (fail_tests or []))

    prompt = f"""\
Repository: {repo}

## Issue Description
{problem}
"""
    if hints:
        prompt += f"\n## Hints\n{hints}\n"

    if fail_tests_str:
        prompt += f"\n## Tests That Must Pass After Your Fix\n{fail_tests_str}\n"

    prompt += "\n## Task\nProvide the unified diff patch:\n"
    return prompt


# ── Patch syntax validation ────────────────────────────────────────────────────

UNIFIED_DIFF_HEADER = re.compile(
    r"^---\s+\S+.*\n\+\+\+\s+\S+.*\n@@",
    re.MULTILINE,
)

def is_valid_unified_diff(text: str) -> bool:
    """Return True if `text` looks like a syntactically valid unified diff."""
    if not text or not text.strip():
        return False
    # Must have at least one diff header
    if not UNIFIED_DIFF_HEADER.search(text):
        return False
    # Try parsing with unidiff
    try:
        import unidiff
        patch = unidiff.PatchSet(text)
        return len(patch) > 0
    except Exception:
        # Fallback: just check for the header pattern
        return True


# ── LLM backends ──────────────────────────────────────────────────────────────

class LLMClient:
    """Abstract base."""
    def call(self, messages: list[dict], temperature: float, seed: int) -> dict:
        raise NotImplementedError


class OpenAICompatibleClient(LLMClient):
    """Works with OpenAI, Together, Groq, vLLM, LM Studio, etc."""

    def __init__(self, cfg: dict):
        from openai import OpenAI
        api_key  = os.environ.get(cfg["api_key_env"], "sk-dummy")
        base_url = os.environ.get("OPENAI_BASE_URL", cfg["base_url"])
        self.model      = cfg["model"]
        self.max_tokens = cfg["max_tokens"]
        self.timeout    = cfg["timeout_sec"]
        self.client     = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=cfg.get("request_timeout", 180),
        )

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=4, max=30))
    def call(self, messages: list[dict], temperature: float, seed: int) -> dict:
        t0 = time.perf_counter()
        extra_kwargs: dict = {}
        # Some providers honour `seed` for reproducibility
        if temperature == 0.0:
            extra_kwargs["seed"] = seed

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=self.max_tokens,
            **extra_kwargs,
        )
        latency = time.perf_counter() - t0

        content = response.choices[0].message.content or ""
        usage   = response.usage

        return {
            "content":           content,
            "prompt_tokens":     usage.prompt_tokens     if usage else -1,
            "completion_tokens": usage.completion_tokens if usage else -1,
            "latency_sec":       round(latency, 4),
        }


class OllamaClient(LLMClient):
    """Calls Ollama's /api/chat endpoint directly via httpx."""

    def __init__(self, cfg: dict):
        self.base_url   = cfg["base_url"].rstrip("/")
        self.model      = cfg["model"]
        self.max_tokens = cfg["max_tokens"]
        self.timeout    = cfg["timeout_sec"]

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=4, max=30))
    def call(self, messages: list[dict], temperature: float, seed: int) -> dict:
        t0      = time.perf_counter()
        payload = {
            "model":    self.model,
            "messages": messages,
            "stream":   False,
            "options": {
                "temperature": temperature,
                "num_predict": self.max_tokens,
                "seed":        seed,
            },
        }
        with httpx.Client(timeout=self.timeout) as http:
            resp = http.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()

        latency  = time.perf_counter() - t0
        content  = data.get("message", {}).get("content", "")
        pt       = data.get("prompt_eval_count", -1)
        ct       = data.get("eval_count", -1)

        return {
            "content":           content,
            "prompt_tokens":     pt,
            "completion_tokens": ct,
            "latency_sec":       round(latency, 4),
        }


def build_client(cfg: dict) -> LLMClient:
    backend = cfg["llm"]["backend"]
    if backend == "openai_compatible":
        return OpenAICompatibleClient(cfg["llm"]["openai_compatible"])
    elif backend == "ollama":
        return OllamaClient(cfg["llm"]["ollama"])
    else:
        raise ValueError(f"Unknown llm.backend: {backend!r}. "
                         "Choose 'openai_compatible' or 'ollama'.")


# ── Main loop ──────────────────────────────────────────────────────────────────

def run_experiment(cfg: dict, instances: list[dict], out_dir: Path):
    client       = build_client(cfg)
    temperatures = cfg["temperatures"]
    k            = cfg["experiment"]["k_repetitions"]
    seed_base    = cfg["experiment"]["seed_base"]

    total_runs = len(instances) * len(temperatures) * k
    console.print(f"\n[bold]Experiment plan:[/bold] "
                  f"{len(instances)} instances × {len(temperatures)} temps × k={k} "
                  f"= [cyan]{total_runs}[/cyan] LLM calls\n")

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Running agent...", total=total_runs)

        for instance in instances:
            iid = instance["instance_id"]

            # Build messages once per instance
            messages = [
                {"role": "system",  "content": SYSTEM_PROMPT},
                {"role": "user",    "content": build_user_prompt(instance)},
            ]

            for temp in temperatures:
                for run_id in range(1, k + 1):
                    seed       = seed_base + run_id
                    trace_file = out_dir / f"{iid}__{str(temp).replace('.', 'p')}__{run_id:02d}.json"

                    # Skip if already computed (allow resuming interrupted runs)
                    if trace_file.exists():
                        progress.advance(task)
                        continue

                    result = {
                        "instance_id":        iid,
                        "run_id":             run_id,
                        "temperature":        temp,
                        "seed":               seed,
                        "prompt_tokens":      -1,
                        "completion_tokens":  -1,
                        "latency_sec":        -1.0,
                        "patch_valid_syntax": False,
                        "patch_diff":         "",
                        "error":              None,
                    }

                    try:
                        progress.update(
                            task,
                            description=f"[cyan]{iid}[/cyan] temp={temp} run={run_id}",
                        )
                        api_result = client.call(messages, temperature=temp, seed=seed)

                        raw_content = api_result["content"]
                        # Strip markdown code fences if the model wrapped the diff
                        patch_text  = _strip_code_fences(raw_content)

                        result.update({
                            "prompt_tokens":      api_result["prompt_tokens"],
                            "completion_tokens":  api_result["completion_tokens"],
                            "latency_sec":        api_result["latency_sec"],
                            "patch_valid_syntax": is_valid_unified_diff(patch_text),
                            "patch_diff":         patch_text,
                        })

                    except Exception as exc:
                        console.print(
                            f"\n[red]✗ Error on {iid} temp={temp} run={run_id}: {exc}[/red]"
                        )
                        real_error = exc.last_attempt.exception() if hasattr(exc, "last_attempt") else exc
                        print(f"✗ Error on {iid} temp={temp} run={run_id}: {real_error}")
                        if hasattr(real_error, "response") and real_error.response is not None:
                            print("   Detalle HTTP:", real_error.response.status_code, real_error.response.text)
                        result["error"] = traceback.format_exc()

                    with open(trace_file, "w", encoding="utf-8") as f:
                        json.dump(result, f, indent=2, ensure_ascii=False)

                    progress.advance(task)

    console.print(f"\n[bold green]✓ All traces saved to {out_dir}[/bold green]")


def _strip_code_fences(text: str) -> str:
    """Remove ```diff / ``` markdown wrappers if present."""
    text = text.strip()
    # Match code fences: ```diff\n...\n``` or ```\n...\n```
    fence_re = re.compile(
        r"^```[a-zA-Z]*\n(.*?)\n```$",
        re.DOTALL,
    )
    m = fence_re.match(text)
    if m:
        return m.group(1).strip()
    return text


# ── Entry point ────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run LLM agent on SWE-bench pilot instances")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument(
        "--phase", choices=["pilot", "full"], default="pilot",
        help="pilot → first 5 instances, full → all 50"
    )
    args = parser.parse_args()

    cfg     = load_config(Path(args.config))
    ds_cfg  = cfg["dataset"]
    p_cfg   = cfg["paths"]

    sample_file = REPO_ROOT / ds_cfg["sample_file"]
    if not sample_file.exists():
        console.print(f"[red]✗ Sample file not found: {sample_file}\n"
                      "Run  python src/1_sample_dataset.py  first.[/red]")
        sys.exit(1)

    with open(sample_file, encoding="utf-8") as f:
        meta = json.load(f)

    all_instances = meta["instances"]
    n = ds_cfg["pilot_n"] if args.phase == "pilot" else ds_cfg["final_n"]
    instances = all_instances[:n]

    console.print(f"[bold blue]Phase:[/bold blue] {args.phase} "
                  f"({len(instances)} instances loaded from {sample_file})")

    out_dir = REPO_ROOT / p_cfg["raw_traces"]
    out_dir.mkdir(parents=True, exist_ok=True)

    run_experiment(cfg, instances, out_dir)


if __name__ == "__main__":
    main()
