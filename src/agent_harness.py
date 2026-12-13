"""
Shared Multi-Turn SWE-bench Agent Harness (Native Tool Calling)
===============================================================
Supports:
  - Native Google Gemini REST API (`generateContent` with `functionDeclarations`,
    `seed`, `temperature`, `maxOutputTokens`, and `finishReason`)
  - Local Ollama API (`qwen2.5:latest`, etc. with `tools` + fixed `seed`)
  - Multi-turn tools: `list_files`, `grep`, `file_outline`, `read_file`,
    `propose_edits` (SEARCH/REPLACE -> unified diff + `git apply --check`), `finish`
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import traceback
from pathlib import Path

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from repo_context import (
    apply_edits_to_unified_diff,
    get_file_outline,
    grep_repo,
    initial_candidate_hints,
    list_repo_files,
    read_file_lines,
)

AGENT_SYSTEM_PROMPT = """\
You are an expert software engineer resolving a real GitHub issue in a Python repository.
You have tools to search, outline, read repository files, and submit SEARCH/REPLACE edits, with a strict budget of 3 turns.

WORKFLOW:
1. Check `Located Target Code Windows` in the prompt first. If the buggy lines are already shown, call `propose_edits` IMMEDIATELY on Turn 1.
2. Otherwise, use Turn 1 for `read_file` or `grep` to inspect the exact lines, and call `propose_edits` on Turn 2 (Turn 3 is reserved to fix any edit mismatch).
3. In `propose_edits`:
   - Copy `search` verbatim WITHOUT the `  123: ` line-number prefixes. Include 2-4 unchanged context lines.
   - Combine nearby edits in the same file into a SINGLE edit block (do NOT submit overlapping edits in one call).
   - Do NOT edit test files; the benchmark runs its own test suite.
"""

TOOL_SPECS = [
    {
        "name": "list_files",
        "description": "List tracked files in the repository matching an optional path prefix.",
        "parameters": {
            "type": "object",
            "properties": {
                "prefix": {"type": "string", "description": "Optional directory or path prefix (e.g. 'sklearn/tree')."}
            },
        },
    },
    {
        "name": "grep",
        "description": "Search Python files in the repository for a literal substring.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Literal text or identifier to search for."},
                "path_prefix": {"type": "string", "description": "Optional path prefix to narrow search."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "file_outline",
        "description": "Return Python AST classes, methods, and functions with line ranges for a file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative repository file path."}
            },
            "required": ["path"],
        },
    },
    {
        "name": "read_file",
        "description": "Read exact 1-based numbered lines from a file (up to 250 lines per call).",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative repository file path."},
                "start_line": {"type": "integer", "description": "1-based start line."},
                "end_line": {"type": "integer", "description": "1-based end line (inclusive)."},
            },
            "required": ["path", "start_line", "end_line"],
        },
    },
    {
        "name": "propose_edits",
        "description": "Apply exact verbatim SEARCH/REPLACE edits to one or more files, compile a unified diff, and run `git apply --check`.",
        "parameters": {
            "type": "object",
            "properties": {
                "edits": {
                    "type": "array",
                    "description": "List of file edits.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "file": {"type": "string", "description": "Relative repository file path."},
                            "search": {"type": "string", "description": "Exact verbatim lines from read_file (no line numbers)."},
                            "replace": {"type": "string", "description": "Replacement code lines."},
                        },
                        "required": ["file", "search", "replace"],
                    },
                }
            },
            "required": ["edits"],
        },
    },
    {
        "name": "finish",
        "description": "Finish the episode and submit the last verified patch.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {"type": "string", "description": "Brief summary of the fix."}
            },
            "required": ["summary"],
        },
    },
]


def _gemini_tool_declarations() -> list[dict]:
    return [{"functionDeclarations": TOOL_SPECS}]


def _ollama_tools() -> list[dict]:
    return [{"type": "function", "function": spec} for spec in TOOL_SPECS]


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in (429, 500, 502, 503, 504)
    return isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError))


class GeminiKeyPool:
    """Thread-safe key rotator respecting free-tier RPM/RPD limits per project key."""

    def __init__(self, keys: list[str], min_interval_sec: float = 4.6):
        self._keys = [k.strip() for k in keys if k.strip()]
        if not self._keys:
            raise RuntimeError("No Gemini API keys configured.")
        self._min_interval = float(min_interval_sec)
        self._lock = threading.Lock()
        self._state = {
            k: {"next_ready": 0.0, "exhausted": False, "cooldown": 0.0}
            for k in self._keys
        }
        self._rr = 0

    def acquire(self) -> tuple[str, float]:
        """Return (api_key, wait_sec_needed) for the earliest available active key."""
        while True:
            wait = 0.0
            chosen = None
            with self._lock:
                active = [k for k in self._keys if not self._state[k]["exhausted"]]
                if not active:
                    raise RuntimeError("All configured Gemini API keys exhausted their daily quota (429).")
                now = time.monotonic()
                best_k = None
                best_t = float("inf")
                for offset in range(len(active)):
                    k = active[(self._rr + offset) % len(active)]
                    avail = max(self._state[k]["next_ready"], self._state[k]["cooldown"])
                    if avail < best_t:
                        best_t = avail
                        best_k = k
                chosen = best_k
                if best_t > now:
                    wait = best_t - now
                else:
                    self._state[chosen]["next_ready"] = now + self._min_interval
                    self._rr = (self._rr + 1) % len(active)
                    return chosen, 0.0
            time.sleep(min(wait, 2.0))

    def mark_cooldown(self, key: str, seconds: float = 20.0):
        with self._lock:
            if key in self._state:
                self._state[key]["cooldown"] = time.monotonic() + seconds

    def mark_exhausted(self, key: str):
        with self._lock:
            if key in self._state:
                self._state[key]["exhausted"] = True


class GeminiNativeClient:
    """Google Gemini Native REST client with multi-key rate-limited pool, `seed`, and `finishReason`."""

    def __init__(self, cfg: dict):
        self.model = cfg["model"]
        keys_str = os.environ.get("GEMINI_API_KEYS", "")
        keys = [k.strip() for k in keys_str.split(",") if k.strip()] if keys_str else []
        if not keys:
            single = os.environ.get(cfg.get("api_key_env", "OPENAI_API_KEY"), "").strip()
            if single:
                keys = [single]
        self.pool = GeminiKeyPool(keys, min_interval_sec=float(cfg.get("key_interval_sec", 5.8)))
        self.max_tokens = int(cfg.get("max_tokens", 4096))
        self.timeout = float(cfg.get("request_timeout", 180))
        self.url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"

    def step(
        self,
        system_prompt: str,
        contents: list[dict],
        temperature: float,
        seed: int,
        use_tools: bool = True,
        allowed_tools: list[str] | None = None,
    ) -> dict:
        payload: dict = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": contents,
            "generationConfig": {
                "temperature": float(temperature),
                "seed": int(seed),
                "maxOutputTokens": self.max_tokens,
            },
        }
        if use_tools:
            payload["tools"] = _gemini_tool_declarations()
            if allowed_tools:
                payload["toolConfig"] = {
                    "functionCallingConfig": {
                        "mode": "ANY",
                        "allowedFunctionNames": allowed_tools,
                    }
                }

        last_exc: Exception | None = None
        for attempt in range(1, 16):
            api_key, _ = self.pool.acquire()
            t0 = time.perf_counter()
            try:
                with httpx.Client(timeout=self.timeout) as http:
                    resp = http.post(f"{self.url}?key={api_key}", json=payload)
                    if resp.status_code == 429:
                        is_daily = False
                        try:
                            details = resp.json().get("error", {}).get("details", [])
                            for det in details:
                                for v in det.get("violations", []):
                                    if "PerDay" in str(v.get("quotaId", "")):
                                        is_daily = True
                        except Exception:
                            is_daily = False
                        if is_daily:
                            self.pool.mark_exhausted(api_key)
                        else:
                            self.pool.mark_cooldown(api_key, seconds=62.0)
                        resp.raise_for_status()
                    resp.raise_for_status()
                    data = resp.json()
                latency = time.perf_counter() - t0
                break
            except Exception as exc:
                last_exc = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code in (429, 500, 502, 503, 504):
                    time.sleep(min(2.0 * attempt, 15.0))
                    continue
                if isinstance(exc, (httpx.TimeoutException, httpx.ConnectError, httpx.ReadError)):
                    time.sleep(min(2.0 * attempt, 15.0))
                    continue
                raise
        else:
            raise RuntimeError(f"Gemini request failed after retries: {last_exc}")

        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Empty candidates from Gemini: {data}")
        cand = candidates[0]
        content = cand.get("content") or {"role": "model", "parts": []}
        parts = content.get("parts") or []

        tool_calls: list[dict] = []
        text_parts: list[str] = []
        for p in parts:
            if "functionCall" in p:
                fc = p["functionCall"]
                tool_calls.append({"name": fc.get("name", ""), "args": fc.get("args") or {}})
            elif "text" in p and p["text"]:
                text_parts.append(p["text"])

        raw_repr = json.dumps(parts, ensure_ascii=False)
        finish_reason = cand.get("finishReason", "UNKNOWN")
        usage = data.get("usageMetadata") or {}
        return {
            "model_content": content,
            "tool_calls": tool_calls,
            "text": "\n".join(text_parts),
            "raw_repr": raw_repr,
            "prompt_tokens": int(usage.get("promptTokenCount", -1)),
            "completion_tokens": int(usage.get("candidatesTokenCount", -1)),
            "thoughts_tokens": int(usage.get("thoughtsTokenCount", 0)),
            "finish_reason": finish_reason,
            "truncated": finish_reason == "MAX_TOKENS",
            "latency_sec": round(latency, 4),
            "model_version": data.get("modelVersion", self.model),
        }


class OllamaNativeClient:
    """Local Ollama REST client with native tools and fixed seed."""

    def __init__(self, cfg: dict):
        self.base_url = cfg.get("base_url", "http://127.0.0.1:11434").rstrip("/")
        self.base_url = self.base_url.replace("localhost", "127.0.0.1")
        self.model = cfg["model"]
        self.max_tokens = int(cfg.get("max_tokens", 4096))
        self.timeout = float(cfg.get("timeout_sec", 240))

    @retry(
        retry=retry_if_exception(_is_retryable),
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=2, max=20),
        reraise=True,
    )
    def step(
        self,
        system_prompt: str,
        messages: list[dict],
        temperature: float,
        seed: int,
        use_tools: bool = True,
    ) -> dict:
        payload: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system_prompt}] + list(messages),
            "stream": False,
            "options": {
                "temperature": float(temperature),
                "seed": int(seed),
                "num_predict": self.max_tokens,
            },
        }
        if use_tools:
            payload["tools"] = _ollama_tools()

        t0 = time.perf_counter()
        with httpx.Client(timeout=self.timeout, trust_env=False) as http:
            resp = http.post(f"{self.base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
        latency = time.perf_counter() - t0
        msg = data.get("message") or {}
        tool_calls: list[dict] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = {}
            tool_calls.append({"name": fn.get("name", ""), "args": args})

        done_reason = data.get("done_reason", "stop")
        return {
            "model_message": msg,
            "tool_calls": tool_calls,
            "text": msg.get("content", ""),
            "raw_repr": json.dumps(msg, ensure_ascii=False),
            "prompt_tokens": int(data.get("prompt_eval_count", -1)),
            "completion_tokens": int(data.get("eval_count", -1)),
            "thoughts_tokens": 0,
            "finish_reason": done_reason.upper(),
            "truncated": done_reason == "length",
            "latency_sec": round(latency, 4),
            "model_version": self.model,
        }


def build_agent_client(cfg: dict, backend_override: str | None = None):
    backend = backend_override or cfg["llm"]["backend"]
    if backend in ("gemini_native", "openai_compatible"):
        return GeminiNativeClient(cfg["llm"]["openai_compatible"])
    if backend == "ollama":
        return OllamaNativeClient(cfg["llm"]["ollama"])
    raise ValueError(f"Unknown backend: {backend}")


def build_initial_user_message(
    instance: dict,
    candidate_hints: str,
    problem_override: str | None = None,
) -> str:
    repo = instance.get("repo", "unknown/repo")
    problem = (problem_override if problem_override is not None else instance.get("problem_statement", "")).strip()
    hints = (instance.get("hints_text") or "").strip()
    fail_tests = instance.get("FAIL_TO_PASS") or []
    if isinstance(fail_tests, str):
        try:
            fail_tests = json.loads(fail_tests)
        except Exception:
            fail_tests = [fail_tests]

    fail_tests_str = "\n".join(f"  - {t}" for t in fail_tests[:12])
    parts = [
        f"Repository: {repo}",
        f"## Issue Description\n{problem[:5500]}",
    ]
    if hints:
        parts.append(f"## Hints\n{hints[:1500]}")
    if fail_tests_str:
        parts.append(f"## Target Tests That Must Pass\n{fail_tests_str}")
    if candidate_hints:
        parts.append(candidate_hints)
    parts.append(
        "## Task\n"
        "Investigate the repository with your tools, inspect the relevant source lines with `read_file`, "
        "apply your fix with `propose_edits`, and once `git apply --check` succeeds, call `finish`."
    )
    return "\n\n".join(parts)


def _is_valid_unified_diff(text: str) -> bool:
    if not text or not text.strip():
        return False
    if not re.search(r"^---\s+\S+.*\n\+\+\+\s+\S+.*\n@@", text, re.MULTILINE):
        return False
    try:
        import unidiff
        return len(unidiff.PatchSet(text)) > 0
    except Exception:
        return True


def _execute_tool(name: str, args: dict, repo_dir: Path) -> tuple[str, dict]:
    """Execute one repository tool call and return (observation_text, metadata)."""
    if name == "list_files":
        return list_repo_files(repo_dir, prefix=str(args.get("prefix", ""))), {}
    if name == "grep":
        q = str(args.get("query", ""))
        return grep_repo(repo_dir, q, path_prefix=str(args.get("path_prefix", ""))), {"query": q}
    if name == "file_outline":
        p = str(args.get("path", ""))
        return get_file_outline(repo_dir, p), {"path": p}
    if name == "read_file":
        p = str(args.get("path", ""))
        s = int(args.get("start_line", 1))
        e = int(args.get("end_line", s + 199))
        return read_file_lines(repo_dir, p, s, e), {"path": p, "start_line": s, "end_line": e}
    if name == "propose_edits":
        edits = args.get("edits") or []
        ok, diff_text, feedback = apply_edits_to_unified_diff(repo_dir, edits)
        if ok:
            obs = (
                f"SUCCESS: {feedback}\n"
                f"Unified diff preview:\n{diff_text[:2500]}\n"
                "Call `finish` now if the fix is complete, or call `propose_edits` to refine."
            )
        else:
            obs = f"EDIT FAILED: {feedback}"
        return obs, {"n_edits": len(edits) if isinstance(edits, list) else 0, "apply_ok": ok, "diff_text": diff_text}
    if name == "finish":
        return "DONE", {"summary": str(args.get("summary", ""))[:300]}
    return f"Unknown tool '{name}'.", {}


def run_agent_episode(
    client,
    instance: dict,
    repo_dir: Path,
    temperature: float,
    seed: int,
    max_turns: int = 8,
    problem_override: str | None = None,
    candidate_hints: str | None = None,
) -> dict:
    """Execute one multi-turn tool-using agent trajectory for a SWE-bench instance."""
    if candidate_hints is None:
        candidate_hints = initial_candidate_hints(instance, repo_dir)

    init_msg = build_initial_user_message(instance, candidate_hints, problem_override)
    is_gemini = isinstance(client, GeminiNativeClient)
    if is_gemini:
        history: list[dict] = [{"role": "user", "parts": [{"text": init_msg}]}]
    else:
        history = [{"role": "user", "content": init_msg}]

    total_prompt_tok = 0
    total_comp_tok = 0
    total_thoughts_tok = 0
    total_latency = 0.0
    truncated_turns = 0
    finish_reasons: list[str] = []
    raw_turns: list[str] = []
    trajectory: list[dict] = []

    last_valid_diff = ""
    last_raw_diff = ""
    patch_applied_precheck = False
    model_version = getattr(client, "model", "unknown")
    error_msg = None

    try:
        for turn in range(1, max_turns + 1):
            # Force `propose_edits` from Turn 2 onward (for max_turns <= 3) so Turn 3 stays available for retry
            force_edit = (turn >= max(2, max_turns - 1)) and (not patch_applied_precheck) and is_gemini
            step_kwargs = {"use_tools": True}
            if force_edit:
                step_kwargs["allowed_tools"] = ["propose_edits"]
            res = client.step(
                AGENT_SYSTEM_PROMPT,
                history,
                temperature=temperature,
                seed=seed,
                **step_kwargs,
            )
            raw_turns.append(res["raw_repr"])
            finish_reasons.append(res["finish_reason"])
            model_version = res.get("model_version", model_version)
            if res["prompt_tokens"] >= 0:
                total_prompt_tok += res["prompt_tokens"]
            if res["completion_tokens"] >= 0:
                total_comp_tok += res["completion_tokens"]
            total_thoughts_tok += res.get("thoughts_tokens", 0)
            total_latency += res["latency_sec"]
            if res["truncated"]:
                truncated_turns += 1

            if is_gemini:
                history.append(res["model_content"])
            else:
                history.append(res["model_message"])

            tcalls = res["tool_calls"]
            if not tcalls:
                trajectory.append({
                    "turn": turn,
                    "action": "no_tool_call",
                    "finish_reason": res["finish_reason"],
                    "truncated": res["truncated"],
                })
                prompt_nudge = (
                    "Please invoke a tool (`grep`, `read_file`, `propose_edits`, or `finish`). "
                    + ("If you have not proposed an edit yet, call `propose_edits` now." if turn >= max_turns - 1 else "")
                )
                if is_gemini:
                    history.append({"role": "user", "parts": [{"text": prompt_nudge}]})
                else:
                    history.append({"role": "user", "content": prompt_nudge})
                continue

            finished = False
            resp_parts = []
            for tc in tcalls:
                tname = tc["name"]
                targs = tc["args"] if isinstance(tc["args"], dict) else {}
                obs, meta = _execute_tool(tname, targs, repo_dir)
                step_log = {"turn": turn, "action": tname, "finish_reason": res["finish_reason"]}
                for k, v in meta.items():
                    if k != "diff_text":
                        step_log[k] = v
                trajectory.append(step_log)

                if tname == "propose_edits":
                    if meta.get("diff_text"):
                        last_raw_diff = meta["diff_text"]
                    if meta.get("apply_ok"):
                        last_valid_diff = meta["diff_text"]
                        patch_applied_precheck = True
                        finished = True
                if tname == "finish":
                    finished = True

                if turn == max_turns - 1 and not patch_applied_precheck and tname != "finish":
                    obs += "\n\nFINAL TURN WARNING: Next turn is your last turn. Call `propose_edits` now."

                if is_gemini:
                    resp_parts.append({"functionResponse": {"name": tname, "response": {"result": obs}}})
                else:
                    history.append({"role": "tool", "content": obs})

            if finished:
                break
            if is_gemini and resp_parts:
                history.append({"role": "user", "parts": resp_parts})

    except Exception:
        error_msg = traceback.format_exc()

    final_diff = last_valid_diff if last_valid_diff else last_raw_diff
    return {
        "model": model_version,
        "temperature": temperature,
        "seed": seed,
        "turns_used": len(raw_turns),
        "prompt_tokens": total_prompt_tok if raw_turns else -1,
        "completion_tokens": total_comp_tok if raw_turns else -1,
        "thoughts_tokens": total_thoughts_tok,
        "latency_sec": round(total_latency, 4) if raw_turns else -1.0,
        "truncated_turns": truncated_turns,
        "any_truncated": truncated_turns > 0,
        "finish_reasons": finish_reasons,
        "patch_valid_syntax": _is_valid_unified_diff(final_diff),
        "patch_applied_precheck": patch_applied_precheck,
        "patch_diff": final_diff,
        "trajectory": trajectory,
        "raw_turns": raw_turns,
        "error": error_msg,
    }
