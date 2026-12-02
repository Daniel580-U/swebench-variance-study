"""
Repository context helper for SWE-bench instances.
Caches shallow single-commit checkouts in data/repos_cache/ and extracts
relevant source file excerpts (with exact line numbers) for the LLM prompt.
"""

import re
import subprocess
from pathlib import Path

FILE_PATH_RE = re.compile(r"([a-zA-Z0-9_./-]+\.py)\b")
IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]{3,})\b")


def ensure_repo_checkout(repo: str, base_commit: str, cache_root: Path) -> Path | None:
    """
    Ensure `repo` at `base_commit` is checked out in `cache_root`.
    Returns the local Path on success, or None on failure.
    """
    safe_name = f"{repo.replace('/', '__')}__{base_commit[:10]}"
    dest = cache_root / safe_name
    marker = dest / ".swebench_ready"
    if marker.exists():
        return dest

    dest.mkdir(parents=True, exist_ok=True)
    github_url = f"https://github.com/{repo}.git"
    try:
        subprocess.run(
            ["git", "init", "--quiet"],
            cwd=str(dest), capture_output=True, text=True, check=True,
        )
        subprocess.run(
            ["git", "remote", "add", "origin", github_url],
            cwd=str(dest), capture_output=True, text=True, check=False,
        )
        subprocess.run(
            ["git", "fetch", "--depth=1", "--quiet", "origin", base_commit],
            cwd=str(dest), capture_output=True, text=True, timeout=180, check=True,
        )
        subprocess.run(
            ["git", "checkout", "FETCH_HEAD", "--quiet"],
            cwd=str(dest), capture_output=True, text=True, check=True,
        )
        marker.write_text("ok", encoding="utf-8")
        return dest
    except Exception:
        return None


def _format_numbered_excerpt(path: Path, rel_path: str, max_lines: int = 180) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return ""
    if len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = f"\n... (truncated at {max_lines} lines)"
    else:
        truncated = ""
    numbered = "\n".join(f"{idx + 1:4d}: {line}" for idx, line in enumerate(lines))
    return f"### File: {rel_path}\n```python\n{numbered}{truncated}\n```"


def extract_relevant_context(
    instance: dict,
    repo_dir: Path | None,
    max_files: int = 2,
    max_lines_per_file: int = 75,
    max_total_chars: int = 8000,
) -> str:
    """
    Find up to `max_files` Python files in `repo_dir` relevant to `instance`
    and return them formatted with exact 1-based line numbers.
    """
    if repo_dir is None or not repo_dir.exists():
        return ""

    text_blob = "\n".join([
        instance.get("problem_statement") or "",
        instance.get("hints_text") or "",
        " ".join(instance.get("FAIL_TO_PASS") or []),
    ])

    selected: list[tuple[str, Path]] = []
    seen: set[str] = set()

    # 1) Direct file path mentions in problem_statement / hints / FAIL_TO_PASS
    for match in FILE_PATH_RE.findall(text_blob):
        clean = match.lstrip("./")
        candidate = repo_dir / clean
        if candidate.is_file() and clean not in seen and "test" not in clean.lower():
            selected.append((clean, candidate))
            seen.add(clean)
            if len(selected) >= max_files:
                break

    # 2) Fallback: search with `git grep` for distinctive identifiers
    if len(selected) < max_files:
        stop = {
            "python", "self", "None", "True", "False", "return", "import",
            "from", "class", "error", "issue", "should", "when", "with",
            "that", "this", "have", "does", "expected", "actual", "value",
        }
        idents = [w for w in IDENT_RE.findall(text_blob) if w not in stop]
        # Prefer CamelCase or snake_case longer identifiers
        idents = sorted(set(idents), key=lambda s: (len(s), "_" in s), reverse=True)[:6]
        for ident in idents:
            if len(selected) >= max_files:
                break
            res = subprocess.run(
                ["git", "grep", "-l", "--fixed-strings", ident, "--", "*.py"],
                cwd=str(repo_dir), capture_output=True, text=True, timeout=15,
            )
            if res.returncode == 0:
                for rel in res.stdout.splitlines():
                    rel = rel.strip()
                    if not rel or rel in seen or "test" in rel.lower():
                        continue
                    cand = repo_dir / rel
                    if cand.is_file():
                        selected.append((rel, cand))
                        seen.add(rel)
                        if len(selected) >= max_files:
                            break

    excerpts = [
        _format_numbered_excerpt(p, rel, max_lines=max_lines_per_file)
        for rel, p in selected
    ]
    excerpts = [e for e in excerpts if e]
    if not excerpts:
        return ""
    combined = "\n\n## Relevant Repository Files (with 1-based line numbers)\n" + "\n\n".join(excerpts)
    if len(combined) > max_total_chars:
        combined = combined[:max_total_chars] + "\n... (context truncated for token limit)\n```"
    return combined
