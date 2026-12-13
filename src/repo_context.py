"""
Repository context & tool helpers for SWE-bench instances.
Caches shallow single-commit checkouts in data/repos_cache/ and provides
agentic repository inspection tools plus SEARCH/REPLACE -> unified diff
compilation with live `git apply --check` verification.
"""

from __future__ import annotations

import ast
import difflib
import re
import subprocess
import tempfile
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


def _safe_repo_path(repo_dir: Path, rel_path: str) -> Path | None:
    clean = rel_path.strip().lstrip("./").replace("\\", "/")
    if clean.startswith("a/") or clean.startswith("b/"):
        clean = clean[2:]
    cand = (repo_dir / clean).resolve()
    try:
        cand.relative_to(repo_dir.resolve())
    except ValueError:
        return None
    return cand


def list_repo_files(repo_dir: Path, prefix: str = "", max_files: int = 80) -> str:
    """List tracked repository files matching an optional path prefix."""
    cmd = ["git", "ls-files"]
    if prefix:
        cmd.extend(["--", prefix.lstrip("./")])
    try:
        res = subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True, timeout=25)
    except subprocess.TimeoutExpired:
        return f"Listing files timed out for prefix '{prefix}'; try a narrower prefix or `grep`."
    if res.returncode != 0:
        return f"Error listing files: {res.stderr.strip()}"
    files = [f for f in res.stdout.splitlines() if f.strip()]
    if not files:
        return f"No tracked files matched prefix '{prefix}'."
    shown = files[:max_files]
    extra = f"\n... ({len(files) - max_files} more files)" if len(files) > max_files else ""
    return "\n".join(shown) + extra


def _python_grep(repo_dir: Path, query: str, path_prefix: str = "", max_hits: int = 30, files_only: bool = False) -> list[str]:
    """Fast cross-platform literal search over tracked Python files."""
    cmd = ["git", "ls-files"]
    if path_prefix:
        cmd.extend(["--", path_prefix.lstrip("./")])
    else:
        cmd.append("*.py")
    res = subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True, timeout=30)
    if res.returncode != 0:
        return []
    hits: list[str] = []
    for rel in res.stdout.splitlines():
        rel = rel.strip()
        if not rel:
            continue
        p = repo_dir / rel
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        if query not in text:
            continue
        if files_only:
            hits.append(rel)
            if len(hits) >= max_hits:
                break
        else:
            for idx, line in enumerate(text.splitlines(), 1):
                if query in line:
                    hits.append(f"{rel}:{idx}: {line.strip()[:160]}")
                    if len(hits) >= max_hits:
                        return hits
    return hits


def grep_repo(repo_dir: Path, query: str, path_prefix: str = "", max_hits: int = 30) -> str:
    """Search repository Python files for a literal substring."""
    if not query or not query.strip():
        return "Query must be non-empty."
    q = query.strip()
    lines: list[str] = []
    try:
        cmd = ["git", "grep", "-n", "--fixed-strings", q, "--"]
        cmd.append(path_prefix.lstrip("./") if path_prefix else "*.py")
        res = subprocess.run(cmd, cwd=str(repo_dir), capture_output=True, text=True, timeout=20)
        lines = [ln for ln in res.stdout.splitlines() if ln.strip()]
    except subprocess.TimeoutExpired:
        lines = _python_grep(repo_dir, q, path_prefix=path_prefix, max_hits=max_hits + 1)
    if not lines:
        return f"No matches found for '{q}'."
    shown = lines[:max_hits]
    extra = f"\n... ({len(lines) - max_hits} more matches)" if len(lines) > max_hits else ""
    return "\n".join(shown) + extra


def get_file_outline(repo_dir: Path, rel_path: str) -> str:
    """Return Python AST outline (classes, methods, functions with line ranges)."""
    path = _safe_repo_path(repo_dir, rel_path)
    if path is None or not path.is_file():
        return f"File not found: {rel_path}"
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except Exception as exc:
        return f"Could not parse AST for {rel_path}: {exc}"

    total_lines = len(src.splitlines())
    items: list[str] = [f"{rel_path} ({total_lines} lines):"]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end = getattr(node, "end_lineno", node.lineno)
            items.append(f"  class {node.name} [L{node.lineno}-{end}]")
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    send = getattr(sub, "end_lineno", sub.lineno)
                    items.append(f"    def {sub.name} [L{sub.lineno}-{send}]")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end = getattr(node, "end_lineno", node.lineno)
            items.append(f"  def {node.name} [L{node.lineno}-{end}]")
    if len(items) == 1:
        items.append("  (no top-level classes or functions)")
    return "\n".join(items[:120])


def read_file_lines(repo_dir: Path, rel_path: str, start_line: int = 1, end_line: int = 200) -> str:
    """Read 1-based line range from a file (max 250 lines per call)."""
    path = _safe_repo_path(repo_dir, rel_path)
    if path is None or not path.is_file():
        return f"File not found: {rel_path}"
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as exc:
        return f"Error reading {rel_path}: {exc}"

    total = len(lines)
    s = int(start_line)
    e = int(end_line)
    if s > e:
        s, e = e, s
    start = max(1, s)
    end = min(total, max(start, e))
    if end - start + 1 > 250:
        end = start + 249
    chunk = "\n".join(f"{i:4d}: {lines[i - 1]}" for i in range(start, end + 1))
    return f"### File: {rel_path} (lines {start}-{end} of {total})\n```python\n{chunk}\n```"


def _extract_targeted_windows(repo_dir: Path, rel_path: str, idents: list[str], max_lines: int = 200) -> str:
    """Extract AST-aligned or grep-centered code window (up to `max_lines`) from `rel_path`."""
    path = _safe_repo_path(repo_dir, rel_path)
    if path is None or not path.is_file():
        return ""
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
    except Exception:
        return ""
    lines = src.splitlines()
    if len(lines) <= max_lines:
        return read_file_lines(repo_dir, rel_path, 1, len(lines))

    # Find matching line numbers for distinctive identifiers
    hit_lines: list[int] = []
    for ident in idents:
        for idx, ln in enumerate(lines, 1):
            if ident in ln:
                hit_lines.append(idx)
                break

    # Try aligning to enclosing AST function/class if a hit line was found
    if hit_lines:
        target_ln = hit_lines[0]
        try:
            tree = ast.parse(src)
            best_span: tuple[int, int] | None = None
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    s = getattr(node, "lineno", 0)
                    e = getattr(node, "end_lineno", s)
                    if s <= target_ln <= e:
                        if best_span is None or (e - s) < (best_span[1] - best_span[0]):
                            best_span = (s, e)
            if best_span is not None:
                s, e = best_span
                if e - s + 1 <= max_lines:
                    return read_file_lines(repo_dir, rel_path, max(1, s - 10), min(len(lines), e + 10))
        except Exception:
            pass
        half = max_lines // 2
        s = max(1, target_ln - half)
        return read_file_lines(repo_dir, rel_path, s, min(len(lines), s + max_lines - 1))

    return read_file_lines(repo_dir, rel_path, 1, max_lines)


def initial_candidate_hints(instance: dict, repo_dir: Path | None, max_files: int = 3) -> str:
    """
    Build rich Agentless-style localization hints: AST symbol outlines plus
    targeted full function/class excerpts (up to ~16k chars) around issue symbols,
    eliminating blind 75-line top-of-file truncation.
    """
    if repo_dir is None or not repo_dir.exists():
        return ""

    text_blob = "\n".join([
        instance.get("problem_statement") or "",
        instance.get("hints_text") or "",
        " ".join(instance.get("FAIL_TO_PASS") or []),
    ])

    selected: list[str] = []
    seen: set[str] = set()

    for match in FILE_PATH_RE.findall(text_blob):
        clean = match.lstrip("./")
        cand = _safe_repo_path(repo_dir, clean)
        if cand and cand.is_file() and clean not in seen and "test" not in clean.lower():
            selected.append(clean)
            seen.add(clean)
            if len(selected) >= max_files:
                break

    stop = {
        "python", "self", "None", "True", "False", "return", "import",
        "from", "class", "error", "issue", "should", "when", "with",
        "that", "this", "have", "does", "expected", "actual", "value",
    }
    idents = [w for w in IDENT_RE.findall(text_blob) if w not in stop]
    idents = sorted(set(idents), key=lambda s: (len(s), "_" in s), reverse=True)[:6]

    if len(selected) < max_files:
        for ident in idents:
            if len(selected) >= max_files:
                break
            matched_files: list[str] = []
            try:
                res = subprocess.run(
                    ["git", "grep", "-l", "--fixed-strings", ident, "--", "*.py"],
                    cwd=str(repo_dir), capture_output=True, text=True, timeout=20,
                )
                if res.returncode == 0:
                    matched_files = res.stdout.splitlines()
            except subprocess.TimeoutExpired:
                matched_files = _python_grep(repo_dir, ident, max_hits=20, files_only=True)
            for rel in matched_files:
                rel = rel.strip()
                if not rel or rel in seen or "test" in rel.lower():
                    continue
                cand = _safe_repo_path(repo_dir, rel)
                if cand and cand.is_file():
                    selected.append(rel)
                    seen.add(rel)
                    if len(selected) >= max_files:
                        break

    if not selected:
        return ""
    outlines = [get_file_outline(repo_dir, rel) for rel in selected]
    windows: list[str] = []
    total_chars = 0
    for rel in selected[:2]:
        w = _extract_targeted_windows(repo_dir, rel, idents, max_lines=180)
        if w and total_chars + len(w) <= 16000:
            windows.append(w)
            total_chars += len(w)
    res_str = "## Candidate Files & Symbol Outlines\n" + "\n\n".join(outlines)
    if windows:
        res_str += "\n\n## Located Target Code Windows (full AST-aligned functions/sections)\n" + "\n\n".join(windows)
    return res_str


def _replace_unique(content: str, search: str, replace: str) -> tuple[bool, str, str]:
    """Replace `search` with `replace` ensuring an exact unique match."""
    if not search:
        return False, content, "Empty SEARCH block is not allowed."
    count = content.count(search)
    if count == 1:
        return True, content.replace(search, replace, 1), ""
    if count > 1:
        return False, content, f"SEARCH block matched {count} locations; include more context lines."

    # Fallback: match ignoring trailing spaces on each line
    c_lines = content.splitlines(keepends=True)
    s_lines = search.splitlines(keepends=False)
    c_norm = [ln.rstrip(" \t\r\n") for ln in c_lines]
    s_norm = [ln.rstrip(" \t\r\n") for ln in s_lines]
    matches = []
    m = len(s_norm)
    for i in range(len(c_norm) - m + 1):
        if c_norm[i : i + m] == s_norm:
            matches.append(i)
    if len(matches) == 1:
        idx = matches[0]
        rep_text = replace
        if c_lines[idx].endswith("\n") and not rep_text.endswith("\n"):
            rep_text += "\n"
        new_content = "".join(c_lines[:idx]) + rep_text + "".join(c_lines[idx + m :])
        return True, new_content, ""
    if len(matches) > 1:
        return False, content, f"SEARCH block matched {len(matches)} locations (whitespace-normalized); include more context."
    return False, content, "SEARCH block not found verbatim in file. Re-read the exact lines using read_file."


def apply_edits_to_unified_diff(repo_dir: Path, edits: list[dict]) -> tuple[bool, str, str]:
    """
    Convert a list of {file, search, replace} edits into a unified diff against
    `repo_dir` and validate it via `git apply --check`.
    Returns (ok, unified_diff_text, feedback_message).
    """
    if not isinstance(edits, list) or not edits:
        return False, "", "edits must be a non-empty list of {file, search, replace} objects."

    file_buffers: dict[str, str] = {}
    orig_buffers: dict[str, str] = {}

    for i, ed in enumerate(edits):
        if not isinstance(ed, dict):
            return False, "", f"Edit #{i+1} must be an object with keys: file, search, replace."
        rel = str(ed.get("file", "")).strip().lstrip("./").replace("\\", "/")
        if rel.startswith("a/") or rel.startswith("b/"):
            rel = rel[2:]
        search = ed.get("search")
        replace = ed.get("replace")
        if not rel or search is None or replace is None:
            return False, "", f"Edit #{i+1} missing required keys (file, search, replace)."

        path = _safe_repo_path(repo_dir, rel)
        if path is None or not path.is_file():
            return False, "", f"File not found in repository: {rel}"

        if rel not in file_buffers:
            text = path.read_text(encoding="utf-8", errors="replace")
            orig_buffers[rel] = text
            file_buffers[rel] = text

        ok, updated, err = _replace_unique(file_buffers[rel], str(search), str(replace))
        if not ok:
            return False, "", f"In {rel} (edit #{i+1}): {err}"
        file_buffers[rel] = updated

    diff_chunks: list[str] = []
    for rel in orig_buffers:
        orig_lines = orig_buffers[rel].splitlines(keepends=True)
        new_lines = file_buffers[rel].splitlines(keepends=True)
        if orig_lines == new_lines:
            continue
        udiff = list(difflib.unified_diff(
            orig_lines, new_lines,
            fromfile=f"a/{rel}", tofile=f"b/{rel}", n=3,
        ))
        if udiff:
            diff_chunks.append(f"diff --git a/{rel} b/{rel}\n" + "".join(udiff))

    if not diff_chunks:
        return False, "", "Edits produced an empty diff (no net changes)."

    unified_diff = "\n".join(diff_chunks)
    if not unified_diff.endswith("\n"):
        unified_diff += "\n"

    with tempfile.NamedTemporaryFile(mode="w", suffix=".patch", delete=False, encoding="utf-8") as tmp:
        tmp.write(unified_diff)
        tmp_path = tmp.name
    try:
        res = subprocess.run(
            ["git", "apply", "--check", tmp_path],
            cwd=str(repo_dir), capture_output=True, text=True,
        )
        if res.returncode != 0:
            return False, unified_diff, f"git apply --check failed: {res.stderr.strip()}"
        return True, unified_diff, "Patch compiled and passed `git apply --check` cleanly."
    finally:
        Path(tmp_path).unlink(missing_ok=True)


# Legacy helper retained for backward compatibility if imported elsewhere
def _format_numbered_excerpt(path: Path, rel_path: str, max_lines: int = 180) -> str:
    return read_file_lines(path.parent, rel_path, 1, max_lines)


def extract_relevant_context(
    instance: dict,
    repo_dir: Path | None,
    max_files: int = 2,
    max_lines_per_file: int = 75,
    max_total_chars: int = 8000,
) -> str:
    return initial_candidate_hints(instance, repo_dir, max_files=max_files)
