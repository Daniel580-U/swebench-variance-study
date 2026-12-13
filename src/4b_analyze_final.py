#!/usr/bin/env python3
"""
Script 4b — Final Phase Statistical Analysis & Publication Figures
==================================================================
Computes all metrics requested by the peer review:
  - Separate Apply@1 / Apply@k (git apply --check) vs Pass@1 / Pass@k / Cons@k
    (real Docker SWE-bench unit-test resolution)
  - Exact Wilson score 95% CIs for proportions (non-degenerate at 0/N or N/N)
  - Cluster Bootstrap 95% CIs (B=10,000, resampled by instance) for per-instance
    rates, continuous dispersion metrics, and paired differences (P1/P2 & P3)
  - Exact McNemar paired tests (both instance-level and run-level) for P1 and P3
  - Byte-for-byte identical rate across repetitions (`exact_patch_match`,
    `exact_traj_match`), plus local Ollama deterministic control comparison
  - Robust patch similarity (`SequenceMatcher` ONLY on valid diffs and ONLY on
    added/removed `+/-` lines, plus AST symbol Jaccard similarity)
  - Truncation audit (`truncated_turns`, `any_truncated`) and Single-Call vs
    Multi-Turn Agent ablation comparison
  - 300 DPI publication-ready Spanish figures in `results/figures/`

Usage:
    python src/4b_analyze_final.py
"""

from __future__ import annotations

import argparse
import ast
import difflib
import json
import math
import re
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).parent.parent
console = Console()


def wilson_ci(k_succ: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Exact-friendly Wilson score 95% CI for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k_succ / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return float(p), max(0.0, float(center - half)), min(1.0, float(center + half))


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Cluster bootstrap (instance-level) 95% CI."""
    rng = np.random.default_rng(seed)
    vals = np.asarray(values, dtype=float)
    vals = vals[~np.isnan(vals)]
    if len(vals) == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(vals))
    if np.all(vals == vals[0]):
        return mean, mean, mean
    idx = rng.integers(0, len(vals), size=(n_boot, len(vals)))
    boots = vals[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return mean, float(lo), float(hi)


def bootstrap_diff_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    """Instance-paired bootstrap 95% CI for difference (b - a)."""
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    return bootstrap_ci(diff, n_boot=n_boot, seed=seed)


def mcnemar_exact_p(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact binomial McNemar test on paired binary arrays."""
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n_disc = n01 + n10
    if n_disc == 0:
        return n01, n10, 1.0
    p = float(binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue)
    return n01, n10, p


def extract_hunk_changes(diff_text: str) -> str:
    """Extract ONLY added/removed lines (+/-) excluding diff headers and context."""
    if not diff_text:
        return ""
    lines = []
    for ln in diff_text.splitlines():
        if ln.startswith(("diff --git", "index ", "--- ", "+++ ", "@@")):
            continue
        if ln.startswith(("+", "-")):
            lines.append(ln)
    return "\n".join(lines)


def _symbol_ranges(repo_dir: Path, rel_path: str) -> list[tuple[int, int, str]]:
    p = repo_dir / rel_path
    if not p.is_file():
        return []
    try:
        tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    ranges = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s = getattr(node, "lineno", 0)
            e = getattr(node, "end_lineno", s)
            if s > 0:
                ranges.append((s, e, f"{rel_path}::{node.name}"))
    return ranges


def touched_ast_symbols(diff_text: str, repo_dir: Path | None) -> set[str]:
    """Return set of touched file::symbol identifiers using AST line ranges."""
    if not diff_text:
        return set()
    touched: set[str] = set()
    cur_file = None
    hunk_re = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
    cache_ranges: dict[str, list[tuple[int, int, str]]] = {}

    for ln in diff_text.splitlines():
        if ln.startswith("+++ "):
            path = ln[4:].strip()
            if path.startswith("b/"):
                path = path[2:]
            cur_file = path
            touched.add(f"file::{cur_file}")
        elif ln.startswith("@@") and cur_file:
            m = hunk_re.match(ln)
            if m and repo_dir is not None:
                start = int(m.group(1))
                count = int(m.group(2) or "1")
                end = start + max(1, count) - 1
                if cur_file not in cache_ranges:
                    cache_ranges[cur_file] = _symbol_ranges(repo_dir, cur_file)
                for s, e, sym in cache_ranges[cur_file]:
                    if not (end < s or start > e):
                        touched.add(sym)
    return touched


def pairwise_hunk_similarity(valid_diffs: list[str]) -> float:
    """Mean pairwise SequenceMatcher ratio on +/- lines across VALID diffs only."""
    cleaned = [extract_hunk_changes(d) for d in valid_diffs if d]
    cleaned = [c for c in cleaned if c]
    pairs = list(combinations(cleaned, 2))
    if not pairs:
        return float("nan")
    return float(np.mean([difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() for a, b in pairs]))


def pairwise_ast_jaccard(valid_diffs: list[str], repo_dir: Path | None) -> float:
    """Mean pairwise Jaccard similarity of touched AST symbols/files across valid diffs."""
    sym_sets = [touched_ast_symbols(d, repo_dir) for d in valid_diffs if d]
    sym_sets = [s for s in sym_sets if s]
    pairs = list(combinations(sym_sets, 2))
    if not pairs:
        return float("nan")
    scores = []
    for a, b in pairs:
        u = len(a | b)
        scores.append(len(a & b) / u if u > 0 else 1.0)
    return float(np.mean(scores))


def load_traces_for_group(traces_dir: Path, instance_id: str, tag: str) -> list[dict]:
    items = []
    for f in sorted(traces_dir.glob(f"{instance_id}__{tag}__*.json")):
        try:
            items.append(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            pass
    return items


def exact_repetition_stats(traces: list[dict]) -> tuple[bool, bool]:
    """Return (all_patches_byte_identical, all_trajectories_byte_identical)."""
    if len(traces) < 2:
        return False, False
    patches = [t.get("patch_diff", "") for t in traces]
    # Only count exact patch identity if non-empty or all empty
    all_patch_eq = len(set(patches)) == 1
    if "raw_turns" in traces[0]:
        trajs = [json.dumps(t.get("raw_turns", []), sort_keys=True) for t in traces]
    else:
        trajs = [t.get("raw_response", "") for t in traces]
    all_traj_eq = len(set(trajs)) == 1
    return all_patch_eq, all_traj_eq


def aggregate_by_instance(
    df: pd.DataFrame,
    traces_dir: Path,
    inst_meta: dict[str, dict],
    cache_dir: Path,
    group_col: str = "temperature",
) -> pd.DataFrame:
    rows = []
    for (iid, gval), grp in df.groupby(["instance_id", group_col]):
        tag = str(gval).replace(".", "p") if group_col == "temperature" else str(gval)
        traces = load_traces_for_group(traces_dir, iid, tag)
        valid_diffs = [t.get("patch_diff", "") for t in traces if t.get("patch_valid_syntax") and t.get("patch_diff")]
        meta = inst_meta.get(iid, {})
        repo_dir = None
        if meta:
            safe_name = f"{meta['repo'].replace('/', '__')}__{meta['base_commit'][:10]}"
            cand = cache_dir / safe_name
            if cand.exists():
                repo_dir = cand

        hunk_sim = pairwise_hunk_similarity(valid_diffs)
        ast_jac = pairwise_ast_jaccard(valid_diffs, repo_dir)
        eq_patch, eq_traj = exact_repetition_stats(traces)

        n_res = int(grp["resolved"].sum())
        n_app = int(grp["patch_applied"].sum())
        k = len(grp)
        rows.append({
            "instance_id": iid,
            group_col: gval,
            "k": k,
            "pass_at_1": grp["resolved"].mean(),
            "pass_at_k": float(grp["resolved"].any()),
            "cons_at_k": float(n_res == 0 or n_res == k),
            "cons_pass_at_k": float(n_res == k),
            "apply_at_1": grp["patch_applied"].mean(),
            "apply_at_k": float(grp["patch_applied"].any()),
            "apply_cons_at_k": float(n_app == 0 or n_app == k),
            "syntax_rate": grp["patch_valid_syntax"].mean(),
            "exact_patch_match": float(eq_patch),
            "exact_traj_match": float(eq_traj),
            "hunk_similarity": hunk_sim,
            "ast_jaccard": ast_jac,
            "std_comp_tok": grp["completion_tokens"].std(ddof=0),
            "mean_comp_tok": grp["completion_tokens"].mean(),
            "mean_turns": grp["turns_used"].mean(),
            "mean_latency": grp["latency_sec"].mean(),
            "any_truncated_rate": grp["any_truncated"].mean(),
        })
    return pd.DataFrame(rows)


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })


def main():
    parser = argparse.ArgumentParser(description="Final statistical analysis and figures")
    parser.add_argument("--final-csv", default=str(REPO_ROOT / "results" / "summary_agent_final.csv"))
    parser.add_argument("--traces-dir", default=str(REPO_ROOT / "results" / "raw_traces_agent"))
    parser.add_argument("--p3-csv", default=str(REPO_ROOT / "results" / "summary_agent_p3.csv"))
    parser.add_argument("--p3-traces", default=str(REPO_ROOT / "results" / "raw_traces_agent_p3"))
    parser.add_argument("--ollama-csv", default=str(REPO_ROOT / "results" / "summary_ollama_ctrl.csv"))
    parser.add_argument("--ollama-traces", default=str(REPO_ROOT / "results" / "raw_traces_ollama_ctrl"))
    parser.add_argument("--baseline-v1-csv", default=str(REPO_ROOT / "results" / "summary_final.csv"))
    args = parser.parse_args()

    fig_dir = REPO_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    with open(REPO_ROOT / "data" / "sample_instances.json", encoding="utf-8") as f:
        inst_meta = {x["instance_id"]: x for x in json.load(f)["instances"]}
    cache_dir = REPO_ROOT / "data" / "repos_cache"

    df = pd.read_csv(args.final_csv)
    for bcol in ["resolved", "patch_applied", "patch_valid_syntax", "any_truncated"]:
        df[bcol] = df[bcol].astype(bool)

    agg = aggregate_by_instance(df, Path(args.traces_dir), inst_meta, cache_dir, "temperature")
    agg.to_csv(REPO_ROOT / "results" / "summary_agent_final_agg.csv", index=False)

    stats_out: dict = {"n_instances": int(agg["instance_id"].nunique()), "n_runs": int(len(df))}

    # Main table (Wilson CI for binomial proportions, cluster bootstrap for continuous)
    tbl = Table(title="Agent Multi-Turn Metrics (Wilson 95% CI / Cluster Bootstrap B=10,000)", show_lines=True)
    for col in ["Temp", "Pass@1", "Pass@k", "Cons@k", "Apply@1", "Syntax", "ExactPatch", "ExactTraj", "HunkSim", "AST-Jacc", "Trunc"]:
        tbl.add_column(col)

    for temp in sorted(agg["temperature"].unique()):
        sub_df = df[df["temperature"] == temp]
        sub_agg = agg[agg["temperature"] == temp]
        n_runs = len(sub_df)
        n_inst = len(sub_agg)

        w_p1 = wilson_ci(int(sub_df["resolved"].sum()), n_runs)
        w_pk = wilson_ci(int(sub_agg["pass_at_k"].sum()), n_inst)
        w_ck = wilson_ci(int(sub_agg["cons_at_k"].sum()), n_inst)
        w_cpk = wilson_ci(int(sub_agg["cons_pass_at_k"].sum()), n_inst)
        w_a1 = wilson_ci(int(sub_df["patch_applied"].sum()), n_runs)
        w_ak = wilson_ci(int(sub_agg["apply_at_k"].sum()), n_inst)
        w_sy = wilson_ci(int(sub_df["patch_valid_syntax"].sum()), n_runs)
        w_ep = wilson_ci(int(sub_agg["exact_patch_match"].sum()), n_inst)
        w_et = wilson_ci(int(sub_agg["exact_traj_match"].sum()), n_inst)
        w_tr = wilson_ci(int(sub_df["any_truncated"].sum()), n_runs)

        b_p1 = bootstrap_ci(sub_agg["pass_at_1"].values)
        b_sim = bootstrap_ci(sub_agg["hunk_similarity"].values)
        b_ast = bootstrap_ci(sub_agg["ast_jaccard"].values)
        b_tok = bootstrap_ci(sub_agg["std_comp_tok"].values)
        b_trn = bootstrap_ci(sub_agg["mean_turns"].values)

        stats_out[str(temp)] = {
            "n_runs": n_runs,
            "n_instances": n_inst,
            "pass_at_1_wilson": list(w_p1),
            "pass_at_1_boot": list(b_p1),
            "pass_at_k_wilson": list(w_pk),
            "cons_at_k_wilson": list(w_ck),
            "cons_pass_at_k_wilson": list(w_cpk),
            "apply_at_1_wilson": list(w_a1),
            "apply_at_k_wilson": list(w_ak),
            "syntax_rate_wilson": list(w_sy),
            "exact_patch_match_wilson": list(w_ep),
            "exact_traj_match_wilson": list(w_et),
            "truncated_episodes_wilson": list(w_tr),
            "truncated_turns_total": int(sub_df["truncated_turns"].sum()),
            "hunk_similarity_boot": list(b_sim),
            "ast_jaccard_boot": list(b_ast),
            "std_comp_tok_boot": list(b_tok),
            "mean_turns_boot": list(b_trn),
            "mean_latency": float(sub_df["latency_sec"].mean()),
            "std_latency": float(sub_agg["mean_latency"].std(ddof=0)),
            "counts": {
                "resolved": int(sub_df["resolved"].sum()),
                "pass_k": int(sub_agg["pass_at_k"].sum()),
                "cons_k": int(sub_agg["cons_at_k"].sum()),
                "cons_pass_k": int(sub_agg["cons_pass_at_k"].sum()),
                "applied": int(sub_df["patch_applied"].sum()),
                "apply_k": int(sub_agg["apply_at_k"].sum()),
                "syntax": int(sub_df["patch_valid_syntax"].sum()),
                "exact_patch": int(sub_agg["exact_patch_match"].sum()),
                "exact_traj": int(sub_agg["exact_traj_match"].sum()),
                "truncated_episodes": int(sub_df["any_truncated"].sum()),
            },
        }
        tbl.add_row(
            f"{temp}",
            f"{w_p1[0]:.3f} [{w_p1[1]:.3f},{w_p1[2]:.3f}]",
            f"{w_pk[0]:.3f} [{w_pk[1]:.3f},{w_pk[2]:.3f}]",
            f"{w_ck[0]:.3f} [{w_ck[1]:.3f},{w_ck[2]:.3f}]",
            f"{w_a1[0]:.3f} [{w_a1[1]:.3f},{w_a1[2]:.3f}]",
            f"{w_sy[0]:.3f}",
            f"{w_ep[0]:.3f}",
            f"{w_et[0]:.3f}",
            f"{b_sim[0]:.3f} [{b_sim[1]:.3f},{b_sim[2]:.3f}]",
            f"{b_ast[0]:.3f} [{b_ast[1]:.3f},{b_ast[2]:.3f}]",
            f"{w_tr[0]:.3f}",
        )
    console.print(tbl)

    # McNemar T=0.0 vs T=0.7
    t0 = agg[agg["temperature"] == 0.0].set_index("instance_id")
    t7 = agg[agg["temperature"] == 0.7].set_index("instance_id")
    common = t0.index.intersection(t7.index)
    r0 = df[df["temperature"] == 0.0].set_index(["instance_id", "run_id"])
    r7 = df[df["temperature"] == 0.7].set_index(["instance_id", "run_id"])
    rc = r0.index.intersection(r7.index)

    stats_out["mcnemar_T0_vs_T07"] = {
        "instance_pass_k": dict(zip(["n01", "n10", "p_value"], mcnemar_exact_p(t0.loc[common, "pass_at_k"].astype(int).values, t7.loc[common, "pass_at_k"].astype(int).values))),
        "run_resolved": dict(zip(["n01", "n10", "p_value"], mcnemar_exact_p(r0.loc[rc, "resolved"].astype(int).values, r7.loc[rc, "resolved"].astype(int).values))),
        "run_applied": dict(zip(["n01", "n10", "p_value"], mcnemar_exact_p(r0.loc[rc, "patch_applied"].astype(int).values, r7.loc[rc, "patch_applied"].astype(int).values))),
        "run_syntax": dict(zip(["n01", "n10", "p_value"], mcnemar_exact_p(r0.loc[rc, "patch_valid_syntax"].astype(int).values, r7.loc[rc, "patch_valid_syntax"].astype(int).values))),
        "diff_pass_at_1_boot": list(bootstrap_diff_ci(t0.loc[common, "pass_at_1"].values, t7.loc[common, "pass_at_1"].values)),
        "diff_hunk_sim_boot": list(bootstrap_diff_ci(t0.loc[common, "hunk_similarity"].fillna(0).values, t7.loc[common, "hunk_similarity"].fillna(0).values)),
    }

    # Baseline v1 single-call ablation comparison (A4 verification)
    v1_path = Path(args.baseline_v1_csv)
    if v1_path.exists():
        df_v1 = pd.read_csv(v1_path)
        df_v1["resolved"] = df_v1["resolved"].astype(bool)  # in v1, resolved == git apply --check
        df_v1["patch_valid_syntax"] = df_v1["patch_valid_syntax"].astype(bool)
        v1_app = int(df_v1["resolved"].sum())
        v1_n = len(df_v1)
        v2_app = int(df["patch_applied"].sum())
        v2_n = len(df)
        stats_out["ablation_v1_vs_v2"] = {
            "v1_singlecall_apply": list(wilson_ci(v1_app, v1_n)),
            "v1_counts": {"applied": v1_app, "n": v1_n, "ge1180_tok": int((df_v1["completion_tokens"] >= 1180).sum())},
            "v2_agent_apply": list(wilson_ci(v2_app, v2_n)),
            "v2_counts": {"applied": v2_app, "n": v2_n, "truncated_episodes": int(df["any_truncated"].sum())},
        }

    # Ollama local deterministic control (B3)
    ol_path = Path(args.ollama_csv)
    if ol_path.exists():
        df_ol = pd.read_csv(ol_path)
        for bcol in ["resolved", "patch_applied", "patch_valid_syntax", "any_truncated"]:
            df_ol[bcol] = df_ol[bcol].astype(bool)
        agg_ol = aggregate_by_instance(df_ol, Path(args.ollama_traces), inst_meta, cache_dir, "temperature")
        agg_ol.to_csv(REPO_ROOT / "results" / "summary_ollama_ctrl_agg.csv", index=False)
        ol_stats = {}
        for temp in sorted(agg_ol["temperature"].unique()):
            s_df = df_ol[df_ol["temperature"] == temp]
            s_ag = agg_ol[agg_ol["temperature"] == temp]
            ol_stats[str(temp)] = {
                "n_runs": int(len(s_df)),
                "n_instances": int(len(s_ag)),
                "apply_at_1_wilson": list(wilson_ci(int(s_df["patch_applied"].sum()), len(s_df))),
                "syntax_wilson": list(wilson_ci(int(s_df["patch_valid_syntax"].sum()), len(s_df))),
                "exact_traj_match_wilson": list(wilson_ci(int(s_ag["exact_traj_match"].sum()), len(s_ag))),
                "exact_patch_match_wilson": list(wilson_ci(int(s_ag["exact_patch_match"].sum()), len(s_ag))),
                "hunk_similarity_boot": list(bootstrap_ci(s_ag["hunk_similarity"].values)),
                "counts": {
                    "exact_traj": int(s_ag["exact_traj_match"].sum()),
                    "exact_patch": int(s_ag["exact_patch_match"].sum()),
                    "applied": int(s_df["patch_applied"].sum()),
                },
            }
        stats_out["ollama_control"] = ol_stats

    # P3 Perturbation sensitivity with CIs and paired McNemar tests (B4)
    p3_path = Path(args.p3_csv)
    if p3_path.exists():
        df_p3 = pd.read_csv(p3_path)
        for bcol in ["resolved", "patch_applied", "patch_valid_syntax", "any_truncated"]:
            df_p3[bcol] = df_p3[bcol].astype(bool)
        agg_p3 = aggregate_by_instance(df_p3, Path(args.p3_traces), inst_meta, cache_dir, "perturbation")
        agg_p3.to_csv(REPO_ROOT / "results" / "summary_agent_p3_agg.csv", index=False)

        modes = ["paraphrase", "reorder", "backtranslate"]
        mode_labels = {"paraphrase": "Parafraseo", "reorder": "Reordenamiento", "backtranslate": "Retrotraducción"}
        p3_stats = {}
        base_r = df[df["temperature"] == 0.0].set_index(["instance_id", "run_id"])

        for mode in modes:
            sub_df = df_p3[df_p3["perturbation"] == mode]
            sub_ag = agg_p3[agg_p3["perturbation"] == mode].set_index("instance_id")
            cm = t0.index.intersection(sub_ag.index)
            pm_r = sub_df.set_index(["instance_id", "run_id"])
            rc_p3 = base_r.index.intersection(pm_r.index)

            n_m = len(sub_df)
            ni_m = len(sub_ag)
            p3_stats[mode] = {
                "pass_at_1_wilson": list(wilson_ci(int(sub_df["resolved"].sum()), n_m)),
                "pass_at_k_wilson": list(wilson_ci(int(sub_ag["pass_at_k"].sum()), ni_m)),
                "apply_at_1_wilson": list(wilson_ci(int(sub_df["patch_applied"].sum()), n_m)),
                "syntax_rate_wilson": list(wilson_ci(int(sub_df["patch_valid_syntax"].sum()), n_m)),
                "hunk_similarity_boot": list(bootstrap_ci(sub_ag["hunk_similarity"].values)),
                "ast_jaccard_boot": list(bootstrap_ci(sub_ag["ast_jaccard"].values)),
                "delta_pass_at_1_boot": list(bootstrap_diff_ci(t0.loc[cm, "pass_at_1"].values, sub_ag.loc[cm, "pass_at_1"].values)),
                "delta_apply_at_1_boot": list(bootstrap_diff_ci(t0.loc[cm, "apply_at_1"].values, sub_ag.loc[cm, "apply_at_1"].values)),
                "delta_syntax_boot": list(bootstrap_diff_ci(t0.loc[cm, "syntax_rate"].values, sub_ag.loc[cm, "syntax_rate"].values)),
                "mcnemar_run_resolved": dict(zip(["n01", "n10", "p_value"], mcnemar_exact_p(base_r.loc[rc_p3, "resolved"].astype(int).values, pm_r.loc[rc_p3, "resolved"].astype(int).values))),
                "mcnemar_inst_pass_k": dict(zip(["n01", "n10", "p_value"], mcnemar_exact_p(t0.loc[cm, "pass_at_k"].astype(int).values, sub_ag.loc[cm, "pass_at_k"].astype(int).values))),
                "mcnemar_run_applied": dict(zip(["n01", "n10", "p_value"], mcnemar_exact_p(base_r.loc[rc_p3, "patch_applied"].astype(int).values, pm_r.loc[rc_p3, "patch_applied"].astype(int).values))),
                "mcnemar_run_syntax": dict(zip(["n01", "n10", "p_value"], mcnemar_exact_p(base_r.loc[rc_p3, "patch_valid_syntax"].astype(int).values, pm_r.loc[rc_p3, "patch_valid_syntax"].astype(int).values))),
                "counts": {
                    "resolved": int(sub_df["resolved"].sum()),
                    "pass_k": int(sub_ag["pass_at_k"].sum()),
                    "applied": int(sub_df["patch_applied"].sum()),
                    "syntax": int(sub_df["patch_valid_syntax"].sum()),
                },
            }
        stats_out["p3"] = p3_stats

        # Figure 4: P3 Sensitivity
        fig, ax = plt.subplots(figsize=(7.6, 4.1))
        labels = ["Original (T=0.0)"] + [mode_labels[m] for m in modes]
        p1_tup = [stats_out["0.0"]["pass_at_1_wilson"]] + [p3_stats[m]["pass_at_1_wilson"] for m in modes]
        a1_tup = [stats_out["0.0"]["apply_at_1_wilson"]] + [p3_stats[m]["apply_at_1_wilson"] for m in modes]
        xp = np.arange(len(labels))
        w = 0.34
        for idx, (tups, color, lbl) in enumerate([(p1_tup, "#2176AE", "Pass@1 (pruebas Docker)"), (a1_tup, "#F39C12", "Apply@1 (git apply)")]):
            means = [t[0] for t in tups]
            elo = [max(0.0, t[0] - t[1]) for t in tups]
            ehi = [max(0.0, t[2] - t[0]) for t in tups]
            bars = ax.bar(xp + (idx - 0.5) * w, means, width=w * 0.9, color=color, alpha=0.88, yerr=[elo, ehi], capsize=3.5, label=lbl)
            for b, mv, eh in zip(bars, means, ehi):
                ax.text(b.get_x() + b.get_width() / 2, mv + eh + 0.02, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(xp)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.18)
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
        ax.set_ylabel("Tasa (IC 95% Wilson)")
        ax.set_title("Sensibilidad del agente multi-turno ante perturbaciones superficiales (P3)", fontweight="bold")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_final_p3_sensitivity.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    # Figure 1 (fig_final_consistency.png): Pass@1, Pass@k, Cons@k, Apply@1, Syntax
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    m_keys = [
        ("pass_at_1_wilson", "Pass@1\n(Docker)"),
        ("pass_at_k_wilson", "Pass@k\n(best-of-3)"),
        ("cons_at_k_wilson", "Cons@k\n(total)"),
        ("apply_at_1_wilson", "Apply@1\n(git apply)"),
        ("syntax_rate_wilson", "Sintaxis\n(unidiff)"),
    ]
    x = np.arange(len(m_keys))
    w = 0.35
    for idx, (temp, color, label) in enumerate([(0.0, "#2176AE", "T=0.0 (determinista nominal)"), (0.7, "#E84855", "T=0.7 (estocástica)")]):
        tups = [stats_out[str(temp)][mk[0]] for mk in m_keys]
        means = [t[0] for t in tups]
        elo = [max(0.0, t[0] - t[1]) for t in tups]
        ehi = [max(0.0, t[2] - t[0]) for t in tups]
        bars = ax.bar(x + (idx - 0.5) * w, means, width=w * 0.9, color=color, alpha=0.88, yerr=[elo, ehi], capsize=3.5, label=label)
        for b, mv, eh in zip(bars, means, ehi):
            ax.text(b.get_x() + b.get_width() / 2, mv + eh + 0.02, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.2)
    ax.set_xticks(x)
    ax.set_xticklabels([mk[1] for mk in m_keys])
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
    ax.set_ylabel("Tasa (IC 95% Wilson)")
    ax.set_title(f"Agente multi-turno en SWE-bench Verified (n={stats_out['n_instances']}, k=3): Resolución y aplicabilidad", fontweight="bold")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_final_consistency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Tokens vs Latency + Hunk & AST Similarity
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2))
    ax = axes[0]
    for temp, marker in [(0.0, "o"), (0.7, "s")]:
        sub = df[(df["temperature"] == temp) & (df["completion_tokens"] >= 0) & (df["latency_sec"] <= 180.0)]
        sr = sub[sub["resolved"]]
        sf = sub[~sub["resolved"]]
        ax.scatter(sr["completion_tokens"], sr["latency_sec"], c="#2ecc71", marker=marker, alpha=0.75, s=36, label=f"Resuelve (T={temp})", edgecolors="k", linewidths=0.3)
        ax.scatter(sf["completion_tokens"], sf["latency_sec"], c="#e74c3c", marker=marker, alpha=0.55, s=36, label=f"Falla (T={temp})", edgecolors="k", linewidths=0.3)
    ax.set_xlabel("Tokens de completado acumulados")
    ax.set_ylabel("Latencia del episodio (s)")
    ax.set_title("Consumo de tokens vs. Latencia por resultado")
    ax.legend(fontsize=7, ncol=2)

    ax2 = axes[1]
    h0 = agg[agg["temperature"] == 0.0]["hunk_similarity"].dropna().values
    h7 = agg[agg["temperature"] == 0.7]["hunk_similarity"].dropna().values
    a0 = agg[agg["temperature"] == 0.0]["ast_jaccard"].dropna().values
    a7 = agg[agg["temperature"] == 0.7]["ast_jaccard"].dropna().values
    data_bp = [d if len(d) > 0 else [0.0] for d in [h0, h7, a0, a7]]
    bp = ax2.boxplot(data_bp, tick_labels=["Hunks\nT=0.0", "Hunks\nT=0.7", "AST\nT=0.0", "AST\nT=0.7"], patch_artist=True)
    for patch, color in zip(bp["boxes"], ["#2176AE", "#E84855", "#5DADE2", "#F1948A"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.72)
    ax2.set_ylabel("Similitud entre repeticiones (parches válidos)")
    ax2.set_title("Similitud de líneas modificadas (+/-) y símbolos AST")
    ax2.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_final_tokens_latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Determinism control (Gemini vs Ollama) if available
    if "ollama_control" in stats_out:
        fig, ax = plt.subplots(figsize=(7.8, 3.9))
        cats = ["Gemini T=0.0", "Gemini T=0.7", "Ollama T=0.0\n(control local)", "Ollama T=0.7\n(control local)"]
        et_tups = [
            stats_out["0.0"]["exact_traj_match_wilson"],
            stats_out["0.7"]["exact_traj_match_wilson"],
            stats_out["ollama_control"]["0.0"]["exact_traj_match_wilson"],
            stats_out["ollama_control"]["0.7"]["exact_traj_match_wilson"],
        ]
        ep_tups = [
            stats_out["0.0"]["exact_patch_match_wilson"],
            stats_out["0.7"]["exact_patch_match_wilson"],
            stats_out["ollama_control"]["0.0"]["exact_patch_match_wilson"],
            stats_out["ollama_control"]["0.7"]["exact_patch_match_wilson"],
        ]
        xc = np.arange(len(cats))
        w = 0.34
        for idx, (tups, color, lbl) in enumerate([(et_tups, "#2E86AB", "Trayectoria byte-idéntica"), (ep_tups, "#A23B72", "Parche byte-idéntico")]):
            means = [t[0] for t in tups]
            elo = [max(0.0, t[0] - t[1]) for t in tups]
            ehi = [max(0.0, t[2] - t[0]) for t in tups]
            bars = ax.bar(xc + (idx - 0.5) * w, means, width=w * 0.9, color=color, alpha=0.88, yerr=[elo, ehi], capsize=3.5, label=lbl)
            for b, mv, eh in zip(bars, means, ehi):
                ax.text(b.get_x() + b.get_width() / 2, mv + eh + 0.02, f"{mv:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(xc)
        ax.set_xticklabels(cats)
        ax.set_ylim(0, 1.18)
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
        ax.set_ylabel("Proporción de instancias (IC 95% Wilson)")
        ax.set_title("Control de determinismo con semilla fija (s=42): API remota vs. Ollama local", fontweight="bold")
        ax.legend(loc="upper left")
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_final_determinism_ctrl.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    out_json = REPO_ROOT / "results" / "final_agent_stats.json"
    out_json.write_text(json.dumps(stats_out, indent=2), encoding="utf-8")
    console.print(f"[bold green]✓ Saved full statistical summary -> {out_json}[/bold green]")


if __name__ == "__main__":
    main()
