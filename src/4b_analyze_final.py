#!/usr/bin/env python3
"""
Script 4b — Final Phase Statistical Analysis & Figures
=======================================================
Reads results/summary_final.csv (and optionally results/summary_p3.csv),
computes:
  - Pass@1, Pass@k, Cons@k with 95% Bootstrap CIs (B = 10,000)
  - McNemar's test comparing T=0.0 vs T=0.7
  - Patch similarity (SequenceMatcher) and token/latency dispersion
  - P3 perturbation sensitivity (Delta Pass@1 and Delta valid_syntax)
  - 300 DPI publication-ready Spanish figures in results/figures/

Usage:
    python src/4b_analyze_final.py
"""

import argparse
import difflib
import json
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


def bootstrap_ci(values: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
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


def mcnemar_exact_p(a: np.ndarray, b: np.ndarray) -> tuple[int, int, float]:
    """Exact binomial McNemar test on paired binary arrays a (T=0.0) and b (T=0.7)."""
    n01 = int(np.sum((a == 0) & (b == 1)))
    n10 = int(np.sum((a == 1) & (b == 0)))
    n_disc = n01 + n10
    if n_disc == 0:
        return n01, n10, 1.0
    p = float(binomtest(min(n01, n10), n_disc, 0.5, alternative="two-sided").pvalue)
    return n01, n10, p


def load_patch_diffs(traces_dir: Path, instance_id: str, tag: str) -> list[str]:
    patches = []
    for f in sorted(traces_dir.glob(f"{instance_id}__{tag}__*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            pd_ = data.get("patch_diff", "")
            if pd_:
                patches.append(pd_)
        except Exception:
            pass
    return patches


def pairwise_similarity(patches: list[str]) -> float:
    pairs = list(combinations(patches, 2))
    if not pairs:
        return float("nan")
    return float(np.mean([difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() for a, b in pairs]))


def apply_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })


def aggregate_by_instance(df: pd.DataFrame, traces_dir: Path, group_col: str = "temperature") -> pd.DataFrame:
    rows = []
    for (iid, gval), grp in df.groupby(["instance_id", group_col]):
        tag = str(gval).replace(".", "p") if group_col == "temperature" else str(gval)
        patches = load_patch_diffs(traces_dir, iid, tag)
        sim = pairwise_similarity(patches)
        n_res = int(grp["resolved"].sum())
        n_syn = int(grp["patch_valid_syntax"].sum())
        k = len(grp)
        rows.append({
            "instance_id": iid,
            group_col: gval,
            "k": k,
            "pass_at_1": grp["resolved"].mean(),
            "pass_at_k": float(grp["resolved"].any()),
            "cons_at_k": float(n_res == 0 or n_res == k),
            "syntax_rate": grp["patch_valid_syntax"].mean(),
            "syntax_cons": float(n_syn == 0 or n_syn == k),
            "std_comp_tok": grp["completion_tokens"].std(ddof=0),
            "mean_comp_tok": grp["completion_tokens"].mean(),
            "mean_latency": grp["latency_sec"].mean(),
            "std_latency": grp["latency_sec"].std(ddof=0),
            "patch_similarity": sim,
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Final phase statistical analysis")
    parser.add_argument("--final-csv", default=str(REPO_ROOT / "results" / "summary_final.csv"))
    parser.add_argument("--traces-dir", default=str(REPO_ROOT / "results" / "raw_traces_full"))
    parser.add_argument("--p3-csv", default=str(REPO_ROOT / "results" / "summary_p3.csv"))
    parser.add_argument("--p3-traces", default=str(REPO_ROOT / "results" / "raw_traces_p3"))
    args = parser.parse_args()

    fig_dir = REPO_ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    apply_style()

    df = pd.read_csv(args.final_csv)
    df["resolved"] = df["resolved"].astype(bool)
    df["patch_valid_syntax"] = df["patch_valid_syntax"].astype(bool)

    agg = aggregate_by_instance(df, Path(args.traces_dir), "temperature")
    agg.to_csv(REPO_ROOT / "results" / "summary_final_agg.csv", index=False)

    # Bootstrap summary table
    stats_out = {}
    summary_table = Table(title="Final Phase Bootstrap Metrics (B=10,000, 95% CI)", show_lines=True)
    for col in ["Temp", "Pass@1", "Pass@k", "Cons@k", "Valid Syntax", "Patch Sim", "Tok Std"]:
        summary_table.add_column(col)

    for temp in sorted(agg["temperature"].unique()):
        sub = agg[agg["temperature"] == temp]
        m_p1, lo_p1, hi_p1 = bootstrap_ci(sub["pass_at_1"].values)
        m_pk, lo_pk, hi_pk = bootstrap_ci(sub["pass_at_k"].values)
        m_ck, lo_ck, hi_ck = bootstrap_ci(sub["cons_at_k"].values)
        m_sy, lo_sy, hi_sy = bootstrap_ci(sub["syntax_rate"].values)
        m_sm, lo_sm, hi_sm = bootstrap_ci(sub["patch_similarity"].values)
        m_tk, lo_tk, hi_tk = bootstrap_ci(sub["std_comp_tok"].values)
        stats_out[str(temp)] = {
            "pass_at_1": [m_p1, lo_p1, hi_p1],
            "pass_at_k": [m_pk, lo_pk, hi_pk],
            "cons_at_k": [m_ck, lo_ck, hi_ck],
            "syntax_rate": [m_sy, lo_sy, hi_sy],
            "patch_similarity": [m_sm, lo_sm, hi_sm],
            "std_comp_tok": [m_tk, lo_tk, hi_tk],
            "mean_latency": float(sub["mean_latency"].mean()),
            "std_latency": float(sub["std_latency"].mean()),
        }
        summary_table.add_row(
            f"{temp}",
            f"{m_p1:.3f} [{lo_p1:.3f}, {hi_p1:.3f}]",
            f"{m_pk:.3f} [{lo_pk:.3f}, {hi_pk:.3f}]",
            f"{m_ck:.3f} [{lo_ck:.3f}, {hi_ck:.3f}]",
            f"{m_sy:.3f} [{lo_sy:.3f}, {hi_sy:.3f}]",
            f"{m_sm:.3f} [{lo_sm:.3f}, {hi_sm:.3f}]",
            f"{m_tk:.1f} [{lo_tk:.1f}, {hi_tk:.1f}]",
        )
    console.print(summary_table)

    # McNemar paired tests across instances (Pass@k) and across runs (run-level)
    t0 = agg[agg["temperature"] == 0.0].set_index("instance_id")
    t7 = agg[agg["temperature"] == 0.7].set_index("instance_id")
    common = t0.index.intersection(t7.index)
    n01_inst, n10_inst, p_inst = mcnemar_exact_p(
        t0.loc[common, "pass_at_k"].astype(int).values,
        t7.loc[common, "pass_at_k"].astype(int).values,
    )
    # Run-level paired by (instance_id, run_id)
    r0 = df[df["temperature"] == 0.0].set_index(["instance_id", "run_id"])
    r7 = df[df["temperature"] == 0.7].set_index(["instance_id", "run_id"])
    r_common = r0.index.intersection(r7.index)
    n01_run, n10_run, p_run = mcnemar_exact_p(
        r0.loc[r_common, "resolved"].astype(int).values,
        r7.loc[r_common, "resolved"].astype(int).values,
    )
    stats_out["mcnemar"] = {
        "instance_pass_k": {"n01": n01_inst, "n10": n10_inst, "p_value": p_inst},
        "run_level_resolved": {"n01": n01_run, "n10": n10_run, "p_value": p_run},
    }
    console.print(f"\n[bold]McNemar (Pass@k por instancia):[/bold] n01={n01_inst}, n10={n10_inst}, p={p_inst:.4f}")
    console.print(f"[bold]McNemar (por corrida emparejada):[/bold] n01={n01_run}, n10={n10_run}, p={p_run:.4f}")

    # Figure 1: Final Consistency & Pass rates with 95% CI
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    metrics = [("pass_at_1", "Pass@1"), ("pass_at_k", "Pass@k"), ("cons_at_k", "Cons@k"), ("syntax_rate", "Sintaxis válida")]
    x = np.arange(len(metrics))
    w = 0.35
    for idx, (temp, color, label) in enumerate([(0.0, "#2176AE", "T=0.0 (determinista)"), (0.7, "#E84855", "T=0.7 (estocástica)")]):
        means = [stats_out[str(temp)][m[0]][0] for m in metrics]
        err_lo = [stats_out[str(temp)][m[0]][0] - stats_out[str(temp)][m[0]][1] for m in metrics]
        err_hi = [stats_out[str(temp)][m[0]][2] - stats_out[str(temp)][m[0]][0] for m in metrics]
        bars = ax.bar(x + (idx - 0.5) * w, means, width=w * 0.9, color=color, alpha=0.85,
                      yerr=[err_lo, err_hi], capsize=4, label=label)
        for b, mval, ehi in zip(bars, means, err_hi):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ehi + 0.025, f"{mval:.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([m[1] for m in metrics])
    ax.set_ylim(0, 1.18)
    ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
    ax.set_ylabel("Tasa (IC 95% Bootstrap)")
    ax.set_title(f"Resultados a escala completa (n={len(common)} instancias, k=3): Tasas con IC 95%", fontweight="bold")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_final_consistency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Tokens vs Latency + Similarity distribution
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    ax = axes[0]
    for temp, marker in [(0.0, "o"), (0.7, "s")]:
        sub = df[(df["temperature"] == temp) & (df["completion_tokens"] >= 0) & (df["latency_sec"] <= 60.0)]
        sr = sub[sub["resolved"]]
        sf = sub[~sub["resolved"]]
        ax.scatter(sr["completion_tokens"], sr["latency_sec"], c="#2ecc71", marker=marker, alpha=0.75, s=40, label=f"Aplica (T={temp})", edgecolors="k", linewidths=0.3)
        ax.scatter(sf["completion_tokens"], sf["latency_sec"], c="#e74c3c", marker=marker, alpha=0.65, s=40, label=f"Falla (T={temp})", edgecolors="k", linewidths=0.3)
    ax.set_xlabel("Tokens de completado")
    ax.set_ylabel("Latencia (s)")
    ax.set_title("Tokens de completado vs. Latencia (latencia <= 60 s)")
    ax.legend(fontsize=7, ncol=2)

    ax2 = axes[1]
    sim0 = agg[agg["temperature"] == 0.0]["patch_similarity"].dropna().values
    sim7 = agg[agg["temperature"] == 0.7]["patch_similarity"].dropna().values
    bp = ax2.boxplot([sim0, sim7], tick_labels=["T=0.0", "T=0.7"], patch_artist=True)
    for patch, color in zip(bp["boxes"], ["#2176AE", "#E84855"]):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax2.set_ylabel("Similitud entre parches (SequenceMatcher)")
    ax2.set_title("Distribución de similitud léxica entre repeticiones")
    ax2.set_ylim(0, 1.05)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig_final_tokens_latency.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    # P3 Analysis if available
    p3_path = Path(args.p3_csv)
    if p3_path.exists():
        df_p3 = pd.read_csv(p3_path)
        df_p3["resolved"] = df_p3["resolved"].astype(bool)
        df_p3["patch_valid_syntax"] = df_p3["patch_valid_syntax"].astype(bool)
        agg_p3 = aggregate_by_instance(df_p3, Path(args.p3_traces), "perturbation")
        agg_p3.to_csv(REPO_ROOT / "results" / "summary_p3_agg.csv", index=False)

        base_p1 = stats_out["0.0"]["pass_at_1"][0]
        base_sy = stats_out["0.0"]["syntax_rate"][0]
        p3_stats = {}
        modes = ["paraphrase", "reorder", "backtranslate"]
        mode_labels = {"paraphrase": "Parafraseo", "reorder": "Reordenamiento", "backtranslate": "Retrotraducción"}
        for mode in modes:
            sub = agg_p3[agg_p3["perturbation"] == mode]
            m1, l1, h1 = bootstrap_ci(sub["pass_at_1"].values)
            ms, ls, hs = bootstrap_ci(sub["syntax_rate"].values)
            msim, lsim, hsim = bootstrap_ci(sub["patch_similarity"].values)
            p3_stats[mode] = {
                "pass_at_1": [m1, l1, h1],
                "delta_pass_at_1": abs(base_p1 - m1),
                "syntax_rate": [ms, ls, hs],
                "delta_syntax": abs(base_sy - ms),
                "patch_similarity": [msim, lsim, hsim],
            }
        stats_out["p3"] = p3_stats

        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        labels = ["Original (T=0.0)"] + [mode_labels[m] for m in modes]
        p1_vals = [base_p1] + [p3_stats[m]["pass_at_1"][0] for m in modes]
        sy_vals = [base_sy] + [p3_stats[m]["syntax_rate"][0] for m in modes]
        xp = np.arange(len(labels))
        b1 = ax.bar(xp - 0.18, p1_vals, width=0.35, color="#2176AE", label="Aplicabilidad (Pass@1)")
        b2 = ax.bar(xp + 0.18, sy_vals, width=0.35, color="#F39C12", label="Sintaxis diff válida")
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(xp)
        ax.set_xticklabels(labels)
        ax.set_ylim(0, 1.15)
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
        ax.set_ylabel("Tasa promedio (n=50, k=3)")
        ax.set_title("P3: Sensibilidad ante perturbaciones superficiales del enunciado", fontweight="bold")
        ax.legend()
        fig.tight_layout()
        fig.savefig(fig_dir / "fig_final_p3_sensitivity.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

    with open(REPO_ROOT / "results" / "final_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats_out, f, indent=2)
    console.print("[bold green]✓ Final statistical report and figures saved![/bold green]")


if __name__ == "__main__":
    main()
