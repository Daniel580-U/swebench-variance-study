#!/usr/bin/env python3
"""
Script 4 — Analyze Variance
============================
Reads results/summary_pilot.csv and computes:

Metrics
-------
  - Pass@1              : P(any single run resolves the instance)
  - Pass@k              : P(at least one of the k runs resolves)
  - Pass^k (consistency): fraction of instances where ALL k runs agree
                          (all resolved OR all failed)
  - Token variance      : std-dev of prompt/completion tokens per instance
  - Patch similarity    : mean pairwise SequenceMatcher ratio between patches
                          generated for the same instance at the same temperature

Figures (300 DPI, publication-ready)
--------------------------------------
  fig1_consistency.pdf  — bar chart: consistency & pass-rates per instance × temp
  fig2_tokens_latency.pdf — scatter: token usage vs latency, coloured by resolved

Usage:
    python src/4_analyze_variance.py
    python src/4_analyze_variance.py --config config.yaml
"""

import argparse
import difflib
import json
import warnings
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd
import yaml
from rich.console import Console
from rich.table import Table

warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPT_DIR = Path(__file__).parent
REPO_ROOT  = SCRIPT_DIR.parent
CONFIG_PATH = REPO_ROOT / "config.yaml"

console = Console()


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Metric helpers ────────────────────────────────────────────────────────────

def pass_at_1(group: pd.DataFrame) -> float:
    """Fraction of individual runs that resolved."""
    return group["resolved"].mean()


def pass_at_k(group: pd.DataFrame) -> float:
    """1 if at least one run in the group resolved, else 0."""
    return float(group["resolved"].any())


def pass_hat_k(group: pd.DataFrame) -> float:
    """
    Consistency (Pass^k): 1 if ALL runs agree (all resolved OR all failed).
    0 if there is any disagreement.
    """
    n_resolved = group["resolved"].sum()
    k          = len(group)
    return float(n_resolved == 0 or n_resolved == k)


def pairwise_similarity(patches: list[str]) -> float:
    """
    Mean pairwise SequenceMatcher ratio for all pairs in `patches`.
    Returns NaN if fewer than 2 patches.
    """
    pairs = list(combinations(patches, 2))
    if not pairs:
        return float("nan")
    ratios = [
        difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()
        for a, b in pairs
    ]
    return float(np.mean(ratios))


def load_patch_diffs(raw_dir: Path, instance_id: str, temperature: float) -> list[str]:
    """Load patch_diff strings from trace JSON files for a given instance × temperature."""
    temp_str = str(temperature).replace(".", "p")
    patches  = []
    for f in sorted(raw_dir.glob(f"{instance_id}__{temp_str}__*.json")):
        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            pd_  = data.get("patch_diff", "")
            if pd_:
                patches.append(pd_)
        except Exception:
            pass
    return patches


# ── Figure helpers ────────────────────────────────────────────────────────────

def apply_publication_style():
    """Apply a clean, publication-ready matplotlib style."""
    plt.rcParams.update({
        "font.family":       "serif",
        "font.size":         10,
        "axes.titlesize":    11,
        "axes.labelsize":    10,
        "xtick.labelsize":   8,
        "ytick.labelsize":   8,
        "legend.fontsize":   8,
        "figure.dpi":        300,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.grid":         True,
        "grid.alpha":        0.35,
        "grid.linestyle":    "--",
        "lines.linewidth":   1.5,
        "patch.edgecolor":   "white",
        "patch.linewidth":   0.5,
    })


TEMP_COLORS = {0.0: "#2176AE", 0.7: "#E84855"}
TEMP_LABELS = {0.0: "T=0.0 (determinista)", 0.7: "T=0.7 (estocástica)"}


# ── Figure 1: Consistency per instance ───────────────────────────────────────

def plot_consistency(agg: pd.DataFrame, out_path: Path, fmt: str):
    """
    Grouped bar chart showing Pass@1, Pass@k, Pass^k per instance × temperature.

    agg columns expected: instance_id, temperature, pass_at_1, pass_at_k, pass_hat_k
    """
    instances    = agg["instance_id"].unique()
    temperatures = sorted(agg["temperature"].unique())
    n_inst       = len(instances)
    n_temps      = len(temperatures)
    n_metrics    = 3
    metric_cols  = ["pass_at_1", "pass_at_k", "pass_hat_k"]
    metric_names = ["Pass@1", "Pass@k", "Cons@k (consistencia)"]
    metric_hatches = ["", "//", ".."]

    # Layout: one cluster of bars per instance, subdivided by temp × metric
    fig, axes = plt.subplots(
        1, n_temps, figsize=(max(8, n_inst * 1.4 * n_temps), 4.2),
        sharey=True,
    )
    if n_temps == 1:
        axes = [axes]

    group_width  = 0.8
    bar_width    = group_width / n_metrics
    x            = np.arange(n_inst)

    for ax_idx, (temp, ax) in enumerate(zip(temperatures, axes)):
        sub = agg[agg["temperature"] == temp].set_index("instance_id")
        color = TEMP_COLORS.get(temp, "#555555")

        for m_idx, (col, name, hatch) in enumerate(
            zip(metric_cols, metric_names, metric_hatches)
        ):
            offsets = x + (m_idx - n_metrics / 2 + 0.5) * bar_width
            vals    = [sub.loc[inst, col] if inst in sub.index else 0.0
                       for inst in instances]
            bars    = ax.bar(
                offsets, vals,
                width=bar_width * 0.9,
                color=color,
                alpha=0.55 + 0.15 * m_idx,
                hatch=hatch,
                label=name,
                edgecolor="white",
            )
            # Value labels on top
            for bar, val in zip(bars, vals):
                if val > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.02,
                        f"{val:.2f}",
                        ha="center", va="bottom", fontsize=6,
                    )

        ax.set_title(TEMP_LABELS.get(temp, f"T={temp}"), fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [inst.split("__")[-1] if "__" in inst else inst[:20]
             for inst in instances],
            rotation=35, ha="right", fontsize=7,
        )
        ax.set_ylim(0, 1.25)
        ax.yaxis.set_major_formatter(ticker.PercentFormatter(xmax=1))
        ax.legend(loc="upper center", ncol=3, framealpha=0.9, fontsize=7.5)
        if ax_idx == 0:
            ax.set_ylabel("Tasa")

    fig.suptitle(
        "Confiabilidad del benchmark: Pass@1, Pass@k y Cons@k (consistencia)\npor instancia y temperatura",
        fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out_file = out_path.with_suffix(f".{fmt}")
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    console.print(f"[green]✓ Figure 1 saved → {out_file}[/green]")


# ── Figure 2: Token usage & latency scatter ──────────────────────────────────

def plot_tokens_latency(df: pd.DataFrame, out_path: Path, fmt: str):
    """
    Scatter plot: completion_tokens (x) vs latency_sec (y),
    coloured by resolved, shaped by temperature.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    temperatures = sorted(df["temperature"].unique())
    markers      = {0.0: "o", 0.7: "s"}  # circle vs square

    # ── Left panel: completion tokens vs latency ──────────────────────────────
    ax = axes[0]
    for temp in temperatures:
        sub     = df[df["temperature"] == temp]
        color   = sub["resolved"].map({True: "#2ecc71", False: "#e74c3c"})
        marker  = markers.get(temp, "^")
        label_r = f"Resolved  T={temp}"
        label_f = f"Failed    T={temp}"

        sub_res  = sub[sub["resolved"]]
        sub_fail = sub[~sub["resolved"]]

        ax.scatter(
            sub_res["completion_tokens"], sub_res["latency_sec"],
            c="#2ecc71", marker=marker, alpha=0.75, s=60,
            label=f"Aplica (T={temp})", edgecolors="k", linewidths=0.4,
        )
        ax.scatter(
            sub_fail["completion_tokens"], sub_fail["latency_sec"],
            c="#e74c3c", marker=marker, alpha=0.75, s=60,
            label=f"Falla  (T={temp})", edgecolors="k", linewidths=0.4,
        )

    ax.set_xlabel("Tokens de completado")
    ax.set_ylabel("Latencia (s)")
    ax.set_title("Tokens de completado vs. Latencia\n(según aplicabilidad del parche)")
    ax.legend(fontsize=7, ncol=2)

    # ── Right panel: token variance per instance ──────────────────────────────
    ax2 = axes[1]
    for temp in temperatures:
        sub = df[df["temperature"] == temp]
        grp = sub.groupby("instance_id")["completion_tokens"]
        ids  = [g for g, _ in grp]
        stds = [grp.get_group(g).std(ddof=0) for g in ids]
        x_pos = np.arange(len(ids))
        color = TEMP_COLORS.get(temp, "steelblue")
        ax2.bar(
            x_pos + (0.2 if temp == 0.7 else -0.2),
            stds,
            width=0.38,
            color=color,
            alpha=0.75,
            label=TEMP_LABELS.get(temp, f"T={temp}"),
        )

    ax2.set_xticks(np.arange(len(ids)))
    ax2.set_xticklabels(
        [i.split("__")[-1] if "__" in i else i[:18] for i in ids],
        rotation=35, ha="right", fontsize=7,
    )
    ax2.set_xlabel("Instancia")
    ax2.set_ylabel("Desv. estándar de tokens de completado")
    ax2.set_title("Varianza de tokens por instancia\n(entre k=3 repeticiones)")
    ax2.legend(fontsize=7)

    fig.suptitle(
        "Dispersión de latencia y consumo de tokens entre corridas",
        fontweight="bold", y=1.01,
    )
    fig.tight_layout()
    out_file = out_path.with_suffix(f".{fmt}")
    fig.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close(fig)
    console.print(f"[green]✓ Figure 2 saved → {out_file}[/green]")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Analyze benchmark variance")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    args = parser.parse_args()

    cfg         = load_config(Path(args.config))
    p_cfg       = cfg["paths"]
    anal_cfg    = cfg["analysis"]
    fmt         = anal_cfg["figure_format"]
    k           = cfg["experiment"]["k_repetitions"]

    csv_path = REPO_ROOT / p_cfg["summary_pilot"]
    if not csv_path.exists():
        console.print(f"[red]✗ {csv_path} not found.\n"
                      "Run  python src/3_evaluate_patches.py  first.[/red]")
        import sys; sys.exit(1)

    raw_dir  = REPO_ROOT / p_cfg["raw_traces"]
    fig_dir  = REPO_ROOT / p_cfg["figures"]
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    df["resolved"]           = df["resolved"].astype(bool)
    df["patch_valid_syntax"] = df["patch_valid_syntax"].astype(bool)

    console.print(f"[bold blue]Loaded {len(df)} rows from {csv_path}[/bold blue]\n")

    # ── Per-instance × temperature aggregate metrics ──────────────────────────
    agg_rows = []
    for (iid, temp), grp in df.groupby(["instance_id", "temperature"]):
        patches = load_patch_diffs(raw_dir, iid, temp)
        sim     = pairwise_similarity(patches)

        agg_rows.append({
            "instance_id":       iid,
            "temperature":       temp,
            "k":                 len(grp),
            "pass_at_1":         pass_at_1(grp),
            "pass_at_k":         pass_at_k(grp),
            "pass_hat_k":        pass_hat_k(grp),
            "mean_prompt_tok":   grp["prompt_tokens"].mean(),
            "std_prompt_tok":    grp["prompt_tokens"].std(ddof=0),
            "mean_comp_tok":     grp["completion_tokens"].mean(),
            "std_comp_tok":      grp["completion_tokens"].std(ddof=0),
            "mean_latency":      grp["latency_sec"].mean(),
            "std_latency":       grp["latency_sec"].std(ddof=0),
            "patch_similarity":  sim,
            "n_valid_syntax":    grp["patch_valid_syntax"].sum(),
        })

    agg = pd.DataFrame(agg_rows)

    # ── Global summary table ──────────────────────────────────────────────────
    table = Table(title="Variance Analysis Summary", show_lines=True)
    for col in [
        "instance_id", "temperature", "k",
        "pass_at_1", "pass_at_k", "pass_hat_k",
        "std_comp_tok", "mean_latency", "patch_similarity",
    ]:
        table.add_column(col, justify="right" if col not in {"instance_id"} else "left")

    for _, row in agg.iterrows():
        sim_str = f"{row['patch_similarity']:.3f}" if not pd.isna(row["patch_similarity"]) else "N/A"
        table.add_row(
            str(row["instance_id"]),
            str(row["temperature"]),
            str(int(row["k"])),
            f"{row['pass_at_1']:.2f}",
            f"{row['pass_at_k']:.2f}",
            f"{row['pass_hat_k']:.2f}",
            f"{row['std_comp_tok']:.1f}",
            f"{row['mean_latency']:.2f}s",
            sim_str,
        )
    console.print(table)

    # ── Global aggregates ─────────────────────────────────────────────────────
    for temp in sorted(df["temperature"].unique()):
        sub = agg[agg["temperature"] == temp]
        console.print(
            f"\n[bold]Temperature {temp}[/bold]"
            f"\n  Mean Pass@1       = {sub['pass_at_1'].mean():.3f}"
            f"\n  Mean Pass@k       = {sub['pass_at_k'].mean():.3f}"
            f"\n  Mean Pass^k       = {sub['pass_hat_k'].mean():.3f}"
            f"\n  Mean patch sim    = {sub['patch_similarity'].mean():.3f}"
            f"\n  Mean comp-tok std = {sub['std_comp_tok'].mean():.1f}"
            f"\n  Mean latency std  = {sub['std_latency'].mean():.2f}s"
        )

    # ── Save aggregate CSV ────────────────────────────────────────────────────
    agg_csv = REPO_ROOT / p_cfg["summary_pilot"].replace(".csv", "_agg.csv")
    agg.to_csv(agg_csv, index=False)
    console.print(f"\n[green]✓ Aggregated stats saved → {agg_csv}[/green]")

    # ── Figures ───────────────────────────────────────────────────────────────
    apply_publication_style()

    fig1_path = fig_dir / "fig1_consistency"
    fig2_path = fig_dir / "fig2_tokens_latency"

    plot_consistency(agg, fig1_path, fmt)
    plot_tokens_latency(df, fig2_path, fmt)

    console.print(f"\n[bold green]✓ Analysis complete. Figures in {fig_dir}/[/bold green]")


if __name__ == "__main__":
    main()
