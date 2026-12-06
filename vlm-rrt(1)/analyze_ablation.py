import argparse
import os
import warnings

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    from scipy import stats
except ImportError:
    stats = None

STAGE_ORDER = [
    "0_vanilla_rrt",
    "1_clef_raw",
    "2_clef_fallback",
    "3_clef_fallback_frontier",
    "4_clef_full_tabu",
]
SHORT_LABELS = [
    "Vanilla\nRRT",
    "Clef\nRaw",
    "Clef +\nFallback",
    "Clef + FB\n+ Frontier",
    "Clef + FB\n+ Fr + Tabu",
]
COLORS = ["#64748b", "#ef4444", "#f97316", "#10b981", "#2563eb"]


def print_summary(df: pd.DataFrame):
    rows = []
    for stage in STAGE_ORDER:
        grp = df[df["Stage"] == stage]
        if grp.empty:
            continue
        ok = grp[grp["Success"] == "Yes"]
        rows.append({
            "Stage": stage,
            "Success": f"{len(ok)}/{len(grp)} ({100 * len(ok) / len(grp):.0f}%)",
            "Avg_Iters_(All)": round(grp["Iterations"].mean(), 1),
            "Med_Iters": round(grp["Iterations"].median(), 1),
            "Avg_Iters_(OK)": round(ok["Iterations"].mean(), 1) if len(ok) else None,
            "Avg_Path_m_(OK)": round(ok["Path_Length_m"].mean(), 2) if len(ok) else None,
            "Tot_Wall_min": round(grp["Wall_Time_s"].sum() / 60.0, 1),
            "Avg_Calls": round(grp["VLM_Calls"].mean(), 1),
            "Avg_FB": round(grp["Collision_Fallbacks"].mean(), 1),
            "Tot_Tabu": int(grp["Tabu_Blacklisted"].sum()),
        })

    print("=== ABLATION LADDER SUMMARY ===")
    print(pd.DataFrame(rows).to_string(index=False))

    if stats is None:
        return

    piv = df.pivot(index="Seed", columns="Stage", values="Iterations")
    print("\n=== PAIRED ITERATION TESTS (ALL SEEDS) ===")
    comparisons = [
        ("0_vanilla_rrt", "1_clef_raw"),
        ("0_vanilla_rrt", "3_clef_fallback_frontier"),
        ("0_vanilla_rrt", "4_clef_full_tabu"),
        ("1_clef_raw", "3_clef_fallback_frontier"),
        ("3_clef_fallback_frontier", "4_clef_full_tabu"),
    ]
    for a, b in comparisons:
        if a not in piv.columns or b not in piv.columns:
            continue
        sub = piv[[a, b]].dropna()
        if len(sub) < 2:
            continue
        va, vb = sub[a], sub[b]
        red = (1 - vb.mean() / va.mean()) * 100
        _, p_t = stats.ttest_rel(va, vb)
        p_w = stats.wilcoxon(va, vb).pvalue if (va != vb).any() else 1.0
        print(
            f"{a:24s} vs {b:24s} | {va.mean():5.1f} -> {vb.mean():5.1f} "
            f"({red:+6.1f}%) | t-test p={p_t:.5f} | Wilcoxon p={p_w:.5f}"
        )


def save_plots(df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    present = [(s, l, c) for s, l, c in zip(STAGE_ORDER, SHORT_LABELS, COLORS) if s in df["Stage"].unique()]
    stages = [p[0] for p in present]
    labels = [p[1] for p in present]
    colors = [p[2] for p in present]
    x = np.arange(len(stages))
    rng = np.random.default_rng(42)

    # Figure 1: 3-panel ablation ladder
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=180)

    ax = axes[0]
    means = [df[df["Stage"] == s]["Iterations"].mean() for s in stages]
    stds = [df[df["Stage"] == s]["Iterations"].std(ddof=1) for s in stages]
    succs = [int((df[df["Stage"] == s]["Success"] == "Yes").sum()) for s in stages]
    totals = [len(df[df["Stage"] == s]) for s in stages]
    ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85, edgecolor="#1e293b", linewidth=0.8, zorder=2)
    for i, s in enumerate(stages):
        vals = df[df["Stage"] == s]["Iterations"].values
        ok_mask = (df[df["Stage"] == s]["Success"] == "Yes").values
        jitter = rng.uniform(-0.14, 0.14, size=len(vals))
        ax.scatter(x[i] + jitter[ok_mask], vals[ok_mask], color="#0f172a", s=18, alpha=0.65, zorder=3)
        if (~ok_mask).any():
            ax.scatter(x[i] + jitter[~ok_mask], vals[~ok_mask], color="#b91c1c", marker="x", s=50, linewidths=2.0, zorder=4)
        top_y = max(means[i] + (stds[i] if not np.isnan(stds[i]) else 0), vals.max()) + 38
        ax.text(x[i], top_y, f"{means[i]:.1f}\n({succs[i]}/{totals[i]})", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Iterations to Goal", fontweight="bold")
    ax.set_title("A. Sample Efficiency & Success Rate", fontweight="bold", pad=12)
    ax.set_ylim(0, 1250)
    ax.axhline(1000, color="#b91c1c", linestyle=":", linewidth=1, alpha=0.6)

    ax = axes[1]
    p_means = [df[(df["Stage"] == s) & (df["Success"] == "Yes")]["Path_Length_m"].mean() for s in stages]
    p_stds = [df[(df["Stage"] == s) & (df["Success"] == "Yes")]["Path_Length_m"].std(ddof=1) for s in stages]
    ax.bar(x, p_means, yerr=p_stds, capsize=4, color=colors, alpha=0.85, edgecolor="#1e293b", linewidth=0.8, zorder=2)
    for i, s in enumerate(stages):
        vals = df[(df["Stage"] == s) & (df["Success"] == "Yes")]["Path_Length_m"].values
        if len(vals):
            jitter = rng.uniform(-0.14, 0.14, size=len(vals))
            ax.scatter(x[i] + jitter, vals, color="#0f172a", s=18, alpha=0.65, zorder=3)
            top_y = max(p_means[i] + (p_stds[i] if not np.isnan(p_stds[i]) else 0), vals.max()) + 16
            ax.text(x[i], top_y, f"{p_means[i]:.1f} m", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Path Length (m, successful runs)", fontweight="bold")
    ax.set_title("B. Path Quality", fontweight="bold", pad=12)
    ax.set_ylim(350, 880)

    ax = axes[2]
    clef_items = [(s, l, c) for s, l, c in present if s != "0_vanilla_rrt"]
    xc = np.arange(len(clef_items))
    wall_mins = [df[df["Stage"] == s]["Wall_Time_s"].sum() / 60.0 for s, _, _ in clef_items]
    avg_calls = [df[df["Stage"] == s]["VLM_Calls"].mean() for s, _, _ in clef_items]
    ax.bar(xc, wall_mins, color=[c for _, _, c in clef_items], alpha=0.85, edgecolor="#1e293b", linewidth=0.8, zorder=2)
    for i, (wm, ac) in enumerate(zip(wall_mins, avg_calls)):
        ax.text(xc[i], wm + 2.5, f"{wm:.1f} min\n({ac:.0f} calls/seed)", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l, _ in clef_items], fontsize=9)
    ax.set_ylabel("Total Wall Time (min)", fontweight="bold")
    ax.set_title("C. System-1 Compute Cost (Clef-2k)", fontweight="bold", pad=12)
    ax.set_ylim(0, max(wall_mins, default=10) * 1.25)

    fig.suptitle("VLM-RRT System-1 (Clef-2k) Ablation Study (Native Physics)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "ablation_ladder_overview.png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Per-seed grouped comparison
    piv = df.pivot(index="Seed", columns="Stage", values="Iterations")
    seeds = piv.index.values
    plot_specs = [
        ("0_vanilla_rrt", "Vanilla RRT", "#64748b"),
        ("1_clef_raw", "Clef Raw", "#ef4444"),
        ("3_clef_fallback_frontier", "Clef + FB + Frontier", "#10b981"),
        ("4_clef_full_tabu", "Clef + FB + Frontier + Tabu", "#2563eb"),
    ]
    plot_specs = [p for p in plot_specs if p[0] in piv.columns]
    if plot_specs:
        fig, ax = plt.subplots(figsize=(12.5, 4.6), dpi=180)
        w = 0.8 / len(plot_specs)
        offsets = np.linspace(-0.4 + w / 2, 0.4 - w / 2, len(plot_specs))
        for (st, name, col), off in zip(plot_specs, offsets):
            g = df[df["Stage"] == st]
            ok_cnt = int((g["Success"] == "Yes").sum())
            lbl = f"{name} ({ok_cnt}/{len(g)}, avg {g['Iterations'].mean():.1f})"
            ax.bar(seeds + off, piv[st].values, width=w, label=lbl, color=col, alpha=0.88, edgecolor="#1e293b", linewidth=0.6, zorder=2)
            for s in seeds:
                row = g[g["Seed"] == s]
                if not row.empty and row.iloc[0]["Success"] == "No":
                    ax.text(s + off, 1015, "FAIL", ha="center", va="bottom", fontsize=7, fontweight="bold", color="#b91c1c")
        ax.set_xticks(seeds)
        ax.set_xticklabels([f"Seed {s}" for s in seeds], fontsize=9.5)
        ax.set_ylabel("Iterations to Goal", fontweight="bold")
        ax.set_title("Per-Seed Iterations Across Maps (Native VLMRRTPlanner)", fontsize=12, fontweight="bold", pad=12)
        ax.set_ylim(0, 1120)
        ax.axhline(1000, color="#b91c1c", linestyle=":", linewidth=1, alpha=0.5)
        ax.legend(frameon=True, facecolor="white", framealpha=0.95, loc="upper right", fontsize=8.8)
        plt.tight_layout()
        fig.savefig(os.path.join(out_dir, "per_seed_comparison.png"), dpi=180, bbox_inches="tight")
        plt.close(fig)

    print(f"\nPlots saved to {out_dir}/")


def main():
    parser = argparse.ArgumentParser(description="Analyze and plot Clef VLM-RRT ablation results.")
    parser.add_argument("--input", type=str, default="results/ablation_clef_vlmrrt.xlsx", help="Input Excel path")
    parser.add_argument("--plot-dir", type=str, default="results/plots", help="Directory for output PNGs")
    args = parser.parse_args()

    df = pd.read_excel(args.input)
    print_summary(df)
    save_plots(df, args.plot_dir)


if __name__ == "__main__":
    main()
