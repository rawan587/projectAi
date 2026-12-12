from pathlib import Path
import json
import matplotlib.pyplot as plt

VIS_DIR = Path(__file__).resolve().parent
ROOT = VIS_DIR.parent

COLORS = {"before": "#4C72B0", "after": "#DD8452", "best": "#2E7D32",
          "avg": "#1F77B4", "neutral": "#6C7A89", "accent": "#C0392B"}

plt.rcParams.update({
    "figure.dpi": 100, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "axes.titlesize": 13, "axes.titleweight": "bold",
    "axes.labelsize": 11, "legend.frameon": False,
})

def require(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found. Run geneticAlgorithm.ipynb (and then "
            f"Performance_Evaluation.ipynb) first - see README 'How to Run'.")
    return path

def load_experiment(n=1):
    with open(require(VIS_DIR / f"experiment_{n}_best.json")) as f:
        return json.load(f)

def save(fig, name):
    out = VIS_DIR / name
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print("Saved", out)


def family_boxplot(family, title, filename):
    import pandas as pd
    d = pd.read_csv(require(VIS_DIR / "operator_runs.csv"))
    d = d[d["Family"] == family]
    ops = list(dict.fromkeys(d["Operator"]))
    panels = [("Best Fitness", "Best Fitness (higher is better)"),
              ("Selected Features", "Number of Selected Features (lower is better)"),
              ("DT Test Acc (%)", "Decision Tree Test Accuracy (%)")]
    base_acc = None
    acc_file = VIS_DIR / "accuracy_results.csv"
    if acc_file.exists():
        a = pd.read_csv(acc_file)
        base_acc = float(a.loc[a["Model"] == "Decision Tree", "Before GA (%)"].iloc[0])
    palette = [COLORS["before"], COLORS["after"], COLORS["best"]]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (col, label) in zip(axes, panels):
        data = [d.loc[d["Operator"] == o, col].values for o in ops]
        bp = ax.boxplot(data, tick_labels=ops, showmeans=True, patch_artist=True, widths=0.5)
        for box, c in zip(bp["boxes"], palette):
            box.set_facecolor(c); box.set_alpha(0.45)
        for m in bp["medians"]:
            m.set_color("black")
        for i, vals in enumerate(data, start=1):
            ax.scatter([i] * len(vals), vals, s=14, color="black", alpha=0.45, zorder=3)
        if col == "DT Test Acc (%)" and base_acc is not None:
            ax.axhline(base_acc, color=COLORS["accent"], ls="--", label=f"All 30 features ({base_acc:.2f}%)")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_xlabel(f"{family} strategy")
        ax.set_ylabel(label)
        ax.set_title(label.split(" (")[0])
    fig.suptitle(f"{title}  (10 independent runs per strategy)", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.02, "Other operators fixed to the baseline: tournament / one-point / bit-flip. "
             "Same 10 seeds for every strategy.  Triangle = mean.", fontsize=8, color=COLORS["neutral"])
    fig.tight_layout()
    save(fig, filename)
    plt.show()


BASELINE_NOTE = ("Other settings fixed to the baseline: tournament / one-point / bit-flip / generational survivors, "
                 "population 30, 30 generations, crossover rate 0.8, mutation rate 0.02, elitism 2, alpha 0.01. "
                 "Same 10 seeds for every setting.")


def _slug(text):
    return "_".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def convergence_plot(family, filename=None):
    import pandas as pd
    h = pd.read_csv(require(VIS_DIR / "setting_convergence.csv"), dtype={"Setting": str})
    h = h[h["Family"] == family]
    settings = list(dict.fromkeys(h["Setting"]))
    cmap = plt.get_cmap("tab10")
    panels = [("best_fitness", "Best Fitness"), ("avg_fitness", "Average Fitness"),
              ("n_features", "Features in Generation Best")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for i, s in enumerate(settings):
        g = h[h["Setting"] == s].groupby("generation")
        for ax, (col, _) in zip(axes, panels):
            m, sd = g[col].mean(), g[col].std(ddof=1).fillna(0)
            ax.plot(m.index, m.values, color=cmap(i), lw=2, marker="o", ms=2.5, label=s)
            ax.fill_between(m.index, m - sd, m + sd, color=cmap(i), alpha=0.1)
    for ax, (_, label) in zip(axes, panels):
        ax.set_xlabel("Generation")
        ax.set_ylabel(label)
        ax.set_title(label)
    axes[0].legend(title=family, fontsize=8, title_fontsize=8, loc="lower right")
    fig.suptitle(f"{family} - Performance Across Generations  (mean ± std over 10 runs)",
                 fontsize=14, fontweight="bold")
    fig.text(0.01, -0.02, BASELINE_NOTE, fontsize=8, color=COLORS["neutral"])
    fig.tight_layout()
    save(fig, filename or f"convergence_{_slug(family)}.png")
    plt.show()


def parameter_boxplot(family, filename=None):
    import pandas as pd
    d = pd.read_csv(require(VIS_DIR / "parameter_runs.csv"), dtype={"Setting": str})
    d = d[d["Family"] == family]
    settings = list(dict.fromkeys(d["Setting"]))
    panels = [("Best Fitness", "Best Fitness (higher is better)"),
              ("Selected Features", "Number of Selected Features (lower is better)"),
              ("DT Test Acc (%)", "Decision Tree Test Accuracy (%)")]
    base_acc = None
    acc_file = VIS_DIR / "accuracy_results.csv"
    if acc_file.exists():
        a = pd.read_csv(acc_file)
        base_acc = float(a.loc[a["Model"] == "Decision Tree", "Before GA (%)"].iloc[0])
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (col, label) in zip(axes, panels):
        data = [d.loc[d["Setting"] == s, col].values for s in settings]
        bp = ax.boxplot(data, tick_labels=settings, showmeans=True, patch_artist=True, widths=0.5)
        for i, box in enumerate(bp["boxes"]):
            box.set_facecolor(cmap(i)); box.set_alpha(0.45)
        for m in bp["medians"]:
            m.set_color("black")
        for i, vals in enumerate(data, start=1):
            ax.scatter([i] * len(vals), vals, s=14, color="black", alpha=0.45, zorder=3)
        if col == "DT Test Acc (%)" and base_acc is not None:
            ax.axhline(base_acc, color=COLORS["accent"], ls="--", label=f"All 30 features ({base_acc:.2f}%)")
            ax.legend(loc="lower right", fontsize=8)
        ax.set_xlabel(family)
        ax.set_ylabel(label)
        ax.set_title(label.split(" (")[0])
    fig.suptitle(f"{family} Comparison  (10 independent runs per setting)", fontsize=14, fontweight="bold")
    fig.text(0.01, -0.02, BASELINE_NOTE + "  Triangle = mean.", fontsize=8, color=COLORS["neutral"])
    fig.tight_layout()
    save(fig, filename or f"parameter_{_slug(family)}.png")
    plt.show()
