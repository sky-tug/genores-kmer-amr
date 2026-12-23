"""Figures for the experiment.

One validated categorical palette is used throughout, colour is never the only
channel (every figure has a companion table or direct labels in the notebook),
and chrome stays recessive: hairline solid grid, no top or right spine.
"""
from __future__ import annotations

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

# Categorical slots, in fixed order, from a palette validated for colour-vision
# deficiency on a white surface.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
SURFACE, INK, INK_2 = "#ffffff", "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"
SEQ_BLUE = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#0e3d7e"]

#: Colour follows the entity, not its rank, so these mappings are fixed once.
MODEL_COLORS = {"logistic_regression": SERIES[0], "xgboost": SERIES[1],
                "majority": SERIES[2]}
PHENOTYPE_COLORS = {0: SERIES[0], 1: SERIES[1]}  # 0 susceptible, 1 resistant
PHENOTYPE_LABELS = {0: "Susceptible", 1: "Resistant"}


def set_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 130, "savefig.dpi": 200, "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "sans-serif", "font.size": 9,
        "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
        "axes.titlepad": 10, "axes.labelsize": 9, "axes.labelcolor": INK_2,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": INK_2, "ytick.color": INK_2,
        "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "grid.color": GRID, "grid.linewidth": 0.8, "grid.linestyle": "-",
        "legend.frameon": False, "legend.fontsize": 8.5, "legend.labelcolor": INK_2,
        "figure.autolayout": False,
    })


def _grid(ax, axis="y"):
    ax.grid(True, axis=axis, zorder=0)
    ax.set_axisbelow(True)


def antibiotic_counts(table, top_n: int = 10, min_per_class: int | None = None):
    """Labelled genomes per antibiotic, split by phenotype. Most balanced first."""
    rows = table[:top_n][::-1]
    names = [r["antibiotic"] for r in rows]
    pos = np.arange(len(rows))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.2, 0.46 * len(rows) + 1.5))
    for offset, key, cls in ((h / 2 + 0.01, "susceptible", 0), (-h / 2 - 0.01, "resistant", 1)):
        vals = [r[key] for r in rows]
        ax.barh(pos + offset, vals, height=h, color=PHENOTYPE_COLORS[cls],
                label=PHENOTYPE_LABELS[cls], zorder=3)
        for p, v in zip(pos + offset, vals):
            ax.text(v + max(vals) * 0.012, p, f"{v:,}", va="center", ha="left",
                    fontsize=7.5, color=INK_2)
    if min_per_class:
        ax.axvline(min_per_class, color=AXIS, lw=0.8, zorder=2)
        ax.text(min_per_class, len(rows) - 0.3, f"  minimum per class ({min_per_class})",
                fontsize=7.5, color=INK_2, va="top")
    ax.set_yticks(pos, [n[:28] for n in names])
    ax.set_xlabel("Genomes with a laboratory-measured phenotype")
    ax.set_title("Labelled genomes available per antibiotic")
    ax.margins(x=0.12)
    _grid(ax, "x")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    return fig


def assembly_qc(lengths, contigs, gc):
    """Three one-series histograms describing assembly quality of the selected genomes."""
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1))
    panels = [
        (axes[0], np.asarray(lengths) / 1e6, "Assembly size (Mb)", "Assembly size"),
        (axes[1], np.asarray(contigs), "Contigs per assembly", "Fragmentation"),
        (axes[2], np.asarray(gc) * 100, "GC content (%)", "Base composition"),
    ]
    for ax, data, xlabel, title in panels:
        ax.hist(data, bins=18, color=SERIES[0], zorder=3)
        ax.set_xlabel(xlabel)
        ax.set_title(title)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))  # keeps tick labels from colliding
        _grid(ax)
        med = float(np.median(data))
        ax.axvline(med, color=INK_2, lw=1.0, zorder=4)
        ax.annotate(f"median {med:,.2f}" if med < 100 else f"median {med:,.0f}",
                    xy=(med, ax.get_ylim()[1]), xytext=(3, -6), textcoords="offset points",
                    fontsize=7.5, color=INK_2, va="top")
    axes[0].set_ylabel("Number of genomes")
    fig.tight_layout()
    return fig


def roc_curves(y, oof: dict, skip=("majority",)):
    """Mean ROC per model across repeats, with a +/-1 SD band."""
    from sklearn.metrics import roc_auc_score, roc_curve

    grid = np.linspace(0, 1, 201)
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1.0, zorder=2)
    ax.text(0.62, 0.57, "chance", color=INK_2, fontsize=8, rotation=38, rotation_mode="anchor")

    for name, probs in oof.items():
        if name in skip:
            continue
        curves, aucs = [], []
        for repeat in range(probs.shape[0]):
            p = probs[repeat]
            ok = ~np.isnan(p)
            if len(set(np.asarray(y)[ok].tolist())) < 2:
                continue
            fpr, tpr, _ = roc_curve(np.asarray(y)[ok], p[ok])
            curves.append(np.interp(grid, fpr, tpr))
            aucs.append(roc_auc_score(np.asarray(y)[ok], p[ok]))
        if not curves:
            continue
        mean, sd = np.mean(curves, axis=0), np.std(curves, axis=0)
        mean[0], mean[-1] = 0.0, 1.0
        color = MODEL_COLORS.get(name, SERIES[3])
        ax.fill_between(grid, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1),
                        color=color, alpha=0.13, lw=0, zorder=3)
        ax.plot(grid, mean, color=color, lw=1.8, zorder=4,
                label=f"{name.replace('_', ' ')} (AUC {np.mean(aucs):.3f})")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("Resistance prediction, out-of-fold ROC")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.003)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    _grid(ax, "both")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def fold_spread(fold_rows, metric: str = "roc_auc"):
    """Every fold's score, so the spread behind each mean is visible."""
    models = list(dict.fromkeys(r["model"] for r in fold_rows))
    fig, ax = plt.subplots(figsize=(7.0, 0.72 * len(models) + 1.6))
    rng = np.random.default_rng(0)
    for i, model in enumerate(models):
        vals = np.array([r[metric] for r in fold_rows if r["model"] == model], dtype=float)
        vals = vals[~np.isnan(vals)]
        if not vals.size:
            continue
        color = MODEL_COLORS.get(model, SERIES[3])
        jitter = rng.uniform(-0.13, 0.13, vals.size)
        ax.scatter(vals, np.full(vals.size, i) + jitter, s=26, color=color,
                   edgecolor=SURFACE, linewidth=0.8, zorder=4)
        ax.scatter([vals.mean()], [i], marker="|", s=420, color=color, linewidth=2.2, zorder=5)
        ax.text(vals.mean(), i + 0.33, f"mean {vals.mean():.3f}", ha="center",
                fontsize=7.5, color=INK_2)
    ax.set_yticks(range(len(models)), [m.replace("_", " ") for m in models])
    ax.set_xlabel(metric.replace("_", " ").upper() + " (one point per fold)")
    ax.set_title("Spread across cross-validation folds")
    ax.set_ylim(-0.6, len(models) - 0.3)
    ax.margins(x=0.09)  # keep the mean labels clear of the frame
    _grid(ax, "x")
    fig.tight_layout()
    return fig


def confusion(cm, title: str):
    """2x2 confusion matrix on a single-hue sequential ramp, every cell labelled."""
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE)
    cm = np.asarray(cm, dtype=float)
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    ax.imshow(cm / cm.sum(), cmap=cmap, vmin=0, vmax=max(0.6, (cm / cm.sum()).max()))
    labels = ["Susceptible", "Resistant"]
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Measured in the laboratory")
    ax.set_title(title)
    for i in range(2):
        for j in range(2):
            share = cm[i, j] / cm.sum()
            ax.text(j, i, f"{int(cm[i, j])}\n{share * 100:.1f}%", ha="center", va="center",
                    color=SURFACE if share > 0.33 else INK, fontsize=10.5)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig


def kmer_association(rows, decode, top_n: int = 12):
    """How often each top k-mer is present in resistant vs susceptible genomes."""
    rows = rows[:top_n][::-1]
    pos = np.arange(len(rows))
    h = 0.36
    fig, ax = plt.subplots(figsize=(7.6, 0.5 * len(rows) + 1.7))
    for offset, key, cls in ((h / 2 + 0.01, "frac_susceptible", 0),
                             (-h / 2 - 0.01, "frac_resistant", 1)):
        vals = [r[key] for r in rows]
        ax.barh(pos + offset, vals, height=h, color=PHENOTYPE_COLORS[cls],
                label=PHENOTYPE_LABELS[cls], zorder=3)
        for p, v in zip(pos + offset, vals):
            ax.text(v + 0.012, p, f"{v * 100:.0f}%", va="center", ha="left",
                    fontsize=7.5, color=INK_2)
    ax.set_yticks(pos, [f"{decode(r['code'])}  q={r['q_value']:.1e}" for r in rows],
                  fontfamily="monospace", fontsize=8)
    ax.set_xlim(0, 1.16)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Genomes containing the k-mer")
    ax.set_title("Top k-mers by model gain, tested for association with the phenotype")
    _grid(ax, "x")
    ax.legend(loc="lower right", ncol=2)
    fig.tight_layout()
    return fig


def population_structure(coords, explained, y):
    """Principal coordinates of k-mer Jaccard distance, coloured by phenotype."""
    fig, ax = plt.subplots(figsize=(5.8, 5.0))
    y = np.asarray(y)
    for cls in (0, 1):
        m = y == cls
        ax.scatter(coords[m, 0], coords[m, 1], s=30, color=PHENOTYPE_COLORS[cls],
                   edgecolor=SURFACE, linewidth=0.8, label=PHENOTYPE_LABELS[cls], zorder=3)
    ax.set_xlabel(f"PCo 1 ({explained[0] * 100:.1f}% of variation)")
    ax.set_ylabel(f"PCo 2 ({explained[1] * 100:.1f}% of variation)")
    ax.set_title("Genome relatedness and phenotype")
    _grid(ax, "both")
    ax.legend(loc="best")
    fig.tight_layout()
    return fig
