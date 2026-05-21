"""
diagnostics.py
==============
Diagnostic visualization functions for Milestone 2 (Section 5.2.3).

All public functions return a ``matplotlib.figure.Figure`` object so callers
can save or display it as needed.  Pass an existing ``Axes`` via *ax* to embed
the plot in a larger figure layout.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches


# ── Shared colour / style constants ──────────────────────────────────────────
_MAT_CMAPS  = ["Greys_r", "Purples", "Blues", "Reds"]
_MAT_LABELS = ["empty", "passive", "active(+)", "active(−)"]


# ─────────────────────────────────────────────────────────────────────────────
# Q9  Fitness curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_fitness_curve(
    logbook,
    ax=None,
    label: str = "",
    color: str = "royalblue",
    alpha_band: float = 0.20,
) -> plt.Figure | None:
    """Plot max and mean fitness with a shaded ±std band over generations.

    Parameters
    ----------
    logbook    : DEAP ``tools.Logbook`` **or** a dict with keys
                 ``'gen'``, ``'max'``, ``'mean'``, ``'std'``.
    ax         : optional existing ``Axes``; a new figure is created if None.
    label      : legend prefix (useful when overlaying multiple curves).
    color      : colour used for both the line and the shaded band.
    alpha_band : opacity of the std band.

    Returns
    -------
    ``Figure`` when *ax* is None, else None (caller owns the figure).
    """
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = None

    if hasattr(logbook, "select"):          # DEAP Logbook
        gens  = np.array(logbook.select("gen"),  dtype=float)
        maxf  = np.array(logbook.select("max"),  dtype=float)
        meanf = np.array(logbook.select("mean"), dtype=float)
        stdf  = np.array(logbook.select("std"),  dtype=float)
    else:                                   # plain dict / record-list
        gens  = np.array(logbook["gen"],  dtype=float)
        maxf  = np.array(logbook["max"],  dtype=float)
        meanf = np.array(logbook["mean"], dtype=float)
        stdf  = np.array(logbook["std"],  dtype=float)

    pfx = f"{label} " if label else ""
    ax.plot(gens, maxf,  lw=1.8, color=color, label=f"{pfx}max fitness")
    ax.plot(gens, meanf, lw=1.0, color=color, ls="--", alpha=0.80,
            label=f"{pfx}mean fitness")
    ax.fill_between(gens, meanf - stdf, meanf + stdf,
                    color=color, alpha=alpha_band, label=f"{pfx}±std")
    ax.set_xlabel("Generation")
    ax.set_ylabel("Fitness (|Δx CoM|, voxels)")
    ax.set_title("Fitness curve" if not label else f"Fitness curve — {label}")
    ax.legend(fontsize=8)

    if created:
        plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Q10  Diversity curve
# ─────────────────────────────────────────────────────────────────────────────

def plot_diversity_curve(
    div_log: list[float],
    ax=None,
    label: str = "",
    color: str = "#4CAF50",
    threshold_pct: float = 0.10,
) -> tuple:
    """Plot population diversity and mark the diversity-collapse generation.

    "Diversity collapse" is defined as the first generation at which the mean
    pairwise Hamming distance drops below ``threshold_pct × initial_diversity``.

    Parameters
    ----------
    div_log       : list of per-generation diversity values (index = generation).
    ax            : optional existing ``Axes``.
    label         : legend prefix.
    color         : line colour.
    threshold_pct : collapse threshold as a fraction of the generation-0 value.

    Returns
    -------
    (fig_or_None, collapse_gen)  — collapse_gen is None if no collapse observed.
    """
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = None

    div  = np.array(div_log, dtype=float)
    gens = np.arange(len(div))
    thr  = float(div[0]) * threshold_pct if div[0] > 0 else 1e-6

    pfx = f"{label} " if label else ""
    ax.plot(gens, div, lw=1.5, color=color,
            label=f"{pfx}mean Hamming distance")
    ax.axhline(thr, color="red", ls="--", lw=1.2,
               label=f"{threshold_pct*100:.0f}% of initial diversity")

    below        = np.where(div < thr)[0]
    collapse_gen = int(below[0]) if len(below) > 0 else None
    if collapse_gen is not None:
        ax.axvline(collapse_gen, color="orange", ls=":", lw=1.5,
                   label=f"collapse gen = {collapse_gen}")

    ax.set_xlabel("Generation")
    ax.set_ylabel("Mean pairwise Hamming distance")
    ax.set_title("Population diversity over generations")
    ax.legend(fontsize=8)

    if created:
        plt.tight_layout()
    return fig, collapse_gen


# ─────────────────────────────────────────────────────────────────────────────
# Q11  Fitness landscape sample
# ─────────────────────────────────────────────────────────────────────────────

def plot_fitness_landscape(
    fitnesses: list | np.ndarray,
    ax=None,
    n_bins: int = 40,
    title: str = "Fitness landscape sample",
) -> tuple:
    """Histogram of fitness values from random genome sampling.

    Positive-fitness genomes are shown in blue; the annotation reports the
    fraction achieving fitness = 0 (stationary bodies).

    Parameters
    ----------
    fitnesses : flat sequence of scalar fitness values.
    ax        : optional existing ``Axes``.
    n_bins    : number of histogram bins for the positive region.
    title     : axes title.

    Returns
    -------
    (fig_or_None, frac_positive)
    """
    created = ax is None
    if created:
        fig, ax = plt.subplots(figsize=(7, 4))
    else:
        fig = None

    f         = np.array(fitnesses, dtype=float)
    n_total   = len(f)
    n_pos     = int((f > 0).sum())
    frac_pos  = n_pos / n_total

    pos_vals = f[f > 0]
    if len(pos_vals) > 0:
        ax.hist(pos_vals, bins=n_bins, color="#2196F3", edgecolor="white",
                label=f"fitness > 0  ({frac_pos:.1%} of {n_total})")
    ax.axvline(0, color="red", lw=1.3, ls="--")

    ax.text(
        0.97, 0.96,
        f"{(1-frac_pos):.1%} of genomes\nhave fitness = 0",
        transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
        bbox=dict(boxstyle="round", fc="lightyellow", ec="grey", alpha=0.85),
    )
    ax.set_xlabel("Fitness (|Δx CoM|, voxels)")
    ax.set_ylabel("Count")
    ax.set_title(title)
    if len(pos_vals) > 0:
        ax.legend(fontsize=8)

    if created:
        plt.tight_layout()
    return fig, frac_pos


# ─────────────────────────────────────────────────────────────────────────────
# Q12  Voxel material heatmap
# ─────────────────────────────────────────────────────────────────────────────

def plot_material_heatmap(
    individuals: list,
    grid_size: tuple = (6, 6, 6),
    title: str = "Material frequency heatmap (top-10 HoF, Z-averaged)",
) -> plt.Figure:
    """Heatmap of material-type frequency per grid cell across top individuals.

    For 3-D genomes the Z dimension is averaged (collapsed) to produce a 2-D
    heatmap for each of the four material types.  Each cell shows the fraction
    of the given individuals that have that material at that position.

    Parameters
    ----------
    individuals : list of genome arrays or DEAP Individuals.
    grid_size   : (X, Y, Z) genome shape.
    title       : figure super-title.

    Returns
    -------
    ``Figure``
    """
    n_mats = 4
    freq   = np.zeros((n_mats, *grid_size), dtype=float)

    for ind in individuals:
        g = np.asarray(ind).reshape(grid_size)
        for mat in range(n_mats):
            freq[mat] += (g == mat)
    if len(individuals) > 0:
        freq /= len(individuals)

    # Collapse Z (or keep 2-D as-is)
    if len(grid_size) == 3:
        freq_2d = freq.mean(axis=3)     # (n_mats, X, Y)
    else:
        freq_2d = freq                  # (n_mats, X, Y)

    fig, axes = plt.subplots(1, n_mats, figsize=(12, 3.2))
    for mat in range(n_mats):
        ax = axes[mat]
        im = ax.imshow(freq_2d[mat], cmap=_MAT_CMAPS[mat],
                       vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"P({_MAT_LABELS[mat]})", fontsize=9)
        ax.set_xlabel("X column", fontsize=7.5)
        ax.set_ylabel("Y row",    fontsize=7.5)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(title, fontsize=10, y=1.02)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Operator comparison plot (Q15)
# ─────────────────────────────────────────────────────────────────────────────

def plot_operator_comparison(
    results: dict,
    checkpoints: list[int] | None = None,
) -> plt.Figure:
    """Overlay fitness curves with 95% CI bands for multiple mutation operators.

    Parameters
    ----------
    results : dict mapping operator name → list of logbooks (one per seed).
              Each logbook must support ``.select('gen')`` and ``.select('max')``.
    checkpoints : optional list of generation indices to mark with vertical lines.

    Returns
    -------
    ``Figure``
    """
    colors = {"mutate_random_flip": "#2196F3",
              "mutate_block":       "#FF9800",
              "mutate_grow_shrink": "#4CAF50"}
    default_colors = ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"]

    fig, ax = plt.subplots(figsize=(9, 5))

    for k, (op_name, logbooks) in enumerate(results.items()):
        color = colors.get(op_name, default_colors[k % len(default_colors)])

        # Align all runs to the same generation vector
        all_gens = np.array(logbooks[0].select("gen"))
        all_max  = np.array([np.array(lb.select("max"), dtype=float)
                             for lb in logbooks])  # (n_seeds, n_gens)

        mean_f = all_max.mean(axis=0)
        std_f  = all_max.std(axis=0)
        ci95   = 1.96 * std_f / np.sqrt(len(logbooks))

        ax.plot(all_gens, mean_f, lw=1.8, color=color, label=op_name)
        ax.fill_between(all_gens, mean_f - ci95, mean_f + ci95,
                        color=color, alpha=0.20)

    if checkpoints:
        for cp in checkpoints:
            ax.axvline(cp, color="grey", ls=":", lw=1.0, alpha=0.7)

    ax.set_xlabel("Generation")
    ax.set_ylabel("Best fitness (|Δx CoM|, voxels)")
    ax.set_title("Operator comparison: max fitness ± 95% CI (3 seeds each)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    return fig
