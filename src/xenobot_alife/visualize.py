"""
visualize.py
============
Milestone 3 (Section 5.3.4): 3-D voxel visualisation using matplotlib.

PyVista is the renderer specified by the exercise, but it is not installed in
the project's default environment.  This module provides an equivalent renderer
built on ``matplotlib`` 3-D axes (``mpl_toolkits.mplot3d``), which is always
available.  The API mirrors the PyVista-based ``render_genome`` described in the
exercise spec so that the functions can be swapped in later.

Functions
---------
render_genome_3d   : full 3-D voxel cube render (matplotlib).
render_genome_slices : 2-D per-layer slices panel (useful when 3-D is crowded).
compare_genomes_3d : side-by-side 3-D render of up to 4 genomes.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
from mpl_toolkits.mplot3d import Axes3D          # noqa: F401 — registers projection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .representation import EMPTY, PASSIVE, ACTIVE_P, ACTIVE_N

# ── Material colours (matching diagnostics.py) ────────────────────────────────
MAT_COLORS = {
    EMPTY:    (0.93, 0.93, 0.93, 0.0),   # fully transparent (invisible)
    PASSIVE:  (0.53, 0.53, 0.53, 0.80),  # mid-grey
    ACTIVE_P: (0.13, 0.47, 0.71, 0.90),  # blue
    ACTIVE_N: (0.84, 0.15, 0.16, 0.90),  # red
}
LEGEND_PATCHES = [
    mpatches.Patch(facecolor=(0.53, 0.53, 0.53), label="passive"),
    mpatches.Patch(facecolor=(0.13, 0.47, 0.71), label="active (+)"),
    mpatches.Patch(facecolor=(0.84, 0.15, 0.16), label="active (−)"),
]


def _voxel_faces(x: int, y: int, z: int, size: float = 0.9) -> list:
    """Return the 6 faces of a unit cube centred at (x, y, z) as polygon lists."""
    h = size / 2.0
    corners = [
        (x - h, y - h, z - h), (x + h, y - h, z - h),
        (x + h, y + h, z - h), (x - h, y + h, z - h),  # bottom face
        (x - h, y - h, z + h), (x + h, y - h, z + h),
        (x + h, y + h, z + h), (x - h, y + h, z + h),  # top face
    ]
    faces = [
        [corners[0], corners[1], corners[2], corners[3]],   # bottom
        [corners[4], corners[5], corners[6], corners[7]],   # top
        [corners[0], corners[1], corners[5], corners[4]],   # front
        [corners[2], corners[3], corners[7], corners[6]],   # back
        [corners[0], corners[3], corners[7], corners[4]],   # left
        [corners[1], corners[2], corners[6], corners[5]],   # right
    ]
    return faces


def render_genome_3d(
    genome: np.ndarray,
    title: str = "Xenobot morphology",
    ax: Axes3D | None = None,
    elev: float = 25.0,
    azim: float = -60.0,
    voxel_size: float = 0.88,
    show_legend: bool = True,
) -> plt.Figure | None:
    """Render *genome* as coloured 3-D voxel cubes using matplotlib.

    Each non-empty voxel is drawn as an axis-aligned cube coloured by its
    material type.  This is a faithful matplotlib approximation of the PyVista-
    based ``render_genome`` described in the exercise spec.

    Parameters
    ----------
    genome      : 3-D integer genome array of shape (X, Y, Z).
    title       : axes / figure title.
    ax          : optional existing ``Axes3D``; created if None.
    elev / azim : initial camera elevation and azimuth (degrees).
    voxel_size  : cube size relative to the voxel spacing (0–1; <1 leaves gaps).
    show_legend : if True, add a material legend.

    Returns
    -------
    ``Figure`` when *ax* is None, else None (caller owns the figure).
    """
    if genome.ndim == 2:
        genome = genome[:, :, np.newaxis]

    created = ax is None
    if created:
        fig = plt.figure(figsize=(6, 6))
        ax  = fig.add_subplot(111, projection="3d")
    else:
        fig = None

    # Group voxels by material to minimise Poly3DCollection calls
    for mat in (PASSIVE, ACTIVE_P, ACTIVE_N):
        positions = np.argwhere(genome == mat)
        if len(positions) == 0:
            continue
        all_faces = []
        rgba = MAT_COLORS[mat]
        fc   = rgba[:3]
        ec   = tuple(max(0, c - 0.15) for c in fc)
        for x, y, z in positions:
            all_faces.extend(_voxel_faces(int(x), int(y), int(z), voxel_size))
        poly = Poly3DCollection(all_faces,
                                facecolor=fc + (rgba[3],),
                                edgecolor=ec + (0.4,),
                                linewidth=0.3)
        ax.add_collection3d(poly)

    # Set axis limits to genome bounds
    X, Y, Z = genome.shape
    ax.set_xlim(-0.5, X - 0.5)
    ax.set_ylim(-0.5, Y - 0.5)
    ax.set_zlim(-0.5, Z - 0.5)
    ax.set_xlabel("X", fontsize=8); ax.set_ylabel("Y", fontsize=8)
    ax.set_zlabel("Z", fontsize=8)
    ax.set_title(title, fontsize=9, pad=8)
    ax.view_init(elev=elev, azim=azim)

    if show_legend and created:
        ax.legend(handles=LEGEND_PATCHES, loc="upper left", fontsize=7.5,
                  bbox_to_anchor=(0.0, 1.0))
    if created:
        plt.tight_layout()
    return fig


def render_genome_slices(
    genome: np.ndarray,
    title: str = "Genome cross-sections",
    axis: int = 2,
) -> plt.Figure:
    """Show all 2-D cross-sections of *genome* along *axis* (default Z).

    Parameters
    ----------
    genome : 3-D integer genome array.
    title  : figure super-title.
    axis   : axis to slice along (0=X, 1=Y, 2=Z).

    Returns
    -------
    ``Figure``
    """
    if genome.ndim == 2:
        genome = genome[:, :, np.newaxis]

    n_slices = genome.shape[axis]
    cmap     = mcolors.ListedColormap(["#eeeeee", "#888888", "#2178b4", "#d72525"])
    norm     = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap.N)

    ncols = min(n_slices, 6)
    nrows = (n_slices + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 1.5, nrows * 1.5))
    axes = np.array(axes).flatten()

    axis_name = ["X", "Y", "Z"][axis]
    for i in range(n_slices):
        sl  = [slice(None)] * 3
        sl[axis] = i
        sl  = tuple(sl)
        slc = genome[sl]
        if axis == 0:
            slc = slc            # (Y, Z)
        elif axis == 1:
            slc = slc.T          # (X, Z) → transpose for natural orientation
        axes[i].imshow(slc, cmap=cmap, norm=norm, interpolation="nearest")
        axes[i].set_title(f"{axis_name}={i}", fontsize=7.5)
        axes[i].set_xticks([]); axes[i].set_yticks([])

    for j in range(n_slices, len(axes)):
        axes[j].set_visible(False)

    fig.legend(handles=LEGEND_PATCHES, loc="lower center", ncol=3,
               fontsize=7.5, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title, fontsize=10, y=1.01)
    plt.tight_layout(rect=[0, 0.04, 1, 1])
    return fig


def compare_genomes_3d(
    genomes: list[np.ndarray],
    titles: list[str] | None = None,
    main_title: str = "Genome comparison",
    elev: float = 25.0,
    azim: float = -60.0,
) -> plt.Figure:
    """Render up to 4 genomes side-by-side in 3-D subplots.

    Parameters
    ----------
    genomes    : list of genome arrays (1 to 4).
    titles     : per-subplot titles; auto-generated if None.
    main_title : figure super-title.
    elev/azim  : camera angles applied to all subplots.

    Returns
    -------
    ``Figure``
    """
    n   = min(len(genomes), 4)
    fig = plt.figure(figsize=(5 * n, 5))
    for i in range(n):
        ax    = fig.add_subplot(1, n, i + 1, projection="3d")
        ttl   = (titles[i] if titles and i < len(titles) else f"Genome {i + 1}")
        render_genome_3d(
            genomes[i], title=ttl, ax=ax,
            elev=elev, azim=azim, show_legend=(i == 0),
        )
    fig.suptitle(main_title, fontsize=10)
    plt.tight_layout()
    return fig
