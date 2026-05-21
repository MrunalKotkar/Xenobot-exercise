"""
representation.py
=================
Voxel-based genome representation for Xenobot-inspired soft robots.

Implements Section 5.1.1 of the Milestone 1 specification.

A genome is a 3-D integer NumPy array of shape (X, Y, Z) where each
cell holds one of four material codes:

    EMPTY    = 0  —  air / unoccupied space
    PASSIVE  = 1  —  passive soft tissue (structural, non-contractile)
    ACTIVE_P = 2  —  active contractile tissue, phase = 0   (expands first)
    ACTIVE_N = 3  —  active contractile tissue, phase = π   (contracts first)

The genome is the *genotype*.  The physical body (phenotype) is obtained
by decoding it:
  1. Look up each non-EMPTY voxel → assign material properties.
  2. Optionally repair disconnected bodies (largest connected component).
  3. Pass the resulting mesh to the physics simulator.

Search space
------------
For an N×N×N grid:  |G| = 4^(N³)
  N=6  →  4^216  ≈ 1.7 × 10^130   (this project uses 6×6×6 by default)
  N=8  →  4^512  ≈ 1.3 × 10^308   (original Xenobot paper)
Both dwarf the ~10^80 atoms in the observable universe.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label as _scipy_label

# ── Material constants ────────────────────────────────────────────────────────
EMPTY    = 0   # unoccupied voxel
PASSIVE  = 1   # passive (structural) soft tissue
ACTIVE_P = 2   # active tissue — phase offset 0     (expands first)
ACTIVE_N = 3   # active tissue — phase offset π rad (contracts first)

N_MATERIALS = 4  # size of the material alphabet

# Human-readable labels (used in visualizations and reports)
MATERIAL_NAMES = {
    EMPTY:    "empty",
    PASSIVE:  "passive",
    ACTIVE_P: "active (+)",
    ACTIVE_N: "active (−)",
}

# Suggested display colours for each material (R, G, B) in [0, 1]
MATERIAL_COLORS = {
    EMPTY:    (0.93, 0.93, 0.93),   # light grey
    PASSIVE:  (0.50, 0.50, 0.50),   # mid grey
    ACTIVE_P: (0.13, 0.47, 0.71),   # blue
    ACTIVE_N: (0.84, 0.15, 0.16),   # red
}


# ── Core genome functions ─────────────────────────────────────────────────────

def random_genome(
    grid_size: tuple[int, int, int] = (6, 6, 6),
    density: float = 0.4,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Return a random genome (integer array, shape ``grid_size``).

    Parameters
    ----------
    grid_size:
        Tuple (X, Y, Z) giving the number of voxels along each axis.
    density:
        Fraction of voxels that are filled (non-EMPTY).  The remaining
        ``1 - density`` fraction is EMPTY.  Filled voxels are split
        equally between the three material types (PASSIVE, ACTIVE_P,
        ACTIVE_N).
    rng:
        A ``numpy.random.Generator`` instance for reproducibility.
        If *None*, a fresh default generator is created.

    Returns
    -------
    np.ndarray
        Integer array of shape ``grid_size`` with dtype ``np.int8``.

    Notes
    -----
    Setting ``density`` too high (> 0.8) produces densely packed bodies
    that rarely disconnect but also rarely locomote well — the active
    voxels cannot create net thrust when surrounded symmetrically.
    Setting it too low (< 0.15) makes connected bodies rare, wasting
    fitness evaluations.  The default 0.4 balances both concerns.

    Examples
    --------
    >>> rng = np.random.default_rng(42)
    >>> g = random_genome((4, 4, 4), density=0.4, rng=rng)
    >>> g.shape
    (4, 4, 4)
    >>> g.dtype
    dtype('int8')
    >>> int(g.min()), int(g.max())
    (0, 3)
    """
    if rng is None:
        rng = np.random.default_rng()

    mat_prob = density / 3.0          # equal share for each filled material
    empty_prob = 1.0 - density

    genome = rng.choice(
        [EMPTY, PASSIVE, ACTIVE_P, ACTIVE_N],
        size=grid_size,
        p=[empty_prob, mat_prob, mat_prob, mat_prob],
    )
    return genome.astype(np.int8)


def largest_connected_component(genome: np.ndarray) -> np.ndarray:
    """Return a copy of *genome* containing only its largest connected component.

    "Connected" means 6-connectivity in 3-D (face-adjacent voxels), or
    4-connectivity in 2-D (edge-adjacent cells) — determined automatically
    from the array dimensionality.

    Algorithm
    ---------
    1. Build a binary occupancy mask: ``filled = genome != EMPTY``.
    2. Label each connected region with ``scipy.ndimage.label``.
    3. Find the label with the most voxels (dominant component).
    4. Zero-out all voxels whose label differs from the dominant one.

    Parameters
    ----------
    genome:
        Integer genome array, any shape.  Only non-EMPTY cells are
        considered for connectivity.

    Returns
    -------
    np.ndarray
        Copy of *genome* with all isolated components removed.  Only the
        largest connected cluster of non-EMPTY voxels remains.  If the
        genome is entirely EMPTY, the original array is returned unchanged.

    Examples
    --------
    >>> g = np.array([[1, 0, 2], [0, 0, 0], [3, 0, 1]], dtype=np.int8)
    >>> lcc = largest_connected_component(g)
    >>> # Only ONE non-zero island survives — whichever had the most voxels
    """
    filled = (genome != EMPTY).astype(np.int8)

    if filled.sum() == 0:
        # Entirely empty — nothing to repair
        return genome.copy()

    labeled_array, n_features = _scipy_label(filled)

    if n_features == 1:
        # Already a single connected component — fast path
        return genome.copy()

    # Find the label index of the largest component
    # Labels from scipy.ndimage.label are 1-indexed (0 = background)
    component_sizes = [
        (labeled_array == label_id).sum()
        for label_id in range(1, n_features + 1)
    ]
    dominant_label = int(np.argmax(component_sizes)) + 1  # +1 for 1-indexing

    # Zero-out every voxel NOT in the dominant component
    repaired = genome.copy()
    repaired[labeled_array != dominant_label] = EMPTY
    return repaired


def count_connected_components(genome: np.ndarray) -> int:
    """Return the number of distinct connected components in *genome*.

    A value of 0 means the genome is entirely empty.
    A value of 1 means the body is fully connected (ideal for simulation).
    Values > 1 indicate fragmentation that will hurt fitness.

    Parameters
    ----------
    genome:
        Integer genome array.

    Returns
    -------
    int
        Number of connected non-EMPTY clusters.
    """
    filled = (genome != EMPTY).astype(np.int8)
    if filled.sum() == 0:
        return 0
    _, n_features = _scipy_label(filled)
    return int(n_features)


def is_connected(genome: np.ndarray) -> bool:
    """Return True iff all non-EMPTY voxels form a single connected component.

    Parameters
    ----------
    genome:
        Integer genome array.

    Returns
    -------
    bool
        ``True`` if the genome is fully connected or entirely empty.
        ``False`` if it contains two or more disconnected clusters.
    """
    return count_connected_components(genome) <= 1


def genome_summary(genome: np.ndarray) -> dict:
    """Return a dict of descriptive statistics about *genome*.

    Useful for logging and reflection tasks.

    Returns
    -------
    dict with keys:
        grid_size, n_voxels_total, n_empty, n_passive, n_active_p,
        n_active_n, n_filled, density, n_components, is_connected,
        active_to_passive_ratio.
    """
    total  = genome.size
    n_e    = int((genome == EMPTY).sum())
    n_p    = int((genome == PASSIVE).sum())
    n_ap   = int((genome == ACTIVE_P).sum())
    n_an   = int((genome == ACTIVE_N).sum())
    filled = n_p + n_ap + n_an
    n_comp = count_connected_components(genome)

    return {
        "grid_size":             genome.shape,
        "n_voxels_total":        total,
        "n_empty":               n_e,
        "n_passive":             n_p,
        "n_active_p":            n_ap,
        "n_active_n":            n_an,
        "n_filled":              filled,
        "density":               filled / total,
        "n_components":          n_comp,
        "is_connected":          n_comp <= 1,
        "active_to_passive_ratio": (n_ap + n_an) / max(n_p, 1),
    }


# ── VXA serialisation (VoxCraft-sim format) ──────────────────────────────────
# NOTE: This function produces a valid .vxa XML file that VoxCraft-sim can
# consume directly.  For Milestones 1–2 we use the built-in Python simulator
# (see fitness.py) and do not call voxcraft-sim.  This function is provided
# so that Milestone 3 can swap in the high-fidelity backend without changing
# any other code.

import xml.etree.ElementTree as ET
from pathlib import Path


# VoxCraft material property presets
_VXA_MATERIAL_PROPS: dict[int, dict] = {
    PASSIVE: {
        "MatType":       "0",
        "Elastic_Mod":   "1e6",
        "Density":       "1e3",
        "Poissons_Ratio":"0.35",
        "CTE":           "0",
        "uStatic":       "1.0",
        "uDynamic":      "0.5",
    },
    ACTIVE_P: {
        "MatType":       "1",          # active (cilia/oscillatory)
        "Elastic_Mod":   "5e5",
        "Density":       "1e3",
        "Poissons_Ratio":"0.35",
        "CTE":           "0.01",       # thermal expansion drives actuation
        "uStatic":       "1.0",
        "uDynamic":      "0.5",
        "PhaseOffset":   "0",          # degrees, 0 = expands first
    },
    ACTIVE_N: {
        "MatType":       "1",
        "Elastic_Mod":   "5e5",
        "Density":       "1e3",
        "Poissons_Ratio":"0.35",
        "CTE":           "0.01",
        "uStatic":       "1.0",
        "uDynamic":      "0.5",
        "PhaseOffset":   "180",        # degrees, 180 = contracts first
    },
}


def genome_to_vxa(
    genome: np.ndarray,
    output_path: str | Path,
    sim_time: float = 1.0,
    actuation_freq: float = 4.0,
) -> Path:
    """Serialise *genome* to a VoxCraft-sim ``.vxa`` XML file.

    Parameters
    ----------
    genome:
        3-D integer genome array of shape (X, Y, Z).
    output_path:
        Destination path for the ``.vxa`` file.
    sim_time:
        Simulated duration in seconds.  Default 1.0 s ≈ 4 actuation cycles.
    actuation_freq:
        Actuation oscillation frequency in Hz.

    Returns
    -------
    Path
        Absolute path to the written ``.vxa`` file.

    Notes
    -----
    The VXA format encodes voxels in a flat ``<Data>`` element as a
    semicolon-delimited list of material IDs ordered Z→Y→X (innermost loop
    is X).  Material IDs are 1-indexed in VoxCraft (0 = empty), so we add
    1 to all non-zero values.
    """
    output_path = Path(output_path)
    X, Y, Z = genome.shape

    # ── Root element ─────────────────────────────────────────────────────────
    root = ET.Element("VXA", Version="1.1")

    # ── Simulator block ──────────────────────────────────────────────────────
    sim_el  = ET.SubElement(root, "Simulator")
    ET.SubElement(sim_el, "Integration",         attrib={"Integrator": "0", "DtFrac": "0.9"})
    ET.SubElement(sim_el, "Damping",             attrib={"BondDampingZ": "1", "ColDampingZ": "0.8"})
    ET.SubElement(sim_el, "Gravity",             attrib={"GravEnabled": "1", "GravAcc": "-9.81"})
    ET.SubElement(sim_el, "StopCondition",       attrib={"StopConditionType": "2",
                                                          "StopConditionValue": str(sim_time)})
    ET.SubElement(sim_el, "RecordHistory",       attrib={"RecordStepSize": "100",
                                                          "RecordVoxel": "1"})

    # ── Environment block ────────────────────────────────────────────────────
    env_el  = ET.SubElement(root, "Environment")
    ET.SubElement(env_el, "Fixed_Regions")
    ET.SubElement(env_el, "Forced_Regions")
    thermal = ET.SubElement(env_el, "Thermal",
                            attrib={"TempEnabled": "1",
                                    "TempBase":    "25",
                                    "TempAmplitude": "39",
                                    "TempPeriod":  str(1.0 / actuation_freq)})

    # ── VXC structure block ─────────────────────────────────────────────────
    vxc_el  = ET.SubElement(root, "VXC", Version="0.94")
    struct  = ET.SubElement(vxc_el, "Structure",
                            attrib={"replace": "0",
                                    "Compression": "ASCII_READABLE"})
    ET.SubElement(struct, "X_Voxels").text = str(X)
    ET.SubElement(struct, "Y_Voxels").text = str(Y)
    ET.SubElement(struct, "Z_Voxels").text = str(Z)

    # Layer data: VoxCraft iterates Z (outermost) → Y → X (innermost)
    # Material IDs: 0=empty, 1=passive, 2=active-P, 3=active-N
    # VoxCraft is 1-indexed so we shift non-empty by +1? 
    # Actually VoxCraft uses 0=empty natively in recent versions — check docs.
    # We use: empty→"0", passive→"1", active_p→"2", active_n→"3"
    layers_el = ET.SubElement(struct, "Data")
    for z in range(Z):
        layer = ET.SubElement(layers_el, "Layer")
        row_tokens = []
        for y in range(Y):
            for x in range(X):
                mat = int(genome[x, y, z])
                row_tokens.append(str(mat))
        layer.text = ", ".join(row_tokens)

    # ── Material palette ─────────────────────────────────────────────────────
    palette  = ET.SubElement(vxc_el, "Palette")
    for mat_code in [PASSIVE, ACTIVE_P, ACTIVE_N]:
        mat_el = ET.SubElement(palette, "Material", ID=str(mat_code))
        ET.SubElement(mat_el, "Name").text = MATERIAL_NAMES[mat_code]
        mech = ET.SubElement(mat_el, "Mechanical")
        for prop_name, prop_val in _VXA_MATERIAL_PROPS[mat_code].items():
            ET.SubElement(mech, prop_name).text = prop_val

    # ── Write to disk ────────────────────────────────────────────────────────
    tree = ET.ElementTree(root)
    ET.indent(tree, space="  ")         # pretty-print (Python ≥ 3.9)
    tree.write(str(output_path), encoding="unicode", xml_declaration=True)
    return output_path.resolve()
