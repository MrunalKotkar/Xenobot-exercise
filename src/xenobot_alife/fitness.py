"""
fitness.py  (Milestone 1 — Section 5.1.2)
=========================================
Fitness functions for xenobot genome evaluation.

Two backends are provided:

1. ``evaluate_genome``  — the **primary** function required by Section 5.1.2.
   Uses our NumPy mass-spring simulator (evosoro-equivalent).  Returns the
   net CoM displacement after ``sim_steps`` integration steps as a 1-tuple,
   which is the format DEAP expects:  ``(fitness_value,)``.

2. ``scalar_fitness``  — the multi-objective cleanup fitness from the original
   starter repo.  Kept for backward compatibility with ``evolution.py``.

Why a 1-tuple?
--------------
DEAP's ``creator.FitnessMax`` requires fitness values to be tuples — one
element per objective.  For single-objective optimisation the tuple has
one element: ``(float,)``.  The EA unpacks it with ``ind.fitness.values[0]``.

Fitness landscape intuition
---------------------------
The fitness landscape over the genome space is:

* **Highly multimodal** — many local optima with very different morphologies.
* **Neutral-network-rich** — many single-voxel mutations leave fitness unchanged.
* **Epistatic** — removing one voxel can disconnect the body, dropping fitness
  to 0 regardless of other voxels.  This makes the landscape very rugged near
  the connectivity constraint boundary.
* **Low-density** — the vast majority of random genomes have fitness ≈ 0
  (either empty, or all-passive, or disconnected).
"""

from __future__ import annotations

import numpy as np

from .representation import (
    EMPTY,
    largest_connected_component,
    count_connected_components,
    genome_summary,
    ACTIVE_P,
    ACTIVE_N,
)
from .simulator import simulate_xenobot, simulate_full


# ─────────────────────────────────────────────────────────────────────────────
# Primary fitness function (Section 5.1.2)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_genome(
    genome: np.ndarray,
    sim_steps: int = 1000,
    repair: bool = True,
    penalize_disconnected: bool = True,
    freq: float = 1.0,
    amplitude: float = 0.30,
) -> tuple:
    """Evaluate a genome and return its fitness as a 1-tuple.

    This is the evosoro-equivalent fitness function described in
    Section 5.1.2.  It:

    1. Optionally repairs the genome by retaining the largest connected
       component (LCC) — the same strategy the original Xenobot paper used.
    2. Runs the mass-spring simulator for ``sim_steps`` steps.
    3. Returns the net horizontal CoM displacement as ``(fitness,)``.

    Parameters
    ----------
    genome:
        Integer NumPy array produced by ``random_genome()``.  May be 2-D
        or 3-D; 3-D genomes are simulated as their XY cross-section.
    sim_steps:
        Number of integration time steps.  Matches evosoro's ``sim_time``
        measured in steps.  1000 steps at dt=0.005 gives 5 s simulated time.
    repair:
        If True (default), apply ``largest_connected_component()`` before
        simulation.  Avoids wasting evaluations on fragmented bodies.
        If False, the genome is simulated as-is.
    penalize_disconnected:
        If True and ``repair=False`` and the genome is disconnected,
        apply a large negative penalty instead of simulating.
    freq:
        Actuation frequency (Hz) passed to the simulator.
    amplitude:
        Oscillation amplitude passed to the simulator.

    Returns
    -------
    tuple[float]
        A 1-tuple ``(displacement,)`` where displacement is the absolute
        net movement of the centre of mass in voxel units.

    Notes
    -----
    Returning a *tuple* (not a scalar) is the DEAP convention.
    Access the value inside the EA with ``ind.fitness.values[0]``.

    Examples
    --------
    >>> import numpy as np
    >>> from xenobot_alife.representation import ACTIVE_P, PASSIVE
    >>> g = np.array([[PASSIVE, ACTIVE_P, PASSIVE],
    ...               [PASSIVE, PASSIVE,  PASSIVE]], dtype=np.int8)
    >>> fitness, = evaluate_genome(g, sim_steps=300)
    >>> isinstance(fitness, float)
    True
    """
    # ── Step 0: handle degenerate inputs ─────────────────────────────────────
    if genome is None or genome.size == 0:
        return (0.0,)

    # ── Step 1: connectivity repair ───────────────────────────────────────────
    if repair:
        genome = largest_connected_component(genome)
    elif penalize_disconnected:
        if count_connected_components(genome) > 1:
            return (-100.0,)

    # ── Step 2: check for empty genome ────────────────────────────────────────
    if (genome == EMPTY).all():
        return (0.0,)

    # ── Step 3: skip all-passive genomes (no actuators = no locomotion) ───────
    has_active = bool(((genome == ACTIVE_P) | (genome == ACTIVE_N)).any())
    if not has_active:
        return (0.0,)

    # ── Step 4: simulate ─────────────────────────────────────────────────────
    displacement = simulate_xenobot(
        genome,
        sim_steps=sim_steps,
        freq=freq,
        amplitude=amplitude,
    )

    # Absolute displacement: reward movement regardless of direction.
    # Use signed displacement if you want to evolve directional motion.
    return (float(abs(displacement)),)


# ─────────────────────────────────────────────────────────────────────────────
# Detailed evaluation (for notebooks and diagnostics)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_genome_detailed(
    genome: np.ndarray,
    sim_steps: int = 1000,
    repair: bool = True,
    freq: float = 1.0,
    amplitude: float = 0.30,
) -> dict:
    """Like ``evaluate_genome`` but returns a full metrics dictionary.

    Returns
    -------
    dict with keys:
        ``fitness``, ``displacement_x``, ``displacement_abs``,
        ``trajectory``, ``n_nodes``, ``n_springs``,
        ``is_connected``, ``n_active_voxels``,
        ``genome_summary``, ``repaired``.
    """
    repaired_flag = False
    if repair:
        repaired_genome = largest_connected_component(genome)
        repaired_flag   = not np.array_equal(repaired_genome, genome)
        genome          = repaired_genome

    summary  = genome_summary(genome)
    has_active = summary["n_active_p"] + summary["n_active_n"] > 0

    if (genome == EMPTY).all() or not has_active:
        return {
            "fitness":          0.0,
            "displacement_x":   0.0,
            "displacement_abs": 0.0,
            "trajectory":       np.zeros((sim_steps, 2)),
            "n_nodes":          0,
            "n_springs":        0,
            "is_connected":     True,
            "n_active_voxels":  0,
            "genome_summary":   summary,
            "repaired":         repaired_flag,
        }

    sim = simulate_full(genome, sim_steps=sim_steps, freq=freq, amplitude=amplitude)

    return {
        "fitness":          float(abs(sim["displacement_x"])),
        "displacement_x":   sim["displacement_x"],
        "displacement_abs": sim["displacement_abs"],
        "trajectory":       sim["trajectory"],
        "n_nodes":          sim["n_nodes"],
        "n_springs":        sim["n_springs"],
        "is_connected":     sim["is_connected"],
        "n_active_voxels":  sim["n_active_voxels"],
        "genome_summary":   summary,
        "repaired":         repaired_flag,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Original cleanup-world fitness (backward compat with evolution.py)
# ─────────────────────────────────────────────────────────────────────────────

def scalar_fitness(metrics: dict) -> float:
    """Multi-objective scalar fitness for the 2-D debris-cleanup environment.

    This is the original fitness from the starter repo's ``evolution.py``.
    It combines four signals into a single scalar:

    ==================  ======  =========================================
    Signal              Weight  Meaning
    ==================  ======  =========================================
    collected           +10.0   Debris particles collected
    energy               −0.5   Actuator energy expenditure
    mass                 −0.2   Body size (penalises heavy robots)
    connectivity_bonus  ±5/−10  +5 if body connected, −10 if not
    ==================  ======  =========================================

    Parameters
    ----------
    metrics:
        Dictionary returned by ``CleanupEnv.evaluate()``.

    Returns
    -------
    float
        Scalar fitness value (higher is better).
    """
    connectivity_bonus = 5.0 if metrics.get("connected") else -10.0
    return (
        10.0 * metrics["collected"]
        - 0.5 * metrics["energy"]
        - 0.2 * metrics["mass"]
        + connectivity_bonus
    )
