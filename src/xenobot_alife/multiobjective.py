"""
multiobjective.py
=================
Milestone 4 (Section 5.4.1): NSGA-II multi-objective evolutionary algorithm.

Simultaneously optimises two objectives:
  - Objective 1 (+1.0): **Maximise** locomotion distance (CoM displacement)
  - Objective 2 (−1.0): **Minimise** voxel count (material efficiency proxy)

The Pareto front trades off locomotion ability against body compactness.

Key public API
--------------
creator.FitnessMO        — 2-objective DEAP fitness type (weights +1, −1)
creator.IndividualMO     — np.ndarray individual with FitnessMO fitness
evaluate_mo              — evaluates (distance, n_voxels) for a genome
build_toolbox_mo         — returns a DEAP Toolbox for NSGA-II
run_nsga2                — runs NSGA-II, returns (pop, pareto_front, logbook)
hypervolume_2d           — computes 2-D hypervolume indicator
knee_point               — finds the knee-point on the Pareto front
random_search_mo         — random-search baseline for hypervolume comparison
"""

from __future__ import annotations

import random as _random
import numpy as np
from deap import base, creator, tools, algorithms

from .representation import (
    EMPTY, PASSIVE, ACTIVE_P, ACTIVE_N, N_MATERIALS,
    random_genome, largest_connected_component,
    genome_summary,
)
from .fitness import evaluate_genome
from .ea import (
    make_individual,
    mutate_random_flip, mutate_block, mutate_grow_shrink,
    cx_uniform_voxel, cx_one_point_slice,
    diversity,
    GRID_SIZE, DENSITY, SIM_STEPS,
)

# ── DEAP type registration (idempotent) ────────────────────────────────────────
if not hasattr(creator, "FitnessMO"):
    creator.create("FitnessMO", base.Fitness, weights=(1.0, -1.0))
if not hasattr(creator, "IndividualMO"):
    creator.create("IndividualMO", np.ndarray, fitness=creator.FitnessMO)


# ─────────────────────────────────────────────────────────────────────────────
# Individual factory
# ─────────────────────────────────────────────────────────────────────────────

def make_individual_mo(
    grid: tuple = GRID_SIZE,
    density: float = DENSITY,
    rng: np.random.Generator | None = None,
) -> "creator.IndividualMO":
    """Return a random IndividualMO (genome wrapped in NSGA-II type)."""
    g = random_genome(grid, density=density, rng=rng)
    return creator.IndividualMO(g.copy())


# ─────────────────────────────────────────────────────────────────────────────
# Multi-objective fitness evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate_mo(
    genome,
    sim_steps: int = SIM_STEPS,
) -> tuple[float, float]:
    """Evaluate genome for NSGA-II and return ``(distance, n_voxels)``.

    Parameters
    ----------
    genome    : numpy genome array (2-D or 3-D).
    sim_steps : simulation steps for the mass-spring backend.

    Returns
    -------
    ``(distance, n_voxels)`` — a 2-tuple matching the DEAP FitnessMO convention.
    Higher distance is better (weight=+1); lower voxels is better (weight=−1).
    """
    genome    = np.asarray(genome)
    genome    = largest_connected_component(genome)
    distance, = evaluate_genome(genome, sim_steps=sim_steps, repair=False)
    n_voxels  = float((genome != EMPTY).sum())
    return float(distance), n_voxels


# ─────────────────────────────────────────────────────────────────────────────
# Toolbox factory
# ─────────────────────────────────────────────────────────────────────────────

def build_toolbox_mo(
    grid: tuple = GRID_SIZE,
    density: float = DENSITY,
    sim_steps: int = SIM_STEPS,
    mutate_fn=None,
    mate_fn=None,
) -> base.Toolbox:
    """Return a DEAP Toolbox configured for NSGA-II.

    All registered operators return ``creator.IndividualMO`` objects so that
    the 2-objective fitness type is preserved through the evolutionary loop.

    Parameters
    ----------
    grid, density, sim_steps : genome shape, initial density, eval steps.
    mutate_fn : mutation operator (default ``mutate_random_flip``).
    mate_fn   : crossover operator (default ``cx_uniform_voxel``).
    """
    tb = base.Toolbox()
    tb.register("individual", make_individual_mo, grid=grid, density=density)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register(
        "evaluate",
        lambda ind: evaluate_mo(np.asarray(ind), sim_steps=sim_steps),
    )

    # Wrappers: operators from ea.py return creator.Individual — we rewrap as MO
    def _mate(ind1, ind2, **kw):
        c1, c2 = (mate_fn or cx_uniform_voxel)(ind1, ind2, **kw)
        return creator.IndividualMO(np.asarray(c1).copy()), \
               creator.IndividualMO(np.asarray(c2).copy())

    def _mutate(ind, **kw):
        child, = (mutate_fn or mutate_random_flip)(ind, **kw)
        return (creator.IndividualMO(np.asarray(child).copy()),)

    tb.register("mate",   _mate)
    tb.register("mutate", _mutate)
    tb.register("select", tools.selNSGA2)
    tb.register("clone",
                lambda ind: creator.IndividualMO(np.asarray(ind).copy()))
    return tb


# ─────────────────────────────────────────────────────────────────────────────
# NSGA-II runner
# ─────────────────────────────────────────────────────────────────────────────

def run_nsga2(
    toolbox: base.Toolbox,
    mu: int = 60,
    lambda_: int = 60,
    cxpb: float = 0.7,
    mutpb: float = 0.3,
    ngen: int = 100,
    seed: int | None = None,
    verbose: bool = True,
) -> tuple:
    """Run NSGA-II and return ``(population, pareto_front, logbook)``.

    NSGA-II uses crowded-comparison selection (``tools.selNSGA2``) which ranks
    individuals by Pareto front level and then by crowding distance within each
    front.  Offspring are generated with ``varOr`` (each offspring is produced
    by crossover, mutation, or cloning with the given probabilities).

    Parameters
    ----------
    toolbox    : NSGA-II toolbox from ``build_toolbox_mo``.
    mu         : parent population size.
    lambda_    : offspring generated per generation.
    cxpb       : crossover probability in varOr.
    mutpb      : mutation probability in varOr (cxpb + mutpb ≤ 1.0).
    ngen       : number of generations.
    seed       : integer seed for reproducibility.
    verbose    : print progress every 20 generations.

    Returns
    -------
    (population, pareto_front, logbook)
        population   : final NSGA-II population (mu individuals)
        pareto_front : list of non-dominated individuals from the final pop
        logbook      : DEAP Logbook with per-generation summaries
    """
    if seed is not None:
        _random.seed(seed)
        np.random.seed(seed)

    log = tools.Logbook()
    log.header = ["gen", "nevals", "max_dist", "mean_dist", "min_voxels", "mean_voxels"]

    # ── Initial population ───────────────────────────────────────────────────
    pop   = toolbox.population(n=mu)
    fits  = list(map(toolbox.evaluate, pop))
    for ind, fit in zip(pop, fits):
        ind.fitness.values = fit

    # NSGA-II requires an initial sorting pass
    pop   = toolbox.select(pop, mu)

    dists  = [ind.fitness.values[0] for ind in pop]
    voxels = [ind.fitness.values[1] for ind in pop]
    log.record(gen=0, nevals=len(pop),
               max_dist=max(dists),  mean_dist=float(np.mean(dists)),
               min_voxels=min(voxels), mean_voxels=float(np.mean(voxels)))
    if verbose:
        print(log.stream)

    # ── Generational loop ────────────────────────────────────────────────────
    for gen in range(1, ngen + 1):
        offspring = algorithms.varOr(pop, toolbox, lambda_, cxpb, mutpb)
        invalid   = [ind for ind in offspring if not ind.fitness.valid]
        fits      = list(map(toolbox.evaluate, invalid))
        for ind, fit in zip(invalid, fits):
            ind.fitness.values = fit

        pop    = toolbox.select(pop + offspring, mu)
        dists  = [ind.fitness.values[0] for ind in pop]
        voxels = [ind.fitness.values[1] for ind in pop]
        log.record(gen=gen, nevals=len(invalid),
                   max_dist=max(dists),  mean_dist=float(np.mean(dists)),
                   min_voxels=min(voxels), mean_voxels=float(np.mean(voxels)))

        if verbose and gen % 20 == 0:
            print(f"  gen {gen:4d} | max_dist={max(dists):.4f} | "
                  f"min_voxels={min(voxels):.0f} | mean_voxels={np.mean(voxels):.1f}")

    # ── Extract Pareto front ──────────────────────────────────────────────────
    pareto_front = tools.sortNondominated(pop, len(pop), first_front_only=True)[0]
    pareto_front.sort(key=lambda ind: -ind.fitness.values[0])

    return pop, pareto_front, log


# ─────────────────────────────────────────────────────────────────────────────
# Hypervolume indicator (2-D)
# ─────────────────────────────────────────────────────────────────────────────

def hypervolume_2d(
    dist_voxels: list[tuple[float, float]],
    ref_dist: float = 0.0,
    ref_voxels: float | None = None,
) -> float:
    """Compute the 2-D hypervolume indicator for a (distance, voxels) Pareto front.

    Converts the mixed (max d, min v) problem to a pure-maximisation problem
    by mapping voxels → ref_voxels − voxels, then computes the area dominated
    by the front relative to the origin using a single-pass sweep algorithm.

    Parameters
    ----------
    dist_voxels : list of (distance, n_voxels) tuples.
    ref_dist    : reference for the distance axis (default 0.0; all solutions
                  must have distance > ref_dist for a non-zero contribution).
    ref_voxels  : reference for the voxel axis (default GRID_SIZE total voxels).
                  All solutions must have n_voxels < ref_voxels.

    Returns
    -------
    float — hypervolume (area) dominated by the input set w.r.t. the reference.
    """
    if ref_voxels is None:
        ref_voxels = float(np.prod(GRID_SIZE))

    # Convert to (max d, max y2=ref_voxels−v) with reference (0, 0)
    converted = [
        (d, ref_voxels - v)
        for d, v in dist_voxels
        if d > ref_dist and v < ref_voxels
    ]
    if not converted:
        return 0.0

    # Extract Pareto-optimal subset of converted points (max d, max y2)
    converted.sort(key=lambda x: x[0])  # ascending by d
    front: list[tuple[float, float]] = []
    max_y2 = float("-inf")
    for d, y2 in converted:
        if y2 > max_y2:
            front.append((d, y2))
            max_y2 = y2

    # Sweep from right to left (descending d) accumulating L-shaped strips
    front.sort(key=lambda x: -x[0])  # descending by d
    hv       = 0.0
    prev_y2  = 0.0
    for d, y2 in front:
        if y2 > prev_y2:
            hv      += d * (y2 - prev_y2)
            prev_y2  = y2
    return hv


# ─────────────────────────────────────────────────────────────────────────────
# Knee-point identification
# ─────────────────────────────────────────────────────────────────────────────

def knee_point(
    pareto_front: list,
    method: str = "utopia",
) -> int:
    """Return the index of the knee-point on the Pareto front.

    The knee-point is the Pareto-optimal solution that offers the best
    balanced tradeoff between the two objectives.

    Parameters
    ----------
    pareto_front : list of DEAP Individuals with 2-objective fitness, OR
                   list of (distance, n_voxels) tuples.
    method       : ``'utopia'`` — minimum normalised Euclidean distance to the
                   utopia point (max_d, min_v);  ``'balanced'`` — maximum of
                   (d_norm + (1 − v_norm)).

    Returns
    -------
    int — index into *pareto_front* of the knee-point individual.
    """
    if hasattr(pareto_front[0], "fitness"):
        pts = [ind.fitness.values for ind in pareto_front]
    else:
        pts = list(pareto_front)

    dists  = np.array([p[0] for p in pts], dtype=float)
    voxels = np.array([p[1] for p in pts], dtype=float)

    # Normalise to [0, 1]
    d_range = dists.max()  - dists.min()
    v_range = voxels.max() - voxels.min()
    d_norm  = (dists  - dists.min())  / max(d_range, 1e-9)
    v_norm  = (voxels - voxels.min()) / max(v_range, 1e-9)

    if method == "utopia":
        # Utopia = (1, 0) in normalised space — closest point to perfect solution
        dist_to_utopia = np.sqrt((d_norm - 1.0) ** 2 + v_norm ** 2)
        return int(np.argmin(dist_to_utopia))
    else:  # balanced
        return int(np.argmax(d_norm + (1.0 - v_norm)))


# ─────────────────────────────────────────────────────────────────────────────
# Random-search baseline (for hypervolume comparison)
# ─────────────────────────────────────────────────────────────────────────────

def random_search_mo(
    n_evals: int,
    grid: tuple = GRID_SIZE,
    density: float = DENSITY,
    sim_steps: int = 100,
    seed: int | None = None,
) -> list[tuple[float, float]]:
    """Evaluate *n_evals* random genomes for the MO objectives and return all results.

    Used as a baseline: collect all (distance, n_voxels) pairs.  The caller can
    then extract the Pareto front and compute the hypervolume.

    Parameters
    ----------
    n_evals   : number of random genomes to evaluate.
    sim_steps : simulation steps (use a smaller value than the NSGA-II run to keep
                total evaluation budget comparable in wall-clock time).

    Returns
    -------
    list of (distance, n_voxels) 2-tuples.
    """
    rng = np.random.default_rng(seed if seed is not None else 1)
    results = []
    for _ in range(n_evals):
        g = random_genome(grid, density=density, rng=rng)
        g = largest_connected_component(g)
        d, v = evaluate_mo(g, sim_steps=sim_steps)
        results.append((d, v))
    return results


def pareto_front_from_samples(
    dist_voxels: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Extract the Pareto front from a list of (distance, n_voxels) pairs.

    A solution (d, v) is Pareto-optimal (non-dominated) iff there is no other
    solution (d', v') with d' ≥ d AND v' ≤ v (with at least one strict).

    Parameters
    ----------
    dist_voxels : list of (distance, n_voxels) tuples.

    Returns
    -------
    list of non-dominated (distance, n_voxels) tuples, sorted by distance desc.
    """
    sorted_pts = sorted(dist_voxels, key=lambda x: -x[0])  # desc by d
    front: list[tuple[float, float]] = []
    min_v = float("inf")
    for d, v in sorted_pts:
        if v < min_v:
            front.append((d, v))
            min_v = v
    return front


# ─────────────────────────────────────────────────────────────────────────────
# Morphological descriptors
# ─────────────────────────────────────────────────────────────────────────────

def active_to_passive_ratio(genome: np.ndarray) -> float:
    """Fraction of filled voxels that are active (ACTIVE_P or ACTIVE_N)."""
    g       = np.asarray(genome)
    n_act   = int(((g == ACTIVE_P) | (g == ACTIVE_N)).sum())
    n_pas   = int((g == PASSIVE).sum())
    return n_act / max(n_pas + n_act, 1)


def com_height(genome: np.ndarray) -> float:
    """Mean Z-coordinate of non-empty voxels (proxy for centre-of-mass height).

    In the 6×6×6 grid, Z ∈ [0, 5].  A value of 0 means the body is flat on the
    ground; 5 means the body is concentrated at the top.
    """
    g         = np.asarray(genome)
    positions = np.argwhere(g != EMPTY)
    if len(positions) == 0:
        return 0.0
    return float(positions[:, 2].mean()) if g.ndim == 3 else 0.0


def body_symmetry(genome: np.ndarray) -> float:
    """Fraction of voxels that are mirrored about the X=N/2 plane.

    A value of 1.0 means perfect bilateral symmetry; 0.0 means no symmetry.
    """
    g = np.asarray(genome)
    if g.ndim == 2:
        g = g[:, :, np.newaxis]
    flipped = g[::-1, :, :]  # flip X axis
    return float((g == flipped).mean())
