"""
ea.py
=====
DEAP-based evolutionary algorithm for Milestone 2 (Section 5.2).

Provides
--------
- ``creator.FitnessMax`` / ``creator.Individual``  — DEAP genome & fitness types
- ``make_individual``                               — factory for random genomes
- ``mutate_random_flip``                            — voxel-flip mutation
- ``mutate_block``                                  — block-replacement mutation
- ``mutate_grow_shrink``                            — surface grow/shrink mutation
- ``cx_uniform_voxel``                              — uniform crossover
- ``cx_one_point_slice``                            — single-plane slice crossover
- ``diversity``                                     — mean pairwise Hamming distance
- ``build_toolbox``                                 — configurable DEAP Toolbox factory
- ``build_stats``                                   — DEAP Statistics factory
- ``run_evolution``                                 — (μ+λ) EA runner with per-gen logging
- ``neutral_network_size``                          — empirical neutral-network analysis
"""

from __future__ import annotations

import random
import numpy as np
from scipy.ndimage import binary_dilation, binary_erosion
from deap import base, creator, tools, algorithms

from .representation import (
    EMPTY, PASSIVE, ACTIVE_P, ACTIVE_N, N_MATERIALS,
    random_genome, largest_connected_component,
)
from .fitness import evaluate_genome

# ── Default EA parameters ─────────────────────────────────────────────────────
GRID_SIZE = (6, 6, 6)
DENSITY   = 0.4
SIM_STEPS = 200

# ── DEAP type registration (idempotent — safe to re-import in notebooks) ──────
if not hasattr(creator, "FitnessMax"):
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if not hasattr(creator, "Individual"):
    creator.create("Individual", np.ndarray, fitness=creator.FitnessMax)


# ─────────────────────────────────────────────────────────────────────────────
# Individual factory
# ─────────────────────────────────────────────────────────────────────────────

def make_individual(
    grid: tuple = GRID_SIZE,
    density: float = DENSITY,
    rng: np.random.Generator | None = None,
) -> "creator.Individual":
    """Return a random Individual (numpy genome wrapped in DEAP Individual)."""
    g = random_genome(grid, density=density, rng=rng)
    return creator.Individual(g.copy())


# ─────────────────────────────────────────────────────────────────────────────
# Mutation operators
# ─────────────────────────────────────────────────────────────────────────────

def mutate_random_flip(
    individual,
    flip_prob: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple:
    """Flip each voxel to a random material independently with probability *flip_prob*.

    This is the simplest and most common mutation in direct-encoding EAs.  At
    ``flip_prob=0.05`` roughly 5% of a 6×6×6 = 216-cell genome is randomised per
    call, corresponding to ~11 voxels.

    Parameters
    ----------
    individual : DEAP Individual (numpy genome)
    flip_prob  : per-voxel flip probability.
    rng        : numpy Generator; a fresh one is created if None.

    Returns
    -------
    tuple containing one new Individual (DEAP convention).
    """
    if rng is None:
        rng = np.random.default_rng()
    child = creator.Individual(np.asarray(individual).copy())
    mask = rng.random(child.shape) < flip_prob
    if mask.any():
        child[mask] = rng.integers(0, N_MATERIALS, size=int(mask.sum()),
                                   dtype=np.int8)
    return (child,)


def mutate_block(
    individual,
    block_size: int = 2,
    rng: np.random.Generator | None = None,
) -> tuple:
    """Replace a random contiguous block of voxels with new random materials.

    A random start position is chosen; a ``block_size^D`` sub-volume (where D
    is the genome dimensionality) is then filled with uniformly random material
    codes.  This operator explores larger structural changes than random flip,
    at the cost of higher destructiveness.

    Parameters
    ----------
    individual : DEAP Individual (numpy genome)
    block_size : side-length of the block cube/square.
    rng        : numpy Generator.

    Returns
    -------
    tuple containing one new Individual.
    """
    if rng is None:
        rng = np.random.default_rng()
    child = creator.Individual(np.asarray(individual).copy())
    shape = child.shape
    starts = [
        int(rng.integers(0, max(1, s - block_size + 1)))
        for s in shape
    ]
    slices = tuple(
        slice(s, min(s + block_size, shape[i]))
        for i, s in enumerate(starts)
    )
    block_shape = tuple(sl.stop - sl.start for sl in slices)
    child[slices] = rng.integers(0, N_MATERIALS, size=block_shape,
                                  dtype=np.int8)
    return (child,)


def mutate_grow_shrink(
    individual,
    prob_grow: float = 0.4,
    prob_shrink: float = 0.4,
    rng: np.random.Generator | None = None,
) -> tuple:
    """Add or remove single voxels at the body surface via morphological ops.

    *Grow*: dilate the current occupancy mask, pick one empty cell adjacent to
    the body, fill it with a random non-empty material.

    *Shrink*: erode the current occupancy mask, pick one surface (boundary)
    cell, set it to EMPTY.

    Both operations may occur in the same call (independently gated by
    ``prob_grow`` and ``prob_shrink``).  This operator preserves the body's
    overall shape better than random flip, making it biologically motivated —
    cell division (grow) and apoptosis (shrink).

    Parameters
    ----------
    individual  : DEAP Individual (numpy genome)
    prob_grow   : probability of adding one surface voxel.
    prob_shrink : probability of removing one surface voxel.
    rng         : numpy Generator.

    Returns
    -------
    tuple containing one new Individual.
    """
    if rng is None:
        rng = np.random.default_rng()
    child    = creator.Individual(np.asarray(individual).copy())
    occupied = (child != EMPTY)

    # ── Grow ─────────────────────────────────────────────────────────────────
    if rng.random() < prob_grow and occupied.any():
        dilated    = binary_dilation(occupied)
        candidates = np.argwhere(dilated & ~occupied)
        if len(candidates) > 0:
            pos = candidates[int(rng.integers(len(candidates)))]
            mat = int(rng.choice([PASSIVE, ACTIVE_P, ACTIVE_N]))
            child[tuple(pos)] = mat

    # ── Shrink ───────────────────────────────────────────────────────────────
    if rng.random() < prob_shrink and occupied.any():
        eroded     = binary_erosion(occupied)
        candidates = np.argwhere(occupied & ~eroded)
        if len(candidates) > 0:
            pos = candidates[int(rng.integers(len(candidates)))]
            child[tuple(pos)] = EMPTY

    return (child,)


# ─────────────────────────────────────────────────────────────────────────────
# Crossover operators
# ─────────────────────────────────────────────────────────────────────────────

def cx_uniform_voxel(
    ind1,
    ind2,
    indpb: float = 0.5,
    rng: np.random.Generator | None = None,
) -> tuple:
    """Uniform crossover: swap each voxel independently with probability *indpb*.

    At ``indpb=0.5`` each child receives a random half of each parent's genome,
    maximising mixing.  This is the highest-diversity crossover operator and
    tends to disrupt any local spatial structure present in the parents.

    Parameters
    ----------
    ind1, ind2 : DEAP Individuals (must have the same shape).
    indpb      : per-voxel swap probability.
    rng        : numpy Generator.

    Returns
    -------
    tuple of two new Individuals.
    """
    if rng is None:
        rng = np.random.default_rng()
    a1 = np.asarray(ind1).copy()
    a2 = np.asarray(ind2).copy()
    mask = rng.random(a1.shape) < indpb
    tmp          = a1[mask].copy()
    a1[mask]     = a2[mask]
    a2[mask]     = tmp
    return creator.Individual(a1), creator.Individual(a2)


def cx_one_point_slice(
    ind1,
    ind2,
    rng: np.random.Generator | None = None,
) -> tuple:
    """Slice crossover: swap a single axis-aligned hyperplane between the parents.

    For 3-D genomes a random axis and a random index along that axis are chosen;
    the entire 2-D slice at that position is swapped between the two parents.
    This preserves spatial blocks on either side of the cut-plane, making it
    less disruptive than uniform crossover while still enabling genetic mixing.

    Parameters
    ----------
    ind1, ind2 : DEAP Individuals (must have the same shape).
    rng        : numpy Generator.

    Returns
    -------
    tuple of two new Individuals.
    """
    if rng is None:
        rng = np.random.default_rng()
    a1   = np.asarray(ind1).copy()
    a2   = np.asarray(ind2).copy()
    axis = int(rng.integers(a1.ndim))
    idx  = int(rng.integers(a1.shape[axis]))
    sl   = [slice(None)] * a1.ndim
    sl[axis] = idx
    sl   = tuple(sl)
    tmp      = a1[sl].copy()
    a1[sl]   = a2[sl]
    a2[sl]   = tmp
    return creator.Individual(a1), creator.Individual(a2)


# ─────────────────────────────────────────────────────────────────────────────
# Diversity metric
# ─────────────────────────────────────────────────────────────────────────────

def diversity(population: list) -> float:
    """Mean pairwise Hamming distance across the population, in [0, 1].

    Hamming distance between two genomes = fraction of voxels that differ.
    Returns 0.0 for populations of size ≤ 1.

    Implementation: O(n²·d) time, O(n·d) memory where n = pop size, d = genome size.
    For n=50 and d=216 this is ~1225 pair comparisons × 216 floats ≈ negligible.
    """
    n = len(population)
    if n <= 1:
        return 0.0
    flat    = np.array([np.asarray(ind).flatten() for ind in population],
                        dtype=np.int8)
    total   = 0.0
    n_pairs = 0
    for i in range(n):
        diffs    = (flat[i] != flat[i + 1:]).mean(axis=1)
        total   += float(diffs.sum())
        n_pairs += len(diffs)
    return total / n_pairs if n_pairs > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Toolbox factory
# ─────────────────────────────────────────────────────────────────────────────

def build_toolbox(
    grid: tuple = GRID_SIZE,
    density: float = DENSITY,
    sim_steps: int = SIM_STEPS,
    mutate_fn=None,
    mate_fn=None,
    tournsize: int = 3,
) -> base.Toolbox:
    """Return a fully configured DEAP Toolbox.

    Parameters
    ----------
    grid       : genome shape (X, Y, Z).
    density    : initial genome density for random individuals.
    sim_steps  : simulation steps passed to ``evaluate_genome``.
    mutate_fn  : mutation operator (defaults to ``mutate_random_flip``).
    mate_fn    : crossover operator (defaults to ``cx_uniform_voxel``).
    tournsize  : tournament selection size.
    """
    tb = base.Toolbox()
    tb.register("individual", make_individual, grid=grid, density=density)
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register(
        "evaluate",
        lambda ind: evaluate_genome(np.asarray(ind), sim_steps=sim_steps),
    )
    tb.register("mate",   mate_fn   if mate_fn   is not None else cx_uniform_voxel)
    tb.register("mutate", mutate_fn if mutate_fn is not None else mutate_random_flip)
    tb.register("select", tools.selTournament, tournsize=tournsize)
    # Fast clone: avoid deepcopy overhead by explicitly copying the numpy array
    tb.register("clone",
                lambda ind: creator.Individual(np.asarray(ind).copy()))
    return tb


# ─────────────────────────────────────────────────────────────────────────────
# Statistics factory
# ─────────────────────────────────────────────────────────────────────────────

def build_stats() -> tools.Statistics:
    """Return a DEAP Statistics object tracking per-generation fitness."""
    s = tools.Statistics(key=lambda ind: ind.fitness.values[0])
    s.register("max",  np.max)
    s.register("mean", np.mean)
    s.register("std",  np.std)
    s.register("min",  np.min)
    return s


# ─────────────────────────────────────────────────────────────────────────────
# Main EA runner
# ─────────────────────────────────────────────────────────────────────────────

def run_evolution(
    toolbox: base.Toolbox,
    mu: int = 30,
    lambda_: int = 60,
    cxpb: float = 0.5,
    mutpb: float = 0.3,
    ngen: int = 100,
    hof_size: int = 10,
    seed: int | None = None,
    verbose: bool = True,
) -> tuple:
    """Run a (μ+λ) evolutionary algorithm for *ngen* generations.

    Uses DEAP's ``varOr`` variation strategy: each of the ``lambda_`` offspring
    is produced by crossover (prob ``cxpb``), mutation (prob ``mutpb``), or
    cloning (prob ``1 - cxpb - mutpb``).  Requires ``cxpb + mutpb ≤ 1``.

    Parameters
    ----------
    toolbox  : pre-configured DEAP Toolbox (from ``build_toolbox``).
    mu       : parent population size.
    lambda_  : offspring produced per generation.
    cxpb     : crossover probability in varOr.
    mutpb    : mutation probability in varOr.
    ngen     : number of generations.
    hof_size : HallOfFame capacity.
    seed     : integer seed for reproducibility (seeds both ``random`` and ``np.random``).
    verbose  : print progress every 10 generations.

    Returns
    -------
    (population, hof, logbook, div_log)
    population : final population list
    hof        : HallOfFame with the best *hof_size* individuals ever seen
    logbook    : DEAP Logbook with one record per generation
    div_log    : list[float] — diversity value at each generation (including gen 0)
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    stats = build_stats()
    hof   = tools.HallOfFame(hof_size, similar=np.array_equal)
    log   = tools.Logbook()
    log.header = ["gen", "nevals", "max", "mean", "std", "min", "diversity"]

    # ── Generation 0: evaluate initial population ────────────────────────────
    pop   = toolbox.population(n=mu)
    fits  = list(map(toolbox.evaluate, pop))
    for ind, fit in zip(pop, fits):
        ind.fitness.values = fit
    hof.update(pop)

    record = stats.compile(pop)
    div_v  = diversity(pop)
    log.record(gen=0, nevals=len(pop), diversity=div_v, **record)
    if verbose:
        print(log.stream)

    div_log = [div_v]

    # ── Generational loop ────────────────────────────────────────────────────
    for gen in range(1, ngen + 1):
        offspring = algorithms.varOr(pop, toolbox, lambda_, cxpb, mutpb)

        # Evaluate only offspring with invalid (stale) fitness
        invalid  = [ind for ind in offspring if not ind.fitness.valid]
        fits     = list(map(toolbox.evaluate, invalid))
        for ind, fit in zip(invalid, fits):
            ind.fitness.values = fit

        hof.update(offspring)
        pop = toolbox.select(pop + offspring, mu)

        record = stats.compile(pop)
        div_v  = diversity(pop)
        log.record(gen=gen, nevals=len(invalid), diversity=div_v, **record)
        div_log.append(div_v)

        if verbose and gen % 10 == 0:
            print(f"  gen {gen:4d} | max={record['max']:.4f}  "
                  f"mean={record['mean']:.4f}  div={div_v:.3f}")

    return pop, hof, log, div_log


# ─────────────────────────────────────────────────────────────────────────────
# Neutral-network analysis
# ─────────────────────────────────────────────────────────────────────────────

def neutral_network_size(
    genome: np.ndarray,
    parent_fitness: float,
    tolerance: float = 0.02,
    sim_steps: int = 100,
) -> tuple:
    """Count single-voxel mutations that preserve fitness within *tolerance*.

    For each cell in *genome*, this function tries all ``N_MATERIALS - 1``
    alternative materials and evaluates the resulting genome.  A mutation is
    classified as *neutral* if

        |fit_mutant - fit_parent| ≤ tolerance × max(fit_parent, 1e-6)

    This gives an empirical estimate of the neutral network size (number of
    single-step neutral neighbours) for the given genome.

    Parameters
    ----------
    genome          : base genome to analyse.
    parent_fitness  : fitness of the base genome (pre-computed for efficiency).
    tolerance       : relative fitness tolerance for neutrality (default 2%).
    sim_steps       : simulation steps for mutant evaluation (100 is fast and
                      sufficient for relative ranking purposes).

    Returns
    -------
    (n_neutral, n_total, neutral_fraction)
        n_neutral          — number of neutral single-voxel mutations
        n_total            — total number of single-voxel mutations tried
        neutral_fraction   — n_neutral / n_total
    """
    g         = np.asarray(genome).copy()
    threshold = tolerance * max(float(parent_fitness), 1e-6)
    n_neutral = 0
    n_total   = 0

    for idx in np.ndindex(*g.shape):
        orig = int(g[idx])
        for new_val in range(N_MATERIALS):
            if new_val == orig:
                continue
            g[idx] = new_val
            fit, = evaluate_genome(g, sim_steps=sim_steps, repair=True)
            n_total += 1
            if abs(fit - parent_fitness) <= threshold:
                n_neutral += 1
            g[idx] = orig  # revert

    neutral_frac = n_neutral / n_total if n_total > 0 else 0.0
    return n_neutral, n_total, neutral_frac


# ─────────────────────────────────────────────────────────────────────────────
# Milestone 3: Ablation study helpers
# ─────────────────────────────────────────────────────────────────────────────

def make_passive_only_individual(
    grid: tuple = GRID_SIZE,
    density: float = DENSITY,
    rng: np.random.Generator | None = None,
) -> "creator.Individual":
    """Return a random Individual using only EMPTY and PASSIVE materials.

    Used for the ``Single Material`` ablation condition to verify that active
    voxels are necessary for locomotion.
    """
    if rng is None:
        rng = np.random.default_rng()
    g = (rng.random(grid) < density).astype(np.int8)  # 0 or 1 (EMPTY/PASSIVE)
    return creator.Individual(g.copy())


def mutate_passive_only(
    individual,
    flip_prob: float = 0.05,
    rng: np.random.Generator | None = None,
) -> tuple:
    """Mutation constrained to {EMPTY, PASSIVE} — for Single-Material ablation."""
    if rng is None:
        rng = np.random.default_rng()
    child = creator.Individual(np.asarray(individual).copy())
    mask  = rng.random(child.shape) < flip_prob
    if mask.any():
        child[mask] = rng.integers(0, 2, size=int(mask.sum()), dtype=np.int8)
    return (child,)


def build_ablation_toolbox(
    condition: str,
    grid: tuple = GRID_SIZE,
    density: float = DENSITY,
    sim_steps: int = 100,
) -> base.Toolbox:
    """Return a toolbox configured for a specific ablation condition.

    Parameters
    ----------
    condition : one of
        ``'full_ea'``, ``'no_crossover'``, ``'no_connectivity'``,
        ``'random_selection'``, ``'single_material'``, ``'no_mutation'``
    grid, density, sim_steps : passed to ``build_toolbox``.

    Returns
    -------
    base.Toolbox — configured for the named ablation condition.
    """
    if condition == "single_material":
        # Use passive-only genome factory and mutation
        tb = base.Toolbox()
        tb.register("individual", make_passive_only_individual,
                    grid=grid, density=density)
        tb.register("population", tools.initRepeat, list, tb.individual)
        tb.register("evaluate",
                    lambda ind: evaluate_genome(np.asarray(ind), sim_steps=sim_steps))
        tb.register("mate",   cx_uniform_voxel)
        tb.register("mutate", mutate_passive_only)
        tb.register("select", tools.selTournament, tournsize=3)
        tb.register("clone",
                    lambda ind: creator.Individual(np.asarray(ind).copy()))
        return tb

    if condition == "no_connectivity":
        # LCC repair is disabled: evaluate_genome called with repair=False
        tb = build_toolbox(grid=grid, density=density, sim_steps=sim_steps)
        tb.unregister("evaluate")
        tb.register("evaluate",
                    lambda ind: evaluate_genome(
                        np.asarray(ind), sim_steps=sim_steps,
                        repair=False, penalize_disconnected=False))
        return tb

    if condition == "random_selection":
        tb = build_toolbox(grid=grid, density=density, sim_steps=sim_steps)
        tb.unregister("select")
        tb.register("select", tools.selRandom)
        return tb

    # All other conditions use the standard toolbox; cxpb/mutpb are adjusted
    # in the run_evolution call (not in the toolbox).
    return build_toolbox(grid=grid, density=density, sim_steps=sim_steps)


# Ablation condition metadata: (cxpb, mutpb, description)
ABLATION_CONDITIONS: dict[str, dict] = {
    "full_ea":           {"cxpb": 0.5, "mutpb": 0.3,
                          "label": "Full EA (baseline)",
                          "color": "#2196F3"},
    "no_crossover":      {"cxpb": 0.0, "mutpb": 0.6,
                          "label": "No Crossover (cxpb=0)",
                          "color": "#FF9800"},
    "no_connectivity":   {"cxpb": 0.5, "mutpb": 0.3,
                          "label": "No LCC Repair",
                          "color": "#F44336"},
    "random_selection":  {"cxpb": 0.5, "mutpb": 0.3,
                          "label": "Random Selection",
                          "color": "#9C27B0"},
    "single_material":   {"cxpb": 0.5, "mutpb": 0.3,
                          "label": "Single Material (passive only)",
                          "color": "#607D8B"},
    "no_mutation":       {"cxpb": 0.7, "mutpb": 0.0,
                          "label": "No Mutation (mutpb=0)",
                          "color": "#4CAF50"},
}


def run_ablation(
    conditions: list[str] | None = None,
    grid: tuple = GRID_SIZE,
    density: float = DENSITY,
    sim_steps: int = 100,
    mu: int = 20,
    lambda_: int = 40,
    ngen: int = 60,
    seeds: list[int] | None = None,
    verbose: bool = True,
) -> dict[str, list]:
    """Run all ablation conditions and collect per-seed logbooks.

    Parameters
    ----------
    conditions : list of condition keys from ``ABLATION_CONDITIONS``
                 (defaults to all six conditions).
    seeds      : list of integer seeds (defaults to [42, 123, 789]).
    Other parameters are forwarded to ``run_evolution``.

    Returns
    -------
    dict mapping condition name → list of (logbook, div_log) tuples, one per seed.
    """
    if conditions is None:
        conditions = list(ABLATION_CONDITIONS.keys())
    if seeds is None:
        seeds = [42, 123, 789]

    results: dict[str, list] = {}

    for cond in conditions:
        meta = ABLATION_CONDITIONS[cond]
        if verbose:
            print(f"\n── {meta['label']} ──────────────────────────────────────")
        runs: list = []
        for seed in seeds:
            tb = build_ablation_toolbox(
                condition=cond, grid=grid, density=density, sim_steps=sim_steps,
            )
            import time as _time
            t0 = _time.perf_counter()
            _, _, lb, dv = run_evolution(
                tb,
                mu=mu, lambda_=lambda_,
                cxpb=meta["cxpb"], mutpb=meta["mutpb"],
                ngen=ngen, hof_size=5, seed=seed, verbose=False,
            )
            elapsed = _time.perf_counter() - t0
            best    = max(lb.select("max"))
            if verbose:
                print(f"  seed={seed}  best={best:.5f}  {elapsed:.1f}s")
            runs.append((lb, dv))
        results[cond] = runs

    return results
