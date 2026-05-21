"""
map_elites.py
=============
Milestone 4 Extension A: MAP-Elites Quality-Diversity algorithm.

Reference: Mouret & Clune (2015) "Illuminating search spaces by mapping elites"
           https://arxiv.org/abs/1504.04909

MAP-Elites maintains a structured archive (grid) of the *best* genome found for
each "behaviour" bin.  The behaviour space here is 2-D:
  - Axis 0: locomotion distance   (finer axis, correlated with fitness)
  - Axis 1: body symmetry         (bilateral X-axis symmetry score in [0, 1])

The algorithm:
  1. Evaluate a batch of random genomes to initialise the archive.
  2. At each iteration: select a random elite, apply mutation, place the mutant
     in its behaviour bin if it out-performs the current occupant.

MAP-Elites explores a much broader region of morphology space than NSGA-II:
it trades convergence speed for coverage, producing a collection of solutions
that are simultaneously "good" and "diverse" across the behaviour space.
"""

from __future__ import annotations

import numpy as np

from .representation import (
    EMPTY, random_genome, largest_connected_component,
)
from .fitness import evaluate_genome
from .ea import (
    mutate_random_flip, mutate_block, mutate_grow_shrink,
    creator, GRID_SIZE, DENSITY,
)
from .multiobjective import body_symmetry


# ─────────────────────────────────────────────────────────────────────────────
# MAP-Elites archive
# ─────────────────────────────────────────────────────────────────────────────

class MAPElites:
    """MAP-Elites archive and runner for the (distance, symmetry) behaviour space.

    Parameters
    ----------
    n_dist_bins : number of distance bins (rows in the archive).
    n_sym_bins  : number of symmetry bins (columns in the archive).
    dist_max    : upper bound for the distance axis.  Solutions above this are
                  clamped to the last bin.
    """

    def __init__(
        self,
        n_dist_bins: int = 10,
        n_sym_bins:  int = 10,
        dist_max:    float = 0.6,
    ) -> None:
        self.n_dist   = n_dist_bins
        self.n_sym    = n_sym_bins
        self.dist_max = dist_max
        # Archive cell: (genome, fitness, dist, sym) or None
        self._archive: dict[tuple[int, int], tuple] = {}
        self.n_evals  = 0
        self.history: list[int] = []  # archive size per evaluation

    # ── Bin assignment ───────────────────────────────────────────────────────

    def _bin_dist(self, d: float) -> int:
        return int(np.clip(d / self.dist_max * self.n_dist, 0, self.n_dist - 1))

    def _bin_sym(self, s: float) -> int:
        return int(np.clip(s * self.n_sym, 0, self.n_sym - 1))

    # ── Evaluation ──────────────────────────────────────────────────────────

    def _describe_and_evaluate(
        self, genome: np.ndarray, sim_steps: int
    ) -> tuple[float, float, float]:
        """Return (fitness, distance, symmetry)."""
        d, = evaluate_genome(genome, sim_steps=sim_steps)
        s  = body_symmetry(genome)
        return float(d), float(d), float(s)  # fitness = distance here

    # ── Archive update ────────────────────────────────────────────────────────

    def _try_place(
        self, genome: np.ndarray, fitness: float, dist: float, sym: float,
    ) -> bool:
        """Try to place *genome* in its archive cell.  Returns True if placed."""
        i = self._bin_dist(dist)
        j = self._bin_sym(sym)
        key = (i, j)
        if key not in self._archive or self._archive[key][1] < fitness:
            self._archive[key] = (genome.copy(), fitness, dist, sym)
            return True
        return False

    # ── Main run ──────────────────────────────────────────────────────────────

    def run(
        self,
        n_iterations: int = 800,
        init_size:    int = 200,
        grid:         tuple = GRID_SIZE,
        density:      float = DENSITY,
        sim_steps:    int = 100,
        rng:          np.random.Generator | None = None,
        mutate_fn     = None,
        verbose:      bool = True,
    ) -> "MAPElites":
        """Run MAP-Elites for *init_size* random + *n_iterations* mutation steps.

        Parameters
        ----------
        n_iterations : number of mutation-and-place iterations after init.
        init_size    : number of random genomes used to seed the archive.
        grid         : genome shape.
        density      : initial genome density.
        sim_steps    : simulation steps per evaluation.
        rng          : numpy Generator for reproducibility.
        mutate_fn    : mutation operator (default ``mutate_random_flip``).
        verbose      : print progress every 200 iterations.
        """
        if rng is None:
            rng = np.random.default_rng(0)
        if mutate_fn is None:
            mutate_fn = mutate_random_flip

        # ── Phase 1: random initialisation ───────────────────────────────────
        for _ in range(init_size):
            g = random_genome(grid, density=density, rng=rng)
            g = largest_connected_component(g)
            fit, dist, sym = self._describe_and_evaluate(g, sim_steps)
            self._try_place(g, fit, dist, sym)
            self.n_evals += 1
            self.history.append(len(self._archive))

        if verbose:
            print(f"  Init done: {len(self._archive)} / {self.n_dist * self.n_sym} "
                  f"cells occupied")

        # ── Phase 2: mutation loop ────────────────────────────────────────────
        for it in range(n_iterations):
            # Sample a random elite
            elites = list(self._archive.values())
            parent_genome = elites[int(rng.integers(len(elites)))][0]

            # Mutate
            parent_ind = creator.Individual(parent_genome.copy())
            child_ind, = mutate_fn(parent_ind, rng=rng)
            child = np.asarray(child_ind)
            child = largest_connected_component(child)

            fit, dist, sym = self._describe_and_evaluate(child, sim_steps)
            self._try_place(child, fit, dist, sym)
            self.n_evals += 1
            self.history.append(len(self._archive))

            if verbose and (it + 1) % 200 == 0:
                occupied = len(self._archive)
                best_d   = max(v[2] for v in self._archive.values())
                print(f"  iter {it+1:5d} | cells={occupied:4d} / "
                      f"{self.n_dist * self.n_sym} | best_dist={best_d:.4f}")

        return self

    # ── Archive queries ────────────────────────────────────────────────────────

    @property
    def coverage(self) -> float:
        """Fraction of archive cells that are occupied."""
        return len(self._archive) / (self.n_dist * self.n_sym)

    def best(self) -> tuple:
        """Return ``(genome, fitness, dist, sym)`` of the highest-fitness elite."""
        return max(self._archive.values(), key=lambda x: x[1])

    def all_elites(self) -> list[tuple]:
        """Return all ``(genome, fitness, dist, sym)`` tuples in the archive."""
        return list(self._archive.values())

    def fitness_grid(self) -> np.ndarray:
        """Return a ``(n_dist, n_sym)`` array of elite fitness values (NaN = empty)."""
        arr = np.full((self.n_dist, self.n_sym), np.nan)
        for (i, j), (g, fit, d, s) in self._archive.items():
            arr[i, j] = fit
        return arr

    def diversity_vs_nsga2(self, nsga2_pareto: list) -> dict:
        """Compare MAP-Elites and NSGA-II across several diversity metrics.

        Parameters
        ----------
        nsga2_pareto : list of DEAP Individuals from the NSGA-II Pareto front.

        Returns
        -------
        dict with keys:
            ``map_coverage``       — fraction of MAP-Elites archive occupied
            ``map_n_elites``       — number of distinct solutions in archive
            ``nsga2_n_pareto``     — number of Pareto-optimal individuals
            ``map_best_dist``      — best distance found by MAP-Elites
            ``nsga2_best_dist``    — best distance found by NSGA-II
            ``map_mean_hamming``   — mean pairwise Hamming distance (MAP-Elites elites)
            ``nsga2_mean_hamming`` — mean pairwise Hamming distance (NSGA-II front)
        """
        from .ea import diversity as _diversity

        map_genomes    = [e[0] for e in self.all_elites()]
        nsga2_genomes  = [np.asarray(ind) for ind in nsga2_pareto]

        map_inds   = [creator.Individual(g.copy()) for g in map_genomes]
        nsga2_inds = [creator.Individual(g.copy()) for g in nsga2_genomes]

        return {
            "map_coverage":       self.coverage,
            "map_n_elites":       len(self._archive),
            "nsga2_n_pareto":     len(nsga2_pareto),
            "map_best_dist":      max(e[2] for e in self.all_elites()),
            "nsga2_best_dist":    max(ind.fitness.values[0] for ind in nsga2_pareto),
            "map_mean_hamming":   _diversity(map_inds),
            "nsga2_mean_hamming": _diversity(nsga2_inds),
        }
