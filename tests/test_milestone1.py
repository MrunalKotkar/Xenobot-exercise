"""
tests/test_milestone1.py
========================
Comprehensive unit tests for Milestone 1:
  - representation.py  (voxel genome)
  - simulator.py       (mass-spring physics)
  - fitness.py         (evaluate_genome)
  - body.py            (BodyGenome with repair_or_penalize)

Run with:  pytest tests/test_milestone1.py -v
"""

import math
import numpy as np
import pytest

from xenobot_alife.representation import (
    EMPTY, PASSIVE, ACTIVE_P, ACTIVE_N, N_MATERIALS,
    MATERIAL_NAMES, MATERIAL_COLORS,
    random_genome,
    largest_connected_component,
    count_connected_components,
    is_connected,
    genome_summary,
)
from xenobot_alife.simulator import simulate_xenobot, simulate_full
from xenobot_alife.fitness import evaluate_genome, evaluate_genome_detailed
from xenobot_alife.body import BodyGenome


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def rng():
    return np.random.default_rng(42)


@pytest.fixture
def passive_body():
    """3×4 all-passive body — should not locomote."""
    return np.ones((3, 4), dtype=np.int8)


@pytest.fixture
def active_right():
    """Active voxels on the right — should move."""
    return np.array([
        [PASSIVE, PASSIVE, ACTIVE_P],
        [PASSIVE, PASSIVE, ACTIVE_P],
        [PASSIVE, PASSIVE, ACTIVE_P],
    ], dtype=np.int8)


@pytest.fixture
def peristalsis_body():
    """Phase-opposition body — strong locomotion."""
    return np.array([
        [ACTIVE_N, PASSIVE, ACTIVE_P],
        [ACTIVE_N, PASSIVE, ACTIVE_P],
        [ACTIVE_N, PASSIVE, ACTIVE_P],
    ], dtype=np.int8)


@pytest.fixture
def two_island_genome():
    """Two disconnected islands."""
    g = np.zeros((5, 5), dtype=np.int8)
    g[0, 0] = PASSIVE                          # island 1: size 1
    g[2:5, 2:5] = PASSIVE                      # island 2: size 9
    return g


# ─────────────────────────────────────────────────────────────────────────────
# Tests: random_genome
# ─────────────────────────────────────────────────────────────────────────────

class TestRandomGenome:

    def test_shape_2d(self, rng):
        g = random_genome((4, 6), density=0.4, rng=rng)
        assert g.shape == (4, 6)

    def test_shape_3d(self, rng):
        g = random_genome((6, 6, 6), density=0.4, rng=rng)
        assert g.shape == (6, 6, 6)

    def test_dtype(self, rng):
        g = random_genome((4, 4), rng=rng)
        assert g.dtype == np.int8

    def test_valid_material_values(self, rng):
        g = random_genome((8, 8), density=0.5, rng=rng)
        assert g.min() >= EMPTY
        assert g.max() <= ACTIVE_N

    def test_density_low(self, rng):
        """Low density → mostly empty."""
        g = random_genome((10, 10), density=0.1, rng=rng)
        filled_frac = (g != EMPTY).mean()
        assert filled_frac < 0.30, f"Expected <30% filled, got {filled_frac:.1%}"

    def test_density_high(self, rng):
        """High density → mostly filled."""
        g = random_genome((10, 10), density=0.9, rng=rng)
        filled_frac = (g != EMPTY).mean()
        assert filled_frac > 0.70, f"Expected >70% filled, got {filled_frac:.1%}"

    def test_reproducibility(self):
        """Same seed → same genome."""
        g1 = random_genome((6, 6, 6), density=0.4, rng=np.random.default_rng(0))
        g2 = random_genome((6, 6, 6), density=0.4, rng=np.random.default_rng(0))
        assert np.array_equal(g1, g2)

    def test_different_seeds_differ(self):
        g1 = random_genome((6, 6), rng=np.random.default_rng(1))
        g2 = random_genome((6, 6), rng=np.random.default_rng(2))
        assert not np.array_equal(g1, g2)

    def test_no_rng_argument(self):
        """Should work without providing rng (uses internal default)."""
        g = random_genome((4, 4, 4))
        assert g.shape == (4, 4, 4)


# ─────────────────────────────────────────────────────────────────────────────
# Tests: connectivity utilities
# ─────────────────────────────────────────────────────────────────────────────

class TestConnectivity:

    def test_count_empty_genome(self):
        g = np.zeros((4, 4), dtype=np.int8)
        assert count_connected_components(g) == 0

    def test_count_single_component(self):
        g = np.array([[1, 1, 0],
                      [0, 1, 0],
                      [0, 1, 1]], dtype=np.int8)
        assert count_connected_components(g) == 1

    def test_count_two_components(self, two_island_genome):
        assert count_connected_components(two_island_genome) == 2

    def test_count_three_components(self):
        g = np.zeros((5, 5), dtype=np.int8)
        g[0, 0] = 1   # island A
        g[0, 4] = 2   # island B
        g[4, 0] = 3   # island C
        assert count_connected_components(g) == 3

    def test_is_connected_true(self):
        g = np.array([[1, 1, 2], [0, 1, 0]], dtype=np.int8)
        assert is_connected(g)

    def test_is_connected_false(self, two_island_genome):
        assert not is_connected(two_island_genome)

    def test_is_connected_empty(self):
        g = np.zeros((3, 3), dtype=np.int8)
        assert is_connected(g)  # empty genome has 0 components → trivially connected


# ─────────────────────────────────────────────────────────────────────────────
# Tests: largest_connected_component
# ─────────────────────────────────────────────────────────────────────────────

class TestLargestConnectedComponent:

    def test_single_component_unchanged(self):
        g = np.array([[1, 1], [1, 2]], dtype=np.int8)
        result = largest_connected_component(g)
        assert np.array_equal(result, g)

    def test_two_islands_keeps_larger(self, two_island_genome):
        result = largest_connected_component(two_island_genome)
        # Island at [0,0] (size 1) should be removed
        assert result[0, 0] == EMPTY
        # Island at [2:5, 2:5] (size 9) should be kept
        assert result[2, 2] != EMPTY
        assert result[4, 4] != EMPTY

    def test_empty_genome_returns_empty(self):
        g = np.zeros((4, 4), dtype=np.int8)
        result = largest_connected_component(g)
        assert (result == EMPTY).all()

    def test_material_values_preserved(self):
        """LCC should not change the material type, only zero-out other islands."""
        g = np.zeros((4, 4), dtype=np.int8)
        g[0, 0] = ACTIVE_P                     # small island
        g[2:4, 2:4] = ACTIVE_N                 # large island
        result = largest_connected_component(g)
        assert result[0, 0] == EMPTY            # small island zeroed
        assert result[2, 2] == ACTIVE_N         # large island material preserved

    def test_result_is_connected(self, rng):
        """Any genome after LCC should have at most 1 component."""
        for _ in range(20):
            g = random_genome((6, 6), density=0.4, rng=rng)
            result = largest_connected_component(g)
            assert count_connected_components(result) <= 1

    def test_original_not_modified(self, two_island_genome):
        """LCC should not mutate the input genome in-place."""
        original = two_island_genome.copy()
        _ = largest_connected_component(two_island_genome)
        assert np.array_equal(two_island_genome, original)

    def test_3d_genome(self):
        g = np.zeros((4, 4, 2), dtype=np.int8)
        g[0, 0, 0] = PASSIVE                   # small island (size 1)
        g[1:4, 1:4, 0] = PASSIVE               # large island (size 9)
        result = largest_connected_component(g)
        assert result[0, 0, 0] == EMPTY
        assert result[1, 1, 0] == PASSIVE


# ─────────────────────────────────────────────────────────────────────────────
# Tests: genome_summary
# ─────────────────────────────────────────────────────────────────────────────

class TestGenomeSummary:

    def test_keys_present(self, rng):
        g = random_genome((6, 6), rng=rng)
        s = genome_summary(g)
        required_keys = {
            "grid_size", "n_voxels_total", "n_empty", "n_passive",
            "n_active_p", "n_active_n", "n_filled", "density",
            "n_components", "is_connected", "active_to_passive_ratio",
        }
        assert required_keys.issubset(s.keys())

    def test_counts_sum_to_total(self, rng):
        g = random_genome((6, 6), rng=rng)
        s = genome_summary(g)
        assert s["n_empty"] + s["n_passive"] + s["n_active_p"] + s["n_active_n"] == s["n_voxels_total"]

    def test_density_range(self, rng):
        g = random_genome((8, 8), density=0.5, rng=rng)
        s = genome_summary(g)
        assert 0.0 <= s["density"] <= 1.0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: simulate_xenobot
# ─────────────────────────────────────────────────────────────────────────────

class TestSimulator:

    def test_empty_genome_returns_zero(self):
        g = np.zeros((4, 4), dtype=np.int8)
        assert simulate_xenobot(g) == 0.0

    def test_passive_body_does_not_move(self, passive_body):
        # Passive bodies have no actuators — any drift is pure numerical noise
        # from floor friction settling.  We use a loose threshold (1e-4 voxels)
        # since floating-point friction produces O(1e-5) residual displacement.
        d = simulate_xenobot(passive_body, sim_steps=300)
        assert abs(d) < 1e-4, f"Passive body moved too much: {d}"

    def test_active_body_moves(self, active_right):
        d = simulate_xenobot(active_right, sim_steps=500)
        assert abs(d) > 1e-4, f"Active body did not move: {d}"

    def test_returns_float(self, active_right):
        result = simulate_xenobot(active_right, sim_steps=100)
        assert isinstance(result, float)

    def test_directional_symmetry(self):
        """Active voxels on right → positive dx. On left → negative dx."""
        right = np.array([[PASSIVE, ACTIVE_P],
                          [PASSIVE, ACTIVE_P]], dtype=np.int8)
        left  = np.array([[ACTIVE_P, PASSIVE],
                          [ACTIVE_P, PASSIVE]], dtype=np.int8)
        dr = simulate_xenobot(right, sim_steps=400)
        dl = simulate_xenobot(left,  sim_steps=400)
        # Opposite signs (mirror symmetry)
        assert dr * dl < 0, f"Expected opposite signs, got {dr:.4f} and {dl:.4f}"
        # Equal magnitude
        assert abs(abs(dr) - abs(dl)) < 1e-10

    def test_peristalsis_beats_asymmetric(self, active_right, peristalsis_body):
        """Phase-opposition body should locomote more than simple asymmetric body."""
        d_asym  = abs(simulate_xenobot(active_right,     sim_steps=600))
        d_peri  = abs(simulate_xenobot(peristalsis_body, sim_steps=600))
        assert d_peri > d_asym, (
            f"Peristalsis ({d_peri:.4f}) should beat asymmetric ({d_asym:.4f})"
        )

    def test_3d_genome_sliced(self):
        """3-D genome uses XY slice at z=0."""
        g3d = np.zeros((3, 3, 2), dtype=np.int8)
        g3d[:, :, 0] = np.array([[PASSIVE, ACTIVE_P, PASSIVE],
                                  [PASSIVE, PASSIVE,  PASSIVE],
                                  [PASSIVE, PASSIVE,  PASSIVE]], dtype=np.int8)
        d = simulate_xenobot(g3d, sim_steps=300)
        assert isinstance(d, float)

    def test_single_node_no_springs(self):
        g = np.array([[ACTIVE_P]], dtype=np.int8)
        assert simulate_xenobot(g, sim_steps=100) == 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: evaluate_genome (fitness.py)
# ─────────────────────────────────────────────────────────────────────────────

class TestEvaluateGenome:

    def test_returns_tuple(self, active_right):
        result = evaluate_genome(active_right, sim_steps=200)
        assert isinstance(result, tuple)
        assert len(result) == 1

    def test_tuple_element_is_float(self, active_right):
        fitness, = evaluate_genome(active_right, sim_steps=200)
        assert isinstance(fitness, float)

    def test_empty_genome_fitness_zero(self):
        g = np.zeros((4, 4, 4), dtype=np.int8)
        fitness, = evaluate_genome(g)
        assert fitness == 0.0

    def test_passive_genome_fitness_zero(self, passive_body):
        fitness, = evaluate_genome(passive_body, sim_steps=300)
        assert fitness == 0.0

    def test_active_genome_positive_fitness(self, active_right):
        fitness, = evaluate_genome(active_right, sim_steps=500)
        assert fitness > 0.0, f"Active body should have positive fitness, got {fitness}"

    def test_fitness_nonnegative(self, rng):
        """Fitness is absolute displacement — must always be ≥ 0."""
        for _ in range(10):
            g = random_genome((4, 4), density=0.5, rng=rng)
            fitness, = evaluate_genome(g, sim_steps=200)
            assert fitness >= 0.0, f"Negative fitness: {fitness}"

    def test_repair_kwarg(self, two_island_genome):
        """With repair=True, disconnected genome should still evaluate (not crash)."""
        fitness, = evaluate_genome(two_island_genome, sim_steps=200, repair=True)
        assert fitness >= 0.0

    def test_penalty_disconnected(self, two_island_genome):
        """With repair=False and penalize=True, disconnected genome gets penalty."""
        fitness, = evaluate_genome(
            two_island_genome, sim_steps=200,
            repair=False, penalize_disconnected=True,
        )
        assert fitness == -100.0

    def test_3d_genome_shape(self):
        g = random_genome((6, 6, 6), density=0.4, rng=np.random.default_rng(7))
        fitness, = evaluate_genome(g, sim_steps=200)
        assert isinstance(fitness, float)
        assert fitness >= 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Tests: BodyGenome (body.py)
# ─────────────────────────────────────────────────────────────────────────────

class TestBodyGenome:

    def test_existing_connected(self):
        b = BodyGenome(np.array([[1, 1, 0], [0, 1, 2]], dtype=np.int8))
        assert b.is_connected()

    def test_existing_disconnected(self):
        b = BodyGenome(np.array([[1, 0, 0], [0, 0, 2]], dtype=np.int8))
        assert not b.is_connected()

    def test_repair_removes_small_island(self):
        v = np.zeros((4, 5), dtype=np.int8)
        v[0, 0] = PASSIVE                       # small island (size 1)
        v[2:4, 2:5] = PASSIVE                   # large island (size 6)
        repaired = BodyGenome(v).repair_or_penalize()
        assert repaired.voxels[0, 0] == 0       # small island gone
        assert repaired.voxels[2, 2] == PASSIVE  # large island remains

    def test_repair_empty_genome(self):
        b = BodyGenome(np.zeros((4, 4), dtype=np.int8))
        repaired = b.repair_or_penalize()
        assert repaired.voxels.sum() == 0

    def test_repair_single_component_unchanged(self):
        v = np.array([[1, 2, 1], [1, 1, 1]], dtype=np.int8)
        b = BodyGenome(v)
        repaired = b.repair_or_penalize()
        assert np.array_equal(repaired.voxels, v)

    def test_repair_result_is_connected(self, rng):
        for _ in range(20):
            v = rng.integers(0, 4, size=(5, 5), dtype=np.int8).astype(np.int8)
            repaired = BodyGenome(v).repair_or_penalize()
            assert repaired.is_connected() or repaired.voxels.sum() == 0

    def test_density_parameter(self, rng):
        sparse = BodyGenome.random(8, 8, rng, density=0.1)
        dense  = BodyGenome.random(8, 8, rng, density=0.9)
        assert sparse.mass < dense.mass

    def test_mass_property(self):
        v = np.array([[1, 0], [2, 3]], dtype=np.int8)
        b = BodyGenome(v)
        assert b.mass == 3.0

    def test_actuator_count(self):
        v = np.array([[0, 1, 2, 3]], dtype=np.int8)
        b = BodyGenome(v)
        assert b.actuator_count == 2   # materials 2 and 3 are active

    def test_to_3d(self):
        v = np.ones((3, 4), dtype=np.int8)
        b = BodyGenome(v)
        g3d = b.to_3d(depth=2)
        assert g3d.shape == (3, 4, 2)
        assert (g3d[:, :, 0] == v).all()
        assert (g3d[:, :, 1] == v).all()

    def test_repr(self, rng):
        b = BodyGenome.random(6, 6, rng)
        r = repr(b)
        assert "BodyGenome" in r
        assert "mass=" in r


# ─────────────────────────────────────────────────────────────────────────────
# Reflection question helpers (Q1 – Q4)
# ─────────────────────────────────────────────────────────────────────────────

class TestReflectionQ1SearchSpace:

    def test_search_space_6x6x6(self):
        """Q1: search space for 6×6×6 grid = 4^216."""
        grid_cells   = 6 ** 3               # 216
        search_space = N_MATERIALS ** grid_cells  # 4^216
        log10_ss     = grid_cells * math.log10(N_MATERIALS)
        # Should be ~130 orders of magnitude
        assert 125 < log10_ss < 135, f"log10(|G|) = {log10_ss:.1f}"

    def test_search_space_vastly_exceeds_atoms_in_universe(self):
        """Q1: |G| >> 10^80 (atoms in observable universe)."""
        log10_atoms = 80
        log10_ss    = (6 ** 3) * math.log10(4)
        assert log10_ss > log10_atoms * 1.5   # at least 1.5× larger in log space


class TestReflectionQ2Connectivity:

    def test_random_genomes_often_disconnected(self):
        """Q2: most random genomes at density=0.4 have >1 component."""
        rng = np.random.default_rng(0)
        n_disconnected = sum(
            1 for _ in range(200)
            if count_connected_components(random_genome((6, 6), density=0.4, rng=rng)) > 1
        )
        # Typically 40–80% are disconnected at density 0.4
        assert n_disconnected > 30, (
            f"Expected many disconnected genomes, got {n_disconnected}/200"
        )

    def test_high_density_more_connected(self):
        """Q2: higher density → fewer disconnected components on average."""
        rng = np.random.default_rng(1)
        n_disc_low  = sum(
            count_connected_components(random_genome((6, 6), density=0.2, rng=rng)) > 1
            for _ in range(100)
        )
        rng = np.random.default_rng(1)
        n_disc_high = sum(
            count_connected_components(random_genome((6, 6), density=0.8, rng=rng)) > 1
            for _ in range(100)
        )
        assert n_disc_low > n_disc_high, (
            f"Low density ({n_disc_low}) should produce more disconnected genomes "
            f"than high density ({n_disc_high})"
        )
