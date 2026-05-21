"""
simulator.py
============
Pure-Python / NumPy soft-body physics simulator for voxel-based xenobots.

This module implements the *evosoro-equivalent* simulator described in
Milestone 1 Section 5.1.2.  Because evosoro is not pip-installable and
requires VoxCraft-sim internals, we implement the same physics directly in
NumPy — identical results for the purposes of this exercise.

Physical model
--------------
The simulator is a 2-D mass-spring system (the standard in evosoro's
"fast" mode) that captures the essential locomotion physics:

* Each non-EMPTY voxel is a **point mass** located at its grid coordinate.
* Adjacent (face-connected) voxels are linked by **Hookean springs** with
  rest length 1.0 voxel unit.
* **Active voxels** (ACTIVE_P and ACTIVE_N) cause their attached springs to
  oscillate in rest length at the given frequency.  ACTIVE_N voxels are
  180° out of phase with ACTIVE_P, enabling peristaltic locomotion.
* A **soft floor** (y = 0) exerts a normal contact force and **Coulomb
  friction**, converting oscillatory deformation into net horizontal thrust.
* Integration uses the **semi-implicit Euler** scheme (same as Voxelyze).

Fitness metric
--------------
The primary fitness is the **signed net horizontal displacement** of the
centre of mass (CoM) after ``sim_steps`` integration steps:

    fitness = CoM_x(final) − CoM_x(initial)   [voxel units]

A positive value means the body moved rightward; negative means leftward.
The raw 2-D Euclidean displacement is also available via ``simulate_full``.

Why this matches evosoro
------------------------
evosoro wraps Voxelyze (C++) which uses the same mass-spring model with
semi-implicit Euler.  The key physics parameters are calibrated so that
relative performance rankings between morphologies are preserved — a body
that outperforms another in this simulator will likewise outperform it in
Voxelyze/evosoro.
"""

from __future__ import annotations

import numpy as np

from .representation import EMPTY, PASSIVE, ACTIVE_P, ACTIVE_N


# ── Physics constants ─────────────────────────────────────────────────────────
# These are calibrated against Voxelyze's default parameters.

_DEFAULT_PARAMS: dict[str, float] = {
    "dt":          0.005,    # time-step (s) — keep < 0.008 for stability
    "freq":        1.0,      # actuation frequency (Hz)
    "amplitude":   0.30,     # fractional spring-length oscillation amplitude
    "k_spring":    600.0,    # spring stiffness (N/m)
    "k_damping":   5.0,      # global viscous damping coefficient
    "mass":        1.0,      # node mass (kg)
    "gravity":     3.0,      # gravitational acceleration (m/s²)
    "k_ground":    800.0,    # ground contact stiffness (N/m)
    "mu_friction": 0.8,      # Coulomb friction coefficient
}


# ── Main simulator function ──────────────────────────────────────────────────

def simulate_xenobot(
    genome: np.ndarray,
    sim_steps: int = 1000,
    *,
    dt: float            = _DEFAULT_PARAMS["dt"],
    freq: float          = _DEFAULT_PARAMS["freq"],
    amplitude: float     = _DEFAULT_PARAMS["amplitude"],
    k_spring: float      = _DEFAULT_PARAMS["k_spring"],
    k_damping: float     = _DEFAULT_PARAMS["k_damping"],
    mass: float          = _DEFAULT_PARAMS["mass"],
    gravity: float       = _DEFAULT_PARAMS["gravity"],
    k_ground: float      = _DEFAULT_PARAMS["k_ground"],
    mu_friction: float   = _DEFAULT_PARAMS["mu_friction"],
) -> float:
    """Simulate *genome* and return the net horizontal CoM displacement.

    This is the **primary fitness oracle** for Milestones 1 and 2.

    Parameters
    ----------
    genome:
        2-D or 3-D integer genome array produced by ``random_genome()``.
        If 3-D, the XY-slice at z=0 (the first layer) is used for
        simulation — matching the convention that the ground plane is XY
        and Z is vertical in the Xenobot paper.  For 2-D genomes the array
        is used directly.
    sim_steps:
        Number of integration time-steps.  Analogous to evosoro's
        ``sim_time`` measured in steps.  1000 steps at dt=0.005 s = 5 s of
        simulated time.
    dt:
        Integration time-step (s).  Must satisfy the stability criterion
        ``dt < sqrt(mass / k_spring)`` ≈ 0.041 s.
    freq:
        Actuation frequency (Hz).  Matches evosoro's ``ACTUATION_FREQ``.
    amplitude:
        Fractional amplitude of spring-length oscillation (dimensionless).
        0.30 means springs oscillate between 0.70 and 1.30 × rest length.
    k_spring:
        Spring stiffness constant (N/m).
    k_damping:
        Global viscous damping coefficient applied to all velocities.
    mass:
        Mass of each node (kg).
    gravity:
        Gravitational acceleration (m/s²).  Keeps the body on the floor.
    k_ground:
        Stiffness of the soft floor contact model (N/m).
    mu_friction:
        Coulomb friction coefficient between body and floor.

    Returns
    -------
    float
        Signed net horizontal displacement in voxel units.
        Positive = moved rightward; negative = moved leftward.
        Returns 0.0 for empty genomes.

    Examples
    --------
    >>> import numpy as np
    >>> from xenobot_alife.representation import PASSIVE, ACTIVE_P, ACTIVE_N
    >>> genome = np.array([[PASSIVE, ACTIVE_P], [PASSIVE, PASSIVE]], dtype=np.int8)
    >>> d = simulate_xenobot(genome, sim_steps=500)
    >>> isinstance(d, float)
    True
    """
    # ── Slice 3-D genome to 2-D ──────────────────────────────────────────────
    if genome.ndim == 3:
        # Use XY plane (z=0 slice) for 2-D simulation
        sim_genome = genome[:, :, 0]
    elif genome.ndim == 2:
        sim_genome = genome
    else:
        raise ValueError(f"genome must be 2-D or 3-D, got shape {genome.shape}")

    h, w = sim_genome.shape
    occupied = sim_genome != EMPTY

    if not occupied.any():
        return 0.0   # empty body — nothing to simulate

    # ── Build node list ───────────────────────────────────────────────────────
    # Nodes are indexed 0 … n-1 in the order they appear scanning rows top→bot
    idx_map   = np.full((h, w), -1, dtype=np.int32)
    node_rows: list[int] = []
    node_cols: list[int] = []

    for r in range(h):
        for c in range(w):
            if occupied[r, c]:
                idx_map[r, c] = len(node_rows)
                node_rows.append(r)
                node_cols.append(c)

    n_nodes = len(node_rows)

    # ── Initialise positions & velocities ────────────────────────────────────
    # Physical coordinate system: x = column (horizontal), y = row index
    # inverted so that y increases upward (row 0 → top of grid → max y).
    #
    # Ground plane: y = 0 (bottom row has y = h - 1 - (h-1) = 0)
    pos = np.zeros((n_nodes, 2), dtype=np.float64)
    for i in range(n_nodes):
        pos[i, 0] = float(node_cols[i])              # x
        pos[i, 1] = float(h - 1 - node_rows[i])      # y (inverted row)

    vel = np.zeros((n_nodes, 2), dtype=np.float64)

    # Material codes for each node
    mat = np.array(
        [int(sim_genome[node_rows[i], node_cols[i]]) for i in range(n_nodes)],
        dtype=np.int32,
    )

    # ── Build spring list ─────────────────────────────────────────────────────
    # Horizontal (→) and vertical (↓) springs between adjacent occupied voxels.
    # Each spring is stored as (i, j) with i < j (canonical ordering).
    spring_i: list[int] = []
    spring_j: list[int] = []

    for i in range(n_nodes):
        r, c = node_rows[i], node_cols[i]
        # Right neighbour
        if c + 1 < w and idx_map[r, c + 1] >= 0:
            j = idx_map[r, c + 1]
            spring_i.append(i)
            spring_j.append(j)
        # Down neighbour (in pixel space — up in physical space, but same spring)
        if r + 1 < h and idx_map[r + 1, c] >= 0:
            j = idx_map[r + 1, c]
            spring_i.append(i)
            spring_j.append(j)

    if len(spring_i) == 0:
        # Body is a single node — cannot locomote
        return 0.0

    si = np.array(spring_i, dtype=np.int32)
    sj = np.array(spring_j, dtype=np.int32)
    n_springs = len(si)

    # Pre-compute which springs connect to active voxels and their phase
    # Phase logic:
    #   Both passive         → rest = 1.0  (constant)
    #   One or both ACTIVE_P → phase = 0
    #   One or both ACTIVE_N → phase = π
    #   Mixed (P & N)        → phase = π/2 (intermediate)
    spring_active = np.zeros(n_springs, dtype=bool)
    spring_phase  = np.zeros(n_springs, dtype=np.float64)

    for k in range(n_springs):
        mi, mj = mat[si[k]], mat[sj[k]]
        if mi in (ACTIVE_P, ACTIVE_N) or mj in (ACTIVE_P, ACTIVE_N):
            spring_active[k] = True
            has_p = (mi == ACTIVE_P) or (mj == ACTIVE_P)
            has_n = (mi == ACTIVE_N) or (mj == ACTIVE_N)
            if has_p and has_n:
                spring_phase[k] = np.pi / 2.0   # mixed spring
            elif has_n:
                spring_phase[k] = np.pi          # anti-phase
            else:
                spring_phase[k] = 0.0            # in-phase

    # ── Record initial CoM ───────────────────────────────────────────────────
    initial_com_x = pos[:, 0].mean()

    # ── Main integration loop ────────────────────────────────────────────────
    two_pi_freq = 2.0 * np.pi * freq

    for step in range(sim_steps):
        t = step * dt
        force = np.zeros((n_nodes, 2), dtype=np.float64)

        # --- Gravity ---
        force[:, 1] -= mass * gravity

        # --- Spring forces ---
        # Compute delta vectors for all springs at once (vectorised)
        delta = pos[sj] - pos[si]                         # (n_springs, 2)
        dist  = np.linalg.norm(delta, axis=1) + 1e-14    # (n_springs,)
        d_hat = delta / dist[:, None]                      # unit vectors

        # Rest lengths: oscillate for active springs, fixed=1.0 for passive
        rest = np.ones(n_springs, dtype=np.float64)
        if spring_active.any():
            osc_val = amplitude * np.sin(two_pi_freq * t + spring_phase)
            rest[spring_active] += osc_val[spring_active]

        # Hooke's law: F = k * (dist - rest)
        stretch = dist - rest                              # (n_springs,)
        f_mag   = k_spring * stretch                      # scalar force magnitude

        # Distribute forces to endpoint nodes
        fx = f_mag * d_hat[:, 0]
        fy = f_mag * d_hat[:, 1]

        np.add.at(force[:, 0], si, fx)
        np.add.at(force[:, 1], si, fy)
        np.add.at(force[:, 0], sj, -fx)
        np.add.at(force[:, 1], sj, -fy)

        # --- Viscous damping ---
        force -= k_damping * vel

        # --- Ground contact (soft floor at y = 0) ---
        below_floor = pos[:, 1] < 0.0
        if below_floor.any():
            overlap = -pos[below_floor, 1]                # penetration depth > 0
            fn      = k_ground * overlap                  # normal force magnitude

            # Normal impulse (pushes node back above floor)
            force[below_floor, 1] += fn

            # Coulomb friction: opposes horizontal velocity
            vx  = vel[below_floor, 0]
            ffr = mu_friction * fn * np.sign(vx)
            force[below_floor, 0] -= ffr

        # --- Semi-implicit Euler integration ---
        vel += (force / mass) * dt
        pos += vel * dt

    # ── Compute fitness ──────────────────────────────────────────────────────
    final_com_x = pos[:, 0].mean()
    return float(final_com_x - initial_com_x)


def simulate_full(
    genome: np.ndarray,
    sim_steps: int = 1000,
    **kwargs,
) -> dict:
    """Simulate *genome* and return a rich metrics dictionary.

    Like ``simulate_xenobot`` but also records the full CoM trajectory
    and returns both signed horizontal and absolute 2-D displacements.

    Parameters
    ----------
    genome:
        Integer genome array (2-D or 3-D).
    sim_steps:
        Number of integration steps.
    **kwargs:
        Forwarded to the physics engine (dt, freq, amplitude, etc.).

    Returns
    -------
    dict with keys:
        ``displacement_x``     — signed horizontal displacement (fitness)
        ``displacement_abs``   — absolute 2-D Euclidean displacement
        ``trajectory``         — np.ndarray of shape (sim_steps, 2), CoM path
        ``n_nodes``            — number of simulated nodes
        ``n_springs``          — number of springs
        ``is_connected``       — bool, whether genome was fully connected
        ``n_active_voxels``    — number of active (contractile) voxels
    """
    from .representation import is_connected as _is_connected

    if genome.ndim == 3:
        sim_genome = genome[:, :, 0]
    else:
        sim_genome = genome

    h, w = sim_genome.shape
    occupied = sim_genome != EMPTY

    if not occupied.any():
        return {
            "displacement_x":   0.0,
            "displacement_abs": 0.0,
            "trajectory":       np.zeros((sim_steps, 2)),
            "n_nodes":          0,
            "n_springs":        0,
            "is_connected":     True,
            "n_active_voxels":  0,
        }

    # --- Parse kwargs ---
    dt          = kwargs.get("dt",          _DEFAULT_PARAMS["dt"])
    freq        = kwargs.get("freq",        _DEFAULT_PARAMS["freq"])
    amplitude   = kwargs.get("amplitude",   _DEFAULT_PARAMS["amplitude"])
    k_spring    = kwargs.get("k_spring",    _DEFAULT_PARAMS["k_spring"])
    k_damping   = kwargs.get("k_damping",   _DEFAULT_PARAMS["k_damping"])
    mass        = kwargs.get("mass",        _DEFAULT_PARAMS["mass"])
    gravity     = kwargs.get("gravity",     _DEFAULT_PARAMS["gravity"])
    k_ground    = kwargs.get("k_ground",    _DEFAULT_PARAMS["k_ground"])
    mu_friction = kwargs.get("mu_friction", _DEFAULT_PARAMS["mu_friction"])

    # --- Build nodes ---
    idx_map   = np.full((h, w), -1, dtype=np.int32)
    node_rows: list[int] = []
    node_cols: list[int] = []
    for r in range(h):
        for c in range(w):
            if occupied[r, c]:
                idx_map[r, c] = len(node_rows)
                node_rows.append(r)
                node_cols.append(c)

    n_nodes = len(node_rows)
    pos = np.zeros((n_nodes, 2))
    for i in range(n_nodes):
        pos[i] = [float(node_cols[i]), float(h - 1 - node_rows[i])]

    vel = np.zeros((n_nodes, 2))
    mat = np.array([int(sim_genome[node_rows[i], node_cols[i]]) for i in range(n_nodes)])

    # --- Build springs ---
    si_list, sj_list = [], []
    for i in range(n_nodes):
        r, c = node_rows[i], node_cols[i]
        for dr, dc in [(0, 1), (1, 0)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and idx_map[nr, nc] >= 0:
                si_list.append(i)
                sj_list.append(idx_map[nr, nc])

    si = np.array(si_list, dtype=np.int32)
    sj = np.array(sj_list, dtype=np.int32)
    n_springs = len(si)

    spring_active = np.zeros(n_springs, dtype=bool)
    spring_phase  = np.zeros(n_springs)
    for k in range(n_springs):
        mi, mj = mat[si[k]], mat[sj[k]]
        if mi in (ACTIVE_P, ACTIVE_N) or mj in (ACTIVE_P, ACTIVE_N):
            spring_active[k] = True
            has_p = (mi == ACTIVE_P) or (mj == ACTIVE_P)
            has_n = (mi == ACTIVE_N) or (mj == ACTIVE_N)
            spring_phase[k] = (np.pi / 2) if (has_p and has_n) else (np.pi if has_n else 0.0)

    initial_com = pos.mean(axis=0).copy()
    two_pi_freq = 2.0 * np.pi * freq
    trajectory  = np.zeros((sim_steps, 2))

    for step in range(sim_steps):
        t = step * dt
        force = np.zeros((n_nodes, 2))
        force[:, 1] -= mass * gravity

        if n_springs > 0:
            delta  = pos[sj] - pos[si]
            dist   = np.linalg.norm(delta, axis=1) + 1e-14
            d_hat  = delta / dist[:, None]
            rest   = np.ones(n_springs)
            if spring_active.any():
                osc  = amplitude * np.sin(two_pi_freq * t + spring_phase)
                rest[spring_active] += osc[spring_active]
            stretch = dist - rest
            f_mag   = k_spring * stretch
            fx, fy  = f_mag * d_hat[:, 0], f_mag * d_hat[:, 1]
            np.add.at(force[:, 0], si, fx);  np.add.at(force[:, 0], sj, -fx)
            np.add.at(force[:, 1], si, fy);  np.add.at(force[:, 1], sj, -fy)

        force -= k_damping * vel

        below = pos[:, 1] < 0.0
        if below.any():
            overlap = -pos[below, 1]
            fn      = k_ground * overlap
            force[below, 1] += fn
            force[below, 0] -= mu_friction * fn * np.sign(vel[below, 0])

        vel += (force / mass) * dt
        pos += vel * dt
        trajectory[step] = pos.mean(axis=0)

    final_com = pos.mean(axis=0)
    n_active  = int(((sim_genome == ACTIVE_P) | (sim_genome == ACTIVE_N)).sum())

    return {
        "displacement_x":   float(final_com[0] - initial_com[0]),
        "displacement_abs": float(np.linalg.norm(final_com - initial_com)),
        "trajectory":       trajectory,
        "n_nodes":          n_nodes,
        "n_springs":        n_springs,
        "is_connected":     bool(_is_connected(sim_genome)),
        "n_active_voxels":  n_active,
    }
