"""
voxcraft_runner.py
==================
Milestone 3 (Section 5.3.1): VoxCraft-sim integration.

This module provides three levels of evaluation:

1. ``genome_to_vxa``         — serialise a genome to the VoxCraft-sim ``.vxa`` XML format.
2. ``run_voxcraft``          — invoke the voxcraft-sim binary as a subprocess and parse
                               the resulting displacement from the output XML.
3. ``evaluate_with_voxcraft``— high-level wrapper:  tries the voxcraft-sim backend first,
                               falls back transparently to the built-in NumPy mass-spring
                               simulator when the binary is unavailable.

Installation (optional — NumPy fallback is always available)
-------------------------------------------------------------
Linux / WSL::

    git clone https://github.com/voxcraft/voxcraft-sim.git
    cd voxcraft-sim && mkdir build && cd build
    cmake -DCMAKE_BUILD_TYPE=Release ..
    make -j$(nproc)
    export VOXCRAFT_BIN=/path/to/build/voxcraft-sim

Then re-run this module — it will auto-detect the binary.

VoxCraft-sim I/O contract
--------------------------
Input:  a ``.vxa`` XML file describing the voxel structure and simulation parameters.
Output: a directory containing ``results_X.vxh`` files — one per input genome.
        Each ``.vxh`` is an XML file that includes the final centre-of-mass position
        and (optionally) the full CoM trajectory.

The fitness used here is the net horizontal displacement of the CoM:

    fitness = sqrt((x_final - x_init)^2 + (y_final - y_init)^2)

which matches the convention in Kriegman et al. (2020).
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from .representation import (
    EMPTY, PASSIVE, ACTIVE_P, ACTIVE_N,
    genome_to_vxa as _repr_genome_to_vxa,
    largest_connected_component,
    count_connected_components,
)
from .simulator import simulate_xenobot


# ── Binary discovery ─────────────────────────────────────────────────────────

def _find_voxcraft_binary() -> Path | None:
    """Return the path to the voxcraft-sim binary, or None if not found."""
    # 1. Explicit environment variable
    env_bin = os.environ.get("VOXCRAFT_BIN", "")
    if env_bin:
        p = Path(env_bin)
        if p.is_file() and os.access(p, os.X_OK):
            return p

    # 2. Search PATH
    import shutil
    which = shutil.which("voxcraft-sim")
    if which:
        return Path(which)

    # 3. Common build locations relative to this file
    this_dir = Path(__file__).resolve().parent
    candidates = [
        this_dir.parents[2] / "voxcraft-sim" / "build" / "voxcraft-sim",
        Path.home() / "voxcraft-sim" / "build" / "voxcraft-sim",
        Path("/usr/local/bin/voxcraft-sim"),
    ]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c

    return None


VOXCRAFT_BIN: Path | None = _find_voxcraft_binary()
VOXCRAFT_AVAILABLE: bool  = VOXCRAFT_BIN is not None


# ── VXA serialisation ────────────────────────────────────────────────────────

def genome_to_vxa(
    genome: np.ndarray,
    output_path: str | Path,
    sim_time: float = 1.0,
    actuation_freq: float = 4.0,
) -> Path:
    """Serialise *genome* to a VoxCraft-sim ``.vxa`` XML file.

    This is a thin wrapper around ``representation.genome_to_vxa`` that also
    validates the genome shape and returns the resolved output path.

    Parameters
    ----------
    genome        : integer numpy array of shape (X, Y, Z).
    output_path   : destination ``.vxa`` file path.
    sim_time      : simulated duration in seconds (default 1.0 s ≈ 4 actuation cycles).
    actuation_freq: actuation oscillation frequency in Hz.

    Returns
    -------
    Path — absolute path to the written ``.vxa`` file.
    """
    if genome.ndim != 3:
        raise ValueError(
            f"VoxCraft-sim requires a 3-D genome, got shape {genome.shape}. "
            "Use genome.reshape(X, Y, 1) to wrap a 2-D genome."
        )
    return _repr_genome_to_vxa(
        genome,
        output_path=output_path,
        sim_time=sim_time,
        actuation_freq=actuation_freq,
    )


# ── VoxCraft output parser ───────────────────────────────────────────────────

def _parse_vxh_displacement(vxh_path: Path) -> tuple[float, float, float]:
    """Parse a VoxCraft-sim ``.vxh`` output file for CoM displacement.

    VoxCraft-sim writes one ``.vxh`` XML per genome.  The file contains a
    ``<History>`` block with per-step CoM data, and/or a ``<Final_Position>``
    element with the ending CoM.

    This parser tries several element names used across different VoxCraft
    versions and falls back gracefully.

    Returns
    -------
    (dx, dy, dz) — net CoM displacement in voxel units (float triples).
                   Returns (0, 0, 0) on any parsing failure.
    """
    try:
        tree = ET.parse(str(vxh_path))
        root = tree.getroot()

        def _find_float(element, *attr_names: str) -> float | None:
            for attr in attr_names:
                v = element.get(attr)
                if v is not None:
                    try:
                        return float(v)
                    except (ValueError, TypeError):
                        pass
            return None

        # Strategy 1: <Final_Position x=... y=... z=.../>
        for tag in ("Final_Position", "FinalPosition", "final_position"):
            el = root.find(f".//{tag}")
            if el is not None:
                xi = _find_float(el, "x", "X")
                yi = _find_float(el, "y", "Y")
                zi = _find_float(el, "z", "Z")
                if None not in (xi, yi, zi):
                    # Also look for <Initial_Position>
                    for itag in ("Initial_Position", "InitialPosition"):
                        iel = root.find(f".//{itag}")
                        if iel is not None:
                            x0 = _find_float(iel, "x", "X") or 0.0
                            y0 = _find_float(iel, "y", "Y") or 0.0
                            z0 = _find_float(iel, "z", "Z") or 0.0
                            return (xi - x0, yi - y0, zi - z0)
                    return (xi, yi, zi)

        # Strategy 2: <Fitness displacement=.../>
        for tag in ("Fitness", "fitness"):
            el = root.find(f".//{tag}")
            if el is not None:
                d = _find_float(el, "displacement", "value", "fitness")
                if d is not None:
                    return (d, 0.0, 0.0)

        # Strategy 3: parse <History> CoM lines — last row minus first row
        for tag in ("History", "CoM_History", "history"):
            el = root.find(f".//{tag}")
            if el is not None:
                rows = []
                for step_el in el:
                    x = _find_float(step_el, "x_com", "x", "X")
                    y = _find_float(step_el, "y_com", "y", "Y")
                    z = _find_float(step_el, "z_com", "z", "Z")
                    if None not in (x, y, z):
                        rows.append((x, y, z))
                if len(rows) >= 2:
                    dx = rows[-1][0] - rows[0][0]
                    dy = rows[-1][1] - rows[0][1]
                    dz = rows[-1][2] - rows[0][2]
                    return (dx, dy, dz)

    except Exception:
        pass

    return (0.0, 0.0, 0.0)


# ── VoxCraft subprocess runner ────────────────────────────────────────────────

def run_voxcraft(
    vxa_path: str | Path,
    timeout: int = 120,
) -> tuple[float, float, float]:
    """Run voxcraft-sim on *vxa_path* and return the net CoM displacement.

    Parameters
    ----------
    vxa_path : path to the ``.vxa`` input file.
    timeout  : wall-clock timeout in seconds (default 120 s).

    Returns
    -------
    (dx, dy, dz) in voxel units.  Returns (0, 0, 0) on any error.

    Raises
    ------
    RuntimeError if VOXCRAFT_BIN is not set / binary not found.
    """
    if not VOXCRAFT_AVAILABLE:
        raise RuntimeError(
            "voxcraft-sim binary not found.  "
            "Set the VOXCRAFT_BIN environment variable or add voxcraft-sim to PATH.  "
            "Use evaluate_with_voxcraft(...) for automatic fallback to the NumPy simulator."
        )

    vxa_path = Path(vxa_path).resolve()
    with tempfile.TemporaryDirectory() as tmpdir:
        result = subprocess.run(
            [str(VOXCRAFT_BIN), "-i", str(vxa_path), "-o", tmpdir],
            capture_output=True,
            text=True,
            timeout=timeout,
        )

        if result.returncode != 0:
            # Non-zero exit: simulation failed
            return (0.0, 0.0, 0.0)

        # Find the output file (voxcraft-sim writes results_*.vxh)
        out_dir = Path(tmpdir)
        vxh_files = sorted(out_dir.glob("*.vxh")) + sorted(out_dir.glob("results_*.xml"))
        if not vxh_files:
            return (0.0, 0.0, 0.0)

        return _parse_vxh_displacement(vxh_files[0])


# ── High-level evaluation wrapper ─────────────────────────────────────────────

def evaluate_with_voxcraft(
    genome: np.ndarray,
    sim_time: float = 1.0,
    actuation_freq: float = 4.0,
    repair: bool = True,
    fallback_sim_steps: int = 1000,
    fallback_freq: float = 1.0,
    fallback_amplitude: float = 0.30,
    timeout: int = 120,
    verbose: bool = False,
) -> tuple:
    """Evaluate *genome* and return fitness as a 1-tuple ``(displacement,)``.

    Tries the VoxCraft-sim backend first.  When the binary is unavailable
    (the default situation on most machines), transparently falls back to the
    built-in NumPy mass-spring simulator.

    Parameters
    ----------
    genome          : 2-D or 3-D integer genome array.
    sim_time        : VoxCraft simulation duration in seconds.
    actuation_freq  : VoxCraft actuation frequency in Hz.
    repair          : apply LCC repair before evaluation.
    fallback_sim_steps : simulation steps for NumPy fallback.
    fallback_freq      : actuation frequency for NumPy fallback.
    fallback_amplitude : oscillation amplitude for NumPy fallback.
    timeout         : VoxCraft subprocess timeout in seconds.
    verbose         : print which backend is being used.

    Returns
    -------
    ``(fitness,)`` — 1-tuple as required by DEAP.
    """
    # ── Pre-processing ────────────────────────────────────────────────────────
    if repair:
        genome = largest_connected_component(genome)

    if (genome == EMPTY).all():
        return (0.0,)

    has_active = bool(((genome == ACTIVE_P) | (genome == ACTIVE_N)).any())
    if not has_active:
        return (0.0,)

    # ── VoxCraft path ────────────────────────────────────────────────────────
    if VOXCRAFT_AVAILABLE:
        if verbose:
            print(f"[voxcraft] using {VOXCRAFT_BIN}")
        try:
            # VoxCraft requires 3-D genome
            g3d = genome if genome.ndim == 3 else genome[:, :, np.newaxis]
            with tempfile.NamedTemporaryFile(suffix=".vxa", delete=False) as f:
                vxa_path = Path(f.name)
            try:
                genome_to_vxa(g3d, vxa_path, sim_time=sim_time,
                              actuation_freq=actuation_freq)
                dx, dy, dz = run_voxcraft(vxa_path, timeout=timeout)
                horizontal = float(np.sqrt(dx**2 + dy**2))
                return (horizontal,)
            finally:
                vxa_path.unlink(missing_ok=True)
        except Exception as exc:
            if verbose:
                print(f"[voxcraft] failed ({exc}), falling back to NumPy")

    # ── NumPy fallback ───────────────────────────────────────────────────────
    if verbose:
        print("[numpy] using built-in mass-spring simulator")
    displacement = simulate_xenobot(
        genome,
        sim_steps=fallback_sim_steps,
        freq=fallback_freq,
        amplitude=fallback_amplitude,
    )
    return (float(abs(displacement)),)


# ── Convenience: batch evaluate ───────────────────────────────────────────────

def batch_evaluate(
    genomes: list[np.ndarray],
    n_workers: int | None = None,
    **kwargs,
) -> list[tuple]:
    """Evaluate a list of genomes in parallel using multiprocessing.

    Parameters
    ----------
    genomes   : list of genome arrays.
    n_workers : number of worker processes (None = os.cpu_count()).
    **kwargs  : forwarded to ``evaluate_with_voxcraft``.

    Returns
    -------
    list of 1-tuples ``(fitness,)`` in the same order as *genomes*.
    """
    import multiprocessing
    import functools

    worker = functools.partial(evaluate_with_voxcraft, **kwargs)

    if n_workers == 1:
        return [worker(g) for g in genomes]

    # Use spawn context on all platforms for safety
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(processes=n_workers or os.cpu_count()) as pool:
        return pool.map(worker, genomes)


# ── Status summary ────────────────────────────────────────────────────────────

def status() -> dict:
    """Return a dict summarising the VoxCraft-sim availability."""
    return {
        "voxcraft_available": VOXCRAFT_AVAILABLE,
        "voxcraft_bin":       str(VOXCRAFT_BIN) if VOXCRAFT_BIN else None,
        "fallback_backend":   "NumPy mass-spring simulator (simulator.py)",
    }
