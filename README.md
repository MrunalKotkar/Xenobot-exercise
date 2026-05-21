# Evolving Life: Designing Xenobot-Inspired Soft Robots

A complete Python implementation of the Xenobot computational morphogenesis pipeline —
voxel-based evolutionary design of soft-bodied robots using DEAP, NumPy, and a
mass-spring physics simulator.

---

## Overview

This repository implements all four milestones of the **Xenobot Embodied AI Exercise**:

| Milestone | Topic | Key deliverable |
|-----------|-------|----------------|
| **M1** | Representation, Encoding & Fitness | `representation.py`, `simulator.py`, `fitness.py` |
| **M2** | Evolutionary Algorithm | `ea.py`, `diagnostics.py`, `milestone2_notebook.ipynb` |
| **M3** | Full Evolution + Ablation Study | `voxcraft_runner.py`, `visualize.py`, `milestone3_results/` |
| **M4** | Multi-Objective + MAP-Elites | `multiobjective.py`, `map_elites.py`, `milestone4_results/` |

---

## Quick Start

```bash
# Clone and set up (Ubuntu / WSL)
git clone <repo-url>
cd xenobot-exercise

python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
pip install "deap>=1.4"      # required for Milestones 2-4

# Verify installation
pytest tests/ -q             # 114 tests should all pass

# Run baseline evolution (2-D debris-cleanup environment)
python scripts/run_baseline.py --config configs/baseline.yaml
```

---

## Repository Structure

```
xenobot-exercise/
├── src/xenobot_alife/
│   ├── representation.py     M1: Voxel genome, LCC repair, VXA serialisation
│   ├── simulator.py          M1: NumPy mass-spring physics (evosoro-equivalent)
│   ├── fitness.py            M1: evaluate_genome() — DEAP-compatible 1-tuple
│   ├── body.py               M1: BodyGenome (2-D, for cleanup env)
│   ├── controller.py         Oscillator controller for 2-D env
│   ├── env.py                CleanupEnv — debris-collection environment
│   ├── evolution.py          Simple (mu+lambda) EA for cleanup env
│   ├── ea.py                 M2: DEAP EA, 3 mutation operators, 2 crossovers,
│   │                              diversity(), run_evolution(), ablation helpers
│   ├── diagnostics.py        M2: fitness/diversity/landscape/heatmap plots
│   ├── voxcraft_runner.py    M3: VoxCraft-sim integration + NumPy fallback
│   ├── visualize.py          M3: matplotlib 3-D voxel renderer
│   ├── multiobjective.py     M4: NSGA-II, hypervolume_2d, knee_point, morpho. descriptors
│   ├── map_elites.py         M4 Ext A: MAP-Elites (distance x symmetry)
│   └── render.py             Cleanup-env visualisation helpers
│
├── notebooks/
│   ├── milestone1_notebook.ipynb   M1: genome, fitness, reflections Q1-Q4
│   ├── milestone2_notebook.ipynb   M2: baseline EA, diagnostics Q9-Q12, operator comparison Q13-Q16
│   ├── milestone3_notebook.ipynb   M3: VoxCraft integration, scaled run, ablation Q17-Q19
│   └── milestone4_notebook.ipynb   M4: NSGA-II, Pareto front Q20-Q22, morphology Q23-Q26, MAP-Elites
│
├── tests/
│   ├── test_body.py          Body genome basic connectivity
│   ├── test_milestone1.py    58 unit tests for M1 (representation, simulator, fitness)
│   └── test_ea.py            54 unit tests for M2 (operators, diversity, evolution)
│
├── milestone3_results/       Ablation logs, fitness curves, best-robot renders
├── milestone4_results/       NSGA-II Pareto front, hypervolume, MAP-Elites archive
├── final_report.md           Technical report covering all milestones
├── scripts/
│   ├── run_baseline.py       Runs cleanup-environment EA
│   └── download_open_data.py Data download scaffold
└── configs/baseline.yaml     EA hyperparameter configuration
```

---

## Reproducing Each Milestone

### Milestone 1 — Representation, Encoding & Fitness

```bash
pytest tests/test_milestone1.py -v    # 58 tests
jupyter nbconvert --to notebook --execute \
    notebooks/milestone1_notebook.ipynb --inplace
```

Key outputs: genome visualisations, search-space analysis, connectivity distributions,
complexity budget threshold (N=75 for >=1 s/eval on CPU with NumPy backend).

### Milestone 2 — Evolutionary Algorithm

```bash
pytest tests/test_ea.py -v            # 54 tests
jupyter nbconvert --to notebook --execute \
    notebooks/milestone2_notebook.ipynb --inplace \
    --ExecutePreprocessor.timeout=900
```

Key outputs: baseline EA (0.50 voxels best in 100 gen), operator comparison
(random_flip best at gen 80: 0.220 vs block 0.185 vs grow_shrink 0.146),
diversity analysis, neutral network (87.8% neutral fraction at +/-10% tolerance).

### Milestone 3 — Full Evolution + Ablation

```bash
jupyter nbconvert --to notebook --execute \
    notebooks/milestone3_notebook.ipynb --inplace \
    --ExecutePreprocessor.timeout=900
```

Key outputs in `milestone3_results/`:
- `scaled_run_log.csv` — 200-generation logbook (best fitness 0.489 voxels)
- `ablation_fitness_curves.png` — 6-condition comparison with 95% CI
- `ablation_mw_tests.csv` — Mann-Whitney U p-values vs. baseline
- `best_robots_3d.png` — 3-D renders of top-3 evolved bodies
- `best_genome.vxa` — VoxCraft-sim-ready XML for best genome

### Milestone 4 — Multi-Objective + MAP-Elites

```bash
jupyter nbconvert --to notebook --execute \
    notebooks/milestone4_notebook.ipynb --inplace \
    --ExecutePreprocessor.timeout=900
```

Key outputs in `milestone4_results/`:
- `pareto_front.png` — NSGA-II Pareto front (distance vs. voxel count)
- `hypervolume_comparison.png` — NSGA-II HV=82.27 vs. random HV=32.69 (2.52x)
- `map_elites_analysis.png` — behaviour-space coverage (36% of 10x10 grid)
- `q25_structural_motifs.png` — top-5 body cross-sections

---

## Running All Tests

```bash
pytest tests/ -v               # 114 tests, all should pass
pytest tests/ -q --tb=short    # quick mode
```

Test breakdown:
- `test_body.py` (2 tests): BodyGenome connectivity
- `test_milestone1.py` (58 tests): representation, simulator, fitness, reflection helpers
- `test_ea.py` (54 tests): all EA operators, diversity function, run_evolution

---

## VoxCraft-sim Integration (Optional — Milestone 3)

`voxcraft_runner.py` falls back to the NumPy simulator automatically when
`voxcraft-sim` is not found. To enable the high-fidelity backend:

```bash
# Build (Linux/WSL)
git clone https://github.com/voxcraft/voxcraft-sim.git
cd voxcraft-sim && mkdir build && cd build
cmake -DCMAKE_BUILD_TYPE=Release .. && make -j$(nproc)
export VOXCRAFT_BIN=$(pwd)/voxcraft-sim

# Verify detection
python -c "from xenobot_alife.voxcraft_runner import status; print(status())"
```

---

## Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| Python | >=3.10 | Core language |
| NumPy | >=1.24 | Array operations, genome encoding |
| SciPy | >=1.10 | Connectivity labelling, statistics |
| DEAP | >=1.4 | Evolutionary algorithm framework |
| matplotlib | >=3.7 | Visualisation and diagnostics |
| pandas | >=2.0 | Result logging |
| PyYAML | >=6.0 | Config loading |
| pytest | >=7.4 | Unit testing |

Install all at once:
```bash
pip install -e ".[dev]" && pip install "deap>=1.4"
```

---

## Key Results Summary

| Experiment | Configuration | Best fitness | Notes |
|-----------|--------------|-------------|-------|
| M1 random sampling | N=1500, sim_steps=100 | 0.014 mean (positive) | 58.8% genomes > 0 |
| M2 baseline EA | mu=30, lambda=60, 100 gen | 0.501 voxels | 2.7x improvement |
| M3 scaled-up EA | mu=50, lambda=100, 200 gen | 0.489 voxels | random_flip mutation |
| M4 NSGA-II Pareto | mu=60, lambda=60, 100 gen | 0.388 voxels (4-cell) | HV 2.52x > random |
| M4 MAP-Elites | 200 init + 800 iter | 0.305 voxels | 36% coverage (distance x symmetry) |

**Ablation study (M3):** All conditions vs. Full EA baseline (mean=0.276):

| Condition | Mean best | p-value | Significant |
|-----------|----------|---------|-------------|
| No Crossover | 0.279 | 0.469 | No |
| No LCC Repair | 0.221 | <0.001 | Yes |
| Random Selection | 0.080 | <0.001 | Yes |
| Single Material | 0.000 | <0.001 | Yes |
| No Mutation | 0.148 | <0.001 | Yes |

---

## Demo Video Outline

A 3-4 minute walkthrough demonstrating:
1. The voxel genome representation and material types (M1)
2. Fitness curve showing evolutionary progress from gen 0 to gen 200 (M3)
3. 3-D renders of the best-evolved xenobot from three evolutionary stages
4. The Pareto front showing locomotion-efficiency tradeoff (M4)
5. MAP-Elites behaviour-space archive showing discovered diversity (M4)

Run `scripts/run_baseline.py` to regenerate artifacts, then view plots in
`milestone3_results/` and `milestone4_results/`.

---

## Contact

Mrunal Kotkar — mrunalsuhas.kotkar@sjsu.edu
