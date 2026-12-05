# Carrier Trajectory Planning and Control

Moving-deck wave-induced adhesion-aware trajectory planning and preview NMPC tracking control for a carrier-based aircraft towbarless towing system (CVN-78 full-deck dispatch missions).

## Overview

This repository implements a physically coupled, one-way **Wave $\to$ 3-DOF Deck Motion $\to$ Articulated Towbarless Towing System** simulation, causal wave forecasting, adhesion-aware spatiotemporal path planning, and implicit orthogonal-collocation preview NMPC tracking stack:

- **Environment & Wave-Deck Coupling (`cts_sim/environment/`)**:
  - ITTC two-parameter modified Pierson–Moskowitz directional short-crested wave synthesis with Rayleigh random amplitudes (`M_dir(χ)`) and ship roll resonance, plus compatibility layer (`M_uni`).
  - Exact 3D moving-deck rigid-body non-inertial kinematics (`R_y(θ) R_x(φ)`), spatial lever-arm coupling, and two-layer collision checking (exact `Shapely` solid clearance `d_safe = 0.80 m` + wheel-track deck-edge boundary `d_edge = 0.80 m`) with conservative SDF lookup.
- **Causal Wave Forecasting (`cts_sim/prediction/`)**:
  - Direct multi-step ridge VAR (`Direct-VAR`), recursive VAR, analytical Wiener upper bound, `RBF-KELM`, `ZOH`, `Zero-Mean`, `Damped-Hold`, and online adaptive VAR benchmarks across Sea States 3–6 and external ship observations.
- **Articulated Dynamics & Contact (`cts_sim/dynamics/`)**:
  - 8-DOF constrained two-body planar dynamics with free-hitch KKT constraints, 6-wheel normal load distribution with lateral load transfer, coupled wheel friction circles, linearly implicit Rosenbrock–KKT stepping (eliminating zero-speed tire stiffness chatter), and analytical minimax static-hold equilibrium with hysteresis.
- **Adhesion-Aware Spatiotemporal Planning (`cts_sim/planning/`)**:
  - Unbiased conditional 90th-percentile wheel adhesion risk field (`P_flat`, `P0`, `P_env`, `P1`, `P_oracle`).
  - Time-Expanded Hybrid A* and Homotopy $(s,t)$ Dynamic Programming with three-checkpoint event-triggered replanning (`ckpt1_departure`, `ckpt2_turn_gate`, `ckpt3_zero_speed_gear_switch`) and peak-avoidance waiting.
  - Stage-2 Corridor NLP (`CasADi + IPOPT`, 2-point Radau IIA collocation vectorized via `node.map(2*n)` and 14-disc (12+2) convex safe boxes) producing zero-future-leakage dynamically consistent reference snapshots.
- **Five-Tier Control Ladder (`cts_sim/control/`)**:
  - `C_kin` (Pure Pursuit + Reverse LQ + Speed PI), `C0_zoh` (ZOH-Deck NMPC), `C0_mean` (Zero-Mean NMPC), `C1` (VAR-Preview NMPC), and `C_oracle` (Oracle-Preview NMPC), with segmented cruise Riccati terminal cost and shrinking-horizon terminal docking.
- **Experiments, Preregistered Statistics & Bilingual SCI Figures (`cts_sim/experiments/`, `scripts/`)**:
  - Paired Wilcoxon / Hodges–Lehmann with bootstrap 95% CIs, exact McNemar binary tests, Holm–Bonferroni FWER control, overall & per-mission reporting, and 600 DPI / vector PDF publication figures in Chinese and English.

## Primary Real-Deck Missions (CVN-78)

Defined in [configs/scenes_s1_s2_s3.json](configs/scenes_s1_s2_s3.json) and bound in [cts_sim/scenario_binding.py](cts_sim/scenario_binding.py):

| Scene ID | Route | Operational Archetype | Corridors & Wave Headings |
| :--- | :--- | :--- | :--- |
| `M1_T03_P07` | `T03 → P07` | Cross-deck dual-corridor return & reverse parking | Dual homotopy (`port_north` / `starboard_south`), `χ = ±45°` |
| `M2_P07_T04` | `P07 → T04` | Emergency launch-station positioning | Single port-lane corridor, `χ = +45°` |
| `M3_P05_S03` | `P05 → S03` | Stern parking to starboard support bay maintenance transfer | Island transit + edge clearance, `χ = +45°` |
| `M4_P15_P13` | `P15 → P13` | High-density parking reallocation (`-45°` diagonal reverse entry) | Bow-to-mid-deck diagonal slot, `χ = +45°` |

Abstract mechanism benchmarks (`S1`, `S2`) and legacy alias (`S3`) are retained for controlled cross-validation.

## Quick Start

```bash
# Install dependencies (Python >= 3.11; tested on Python 3.13)
pip install -e .

# Run full unit and integration test suite
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -v

# Run CVN-78 real-deck showcase (4 missions, SS5 r3, Track A + Track B)
python scripts/run_experiments.py --mode real_showcase --workers 8 --save-traces

# Generate bilingual SCI publication figures and preregistered statistics
python scripts/generate_figures.py --results-dir results/experiments_real_showcase --langs zh en
```

Other presets in `scripts/run_experiments.py`:
- `--mode real_smoke`: fast end-to-end verification on real CVN-78 missions
- `--mode real_golden`: multi-sea-state (`SS3–SS6`) multi-departure golden statistical suite
- `--mode full`: full `SS3–SS6 × r3–r22 × μ ∈ {0.60, 0.40}` real-deck statistical matrix (supports `--scenes` and `--sea-states` filters)
- `--mode benchmark_golden` / `--mode benchmark_full` / `--mode sensitivity`: retained `S1`/`S2` mechanism benchmarks and physical sensitivity ablations

## Standalone Simulation

Run `python scripts/run_simulation.py` for a single waveform and route. Edit the
**顶部配置区** at the top of [scripts/run_simulation.py](scripts/run_simulation.py)
to choose the endpoints, parked aircraft, sea state, wave seed and heading,
planner and controllers, and figure options. A scene preset takes priority.
Custom runs start with `P01` through `P16` occupied and all `S` and `T` bays
empty. A matching frozen mission reuses its corridors when every corridor
clears the active obstacles and deck edge. Otherwise the simulator synthesizes
a forward leg and reverse docking leg. Both safety margins are 0.80 m.

Use station IDs such as `T04` or explicit coordinates such as
`{"x": 110, "y": 30, "psi_deg": 0, "frame": "E"}`. Positions are in metres and
angles in degrees. Frame `E` places the aircraft evaluation point and frame `M`
places the aircraft main-gear midpoint. Default occupancy clears parked aircraft
that conflict with an endpoint. An explicit `--occupied` list reports endpoint
conflicts as configuration errors. Pass `--occupied` with no IDs for an empty
parking set.

~~~bash
python scripts/run_simulation.py --start T03 --goal P07 --planner P_flat --controllers C0_mean --no-save-figures --no-show
python scripts/run_simulation.py --start T04 --goal P08 --planner P_flat --controllers C0_mean --save-figures --no-show --formats png --dpi 150
python scripts/run_simulation.py --start E:110,30,0 --goal E:130,30,0 --occupied --planner P_flat --compare-planners P0 --controllers C0_mean C1
~~~

Each controller replays the same Stage-2 reference on the same waveform.
Comparison planners contribute Stage-1 paths to Figure 1. Successful runs
produce three separate figures under `OUTPUT_DIR` when saving is enabled.

| Output stem | Contents |
| --- | --- |
| `fig1_path_planning` | Planned paths, swept envelopes, and replanning checkpoints |
| `fig2_trajectory_tracking` | Reference and tracked paths, enlarged docking detail, and terminal acceptance |
| `fig3_control_response` | Commands, speed, articulation, wheel loads, adhesion demand, and tracking errors |

`SAVE_FIGURES="ask"` (or `--ask-save`) prompts in an interactive terminal.
`SHOW_FIGURES="auto"` opens windows when an interactive backend is available.

## Mission Suite

Run `python scripts/run_mission_suite.py` to benchmark the ten station pairs in
[`configs/mission_suite.json`](configs/mission_suite.json) at SS4, SS5, and SS6.
Five `P → S` support transfers cover all five deck parking zones.
Track A evaluates planner–controller combinations. Track B replays the four
controllers on a shared `P_flat` reference for each waveform. Edit the **顶部配置区**
in [`scripts/run_mission_suite.py`](scripts/run_mission_suite.py) or use `--help`
for command-line overrides.

~~~bash
python scripts/run_mission_suite.py --missions R6_T04_S04 --sea-states 5 --workers 2 --formats png --dpi 150 --output-dir results/mission_suite_r6
~~~

The runner saves `trials_summary.csv`, `environment_metadata.json`, and
`mission_summary.md` and `.json`. Each mission gets three standalone figures
under `figures/<mission_id>/`, using SS5 by default. If the selected batch
excludes SS5, figures use the first selected sea state unless overridden.
Use `--no-save-traces` to keep only figures and summaries, or `--no-figures`
to skip rendering.
Use `--save-trace` to export controller traces to the output directory.
