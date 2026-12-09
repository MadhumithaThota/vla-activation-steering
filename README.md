# VLA Steering Research Framework

Implementation of activation control combined with principal steering subspaces, local linear system identification, controllability eigenmodes, LQR/LQT and simulator-based control selection. This extends the earlier independently written CPU prototype; no source from April-48/VLA-Steering was copied, imported or used as a dependency. External robotics libraries and pretrained models are intentionally not reimplemented.

**Status:** 42 local tests passed (including PyTorch), 61 completed CPU experiment episodes across three experiment runs. OpenVLA/LIBERO and RoboMimic integrations are implemented against upstream interfaces but not runtime-validated in the build environment. This is a research framework, not a reproduced robotics benchmark or production robot controller.

## Start here (Windows PowerShell)

Install Python 3.11 from python.org, then open the extracted project folder in PowerShell.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[research]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m steering doctor
.\.venv\Scripts\python.exe -m steering run --config configs/toy_smoke.json --output runs/smoke
```

No GPU, model download, or administrator permission is required for the synthetic benchmark. PyTorch tests skip if PyTorch is not installed. To run every test and the mini neural policy, install CPU PyTorch:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m steering train-mini --output checkpoints/mini.pt
.\.venv\Scripts\python.exe -m steering run --config configs/mini_cpu.json --output runs/mini
```

A small locally generated mini checkpoint and its training report are also included in the ZIP; training is optional if those files are present. It is a synthetic supervised policy, not a foundation VLA.

For Linux/macOS, use `python3 -m venv .venv`, `source .venv/bin/activate`, `python -m pip install -e '.[research]'`, then the same commands with `python`. On macOS use the normal `pip install torch` instead of the Linux/Windows CPU wheel index.

**For full laptop setup and real robotics:** [docs/LAPTOP_SETUP.md](docs/LAPTOP_SETUP.md). For math, experimental design and limitations: [docs/RESEARCH.md](docs/RESEARCH.md). For actual CPU measurements: [results/README.md](results/README.md).

## Research commands

```bash
python -m steering --help
python -m steering inspect --config configs/toy_smoke.json
python -m steering run --config configs/toy_benchmark.json --output runs/benchmark
python -m steering run --config configs/toy_smoke.json --methods baseline pss lqr hybrid combined --steps 20 --output runs/ablation --video
python -m steering sweep --config configs/toy_smoke.json --grid configs/sweep.json --output runs/sweep
```

Each run requires a new/empty output directory. `--keep-going` records episode failures and continues; the command exits nonzero if any episode failed. `--tasks`, `--seeds`, `--initial-ids`, `--steps`, `--methods` override JSON configuration. `save_arrays: true` stores compressed A/B/c/basis matrices per refit. `--video` writes GIFs when the backend exposes an image. Results include raw per-step actions, returns, model fit errors, probe attempts, candidate scores, policy query counts, fallback reasons, paired bootstrap summaries, and plots.

## Layout

```text
steering/
  interfaces.py         # policy, simulator and transition contracts
  torch_adapter.py      # residual output / FFN coefficient input hooks
  subspace.py           # original central-difference SVD
  audit.py              # coordinate sensitivity audit, adaptive/forward probes
  dynamics.py           # affine system identification and held-out transitions
  control.py            # controllability modes, DARE, infinite-horizon LQR
  finite.py             # finite-horizon affine LQT
  research_control.py   # principal, LQR, hybrid, random, finite, height PID
  research_planner.py   # branching, budgets, model reuse, reward scoring
  budget.py             # count model queries and enforce planning cap
  replay_sim.py         # deterministic reset/replay snapshots
  backends/             # synthetic, mini, OpenVLA/LIBERO, RoboMimic
  mini_vla.py           # small supervised neural policy and checkpoint loader
  configuration.py      # JSON experiment configuration
  experiment.py         # paired experiment runner and artifacts
  metrics.py            # statistics, CSV, plots
  cli.py                # doctor / inspect / calibrate / run / sweep / train-mini
configs/                # laptop, benchmark, robotics, parameter sweep profiles
examples/               # original independent prototype examples
scripts/                # Windows CPU and Linux/WSL OpenVLA setup
tests/                 # mathematical, hook, replay, experiment tests
results/                # actual CPU traces, metrics and plots
docs/                  # setup, methods, reproducibility, caveats
```

## Method definitions

- `baseline`: no intervention and no planning calls.
- `random`: random bounded sequences in the selected basis; use `basis: random` to remove response-PSS identification.
- `pss`: controllability eigenmode sequences in the response-PSS basis.
- `lqr`: infinite-horizon target feedback in the selected basis.
- `hybrid`: principal feedforward plus either nominal-trajectory feedback or target-directed LQR.
- `finite`: finite-horizon affine LQT toward the target.
- `pid`: height-axis PID mapped to activation controls using the corresponding B row; requires `height_axis`.
- `combined`: evaluates principal, LQR, both hybrids, finite LQT and optional height PID, then chooses the best simulator return.

All steering methods include the zero-control candidate; exact score ties select it. `basis: pss` is default for all methods except baseline (which does not construct a basis). This means `lqr` is already LQR in a principal activation subspace, not a full-dimensional LQR. Use a random-basis sweep to isolate the benefit of response-PSS. The combined method evaluates more candidates, so it is not query-budget matched by default.

## Real VLA quick path (Linux/WSL, NVIDIA GPU)

Follow the full setup guide before running these commands. The default LIBERO profile runs baseline only because LQR requires a task-specific target. A successful calibration rollout from a separate initial state can produce a target; a failed calibration deliberately does not invent one.

```bash
python -m steering inspect --config configs/libero_spatial.json
python -m steering run --config configs/libero_spatial.json --steps 3 --output runs/libero_baseline_smoke
python -m steering calibrate --config configs/libero_spatial.json --task 0 --initial-id 0 --steps 220 --output runs/libero_target.json
python -m steering run --config configs/libero_spatial.json --target-file runs/libero_target.json --methods baseline pss lqr hybrid combined --steps 3 --output runs/libero_steer_smoke
```

The 3-step runs are plumbing checks, not success-rate evaluations. Do not use the same initial-state ID for calibration and evaluation. The default eval ID is 1. See setup guide for the full-length experiment and GPU constraints.


## Independence and sources

The mathematical implementation is NumPy and the intervention code is PyTorch. No control-system package implements the algorithm on our behalf. Upstream dependencies used only for their own model/environment APIs: [OpenVLA](https://github.com/openvla/openvla), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [RoboMimic](https://robomimic.github.io/docs/). The provided reference repository was a scope reference, not a source-code dependency. The neuron audit and height PID are independently chosen heuristics, not reproductions of CTRL-STEER's learned selector or PPO training. Respect upstream checkpoint and dataset licenses.
