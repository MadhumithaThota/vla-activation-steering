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

System Architecture
Overview

VLA Activation Steering is a framework for controlling Vision-Language-Action (VLA) models through interventions in their internal neural network activations.

Rather than fine-tuning model parameters, the framework identifies controllable directions in the activation space and uses system identification and optimal control techniques to determine how these directions should be modified to influence robot behavior.

The architecture consists of five major components:

VLA Model Adapter: Captures and modifies intermediate neural network activations.
Activation Probing and Subspace Discovery: Identifies activation directions that have measurable effects on robot behavior.
System Identification: Learns a local dynamical model describing the relationship between activation steering inputs and robot state transitions.
Control and Planning: Calculates steering interventions using PSS, LQR, LQT, PID, and hybrid controllers.
Simulation and Evaluation: Executes candidate interventions and measures their performance.
Architecture Diagram
mermaid
flowchart TD
    A[Image + Language Instruction] --> B[VLA Model]
    B --> C[Activation Extraction]
    C --> D[Activation Adapter]

    D --> E[Activation Probing]
    E --> F[Principal Steering Subspace]
    F --> G[System Identification]

    G --> H[Learned Dynamics Model]

    H --> I[Control and Planning]
    I --> J[PSS / LQR / LQT / PID / Hybrid]

    J --> K[Steering Intervention]
    K --> D

    D --> L[Action Prediction]
    L --> M[Robot Simulator]
    M --> N[State Transition and Reward]

    N --> E
    N --> G
    N --> I

    M --> O[Metrics and Evaluation]

1. VLA Model Adapter

Implementation: steering/torch_adapter.py

The adapter provides an interface between the pretrained VLA model and the activation steering framework.

Its responsibilities include:

Accessing intermediate neural network activations.
Registering PyTorch forward hooks.
Capturing activation representations at selected layers.
Applying activation modifications during inference.
Returning the modified model output for action generation.

The framework supports two intervention locations:

Residual output hooks.
Feed-forward network coefficient input hooks.

Let the original activation be:

ℎ
𝑙
∈
𝑅
𝑑

An activation intervention modifies it as follows:

ℎ
𝑙
′
=
ℎ
𝑙
+
Δ
ℎ
𝑙

The modified activation is propagated through the remaining network layers to generate the robot action.

Importantly, the original model weights remain unchanged.

2. Activation Probing and Principal Steering Subspace

Implementation:

steering/audit.py
steering/subspace.py

The objective of activation probing is to identify directions in the activation space that produce meaningful changes in robot behavior.

Activation Probing

The framework perturbs selected activation coordinates and measures the corresponding changes in robot state.

For a baseline activation 
ℎ
, a perturbed activation is:

ℎ
𝑖
′
=
ℎ
+
𝜖
𝑒
𝑖

where:

𝜖
 is the perturbation magnitude.
𝑒
𝑖
 is a coordinate basis vector.

The resulting behavioral response is measured as:

Δ
𝑦
𝑖
=
𝑦
(
ℎ
+
𝜖
𝑒
𝑖
)
−
𝑦
(
ℎ
)

The framework uses these responses to estimate activation sensitivity.

Principal Steering Subspace (PSS)

The measured responses are organized into a sensitivity matrix:

𝑀
=
[
Δ
𝑦
1
,
Δ
𝑦
2
,
…
,
Δ
𝑦
𝑛
]

Singular Value Decomposition is then applied:

𝑀
=
𝑈
Σ
𝑉
𝑇

The dominant singular directions are used to construct a lower-dimensional steering subspace.

This reduces the dimensionality of the steering problem and focuses control on activation directions with measurable behavioral effects.

The resulting steering basis is used by downstream controllers.

3. System Identification

Implementation: steering/dynamics.py

After discovering useful steering directions, the framework estimates how steering interventions affect robot state transitions.

A local linear dynamical model is fitted:

𝑥
𝑡
+
1
=
𝐴
𝑥
𝑡
+
𝐵
𝑢
𝑡
+
𝑐

where:

𝑥
𝑡
: Robot state at time 
𝑡
.
𝑢
𝑡
: Steering coefficients in the learned activation subspace.
𝐴
: State transition matrix.
𝐵
: Steering influence matrix.
𝑐
: Constant offset.

The matrices are estimated using observed state transitions and steering inputs.

The resulting model allows the controller to predict how different steering interventions may influence future robot states.

Model accuracy is evaluated using held-out transitions.

4. Control and Planning

Implementation:

steering/control.py
steering/finite.py
steering/research_control.py
steering/research_planner.py

The learned dynamics model is used by different control algorithms to calculate activation steering inputs.

Principal Steering (PSS)

Uses the learned principal steering directions to construct activation interventions.

Linear Quadratic Regulator (LQR)

Uses feedback control to minimize deviations from a desired target while penalizing excessive steering inputs.

The objective is:

𝐽
=
∑
𝑡
(
𝑥
𝑡
−
𝑥
∗
)
𝑇
𝑄
(
𝑥
𝑡
−
𝑥
∗
)
+
𝑢
𝑡
𝑇
𝑅
𝑢
𝑡

The optimal feedback policy is calculated using the Discrete Algebraic Riccati Equation.

Linear Quadratic Tracking (LQT)

Extends optimal control to finite-horizon trajectory tracking.

Rather than optimizing only for a final target, LQT minimizes deviations from a desired sequence of states.

PID Controller

Implements a height-axis feedback controller that maps height error into steering inputs.

Hybrid Controller

Combines principal steering with feedback control to incorporate both learned steering behavior and state-dependent corrections.

Combined Controller

Evaluates multiple controller candidates using simulator feedback and selects the candidate with the best measured return.

5. Simulation and Evaluation

Implementation:

steering/replay_sim.py
steering/experiment.py
steering/metrics.py
steering/budget.py

The simulation layer provides a controlled environment for evaluating activation steering methods.

The framework supports deterministic replay and simulator snapshots for reproducible candidate evaluation.

Experiments record:

Episode return.
Robot state trajectories.
Activation steering coefficients.
Dynamics model prediction errors.
Simulator query counts.
Candidate controller performance.
Controller fallback behavior.

The metrics module generates experiment summaries, CSV outputs, and plots for comparing different steering strategies.

Implementation Workflow

A typical experiment follows these stages:

Initialize the VLA model and simulator.
Capture intermediate neural network activations.
Run activation probing experiments.
Construct a principal steering subspace using SVD.
Collect state transitions under steering interventions.
Fit the local linear dynamics model.
Initialize the selected control algorithm.
Generate candidate steering interventions.
Evaluate candidate interventions using simulator feedback.
Apply the selected activation intervention.
Record robot trajectories and performance metrics.
Repository Structure
text
vla-activation-steering/
│
├── configs/
│   ├── toy_smoke.json
│   └── sweep.json
│
├── steering/
│   ├── interfaces.py
│   ├── torch_adapter.py
│   ├── subspace.py
│   ├── audit.py
│   ├── dynamics.py
│   ├── control.py
│   ├── finite.py
│   ├── research_control.py
│   ├── research_planner.py
│   ├── replay_sim.py
│   ├── mini_vla.py
│   ├── experiment.py
│   ├── metrics.py
│   ├── budget.py
│   └── cli.py
│
├── tests/
│
├── results/
│
└── README.md

Experimental Methods

The framework supports the following experimental configurations:

Method	Description
Baseline	Original VLA without activation steering
Random	Random steering basis
PSS	Principal steering subspace
LQR	Feedback-based optimal control
LQT	Finite-horizon trajectory tracking
Hybrid	Principal steering combined with feedback
PID	Height-axis feedback controller
Combined	Simulator-based selection among controller candidates

These experiments allow comparisons between learned steering directions, random interventions, and different control strategies.

Research Limitations

The current implementation has several important limitations:

The local linear dynamics model approximates system behavior and may not capture nonlinear robot dynamics.
The discovered steering directions may depend on the task, environment, and initial robot state.
Activation interventions can affect multiple aspects of model behavior.
The effectiveness of steering depends on the selected activation layer and intervention magnitude.
Simulator performance does not automatically imply real-world robot performance.
OpenVLA/LIBERO and RoboMimic integrations require additional runtime validation.

The framework should therefore be interpreted as a research platform for investigating activation-space control rather than a fully validated real-world robotic control system.

## Independence and sources

The mathematical implementation is NumPy and the intervention code is PyTorch. No control-system package implements the algorithm on our behalf. Upstream dependencies used only for their own model/environment APIs: [OpenVLA](https://github.com/openvla/openvla), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO), [RoboMimic](https://robomimic.github.io/docs/). The provided reference repository was a scope reference, not a source-code dependency. The neuron audit and height PID are independently chosen heuristics, not reproductions of CTRL-STEER's learned selector or PPO training. Respect upstream checkpoint and dataset licenses.
