# Laptop execution guide

## 1. Choose a path

| Path | OS | Approximate resources | What it validates |
|---|---|---|---|
| Synthetic NumPy | Windows/macOS/Linux | CPU, ordinary laptop RAM | All core math and control selection |
| Mini neural policy | Windows/macOS/Linux | CPU, PyTorch; ordinary laptop RAM | Actual hooks, frozen network, neural policy rollout |
| OpenVLA 7B + LIBERO | Linux/WSL2 recommended | NVIDIA GPU; 24 GB VRAM recommended for BF16, 32 GB system RAM and 40+ GB free disk are sensible starting points | Real pretrained VLA + robotics task |
| RoboMimic BC | Linux/WSL2 recommended | CPU may suffice for low-dimensional BC, GPU for image BC | Deterministic BC policy + simulator (not language VLA) |

Resource figures are planning estimates, not guarantees. A 7B model alone needs roughly 14 GB for 16-bit weights, before vision encoders, caches and runtime overhead. 4-bit/8-bit loading is optional and unverified; even 8–12 GB VRAM may be insufficient depending on model and runtime. CPU OpenVLA is technically configurable but not practical for repeated planning queries. Start with CPU toy and mini paths even if you have a GPU.

## 2. Windows native CPU

1. Install 64-bit Python 3.11 from https://www.python.org/downloads/ (include Python Launcher). Extract the ZIP and open the `vla_steering_research` directory in VS Code or PowerShell.
2. Run the following commands from that directory. They use the virtual environment's Python directly, avoiding PowerShell activation-policy issues.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[research]"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m steering doctor
.\.venv\Scripts\python.exe -m steering inspect --config configs/toy_smoke.json
.\.venv\Scripts\python.exe -m steering run --config configs/toy_smoke.json --output runs/smoke
```

If `py` is unavailable but `python --version` shows Python 3.10–3.12, substitute `python -m venv .venv`. You can also run `powershell -ExecutionPolicy Bypass -File scripts/setup_cpu.ps1` if you have reviewed the script; this is optional. No administrator privileges are required for the Python setup.

3. Open `runs/smoke/summary.json`, `episodes.csv`, `returns.png`, `success.png`, `queries.png`, and `traces/`. A short smoke run may not reach the success threshold; that is expected. Run the longer paired benchmark:

```powershell
.\.venv\Scripts\python.exe -m steering run --config configs/toy_benchmark.json --output runs/benchmark
```

4. Install PyTorch for the neural path and all tests:

```powershell
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m steering train-mini --output checkpoints/mini.pt
.\.venv\Scripts\python.exe -m steering run --config configs/mini_cpu.json --output runs/mini
```

The included mini checkpoint is generated from 4,096 synthetic training samples (80/20 split). `train-mini` replaces it with a newly trained checkpoint. This training is separate from steering; the policy is frozen during experiments.

## 3. Linux/macOS CPU

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[research]'
python -m pytest -q
python -m steering run --config configs/toy_smoke.json --output runs/smoke
```

For the mini path install `torch` (normal pip on macOS; CPU index on Linux if desired), then use the same train/run commands as above. Apple Silicon MPS is not used by the included mini path; it runs on CPU.

## 4. OpenVLA + LIBERO on Windows via WSL2

This is the **untested external-integration path**. It requires compatible NVIDIA drivers, a GPU, a checkpoint download, and MuJoCo rendering. Do not install the old LIBERO full requirements into your Windows CPU environment: they conflict with OpenVLA's Transformers versions. Use a separate Python 3.10 Linux environment.

### 4.1 Install WSL and verify GPU

In an administrator PowerShell, if WSL is not installed:

```powershell
wsl --install -d Ubuntu
```

Restart if requested. Install/update the Windows NVIDIA driver supporting WSL CUDA from NVIDIA's official site; do not install a Linux display driver inside WSL. In Ubuntu:

```bash
nvidia-smi
sudo apt update
sudo apt install -y git build-essential libgl1 libegl1 libglfw3 libosmesa6 libglib2.0-0
```

Package names vary by Ubuntu release; install the equivalent GL/EGL/Mesa libraries if apt reports a renamed package. Copy the extracted repo to the Linux filesystem (e.g. `~/vla_steering_research`) for better I/O performance. `nvidia-smi` must show the GPU before continuing. If you use native Linux, skip WSL installation.

### 4.2 Create Python 3.10 environment

Install Miniforge or Miniconda for Linux if not already installed (https://github.com/conda-forge/miniforge). Then:

```bash
conda create -n vla-research python=3.10 -y
conda activate vla-research
cd ~/vla_steering_research
bash scripts/setup_libero.sh
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
python -m steering doctor
```

The script installs PyTorch 2.2.0/CUDA 12.1 wheels, Transformers 4.40.1, the compatible model libraries, robosuite 1.4.1, MuJoCo, and the official LIBERO environment. It clones only the official LIBERO dependency, not the reference steering repo. It prints the LIBERO Git revision; set `LIBERO_REVISION` before running to pin a known commit. The compatibility profile is based on upstream documented versions but has not been installed/tested in this environment. `pip check` catches dependency conflicts. On first LIBERO import, its path configuration prompt may appear; use the default paths unless you have a custom dataset location.

If EGL fails in WSL, try CPU offscreen rendering in a fresh shell:

```bash
export MUJOCO_GL=osmesa
export PYOPENGL_PLATFORM=osmesa
```

If `nvidia-smi` works but PyTorch CUDA does not, verify the wheel, driver and environment. Avoid mixing CPU PyTorch with the CUDA environment. Official upstream references: https://github.com/openvla/openvla and https://github.com/Lifelong-Robot-Learning/LIBERO.

### 4.3 Inspect and run baseline first

The supplied profile uses `openvla/openvla-7b-finetuned-libero-spatial`, task 0, initial-state ID 1, automatic FFN down-projection input intervention. The first model load downloads the checkpoint from Hugging Face; this may require substantial disk space and time. The profile explicitly enables custom checkpoint code (`trust_remote_code`); review the model source before running and optionally pin `backend.revision` to a trusted commit. Use a trusted model only. No full training dataset is required for inference.

```bash
python -m steering inspect --config configs/libero_spatial.json
python -m steering run --config configs/libero_spatial.json --steps 3 --output runs/libero_baseline_smoke
```

Inspect prints available observation keys, chosen module, activation width, action, and one-action deterministic replay check. If automatic layer selection fails, set `backend.layer` to an appropriate named module and `backend.activation_dim` if necessary. If the normalization key is wrong, the error lists available keys. `backend.site: "input"` is the FFN coefficient hook; `"output"` is a residual/output hook. The 3-step run is not a benchmark.

For low VRAM, edit a copy of the config: set `"quantization": 4`, optionally `"dtype": "float16"`, install a compatible `bitsandbytes` version in the Linux environment, and retry inspect. This is experimental and not guaranteed to fit or produce the same responses. Use a GPU with sufficient memory if it fails. FlashAttention is not required by our default `attention: eager` path.

### 4.4 Get a target and run the steering algorithm

LQR needs a desired encoded state, not merely a natural-language instruction. The default state is the concatenation of end-effector position and gripper joint positions. It is a limited proxy for task completion; for object manipulation, add relevant object-state keys and use a task-specific goal representation. All target values must follow the same key order and optional state scaling as the encoder. Do not fabricate target coordinates.

Use a separate successful baseline calibration trajectory:

```bash
python -m steering calibrate --config configs/libero_spatial.json --task 0 --initial-id 0 --steps 220 --output runs/libero_target.json
```

If calibration fails, no target file is written. Try another calibration ID (exclude it from evaluation), or derive a target from a successful demonstration and set `backend.target` or `backend.targets` in JSON. Calibration files enforce backend/suite/encoding match and disjoint LIBERO initial IDs. A manually supplied target is your responsibility; document its provenance.

```bash
python -m steering run --config configs/libero_spatial.json --target-file runs/libero_target.json --methods baseline pss lqr hybrid combined --steps 3 --output runs/libero_steer_smoke
```

Once all methods execute with nonzero probe responses and no unexpected fallback, try a longer evaluation on held-out initial IDs:

```bash
python -m steering run --config configs/libero_spatial.json --target-file runs/libero_target.json --methods baseline pss lqr hybrid combined --initial-ids 1 2 3 --steps 220 --output runs/libero_ablation --keep-going
```

This can be extremely slow: a planning step can use dozens or hundreds of VLA queries, and reset/replay re-executes committed simulator actions. Measure a single planning step first. Increase `refit_interval`, lower `probes`, `horizon`, `option_rank` and `train_branches` for a smoke test, but record the changed budget. `query_budget` is a hard cap per planning call, excluding the one committed query; on exhaustion the planner falls back to baseline and logs why. `strict: true` instead fails on exhausted budget or zero probe response.

LIBERO rewards are sparse. With `shaping_weight: 0`, if no short-horizon candidate succeeds, exact ties select baseline. For exploratory runs, use a small positive `shaping_weight` in a separate config to add potential-based progress toward the encoded target. Report it as a separate experiment; raw task reward and success remain unchanged. Do not confuse distance to a calibration pose with true task success.

### 4.5 Troubleshooting

| Symptom | Action |
|---|---|
| CUDA OOM | Close GPU apps; use a larger GPU; try experimental quantization; do not keep several models loaded |
| Zero response Gram matrix | Inspect activation width; try different layer/site, `tokens: all`, larger probe epsilon; see `probe_attempts` in trace |
| Replay mismatch | Stop; deterministic branching assumption failed. Check simulator versions, seeds, render settings, and policy state. Do not disable the check just to obtain results |
| LQR unavailable | Inspect controllability rank, fit rank, held-out RMSE, Riccati error; try finite-horizon controller, more excitation, or lower-dimensional state |
| All candidates baseline | Sparse rewards, small probe response, or weak local model; inspect scores and fallback logs |
| Missing target | Run successful calibration or supply a documented demonstration-derived target |
| Dependency error | Use a fresh Python 3.10 environment; compare pinned versions with official upstream docs; record any changes |

## 5. RoboMimic optional backend

RoboMimic is a separate policy/simulator family, not necessarily a language-conditioned VLA. Use a separate Linux environment matching your checkpoint's RoboMimic and robosuite versions. The adapter supports deterministic feed-forward BC only; it rejects RNN, transformer, GMM, Gaussian, VAE and other non-BC checkpoints because replaying simulator state alone is insufficient for stateful or stochastic policies.

1. Follow https://robomimic.github.io/docs/ for installation and a trusted feed-forward BC checkpoint (e.g. Lift). Checkpoint format and simulator version must match. You can use the official pretrained-model tutorial or train a BC policy. Do not load untrusted `.pth` files; they can contain pickled code.
2. In that environment install this repo with `python -m pip install -e '.[research]'`. Put the checkpoint at `checkpoints/lift_bc.pth` or edit `configs/robomimic_bc.json` to point to it. Confirm `state_keys` from inspect.
3. Run:

```bash
python -m steering inspect --config configs/robomimic_bc.json
python -m steering run --config configs/robomimic_bc.json --steps 3 --output runs/robo_baseline_smoke
python -m steering calibrate --config configs/robomimic_bc.json --initial-id 0 --steps 200 --output runs/robo_target.json
python -m steering run --config configs/robomimic_bc.json --target-file runs/robo_target.json --methods baseline pss lqr hybrid combined --steps 3 --output runs/robo_steer_smoke
```

The adapter uses a checkpoint's observation normalization and environment metadata. It does not use the task string as language conditioning. For calibration and evaluation use disjoint reset seeds (`seed + initial_id`). Real execution was not validated here.

## 6. Publish your own Git repository (optional)

The ZIP is the complete local source tree, not an already-published remote. From the extracted root:

```bash
git init
git add .
git commit -m "Independent activation control and PSS research framework"
```

Create an empty GitHub repository yourself, then add its remote and push. Do not commit external model checkpoints, private datasets, virtual environments, or large generated run directories. The `.gitignore` covers common generated artifacts. The supplied `results/` are small CPU reference artifacts intended to be kept.
