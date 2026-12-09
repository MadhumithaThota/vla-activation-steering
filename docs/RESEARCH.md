# Research method and experimental protocol

## 1. Problem formulation

Given a frozen policy π(o, ℓ), a branchable simulator p(o' | o, a), a prompt ℓ and an encoded target ξd, choose activation perturbations that maximize simulated return. The intervention is δ = S u, where S is a low-dimensional orthonormal activation basis. No policy weight updates occur during steering.

We choose ξ = f(o), a configurable observable state vector (e.g. position and velocity in the toy robot, end-effector and gripper coordinates in LIBERO). This is a design choice, not a claim that ξ is the full simulator state or that the representation is Markov. A new backend may supply a different encoder via the `Episode` contract. The current real backends do not implement learned latent-state estimation. The desired state is explicit or obtained from a successful calibration trajectory, not inferred from language by a separate model.

## 2. Activation intervention

For a selected tensor h, the hook applies h' = h + δ. Output mode intercepts a residual/hidden output. Input mode intercepts the first tensor argument of a module; at a gated FFN down-projection this tensor contains the intermediate coefficients before projection into the residual stream. The latter changes FFN coefficients without changing projection weights. The hook handles [batch, hidden] and [batch, tokens, hidden], preserving tuple metadata. `tokens: last` changes the last token; `all` broadcasts across tokens. During autoregressive generation the hook is applied on every invocation of the chosen module. Hook handles are removed in a `finally` block. Inference mode and frozen parameters prevent training updates. The implementation is single-threaded and assumes deterministic, stateless policy inference.

## 3. Response principal subspace

Sample an orthonormal sketch D ∈ R^(d×p) in activation space, optionally restricted to coordinates selected by an audit. For each observation and direction d_i, evaluate

    J_i = [π(o,ℓ,+εd_i) - π(o,ℓ,-εd_i)] / (2ε).

The forward-difference alternative uses the nominal action in place of the negative perturbation. Stack action responses across observations, optionally normalize action coordinates by configured scales, and divide by sqrt(number of observations). SVD gives J = U Σ Vᵀ. Choose S = D V_r. This is principal within the sampled sketch, not necessarily the global activation space. The energy fraction is sum of retained squared singular values divided by the total squared singular values of J.

The neuron audit ranks sampled individual coordinates by RMS finite-difference action sensitivity; `audit_count` controls how many coordinates are sampled and `audit_keep` restricts the sketch to the highest scores. This is an independent heuristic, not the learned neuron selector from CTRL-STEER. The default audit is disabled because coordinate probing is expensive. The random-basis ablation replaces the response SVD with a random orthonormal basis.

OpenVLA outputs discrete action tokens, so small perturbations may produce identical decoded actions. `epsilon_multipliers` retries the same sketch at larger magnitudes. A zero response at all configured magnitudes is a recorded failure/fallback, never repaired by inventing eigenvalues or injecting artificial noise. Large epsilon may invalidate the local linear assumption; log and tune it on calibration data.

## 4. Local dynamics

Collect branches from the current simulator snapshot using random bounded u, including occasional zero intervention. Fit

    ξ_{k+1} = A ξ_k + B u_k + c

by ridge least squares, with an unpenalized intercept. The centered design matrix is solved using augmented least squares rather than normal equations. `ridge: 0` gives ordinary least squares. Validation branches use held-out random controls from the same root snapshot. This is a local prediction diagnostic, not independent out-of-distribution generalization; for a stochastic snapshot the same RNG trajectory can be shared across branches. Log train/validation RMSE, design rank and condition number. `max_validation_rmse` optionally rejects poor fits. A cache can reuse the fit for `refit_interval` committed steps; `max_model_drift` can force early refitting.

## 5. Controllability and principal control options

For horizon H, C = [B, AB, ..., A^(H-1)B]. The standard state-space Gramian is CCᵀ. The supplied algorithm instead uses the input-space matrix CᵀC. If C = UΣVᵀ, its nonzero eigenvalues are λ_i = σ_i² and eigenvectors v_i are the right singular vectors. We compute these using SVD for numerical stability. The candidate is sqrt(λ_i) v_i. Because C is ordered by increasing powers of A, its input blocks are in reverse chronological order. Reshape into H×m and reverse the rows before rollout. Evaluate both signs and configured amplitudes; bound each control's L2 norm by `radius`. Log controllability rank and retained eigenvalues.

## 6. Infinite-horizon LQR and finite-horizon LQT

For quadratic costs Q (PSD) and R (PD), solve the DARE by fixed-point iteration:

    P = Q + AᵀPA - AᵀPB (R + BᵀPB)^(-1) BᵀPA
    K = (R + BᵀPB)^(-1) BᵀPA.

Check convergence, residual and spectral radius of A−BK. If the DARE fails, do not silently use an unstable gain. The affine equilibrium input is the least-squares solution to B u_eq = ξd − Aξd − c. Its residual is logged. Target feedback is u = u_eq − K(ξ−ξd). A nonzero equilibrium residual means the target is not exactly reachable as a fixed point under the fitted dynamics.

Finite-horizon LQT uses backward dynamic programming for affine dynamics and a time-indexed reference r_t and nominal control v_t. It minimizes the sum of state and input quadratic tracking errors plus terminal cost. With value V_{t+1}(x) = xᵀPx + 2pᵀx + constant, let G = R+BᵀPB, L = BᵀPA, z = Pc+p, g = Bᵀz−Rv_t. The optimal affine input is −G⁻¹Lx−G⁻¹g. Update P and p backward. This finite-horizon solution does not require a stabilizing infinite-horizon DARE. Norm clipping is applied after computing the unconstrained controller; it is not an exact constrained quadratic program.

Hybrid candidates include (a) principal sequence plus feedback around its predicted nominal trajectory, and (b) principal feedforward plus LQR toward the target. Optional finite-horizon hybrid candidates track the nominal sequence with LQT. Height PID maps scalar error to the B-row direction for a chosen state coordinate; it resets integral/derivative state for each branch and bounds the integral. This is a heuristic baseline, not a learned controller.

## 7. Simulator selection

For each candidate, restore the same root state, query the frozen policy with lifted controls, step the simulator and accumulate discounted reward. Optional intervention penalty and potential-based shaping are separate from raw task return:

    score = Σ γ^t [r_t − β ||u_t||² + w(γ Φ(ξ_{t+1}) − Φ(ξ_t))],
    Φ(ξ) = −||ξ−ξd||, with terminal potential 0.

The default is raw discounted reward (β=w=0). Exact ties choose the first candidate, baseline. Only the winning first control is committed. Replan at the next observation. The baseline method skips all planning. Each plan can enforce a hard policy-query cap; exhausted plans fall back to zero intervention or fail in strict mode. The committed action is counted separately. Candidate evaluations use common random numbers in the toy simulator. No independent multi-sample stochastic rollout estimate is implemented.

Real backends use deterministic reset/replay rather than assuming a physics-state vector includes all controller, wrapper and RNG state. The replay adapter checks observable equality and terminal status on restoration. `inspect` also checks repeated policy outputs and one-step branch replay. These are necessary checks, not proof of full hidden-state equivalence. Stateful policies are excluded from the RoboMimic adapter. Reset/replay is intentionally conservative and slow, especially late in an episode.

## 8. Experimental design

Use identical task, seed and initial-state ID across methods. The `run` command forms their Cartesian product. It writes per-episode CSV, per-step JSONL, manifest, aggregate JSON and plots. A target calibration file records provenance and rejects overlapping calibration/evaluation initial IDs for LIBERO. For RoboMimic, reset seeds must be disjoint. For a multi-task real evaluation, supply a separately calibrated target per task using `backend.targets`. Tune hyperparameters on calibration tasks/IDs, then freeze them for held-out evaluation.

Recommended ablations:

1. Baseline versus random controls, principal modes, LQR, hybrid, finite LQT and combined selector.
2. Random activation basis versus response-PSS at equal rank (`configs/sweep.json` demonstrates a grid).
3. Residual output versus FFN coefficient input, with identical policy checkpoint and intervention norm.
4. Probe count, epsilon, rank, horizon, radius, refit interval and reward shaping.
5. Report query cost and latency. Combined evaluates more candidates than single-family methods, so default comparisons are not compute matched. To study compute efficiency, set common caps and tune candidate counts; a cap alone does not guarantee equal realized queries. Report both realized query counts and returns.

Metrics: task success, raw undiscounted episode return, final encoded-state distance (a proxy), planning queries, planning latency, fallback count, model diagnostics and candidate selection. The toy success predicate is positional distance ≤0.20, while the logged final distance includes velocity error. Episodes stop at success, simulator termination or configured horizon. Raw return is therefore affected by time-to-success; report success and return together. The bootstrap CI uses paired episode differences with replacement, assumes independent pairs and is descriptive for small samples. No inferential claim is justified from the six-pair CPU benchmark. Failed episodes are recorded, not silently omitted from all-attempt success rate.

## 9. Configuration fields

`backend`: name, checkpoint, device, site, layer, tokens, optional activation_dim, state_keys, state_scale, target/targets. For LIBERO also suite, unnorm_key, center_crop, warmup, quantization, revision, trust_remote_code. For RoboMimic use trusted deterministic BC checkpoint and compatible environment. Toy supports noise, policy_seed, success_distance. Mini supports checkpoint.

`planner`: probes, subspace_rank, probe_epsilon, epsilon_multipliers, probe_observations, difference, audit_count, audit_keep, basis, action_scale, train_branches, validation_branches, identification_steps, ridge, horizon, option_rank, amplitudes, radius, discount, intervention_penalty, q, r, q_weights, terminal_weight, shaping_weight, finite_hybrid, random_candidates, height_axis, height_kp/ki/kd/dt/integral_limit, query_budget, refit_interval, max_model_drift, max_validation_rmse, strict. `method` is set by the experiment's methods list. See `ResearchConfig` for defaults. `q_weights` and `state_scale` must match the state vector; action_scale must match the decoded action vector. `target` is in encoded (scaled) coordinates.

`experiment`: tasks, seeds, initial_ids, methods, steps, video, save_arrays. Unknown planner or top-level fields fail explicitly; backend-specific settings are consumed by the chosen backend. Outputs are never overwritten by `run`.

## 10. Scope and known limitations

- The CPU fixtures validate math, hooks, and orchestration; they do not establish real robot performance. The mini model is a small supervised MLP with a marker-coordinate vision frontend and two instruction IDs, not a generalist VLA.
- Real OpenVLA/LIBERO and RoboMimic adapters have not been executed here. GPU memory, checkpoint compatibility, rendering, replay and task-specific targets must be verified on the user's machine. Quantization is experimental.
- The default real state representation is a limited physical-state proxy; language goals may need object-state or phase-specific targets. No learned latent state or goal predictor is supplied.
- The neuron audit and PID are independently designed heuristics, not exact CTRL-STEER replication. No PPO or foundation-model pretraining is included; the algorithm assumes a given policy.
- Local linearization, clipping, sparse rewards, quantized actions and finite lookahead can all limit steering effectiveness. The combined selector is not guaranteed to outperform LQR. See actual results.
- The framework is for simulation research only; no real hardware control or safety certification is included.
