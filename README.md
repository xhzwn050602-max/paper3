# CovSurv-EP (v3.1 Causal): Sequential Experimental Design under Informative Binary Censoring & Finite Failure Budgets

Zero offline policy training. Zero RL or evolutionary search heuristics. Fixed acquisition rule with zero dataset-tuned acquisition hyperparameters.

## Overview
`CovSurv-EP` addresses sequential experimental design (Bayesian Optimization & Active Learning) under **informative binary censoring** (failed queries return binary safety feedback $s_t = 0$ without revealing the target response $y_t$) and a **strict finite failure budget $K$** (episodes terminate permanently upon accumulating $K$ failures).

### Three Components (`dualsurv_ep.py`)
1. **One-Class Identifiability Gate + Damped Probit-EP Safety GP (Theorem 1a & Remark 1b)**:
   - Vectorized damped Probit Expectation Propagation over a fixed 6-model spatial grid ($\{\text{Matérn-3/2}, \text{RBF}\} \times \{0.18, 0.28, 0.42\}\sqrt{D}$).
   - **Theorem 1a**: Under a fixed zero-mean, nonsingular Gaussian orthant model with positive amplitude, positive noise, unbounded length-scale domain, and at least one pair whose correlation strictly increases with length scale, all-safe histories ($|\mathcal{F}_t| = 0$) drive the exact orthant MLE to $\hat{\ell}_{\text{MLE}} \to \infty$.
   - **Remark / Counterexample 1b**: Damped finite-sweep Probit-EP does not preserve exact orthant monotonicity. Whenever $|\mathcal{F}_t| = 0$ or $|\mathcal{S}_t| = 0$, the One-Class Gate uniformly averages the 6 spatial models with $\rho = 0$ as a stabilizing rule.
2. **PSD Posterior-Feature Response Kernel (`_compute_covsurv_response_kernel`, Proposition 1)**:
   - Once both safe and failed observations exist, fits the Type-II MAP response GP (over a fixed hyperparameter grid) jointly at $[X_{\text{ctx}}, X_{\text{pool}}]$ to obtain conditional Gaussian posterior mean $\mu_f$ and covariance $\Sigma_f$.
   - Constructs the positive semi-definite (PSD) processed second-moment feature matrix
     $$K_{\text{resp}} = r r^\top + \frac{1}{d}\, M \Sigma_f M,$$
     where $r$ centers $\mu_f$ on the observed safe sample mean (replacing safe context means with observed $y$), divides by the floored safe standard deviation, clips to $[-3.5, 3.5]$, and masks invalid rows; $M$ zeroes safe/invalid context rows and columns; and $d = \max\!\bigl(\sigma_{\text{safe,floored}}^2,\; 0.25 \max_i \Sigma_{f,ii}\bigr) > 0$. Since $r r^\top \succeq 0$ and $M\Sigma_f M / d \succeq 0$, $K_{\text{resp}} \succeq 0$ is guaranteed PSD (not strictly PD in general, as safe subblocks can have rank 1).
   - Mixed convexly with the spatial kernel $K_g(\rho) = \alpha^2[(1-\rho)K_{\text{sp}} + \rho K_{\text{resp}}]$ ($\rho \in \{0.20, 0.45, 0.65\}$) under a 50/50 hierarchical group prior $\pi(H_0)=\pi(H_1)=0.5$ before approximate EP evidence weighting.
3. **Globally Strictly Concave Binomial Survival Log-Weight (`BinSurv`, Theorem 2) + Safe-Domain Utility**:
   - Holding utility $u(x)$ fixed, the log survival weight $\log w_{\text{BS}}(p_s \mid h, k) = \log p_s + \log S_k(h - 1; p_s)$ (with $S_k(h-1; p_s) = I_{p_s}(h-k, k)$ for $k < h$ and $S_k = 1$ for $k \ge h$) is globally strictly concave on $p_s \in (0, 1)$ in exact arithmetic (0/4,059 finite-difference violations in float64; float32 execution uses log-sum-exp stabilization), with exact boundary identities at $h=1$, $k \ge h$, and $k=1$.

## Causal Protocol & Verification Audits (v3.1)
- **Zero Hidden-Failure-Response Leakage (`eval_dualsurv_5seeds.py`)**: Real-world physics replays (`NASA LGBB 2D`, `Bosch Engine 1/2 3D & 4D`, `NASA Airfoil 5D`) use fixed, pre-declared physical scale constants (`y_scale_phys`, `z_scale_phys`), initial safe-row centering, and candidate-pool-only input normalization — **never** computing statistics over hidden censored failure responses. Independent real-data audits across 5 physical views (Bosch Engine 1/2 3D & 4D, NASA Airfoil 5D; 4 interventions `×3, ×100, +1234.5, -9876.5`) confirmed **0/1,280 changed BO/AL trajectories** and **800/800 exact seed-0 trajectory reproductions**. (Note: on Airfoil, SPL defines both $y$ and the safety threshold $z=(130-\text{SPL})/10$, though the canonical selector never reads $z$.)
- **Affine Response Equivariance (`dualsurv_ep.py`, Gate-3 Test 9)**: Under ideal arithmetic with positive scale $a > 0$, nonempty safe history, consistently scaled prior variance $a^2 \sigma_0^2$ and incumbent, inactive absolute safeguard ($10^{-30}$), and fixed tie-breaking, $p_s$ and selected actions are affine-equivariant. In float32 across 128 mixed histories at $a \in \{10^{-3}, 10^{-2}, 10, 100\}$ with zero or scale-relative shifts ($b = -3.25a$), `max |p_s(ay+b) - p_s(y)| <= 1.08e-5` with **128/128 BO & AL action agreement**; extreme absolute shifts ($b = 10^4$ at $a = 10^{-3}$) expose float32 input mantissa limits.
- **Auditability & Locks**: All 10 main `*_raw.npz` archives (`11,700` cells) store full episode outcomes plus per-step `act_trace` (`int16`, shape `(B, T)`), verified with identical locked validation hyperparameters across all 5 seeds (`val_cfg_sha256 = a56a79906d9e...`). Official LGBB archives (`official_lgbb_s0..4_raw.npz`) store outcomes and stopping times without per-step action traces, with a separate official lock (`des=0.8, inf_al=0.5, inf_bo=1.8`).

## Key 5-Seed Results (`results/covsurv_v31_causal_5seeds/aggregated_5seeds.json`, `n_boot = 10,000`)
All primary conclusions lead with the prespecified **all-seed `[0..4]`** 4-family dependence-aware bootstrap (`10,000` draws; Seed-0-excluded `[1..4]` shown as a sensitivity check). **Z** denotes `0/10,000` sign-tail crossings (finite-bootstrap resolution; raw plus-one bound $\approx 2\times 10^{-4}$, Holm-adjusted up to $5.2\times 10^{-3}$ across 26 tests — never literal $p = 0$).

### 1. Replay Controls (10 External Labels incl. Random + 1 Matched-Posterior 2-Step Lookahead; 14 views, 4 families, 5 seeds)
- `CovSurv-EP` beats every included replay control with **Z** (`0/10,000` crossings) on BOTH 4-family BO regret and AL NLL (and secondary Matérn-5/2 AL NLL):
  - vs `gp_safe_dyn` (strongest external baseline): `W = 12/14` (loses on Airfoil 5D BO/AL), BO **`+0.05195 [+0.03825, +0.06555]` (Z)**, AL **`+0.19602 [+0.15098, +0.24736]` (Z)** (`M52 +0.19444`). `K=1` early crash by step 5 drops from `70.06%` to `35.49%` (`-34.58 pp`, 4-family; equal-task `66.94% -> 27.66%`, `-39.29 pp`), gaining `+3.875` safe queries.
  - vs `abl_same_2step` (matched-posterior 2-step lookahead): `W = 12/14`, BO **`+0.16052` (Z)**, AL **`+0.12336` (Z)**, `K=1` early crash `-36.36 pp` (4-family), and faster in single-history `batch=1` A100-40GB microbenchmarks (`p50 = 25.83/44.65 ms` BO/AL vs `183.49/93.07 ms`, `~7.1x/2.1x`).
  - vs `primal_dual`, `dual_gp_crash`, `twostep_gp_screened`, `cmes_heuristic`, `gp_cei_icml14`, `logcei_neurips23`, `safeopt_icml15`, `random`, `scbo_aistats21`: BO `+0.15406` to `+0.73502` (**Z**), AL `+0.30346` to `+0.87159` (**Z**), `K=1` early crash `-41.16 pp` to `-51.12 pp` (4-family).

### 2. Core Single-Switch Internal Ablations (All Seeds `[0..4]`; Seeds `[1..4]` Sensitivity in Brackets)
- **Whole Response-Coupled NIGP (`vs abl_no_nigp`)**: `W = 11/14 (BO 6/7, AL 5/7)`, BO **`+0.01062 [+0.00696, +0.01449]` (Z)** [`+0.01176`, Z], AL `+0.00824 [-0.00063, +0.01779]` (`pH = 0.692`; `M52 +0.00998`).
- **Covariance Feature Alone (`vs abl_nigp_no_cov`)**: `W = 8/14`, BO `+0.00431 [+0.00073, +0.00797]` (nominal 95% CI > 0, `pH = 0.1854` all-seed; `[+0.00601, pH = 0.0176]` seeds 1–4), AL `+0.00545 [-0.00240, +0.01384]` (`pH = 1.0`). *Honest scope*: The BO gain is concentrated on Airfoil 5D (where the objective itself defines the safety threshold); omitting Airfoil yields `-0.00025 [-0.00225, +0.00171]` BO and `+0.00021 [-0.00346, +0.00394]` AL, and `K=8` BO favors no-covariance on 7/7 views. Thus, the evidence establishes whole response-coupled NIGP on BO, while the isolated covariance term is regime-dependent rather than a universal gain.
- **Dynamic Budget Updating (`vs abl_no_k_update`)**: `W = 11/14`, BO `+0.00440 [+0.00093, +0.00791]` (`pH = 0.168`), AL **`+0.01678 [+0.00951, +0.02407]` (`pH = 0.0026`)** [`+0.01818`, Z].
- **Safe-Domain Utility (`vs abl_no_safeeig`)**: AL `6/7`, `+0.03668 [+0.00531, +0.07004]` (`pH = 0.242`), BO exact identity (`0.0000`).
- **Censoring-Aware Safety GP (`vs abl_no_censor`) & Non-Myopic Survival (`vs abl_myopic`)**: `14/14` & `13/14`, **Z** on BOTH BO & AL.
- **Safety Grid vs Matérn-1/2 (`vs abl_m12_binsurv`)**: `W = 10/14`, BO `+0.01523` (**Z**), AL `+0.03072` (`pH = 0.0026`).
- **Honest Trade-Off & Calibration Comparisons**:
  - `vs abl_with_yield`: Primary BO (`-0.00121 [-0.00649, +0.00392]`) and AL (`+0.00768 [-0.01150, +0.02939]`) are unresolved; `CovSurv-EP` retains Theorem 2 global strict concavity and leads secondary `M52-AL` rank (`7.94`), whereas `abl_with_yield` reduces 4-family `K=1` early crashes by `4.10 pp` (`31.38%` vs `35.49%`, equal-task `24.23%` vs `27.66%`) and gains `0.810` safe queries.
  - `vs abl_same_dyn`: Primary BO/AL unresolved (`+0.00498 / +0.01207`), while tuned same-posterior dynamic filtering reduces 4-family `K=1` early crashes by `5.50 pp` and gains `1.601` safe queries.
  - `vs abl_no_ident`: Primary BO/AL unresolved (`-0.00041 / +0.00550`), while the One-Class Gate cuts 4-family `K=1` early crashes by `+2.13 pp [+1.44, +2.82]` (`35.49%` vs `37.62%`), gains `+0.414` safe queries, and lowers descriptive pool Brier/ECE (`0.2062/0.1363` vs `0.2120/0.1486`).
  - `vs abl_best_const_k` (validation-selected over `{1,2,3,4}` per family/objective): Primary BO/AL unresolved (`-0.00470 / -0.01356`), while dynamic `BinSurv` cuts 4-family `K=1` early crashes by **`+7.38 pp [+6.47, +8.28]`** (`35.49%` vs `42.87%`) and gains `+0.762` safe queries.

### 3. Official 2025–2026 Transfer Checks (`strict=True`)
- **Official ASAL (AISTATS'26 — continuous checkpoints projected to discrete pools)**: `CovSurv-EP` beats both `official_asal_matched` and `official_asal_priv` on **6/6** 2D/3D views (**Z** on all 6).
- **Official ALINE (NeurIPS'25) & COPEx-Style (ICML'26) on NASA LGBB 2D (`results/official_covsurv_v31_causal/`)**:
  - **Inference-head plug-in (positive)**: `aline_inf_covsurv` achieves `AL RBF NLL = -0.9142`, `M52 = -0.9704`, `RMSE = 0.1338`, `BO Regret = +0.2008`, outperforming `aline_inf_myopic` (`+0.1366 AL / +0.0284 BO`, Z), `aline_inf_dyn` (`+0.1059 AL / +0.0264 BO`, Z), `aline_inf_dyn_c1` (`+0.0608 AL / +0.0287 BO`, Z), and `copex_style_safe` (`+0.2476 AL`, Z). Tied with `aline_inf_dualsurv` (`-0.0013 AL / -0.0007 BO`).
  - **Design-head plug-in (negative result, reported transparently)**: `aline_des_covsurv` (`-0.5138`) beats `aline_des_raw` (`+0.0257`) and `aline_des_myopic` (`-0.0559`), but underperforms `aline_des_dyn` (`-0.7441`, diff `-0.2303`) and `aline_des_dualsurv` (`-0.5354`, diff `-0.0216`).

## Repository Layout
- `dualsurv_ep.py`: Core `CovSurv-EP` v3.1 implementation + 12 Gate-3 mathematical, concavity, PSD, and affine-equivariance unit tests.
- `eval_dualsurv_5seeds.py`: 14-view 5-seed causal evaluator (core ablations, 11-entry external/lookahead suite, Official ASAL, live-only common-prefix reversal, per-step `act_trace`).
- `eval_official_2025_2026.py`: Official ALINE (NeurIPS'25) + COPEx-style (ICML'26) NASA LGBB 2D 5-seed causal evaluator.
- `aggregate_dualsurv_5seeds.py`: Dependence-aware 4-family bootstrap (`n_boot = 10,000`) + Holm-Bonferroni correction + Seed-0-excluded sensitivity.
- `exp_p0_dualsurv.py` / `exp_p0_counterexample.py`: Exact 128-state gating counterexample & zero-training Safety-VOI verification.
- `results/covsurv_v31_causal_5seeds/`: Complete per-seed JSONs, raw episode `.npz` arrays (with `act_trace`), locked validation config, P0 JSON, and `aggregated_5seeds.json`.
- `results/official_covsurv_v31_causal/`: Complete per-seed Official LGBB JSONs, raw `.npz` arrays, and locked validation config.

## Quick Verification
```bash
# 1. Run all 12 Gate-3 mathematical, concavity, PSD, and affine-equivariance unit tests
python -c "import torch; from dualsurv_ep import run_gate3_dualsurv_tests; run_gate3_dualsurv_tests(torch.device('cpu'))"

# 2. Re-aggregate all 5 seeds directly from raw .npz files (10,000 bootstrap draws)
python aggregate_dualsurv_5seeds.py \
  --main-dir results/covsurv_v31_causal_5seeds \
  --off-dir results/official_covsurv_v31_causal \
  --seeds 0 1 2 3 4 --n-boot 10000 \
  --out results/covsurv_v31_causal_5seeds/reverified_aggregated_5seeds.json
```
