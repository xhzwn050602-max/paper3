# CovSurv-EP (v3.1 Causal): Sequential Experimental Design under Informative Binary Censoring & Finite Failure Budgets

Zero offline policy training. Zero RL or evolutionary search heuristics. Zero free acquisition hyperparameters.

## Overview
`CovSurv-EP` addresses sequential experimental design (Bayesian Optimization & Active Learning) under **informative binary censoring** (failed queries return binary safety feedback $s_t = 0$ without revealing the target response $y_t$) and a **strict finite failure budget $K$** (episodes terminate permanently upon accumulating $K$ failures).

### Three Occam-Minimal Components (`dualsurv_ep.py`)
1. **One-Class Identifiability Gate + Damped Probit-EP Safety GP (Theorem 1a & Remark 1b)**:
   - Vectorized damped Probit Expectation Propagation over a fixed 6-model spatial grid ($\{\text{Matérn-3/2}, \text{RBF}\} \times \{0.18, 0.28, 0.42\}\sqrt{D}$).
   - **Theorem 1a** proves exact Gaussian orthant likelihood collapse ($\hat{\ell}_{\text{MLE}} \to \infty$) under all-safe observations ($|\mathcal{F}_t| = 0$). **Remark / Counterexample 1b** documents that damped finite-sweep Probit-EP does not preserve exact orthant monotonicity. Whenever $|\mathcal{F}_t| = 0$ or $|\mathcal{S}_t| = 0$, the One-Class Gate uniformly averages the 6 spatial models with $\rho = 0$.
2. **PSD Normalized Posterior-Feature Response Kernel (Proposition 1)**:
   - Once both safe and failed observations exist, fits the exact Type-II MAP GP jointly at $[X_{\text{ctx}}, X_{\text{pool}}]$ and constructs the strictly PSD normalized marginal feature kernel
     $$K_{\text{resp}}(x, x') = \tilde{\mu}_f(x)\tilde{\mu}_f(x') + \tilde{\Sigma}_f(x, x'), \qquad \tilde{\mu}_f = \mu_f / c, \quad \tilde{\Sigma}_f = \Sigma_f / c^2,$$
     where $c = \sqrt{\frac{1}{N}\sum_{i=1}^N (\mu_{f,i}^2 + \Sigma_{f,ii})}$, paired with convex mixing $K_g(\rho) = \alpha^2[(1-\rho)K_{\text{sp}} + \rho K_{\text{resp}}]$ ($\rho \in \{0.20, 0.45, 0.65\}$) and a 50/50 hierarchical Bayesian group prior $\pi(H_0)=\pi(H_1)=0.5$.
   - *Scope note*: The exact Law of Total Covariance applies to the unnormalized response prior before unit-RMS feature scaling; unit-RMS normalization guarantees bounded trace ($\operatorname{tr}(K_{\text{resp}}) = N$), strict positive semi-definiteness, and exact affine response equivariance. All variance/std floors in `dualsurv_ep.py`, `survival_bdp.py`, and `baselines_v79.py` are scale-covariant (`prior_var * 1e-6` / `1e-30`).
3. **Globally Strictly Concave Exact Binomial Survival Acquisition (`BinSurv`, Theorem 2) + Safe-Domain Utility**:
   - $\log A_{\text{BS}}(x \mid h, k) = \log u(x) + \log p_s(x) + \log S_k(h - 1; p_s(x))$, globally strictly concave in $p_s \in (0, 1)$ in exact arithmetic (0/4,059 finite-difference violations in float64; float32 execution uses log-sum-exp stabilization), with exact boundary identities at $h=1$, $k \ge h$, and $k=1$.

## Causal Protocol & Verification Audits (v3.1)
- **Zero Hidden-Failure-Response Leakage (`eval_dualsurv_5seeds.py`, Gate-3 Test 13)**: Real-world physics benchmarks (`NASA LGBB 2D`, `Bosch Engine 1/2 3D & 4D`, `NASA Airfoil 5D`) use fixed, pre-declared physical scale constants (`y_scale_phys`, `z_scale_phys`) and observable candidate-pool input normalization only — **never** computing statistics over hidden censored failure responses. Perturbing all hidden failure $y$ by $3\times$ produces **0/32 BO and 0/32 AL action changes** across LGBB, Bosch Engine, and Airfoil.
- **Affine Response Equivariance (`dualsurv_ep.py`, Gate-3 Test 9)**: Across 64 histories and response scales $\{10^{-3}, 10^{-2}, 10, 100\}$ (with scale-relative shifts within float32 mantissa precision), `max |p_s(a y + b) - p_s(y)| <= 9.1e-6` with **0/64 action differences**.
- **Full Action-Trace Auditability**: Every `*_raw.npz` stores full episode metrics plus per-step selected pool indices (`act_trace`, `int16`, shape `(B, T)`), with identical locked validation hyperparameters across all 5 seeds (`val_cfg_sha256 = a56a79906d9e`).

## Key 5-Seed Results (`results/covsurv_v31_causal_5seeds/aggregated_5seeds.json`, `n_boot = 10,000`)
All bootstrap p-values are reported at finite-bootstrap resolution (`p < 1e-4` when 0/10,000 draws cross zero; Holm-Bonferroni adjusted `pH` across the 4-family dependence-aware bootstrap).

### 1. External Baselines & Matched-Posterior 2-Step Lookahead (14 real tasks, 4 families, 5 seeds)
- **All 11 external baselines + `abl_same_2step`**: `CovSurv-EP` beats every external baseline with **`pH < 1e-4`** on BOTH 4-family BO regret and AL NLL (and Matérn-5/2 AL NLL):
  - vs `gp_safe_dyn` (strongest external baseline): `W = 12/14`, BO `+0.0519 [+0.0382, +0.0655]` (`pH < 1e-4`), AL `+0.1960 [+0.1510, +0.2474]` (`M52 +0.1944`), `K=1` early crash `-34.6 pp` (`27.7%` vs `66.9%`), `+3.88` safe evals.
  - vs `abl_same_2step` (matched-posterior 2-step lookahead): `W = 12/14`, BO `+0.1605` (`pH < 1e-4`), AL `+0.1234` (`M52 +0.1359`), `K=1` early crash `-36.4 pp`, and `7.1x` faster on BO (`25.8 ms` vs `183.5 ms` p50 `batch=1` latency on A100-40GB).
  - vs `primal_dual`, `dual_gp_crash`, `twostep_gp_screened`, `cmes_heuristic`, `gp_cei_icml14`, `logcei_neurips23`, `safeopt_icml15`, `random`, `scbo_aistats21`: BO `+0.1541` to `+0.7350` (`pH < 1e-4`), AL `+0.3035` to `+0.8716` (`pH < 1e-4`), `K=1` early crash `-41.2 pp` to `-51.1 pp`.

### 2. Core Single-Switch Internal Ablations (4-Family, 5 seeds; Seed-0-excluded sensitivity `[1..4]` in brackets)
- **Whole Response-Coupled NIGP (`vs abl_no_nigp`)**: `W = 11/14 (BO 6/7, AL 5/7)`, BO **`+0.0106 [+0.0070, +0.0145]` (`pH < 1e-4`)** [`+0.0118, pH < 1e-4`], AL `+0.0082 [-0.0006, +0.0178]` (`M52 +0.0100`).
- **Normalized Response-Kernel Covariance (`vs abl_nigp_no_cov`)**: `W = 8/14 (BO 5/7, AL 3/7)`, BO **`+0.0043 [+0.0007, +0.0080]`** [`+0.0060 [+0.0022, +0.0100], pH = 0.0176`], AL `+0.0055 [-0.0024, +0.0138]` (`M52 +0.0047`). *Scope note*: Positive and statistically supported on BO; positive point estimate but CI crosses 0 on AL (task-dependent).
- **Normalized Kernel vs v2 Scalar Heuristic (`vs abl_v2_nigp`)**: `W = 11/14 (BO 7/7, AL 4/7)`, BO **`+0.0040 [+0.0004, +0.0076]`** [`+0.0068 [+0.0029, +0.0109], pH = 0.0060`], AL `+0.0051 [-0.0028, +0.0136]`.
- **Dynamic Budget Updating (`vs abl_no_k_update`)**: `W = 11/14`, BO `+0.0044 [+0.0009, +0.0079]` [`+0.0063, pH = 0.0108`], AL **`+0.0168 [+0.0095, +0.0241]`** (`M52 +0.0189`).
- **Safe-Domain Utility (`vs abl_no_safeeig`)**: AL `6/7`, **`+0.0367 [+0.0053, +0.0700]`** (`M52 +0.0328`), BO exact identity (`0.0000`).
- **Censoring-Aware Safety GP (`vs abl_no_censor`) & Non-Myopic Survival (`vs abl_myopic`)**: `14/14` & `13/14`, `pH < 1e-4` on BOTH BO & AL.
- **Matérn-5/2 vs Matérn-1/2 (`vs abl_m12_binsurv`)**: `W = 10/14`, BO `+0.0152` (`pH < 1e-4`), AL `+0.0307 [+0.0140, +0.0483]`.
- **Honest Trade-Off & Calibration Ablations**:
  - `vs abl_with_yield` (Occam concavity vs `K=1` conservatism trade-off): Statistically tied on BO (`-0.0012 [-0.0065, +0.0039]`), `CovSurv-EP` better on AL/M52-AL (`+0.0077`, M52 rank `7.94` vs `10.06`) with Theorem 2 global strict concavity; `abl_with_yield` trades strict concavity for lower `K=1` early crashes (`24.2%` vs `27.7%`, `-4.10 pp`).
  - `vs abl_no_ident`: Mean BO/AL tied (`-0.0004 / +0.0055`), while the One-Class Gate strictly improves pool calibration (`BrPl 0.2062 vs 0.2120`, `ECEPl 0.1363 vs 0.1486`) and `K=1` safety (`K1_EC5 +2.13 pp [+1.44, +2.82]`, `K1_Nsf +0.414`).
  - `vs abl_best_const_k`: Mean BO/AL tied against an oracle-tuned constant $k$, while `CovSurv-EP` slashes `K=1` early crashes by **`+7.38 pp [+6.47, +8.28]`** (`27.7%` vs `31.9%`) and gains `+0.762` safe evaluations.

### 3. Official 2025–2026 Checkpoints (`strict=True`)
- **Official ASAL (AISTATS'26 — transferred continuous checkpoints projected to discrete pools)**: `CovSurv-EP` beats both `official_asal_matched` and `official_asal_priv` on **6/6** 2D/3D tasks (`p < 1e-4` on all 6).
- **Official ALINE (NeurIPS'25) & COPEx-Style (ICML'26) on NASA LGBB 2D (`results/official_covsurv_v31_causal/`)**:
  - **Inference-head plug-in (positive)**: `aline_inf_covsurv` achieves `AL RBF NLL = -0.9142`, `M52 NLL = -0.9704`, `RMSE = 0.1338`, `BO Regret = +0.2008`, outperforming `aline_inf_myopic` (`+0.1366 AL / +0.0284 BO`, `p < 1e-4`), `aline_inf_dyn` (`+0.1059 AL / +0.0264 BO`, `p < 1e-4`), `aline_inf_dyn_c1` (`+0.0608 AL / +0.0287 BO`, `p < 1e-4`), and `copex_style_safe` (`+0.2476 AL`, `p < 1e-4`).
  - **Design-head plug-in (negative result, reported transparently)**: `aline_des_covsurv` (`-0.5138`) beats `aline_des_raw` (`+0.0257`) and `aline_des_myopic` (`-0.0559`), but underperforms `aline_des_dyn` (`-0.7441`, diff `-0.2303`) because ALINE's softmax design head outputs sharply uncalibrated probabilities (`46.9%` floored at `1e-12`). Plugging `CovSurv-EP` into ALINE's inference head (`-0.9142`) beats `aline_des_dyn` (`-0.7441`) by **`+0.1701`** (`p < 1e-4`).

## Repository Layout
- `dualsurv_ep.py`: Core `CovSurv-EP` v3.1 implementation + 12 Gate-3 mathematical, concavity, PSD, and affine-equivariance unit tests.
- `eval_dualsurv_5seeds.py`: 14-real-task 5-seed causal evaluator (zero hidden-failure-y leakage + Gate-3 Test 13, core ablations, 11 external baselines, Official ASAL, live-only common-prefix reversal, full per-step `act_trace` logging).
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
