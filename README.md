# CovSurv-EP (v3): Sequential Experimental Design under Informative Binary Censoring & Finite Failure Budgets

Zero offline policy training. Zero RL / evolutionary search heuristics. Zero free acquisition hyperparameters.

## Overview
`CovSurv-EP` (v3) addresses sequential experimental design (Bayesian Optimization & Active Learning) under **informative binary censoring** (where failed experiments yield binary safety feedback $s_t = 0$ without observing the target response $y_t$) and a **strict finite failure budget $K$** (episode terminates permanently once $K$ failures accumulate).

### Three Occam-Minimal Pillars (`dualsurv_ep.py`)
1. **One-Class Identifiability Gate + Probit-EP Safety GP (Theorem 1)**:
   - Vectorized damped Probit Expectation Propagation over a fixed 6-model spatial grid ($\{\text{Matérn-3/2}, \text{RBF}\} \times \{0.18, 0.28, 0.42\}\sqrt{D}$).
   - Theorem 1a proves exact Gaussian orthant collapse ($\hat{\ell}_{\text{MLE}} \to \infty$) under all-safe observations ($|\mathcal{F}_t| = 0$); Theorem 1b shows damped finite-sweep EP breaks exact orthant monotonicity. The One-Class Gate uniformly averages the 6 spatial models with $\rho = 0$ whenever $|\mathcal{F}_t| = 0$ or $|\mathcal{S}_t| = 0$.
2. **Exact Law-of-Total-Covariance Convex NIGP (Proposition 1)**:
   - Once both classes are observed, fits the exact Type-II MAP GP jointly at $[X_{\text{ctx}}, X_{\text{pool}}]$ and constructs the strictly PSD marginal errors-in-variables kernel
     $$K_{\text{resp}}(x, x') = \tilde{\mu}_f(x)\tilde{\mu}_f(x') + \tilde{\Sigma}_f(x, x')$$
     with convex mixing $K_g(\rho) = \alpha^2[(1-\rho)K_{\text{sp}} + \rho K_{\text{resp}}]$ ($\rho \in \{0.20, 0.45, 0.65\}$) and a 50/50 hierarchical Bayesian group prior $\pi(H_0)=\pi(H_1)=0.5$.
3. **Globally Strictly Concave Exact Binomial Survival Acquisition (`BinSurv`, Theorem 2) + Safe-Domain Utility**:
   - $\log A_{\text{BS}}(x \mid h, k) = \log u(x) + \log p_s(x) + \log S_k(h - 1; p_s(x))$, globally strictly concave on $p \in (0, 1)$ (0/4,059 grid violations in float64) with exact boundaries at $h=1$, $k \ge h$, and $k=1$.

## Key 5-Seed Results (`results/covsurv_v3_5seeds/aggregated_5seeds.json`, `n_boot = 10,000`)
- **All 11 External Baselines + Matched-Posterior 2-Step Lookahead**: `CovSurv-EP` beats every external baseline with Holm-adjusted `pH = 0.0000` on BOTH 4-family BO regret and AL NLL (`+0.054` to `+0.728` BO; `+0.108` to `+0.642` AL; `K=1` early-crash reduction `+37.3%` to `+51.3%`; `17.9 ms` BO / `18.4 ms` AL latency, `4.76x` faster than matched 2-step lookahead).
- **Official ASAL (AISTATS'26, `strict=True`)**: Wins **6/6** 2D/3D tasks (`p = 0.0000`) against both matched and privileged checkpoints.
- **Official ALINE (NeurIPS'25) + COPEx-Style (ICML'26) on NASA LGBB 2D**: `aline_inf_covsurv` achieves `AL RBF NLL = -0.7952`, `M52 NLL = -0.8512`, `BO Regret = 0.2245`, outperforming `aline_inf_dyn` (`+0.1041` AL / `+0.0271` BO, `p=0.0`), `aline_inf_dyn_c1` (`+0.0586` AL / `+0.0310` BO, `p=0.0`), `aline_inf_myopic`, and `copex_style_safe` (`+0.2389` AL, `p=0.0`).
- **Core Single-Switch Internal Ablations (4-Family, 5 seeds)**:
  - `vs abl_no_nigp`: **95% CI > 0 on BOTH BO (`+0.0051 [+0.0008, +0.0093]`) and AL (`+0.0087 [+0.0013, +0.0164]`, `M52 +0.0102`)**
  - `vs abl_nigp_no_cov`: `BO +0.0004`, `AL +0.0051` (`M52 +0.0060`), `9/14` wins
  - `vs abl_v2_nigp`: `BO +0.0019` (`7/7` BO wins!), `AL +0.0032` (`M52 +0.0036`), `11/14` wins
  - `vs abl_no_ident`: `BO +0.0014`, `AL +0.0121`, `10/14` wins, `K1_EC5 +2.62% [+1.91%, +3.34%]`
  - `vs abl_fixed_k1`: `BO +0.0009`, `AL +0.0020` (`M52 +0.0066`), `9/14` wins (Seeds 1–4: `BO +0.0020`, `AL +0.0087`)
  - `vs abl_power_hk`: `BO +0.0008`, `AL +0.0048`, `9/14` wins (Seeds 1–4: `13/14` wins)
  - `vs abl_no_k_update`: `BO +0.0024`, `AL +0.0225 [+0.0153, +0.0297]`, `12/14` wins
  - `vs abl_best_const_k`: `BO +0.0226` (`pH=0.0000`), `AL +0.0257`, `11/14` wins
  - `vs abl_same_dyn`: `BO +0.0585` (`pH=0.0000`), `AL +0.0149`, `10/14` wins
  - `vs abl_with_yield` (Occam pruning trade-off): Statistically tied on BO (`+0.0001 [-0.0052, +0.0057]`) and AL (`-0.0049 [-0.0293, +0.0184]`); canonical `BinSurv` is #1 on M52-AL (`7.56`) & AL4F (`8.50`) with exact global strict concavity (0 violations), while `dual_yield` trades strict concavity for extra `K=1` conservatism (`K1_EC5 -4.3%`).

## Repository Layout
- `dualsurv_ep.py`: Core `CovSurv-EP` v3 implementation + 12 Gate-3 mathematical & invariance unit tests.
- `eval_dualsurv_5seeds.py`: 14-real-task 5-seed evaluator (core ablations, 11 external baselines, Official ASAL, live-only common-prefix reversal).
- `eval_official_2025_2026.py`: Official ALINE (NeurIPS'25) + COPEx-Style (ICML'26) NASA LGBB 2D 5-seed evaluator.
- `aggregate_dualsurv_5seeds.py`: Dependence-aware 4-family bootstrap (`n_boot=10,000`) + Holm-Bonferroni correction + Seed-0-excluded sensitivity.
- `exp_p0_dualsurv.py` / `exp_p0_counterexample.py`: Exact 128-state Proposition 1 gating counterexample & zero-training Safety-VOI verification.
- `results/covsurv_v3_5seeds/`: Complete per-seed JSONs, raw episode `.npz` arrays, locked validation config, P0 JSON, and `aggregated_5seeds.json`.
- `results/official_covsurv_v3/`: Complete per-seed Official LGBB JSONs, raw `.npz` arrays, and locked validation config.

## Quick Verification
```bash
# Run all 12 Gate-3 mathematical, concavity, PSD, and invariance unit tests
python -c "import torch; from dualsurv_ep import run_gate3_dualsurv_tests; run_gate3_dualsurv_tests(torch.device('cpu'))"

# Re-aggregate all 5 seeds directly from raw .npz files (10,000 bootstrap draws)
python aggregate_dualsurv_5seeds.py \
  --main-dir results/covsurv_v3_5seeds \
  --off-dir results/official_covsurv_v3 \
  --seeds 0 1 2 3 4 --n-boot 10000 \
  --out results/covsurv_v3_5seeds/reverified_aggregated_5seeds.json
```
