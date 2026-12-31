"""
CovSurv-EP (v3.1): Fixed-Grid Probit-EP Safety Ensemble with PSD Normalized Posterior-Feature
Response Kernel and Globally Strictly Concave Binomial Survival Acquisition for Sequential
Experimental Design (BO & AL) under Informative Binary Censoring and Finite Failure Budgets (K).

Zero offline policy training. Zero RL / ES heuristics. Zero free acquisition hyperparameters.
Three Occam-minimal components (audited via unconfounded single-switch ablations and 12+
mathematical, causal-leakage, and affine-equivariance unit tests):

  1. One-Class Identifiability Gate + Fixed-Grid Probit-EP Safety Ensemble (Theorem 1):
       - Vectorized damped parallel Probit Expectation Propagation (5 sweeps, damping=0.7) over a
         fixed 6-model spatial grid ({Matern-3/2, RBF} x {0.18, 0.28, 0.42}*sqrt(D), amp=2.0, sig_lik=0.20).
       - Theorem 1a (Exact Gaussian Orthant Collapse): For the exact all-safe Gaussian orthant
         likelihood Pr(f_i + eps_i > 0 forall i) with >= 2 distinct inputs and fixed amplitude/noise,
         exact likelihood increases strictly with isotropic correlation (Plackett's identity), pushing
         exact MLE ell -> inf.
       - Remark / Counterexample 1b (Finite-Sweep EP Non-Monotonicity & One-Class Gate): Concrete
         constructions show damped finite-sweep EP does not preserve exact orthant monotonicity.
         Whenever |F_t| = 0 or |S_t| = 0, the One-Class Gate uniformly averages the 6 spatial models
         with rho = 0 (guaranteeing exact 0.00e+00 zero-failure identity).

  2. PSD Normalized Posterior-Feature Response Kernel + Convex Mixing (Proposition 1):
       - Once both classes are observed (|S_t| >= 1 and |F_t| >= 1), fit the Type-II MAP GP on safe
         observations jointly at [X_ctx, X_pool] to obtain standardized clipped posterior means
         mu_tilde_f (exact observed y on safe points, GP mean on censored failures/pool) and
         scalar-normalized conditional covariance Sigma_tilde_f (zeroed on safe rows/cols, normalized
         by positive scalar cov_denom).
       - The constructed response-feature kernel K_resp(x, x') = mu_tilde_f(x) * mu_tilde_f(x') +
         Sigma_tilde_f(x, x') is positive semidefinite (PSD) jointly over [X_ctx, X_pool].
       - Convex kernel mixing K_g(x, x'; rho) = alpha^2 * [(1 - rho) K_sp + rho K_resp] over
         rho in {0.20, 0.45, 0.65} with a 50/50 hierarchical Bayesian group prior pi(H_0)=pi(H_1)=0.5.
       - Proposition 1 guarantees: (a) joint PSD over [X_ctx, X_pool], (b) exact 0.00e+00
         zero-failure identity, (c) exact 0.00e+00 masked-failure-y invariance, and (d) positive
         affine y-scale equivariance (y -> a*y + b, prior_var -> a^2 * prior_var, a > 0).

  3. Globally Strictly Concave Exact Binomial Survival Acquisition (BinSurv, Theorem 2)
     + Safe-Domain Utility (Safe-EIG for AL, Stable Piecewise Log-EI for BO):
       log A_BS(x | h, k) = log u(x) + log p_s(x) + log S_k(h - 1; p_s(x)),
     for active states (k >= 1, h >= 1), where S_k(n; p) = P(Bin(n, 1-p) < k) = I_p(n-k+1, k).
       - Theorem 2a (Global Strict Concavity): For every h >= 1 and 1 <= k <= h, W_BS(p; h, k) =
         log p + log S_k(h - 1; p) is globally strictly concave on p in (0, 1) (Prékopa's theorem;
         verified with 0/4,059 violations in float64; implemented with float64 accumulation and
         endpoint clamping before float32 cast).
       - Theorem 2b (Exact Boundaries & Pairwise Monotone Risk Sorting): Exact myopic boundaries
         at h = 1 and k >= h (W_BS = log p), exact power boundary at k = 1 (W_BS = h * log p),
         and pairwise comparative-static risk monotonicity in k in {1, ..., h} for fixed history.
       - Pareto Trade-Off Ablation: Retains legacy `dual_yield` as single-switch ablation
         `abl_with_yield` documenting the concavity vs K=1 conservatism trade-off.
"""

import math
import torch
import torch.nn.functional as F

from baselines_v79 import log_normal_ei_stable
from survival_bdp import fit_exact_map_gp_full_cov_batched, norm_inv_mills, safe_set_eig_batched


# =============================================================================
# 1. Exact Double-Precision Binomial Survival (Canonical) & Dual-Yield (Ablation)
# =============================================================================
@torch.no_grad()
def log_binom_surv(p: torch.Tensor, k_rem: torch.Tensor, n_fut: int) -> torch.Tensor:
    """
    Exact log S_k(n_fut; p) = log P(Binomial(n_fut, 1 - p) < k_rem) in float64.
      p:     (B, Np) in (0, 1)
      k_rem: (B,) integer-valued remaining failure budget
      n_fut: int >= 0
    Exact boundaries:
      - n_fut <= 0        -> 0.0 (for k_rem >= 1)
      - k_rem >= n_fut+1  -> 0.0
      - k_rem <= 0        -> -1e9
    """
    B, Np = p.shape
    dev = p.device
    k_int = k_rem.round().long()
    has_any = (k_int >= 1).unsqueeze(1)
    if n_fut <= 0:
        out = torch.zeros(B, Np, device=dev, dtype=torch.float32)
        return torch.where(has_any, out, torch.full_like(out, -1e9))
    p64 = p.double().clamp(1e-7, 1.0 - 1e-7)
    lp = torch.log(p64)
    l1p = torch.log1p(-p64)
    j = torch.arange(n_fut + 1, device=dev, dtype=torch.float64)
    log_c = (
        torch.lgamma(torch.tensor(float(n_fut + 1), device=dev, dtype=torch.float64))
        - torch.lgamma(j + 1.0)
        - torch.lgamma(float(n_fut + 1) - j)
    )
    log_pmf = (
        log_c.view(1, 1, -1)
        + j.view(1, 1, -1) * l1p.unsqueeze(-1)
        + (float(n_fut) - j.view(1, 1, -1)) * lp.unsqueeze(-1)
    )
    mask_k = j.view(1, 1, -1) < k_int.view(B, 1, 1).double()
    log_cdf = torch.logsumexp(log_pmf.masked_fill(~mask_k, -1e30), dim=-1).clamp(max=0.0)
    log_cdf = torch.where((k_int > n_fut).unsqueeze(1), torch.zeros_like(log_cdf), log_cdf)
    log_cdf = torch.where(has_any, log_cdf, torch.full_like(log_cdf, -1e9))
    return log_cdf.float()


@torch.no_grad()
def log_binsurv_weight(p: torch.Tensor, k_rem: torch.Tensor, rem_h: int) -> torch.Tensor:
    """
    Canonical Globally Strictly Concave BinSurv log-weight (Theorem 2):
        W_BS(p; h, k) = log p + log S_k(h - 1; p),   for active states k >= 1, h >= 1.
    Exact identities:
      - rem_h <= 1  => log(p)
      - k_rem >= h  => log(p)
      - k_rem == 1  => h * log(p)
      - k_rem <= 0  => -1e9
    """
    k_int = k_rem.round().long()
    has_any = (k_int >= 1).unsqueeze(1)
    p64 = p.double().clamp(1e-7, 1.0 - 1e-7)
    lp = torch.log(p64)
    if rem_h <= 1:
        out = torch.where(has_any, lp, torch.full_like(lp, -1e9))
        return out.float()
    ls = log_binom_surv(p, k_rem, rem_h - 1).double()
    out = lp + ls
    out = torch.where((k_int >= rem_h).unsqueeze(1), lp, out)
    out = torch.where(has_any, out, torch.full_like(out, -1e9))
    return out.float()


@torch.no_grad()
def log_dual_yield_surv(p: torch.Tensor, k_rem: torch.Tensor, rem_h: int) -> torch.Tensor:
    """
    Legacy Dual-Yield-Surv log-weight (retained ONLY for single-switch Occam ablation `abl_with_yield`):
        W_DY(p; h, k) = log S_k(h - 1; p) + log(Y(h, k; p) / h),
    where Y(h, k; p) = sum_{t=0}^{h-1} p * S_k(t; p) = E[N_safe(h, k; p)].
    """
    B, Np = p.shape
    dev = p.device
    k_int = k_rem.round().long()
    p64 = p.double().clamp(1e-7, 1.0 - 1e-7)
    lp = torch.log(p64)
    if rem_h <= 1:
        out = torch.where((k_int >= 1).unsqueeze(1), lp, torch.full_like(lp, -1e9))
        return out.float()

    l1p = torch.log1p(-p64)
    log_terms = [lp]
    log_s_last = torch.zeros(B, Np, device=dev, dtype=torch.float64)
    for t in range(1, rem_h):
        j = torch.arange(t + 1, device=dev, dtype=torch.float64)
        log_c = (
            torch.lgamma(torch.tensor(float(t + 1), device=dev, dtype=torch.float64))
            - torch.lgamma(j + 1.0)
            - torch.lgamma(float(t + 1) - j)
        )
        log_pmf = (
            log_c.view(1, 1, -1)
            + j.view(1, 1, -1) * l1p.unsqueeze(-1)
            + (float(t) - j.view(1, 1, -1)) * lp.unsqueeze(-1)
        )
        mask_k = j.view(1, 1, -1) < k_int.view(B, 1, 1).double()
        ls_t = torch.logsumexp(log_pmf.masked_fill(~mask_k, -1e30), dim=-1).clamp(max=0.0)
        ls_t = torch.where((k_int > t).unsqueeze(1), torch.zeros_like(ls_t), ls_t)
        log_terms.append(lp + ls_t)
        if t == rem_h - 1:
            log_s_last = ls_t

    log_y = torch.logsumexp(torch.stack(log_terms, dim=0), dim=0) - math.log(float(rem_h))
    out = log_s_last + log_y
    out = torch.where((k_int >= rem_h).unsqueeze(1), lp, out)
    out = torch.where((k_int >= 1).unsqueeze(1), out, torch.full_like(out, -1e9))
    return out.float()


# =============================================================================
# 2. Vectorized Damped Probit-EP Core & Joint Response GP Helper
# =============================================================================
@torch.no_grad()
def _fit_f_joint_cov(
    X_ctx: torch.Tensor,
    y_clean: torch.Tensor,
    ok_mask: torch.Tensor,
    X_pool: torch.Tensor,
    prior_var: float,
) -> dict:
    """
    Fits exact Type-II MAP GP on safe observations `ok_mask`, evaluated jointly at
    `[X_ctx, X_pool]` to return exact posterior means and full block covariance matrices
    `(Sig_cc, Sig_pc, Sigma_f=Sig_pp)` in one Cholesky pass.
    Strictly zero-failure & masked-failure-y invariant (depends ONLY on `y_clean[ok_mask]`).
    """
    M = X_ctx.shape[1]
    X_all = torch.cat([X_ctx, X_pool], dim=1)
    f_all = fit_exact_map_gp_full_cov_batched(X_ctx, y_clean, ok_mask, X_all, prior_var=prior_var)
    mu_c = f_all["mu_f"][:, :M]
    mu_p = f_all["mu_f"][:, M:]
    Sig_all = f_all["Sigma_f"]
    Sig_cc = Sig_all[:, :M, :M]
    Sig_pc = Sig_all[:, M:, :M]
    Sig_pp = Sig_all[:, M:, M:]
    pv_floor = max(float(prior_var), 1e-30) * 1e-6
    diag_p = torch.diagonal(Sig_pp, dim1=1, dim2=2).clamp(min=pv_floor)
    var_p = diag_p + f_all["noise_var"].unsqueeze(1)
    return {
        "mu_c": mu_c,
        "mu_f": mu_p,
        "mu_p": mu_p,
        "Sig_cc": Sig_cc,
        "Sig_pc": Sig_pc,
        "Sigma_f": Sig_pp,
        "diag_f": diag_p,
        "var_f": var_p,
        "noise_var": f_all["noise_var"],
    }


@torch.no_grad()
def _run_probit_ep_stack(
    K_tt: torch.Tensor,
    K_pt: torch.Tensor,
    kdiag: torch.Tensor,
    s_ctx: torch.Tensor,
    valid_mask: torch.Tensor,
    sig_lik: float = 0.20,
    n_sweeps: int = 5,
    damping: float = 0.7,
):
    """Vectorized damped parallel Probit Expectation Propagation (EP) across all C x B models."""
    C, B, M, _ = K_tt.shape
    Np = K_pt.shape[2]
    CB = C * B
    dev = K_tt.device
    mf = valid_mask.float()
    mf_e = mf.unsqueeze(0).expand(C, B, M).reshape(CB, M)
    y_sign = (2.0 * s_ctx - 1.0).unsqueeze(0).expand(C, B, M).reshape(CB, M)
    eye_M = torch.eye(M, device=dev).unsqueeze(0)
    sl2 = sig_lik * sig_lik

    K_flat = K_tt.reshape(CB, M, M) + (1e-4 * mf_e + (1.0 - mf_e)).unsqueeze(-1) * eye_M
    tau_s = torch.zeros(CB, M, device=dev)
    nu_s = torch.zeros(CB, M, device=dev)

    for _ in range(n_sweeps):
        st = torch.sqrt(tau_s.clamp(min=0.0))
        L_B = torch.linalg.cholesky(eye_M + st.unsqueeze(2) * K_flat * st.unsqueeze(1))
        V = torch.linalg.solve_triangular(L_B, st.unsqueeze(2) * K_flat, upper=False)
        Sigma = K_flat - torch.bmm(V.transpose(1, 2), V)
        mu = torch.bmm(Sigma, nu_s.unsqueeze(-1)).squeeze(-1)
        sig_ii = torch.diagonal(Sigma, dim1=1, dim2=2).clamp(min=1e-5)
        tau_cav = (1.0 / sig_ii - tau_s).clamp(min=1e-4)
        v_cav = 1.0 / tau_cav
        mu_cav = v_cav * (mu / sig_ii - nu_s)
        denom = torch.sqrt(sl2 + v_cav)
        z = y_sign * mu_cav / denom
        lam = norm_inv_mills(z)
        mu_hat = mu_cav + y_sign * v_cav * lam / denom
        v_hat = (v_cav - (v_cav * v_cav * lam * (z + lam)) / (sl2 + v_cav)).clamp(min=1e-5)
        tau_new = (1.0 / v_hat - tau_cav).clamp(min=0.0, max=1e3)
        nu_new = mu_hat / v_hat - tau_cav * mu_cav
        tau_s = ((1.0 - damping) * tau_s + damping * tau_new) * mf_e
        nu_s = ((1.0 - damping) * nu_s + damping * nu_new) * mf_e

    st = torch.sqrt(tau_s.clamp(min=0.0))
    L_B = torch.linalg.cholesky(eye_M + st.unsqueeze(2) * K_flat * st.unsqueeze(1))
    V = torch.linalg.solve_triangular(L_B, st.unsqueeze(2) * K_flat, upper=False)
    Sigma = K_flat - torch.bmm(V.transpose(1, 2), V)
    mu = torch.bmm(Sigma, nu_s.unsqueeze(-1)).squeeze(-1)
    sig_ii = torch.diagonal(Sigma, dim1=1, dim2=2).clamp(min=1e-5)
    tau_cav = (1.0 / sig_ii - tau_s).clamp(min=1e-4)
    v_cav = 1.0 / tau_cav
    mu_cav = v_cav * (mu / sig_ii - nu_s)
    z = y_sign * mu_cav / torch.sqrt(sl2 + v_cav)
    one_plus = (1.0 + tau_s * v_cav).clamp(min=1e-6)
    log_Z = (
        torch.special.log_ndtr(z)
        + 0.5 * torch.log(one_plus)
        + 0.5 * (tau_s * mu_cav * mu_cav - 2.0 * nu_s * mu_cav - nu_s * nu_s * v_cav) / one_plus
    ) * mf_e
    logdet_B = 2.0 * torch.log(torch.diagonal(L_B, dim1=1, dim2=2).clamp(min=1e-12)).sum(dim=1)
    ep_lml = (log_Z.sum(dim=1) - 0.5 * logdet_B + 0.5 * (nu_s * mu).sum(dim=1)).view(C, B)

    K_pt_flat = K_pt.reshape(CB, Np, M)
    mu_star = torch.bmm(K_pt_flat, (nu_s - tau_s * mu).unsqueeze(-1)).squeeze(-1)
    V_star = torch.linalg.solve_triangular(L_B, st.unsqueeze(2) * K_pt_flat.transpose(1, 2), upper=False)
    var_star = (kdiag.reshape(CB, Np) - (V_star * V_star).sum(dim=1)).clamp(min=1e-5)
    p_all = torch.special.ndtr(mu_star / torch.sqrt(sl2 + var_star)).view(C, B, Np)
    return p_all, ep_lml


@torch.no_grad()
def _build_spatial_iso_kernels(d_tt: torch.Tensor, d_pt: torch.Tensor, D: int, kinds, ls_mults):
    sqrt_D = math.sqrt(float(D))
    ls_vals = torch.tensor([m * sqrt_D for m in ls_mults], device=d_tt.device)
    iso_tt, iso_pt = [], []
    for knd in kinds:
        r_tt = d_tt.unsqueeze(0) / ls_vals.view(-1, 1, 1, 1)
        r_pt = d_pt.unsqueeze(0) / ls_vals.view(-1, 1, 1, 1)
        if knd == "mat12":
            iso_tt.append(torch.exp(-r_tt))
            iso_pt.append(torch.exp(-r_pt))
        elif knd == "mat32":
            s3_tt = math.sqrt(3.0) * r_tt
            s3_pt = math.sqrt(3.0) * r_pt
            iso_tt.append((1.0 + s3_tt) * torch.exp(-s3_tt))
            iso_pt.append((1.0 + s3_pt) * torch.exp(-s3_pt))
        elif knd == "rbf":
            iso_tt.append(torch.exp(-0.5 * r_tt * r_tt))
            iso_pt.append(torch.exp(-0.5 * r_pt * r_pt))
        else:
            raise ValueError(f"Unknown kernel kind: {knd}")
    return iso_tt, iso_pt


@torch.no_grad()
def _compute_covsurv_response_kernel(
    yc1: torch.Tensor,
    ok1: torch.Tensor,
    vm1: torch.Tensor,
    f_joint: dict,
    idx1: torch.Tensor,
    prior_var: float,
    include_cov: bool = True,
):
    """
    Computes the Exact Law-of-Total-Covariance response kernel (Proposition 1):
        K_resp(x, x') = mu_tilde(x) * mu_tilde(x') + Sigma_tilde(x, x')
    where:
      - Safe context rows have exact observed y_i => Sigma_tilde = 0 on safe rows/cols.
      - Censored failures & pool candidates carry exact scalar-normalized GP posterior
        covariance Sigma_f / cov_denom (positive scalar denominator guarantees strict joint PSD!).
      - Set `include_cov=False` ONLY for the single-switch ablation `abl_nigp_no_cov`.
    """
    mf1 = vm1.float()
    ok_f1 = ok1.float()
    n_ok1 = ok_f1.sum(dim=1, keepdim=True).clamp(min=1.0)
    y_mean1 = (yc1 * ok_f1).sum(dim=1, keepdim=True) / n_ok1
    y_var1 = (((yc1 - y_mean1) ** 2) * ok_f1).sum(dim=1, keepdim=True) / (n_ok1 - 1.0).clamp(min=1.0)
    # Scale-covariant variance floor proportional to prior_var!
    y_var1 = y_var1.clamp(min=max(float(prior_var), 1e-30) * 1e-6)
    y_std1 = torch.sqrt(y_var1)

    mu_c_raw = torch.where(ok1, yc1, f_joint["mu_c"][idx1])
    mu_p_raw = f_joint["mu_p"][idx1]
    mu_tc = ((mu_c_raw - y_mean1) / y_std1).clamp(-3.5, 3.5) * mf1
    mu_tp = ((mu_p_raw - y_mean1) / y_std1).clamp(-3.5, 3.5)

    Kr_tt = mu_tc.unsqueeze(2) * mu_tc.unsqueeze(1)
    Kr_pt = mu_tp.unsqueeze(2) * mu_tc.unsqueeze(1)
    Kr_diag = mu_tp * mu_tp

    if include_cov:
        unc_c = (~ok1 & vm1).float()  # 1 strictly on censored failures
        Sig_cc_raw = f_joint["Sig_cc"][idx1]
        diag_c_max = torch.diagonal(Sig_cc_raw, dim1=1, dim2=2).clamp(min=0.0).max(dim=1, keepdim=True).values
        diag_p_raw = f_joint["diag_f"][idx1].clamp(min=0.0)
        diag_p_max = diag_p_raw.max(dim=1, keepdim=True).values
        # Positive scalar normalization preserves 100% exact joint PSD!
        cov_denom = torch.maximum(y_var1, torch.maximum(diag_c_max, diag_p_max) / 4.0)
        Sig_tc = (Sig_cc_raw / cov_denom.unsqueeze(-1)) * (unc_c.unsqueeze(2) * unc_c.unsqueeze(1))
        Sig_tc = 0.5 * (Sig_tc + Sig_tc.transpose(1, 2))
        Sig_tpc = (f_joint["Sig_pc"][idx1] / cov_denom.unsqueeze(-1)) * unc_c.unsqueeze(1)
        diag_tp = diag_p_raw / cov_denom

        Kr_tt = Kr_tt + Sig_tc
        Kr_pt = Kr_pt + Sig_tpc
        Kr_diag = Kr_diag + diag_tp

    return Kr_tt, Kr_pt, Kr_diag


@torch.no_grad()
def fit_covsurv_ep(
    X_ctx: torch.Tensor,
    y_ctx: torch.Tensor,
    s_ctx: torch.Tensor,
    valid_mask: torch.Tensor,
    X_pool: torch.Tensor,
    f_joint: dict,
    prior_var: float,
    kinds=("mat32", "rbf"),
    ls_mults=(0.18, 0.28, 0.42),
    rhos=(0.20, 0.45, 0.65),
    identifiable_gate: bool = True,
    nigp_mode: str = "covsurv",  # "covsurv", "nocov", "none", "v2_add"
    amp: float = 2.0,
    sig_lik: float = 0.20,
) -> torch.Tensor:
    """
    Canonical CovSurv-EP Safety Posterior (Theorem 1 + Proposition 1):
      - Branch A (|F_t| == 0 or |S_t| == 0): Isolated pure spatial Probit-EP with One-Class Gate
        (uniform grid average over the 6 spatial models with rho = 0) -> exact 0.00e+00 zero-failure identity.
      - Branch B (|S_t| >= 1 and |F_t| >= 1): Exact Law-of-Total-Covariance Convex NIGP over
        rho in {0.20, 0.45, 0.65} with exact 50/50 hierarchical Bayesian group prior pi(H_0)=pi(H_1)=0.5.
    """
    B, M, D = X_ctx.shape
    Np = X_pool.shape[1]
    dev = X_ctx.device
    amp2 = amp * amp
    ok_mask = valid_mask & (s_ctx > 0.5)
    has_safe = ok_mask.any(dim=1)
    has_fail = (valid_mask & (s_ctx <= 0.5)).any(dim=1)
    has_both = has_safe & has_fail
    y_clean = torch.where(ok_mask, y_ctx, torch.zeros_like(y_ctx))

    p_out = torch.empty(B, Np, device=dev, dtype=torch.float32)

    # Branch A: One-class histories (isolated -> exact 0.00e+00 zero-failure identity!)
    idx0 = torch.where(~has_both)[0]
    if idx0.numel() > 0:
        Xc0, sc0, vm0, Xp0 = X_ctx[idx0], s_ctx[idx0], valid_mask[idx0], X_pool[idx0]
        B0 = idx0.numel()
        mf0 = vm0.float()
        pair0 = (vm0.unsqueeze(2) & vm0.unsqueeze(1)).float()
        d_tt0 = torch.cdist(Xc0, Xc0, compute_mode="donot_use_mm_for_euclid_dist")
        d_pt0 = torch.cdist(Xp0, Xc0, compute_mode="donot_use_mm_for_euclid_dist")
        iso_tt0, iso_pt0 = _build_spatial_iso_kernels(d_tt0, d_pt0, D, kinds, ls_mults)
        K_tt0 = torch.cat([amp2 * Ks * pair0.unsqueeze(0) for Ks in iso_tt0], dim=0)
        K_pt0 = torch.cat([amp2 * Ks * mf0.unsqueeze(0).unsqueeze(2) for Ks in iso_pt0], dim=0)
        kd0 = torch.full((K_tt0.shape[0], B0, Np), amp2, device=dev)
        p_all0, ep_lml0 = _run_probit_ep_stack(K_tt0, K_pt0, kd0, sc0, vm0, sig_lik=sig_lik)
        if identifiable_gate:
            p_out[idx0] = p_all0.mean(dim=0)
        else:
            w0 = torch.softmax(ep_lml0, dim=0)
            p_out[idx0] = (w0.unsqueeze(-1) * p_all0).sum(dim=0)

    # Branch B: Mixed-class histories (|S_t| >= 1 and |F_t| >= 1)
    idx1 = torch.where(has_both)[0]
    if idx1.numel() > 0:
        Xc1, yc1, sc1, vm1, ok1, Xp1 = X_ctx[idx1], y_clean[idx1], s_ctx[idx1], valid_mask[idx1], ok_mask[idx1], X_pool[idx1]
        B1 = idx1.numel()
        mf1 = vm1.float()
        pair1 = (vm1.unsqueeze(2) & vm1.unsqueeze(1)).float()
        d_tt1 = torch.cdist(Xc1, Xc1, compute_mode="donot_use_mm_for_euclid_dist")
        d_pt1 = torch.cdist(Xp1, Xc1, compute_mode="donot_use_mm_for_euclid_dist")
        iso_tt1, iso_pt1 = _build_spatial_iso_kernels(d_tt1, d_pt1, D, kinds, ls_mults)

        K_tt_l, K_pt_l, kd_l, grp_sizes = [], [], [], []
        # Group H_0: Pure Spatial Models (rho = 0)
        n_g0 = 0
        for Ks_tt, Ks_pt in zip(iso_tt1, iso_pt1):
            K_tt_l.append(amp2 * Ks_tt * pair1.unsqueeze(0))
            K_pt_l.append(amp2 * Ks_pt * mf1.unsqueeze(0).unsqueeze(2))
            kd_l.append(torch.full((len(ls_mults), B1, Np), amp2, device=dev))
            n_g0 += len(ls_mults)
        grp_sizes.append(n_g0)

        # Group H_1: Coupled Informative-Censoring Models
        use_group_balance = True
        if nigp_mode in ("covsurv", "nocov"):
            Kr_tt, Kr_pt, Kr_diag = _compute_covsurv_response_kernel(
                yc1, ok1, vm1, f_joint, idx1, prior_var, include_cov=(nigp_mode == "covsurv")
            )
            n_g1 = 0
            for Ks_tt, Ks_pt in zip(iso_tt1, iso_pt1):
                for rho in rhos:
                    w_sp = (1.0 - rho) * amp2
                    w_r = rho * amp2
                    K_tt_l.append((w_sp * Ks_tt + w_r * Kr_tt.unsqueeze(0)) * pair1.unsqueeze(0))
                    K_pt_l.append((w_sp * Ks_pt + w_r * Kr_pt.unsqueeze(0)) * mf1.unsqueeze(0).unsqueeze(2))
                    kd_l.append(w_sp + w_r * Kr_diag.unsqueeze(0).expand(len(ls_mults), -1, -1))
                    n_g1 += len(ls_mults)
            grp_sizes.append(n_g1)
        elif nigp_mode == "v2_add":
            # Legacy v2 variance-attenuated rank-1 additive NIGP (for direct v3 vs v2 ablation!)
            use_group_balance = False
            ok_f1 = ok1.float()
            n_ok1 = ok_f1.sum(dim=1, keepdim=True).clamp(min=1.0)
            y_mean1 = (yc1 * ok_f1).sum(dim=1, keepdim=True) / n_ok1
            y_var1 = (((yc1 - y_mean1) ** 2) * ok_f1).sum(dim=1, keepdim=True) / (n_ok1 - 1.0).clamp(min=1.0)
            y_var1 = y_var1.clamp(min=max(float(prior_var), 1e-30) * 1e-10)
            mu_c_raw = torch.where(ok1, yc1, f_joint["mu_c"][idx1])
            sig2_c = torch.where(ok1, torch.zeros_like(mu_c_raw), torch.diagonal(f_joint["Sig_cc"][idx1], dim1=1, dim2=2).clamp(min=0.0))
            zc = ((mu_c_raw - y_mean1) / torch.sqrt(y_var1 + sig2_c)).clamp(-3.0, 3.0) * mf1
            zp = ((f_joint["mu_p"][idx1] - y_mean1) / torch.sqrt(y_var1 + f_joint["diag_f"][idx1].clamp(min=0.0))).clamp(-3.0, 3.0)
            zz_tt = zc.unsqueeze(2) * zc.unsqueeze(1)
            zz_pt = zp.unsqueeze(2) * zc.unsqueeze(1)
            n_g1 = 0
            for Ks_tt, Ks_pt in zip(iso_tt1, iso_pt1):
                for tau in (0.35, 0.70, 1.10):
                    t2 = (tau * tau) * amp2
                    K_tt_l.append((amp2 * Ks_tt + t2 * zz_tt.unsqueeze(0)) * pair1.unsqueeze(0))
                    K_pt_l.append((amp2 * Ks_pt + t2 * zz_pt.unsqueeze(0)) * mf1.unsqueeze(0).unsqueeze(2))
                    kd_l.append(amp2 + t2 * (zp * zp).unsqueeze(0).expand(len(ls_mults), -1, -1))
                    n_g1 += len(ls_mults)
            grp_sizes.append(n_g1)
        elif nigp_mode == "none":
            pass
        else:
            raise ValueError(f"Unknown nigp_mode: {nigp_mode}")

        K_tt1 = torch.cat(K_tt_l, dim=0)
        K_pt1 = torch.cat(K_pt_l, dim=0)
        kd1 = torch.cat(kd_l, dim=0)
        p_all1, ep_lml1 = _run_probit_ep_stack(K_tt1, K_pt1, kd1, sc1, vm1, sig_lik=sig_lik)

        if use_group_balance and len(grp_sizes) > 1:
            # Exact 50/50 hierarchical Bayesian group prior pi(H_0) = pi(H_1) = 0.5
            n_grp = len(grp_sizes)
            lp_list = []
            for g_sz in grp_sizes:
                lp_g = -math.log(float(n_grp)) - math.log(float(g_sz))
                lp_list.extend([lp_g] * g_sz)
            log_prior = torch.tensor(lp_list, device=dev).view(-1, 1)
            w1 = torch.softmax(ep_lml1 + log_prior, dim=0)
        else:
            w1 = torch.softmax(ep_lml1, dim=0)
        p_out[idx1] = (w1.unsqueeze(-1) * p_all1).sum(dim=0)

    return p_out.clamp(1e-4, 1.0 - 1e-4)


# Backward-compatible alias for any external caller importing fit_identifiable_ep_nigp
@torch.no_grad()
def fit_identifiable_ep_nigp(
    X_ctx: torch.Tensor,
    y_ctx: torch.Tensor,
    s_ctx: torch.Tensor,
    valid_mask: torch.Tensor,
    X_pool: torch.Tensor,
    f_gp: dict,
    prior_var: float,
    identifiable_gate: bool = True,
    use_nigp: bool = True,
    **kwargs,
) -> torch.Tensor:
    if "Sig_cc" not in f_gp:
        ok_m = valid_mask & (s_ctx > 0.5)
        y_cl = torch.where(ok_m, y_ctx, torch.zeros_like(y_ctx))
        f_gp = _fit_f_joint_cov(X_ctx, y_cl, ok_m, X_pool, prior_var)
    return fit_covsurv_ep(
        X_ctx, y_ctx, s_ctx, valid_mask, X_pool, f_gp, prior_var,
        identifiable_gate=identifiable_gate,
        nigp_mode=("covsurv" if use_nigp else "none"),
    )


# =============================================================================
# 3. Unified CovSurv-EP Action Selector (+ All Strictly Unconfounded Ablations)
# =============================================================================
@torch.no_grad()
def covsurv_ep_select(
    X_ctx: torch.Tensor,
    y_ctx: torch.Tensor,
    s_ctx: torch.Tensor,
    valid_mask: torch.Tensor,
    X_pool: torch.Tensor,
    avail: torch.Tensor,
    y_inc: torch.Tensor,
    k_rem: torch.Tensor,
    rem_h: int,
    task_type: str,
    prior_var: float = 1.0,
    safety_mode: str = "ep_covsurv",
    acq_mode: str = "binsurv",
    k_init: torch.Tensor = None,
    const_k: int = 1,
    dyn_c: float = 1.2,
    use_safe_eig: bool = True,
):
    """
    Unified CovSurv-EP selector with strictly unconfounded single-variable switches:
      Canonical v3 default: safety_mode="ep_covsurv", acq_mode="binsurv", use_safe_eig=True.
      safety_mode:
        - "ep_covsurv"   : Canonical CovSurv-EP (One-Class Gate + Exact-Cov Convex NIGP + 50/50 prior)
        - "ep_nocov"     : Single-switch ablation: removes ONLY Sigma_tilde_f from K_resp
        - "ep_v2_nigp"   : Legacy v2 variance-attenuated additive rank-1 NIGP
        - "ep_unreg"     : Single-switch ablation: disables One-Class Gate (identifiable_gate=False)
        - "ep_uncoupled" : Single-switch ablation: disables NIGP coupling (nigp_mode="none")
        - "ep_no_censor" : Single-switch ablation vs ep_uncoupled: ignores failure observations
        - "m12"          : Legacy Matern-1/2 uniform safety GP
      acq_mode:
        - "binsurv"      : Canonical Exact Strictly-Concave BinSurv log u + log p + log S_k(h-1; p)
        - "dual_yield"   : Single-switch ablation adding legacy redundant log(Y(h,k;p)/h)
        - "myopic"       : log u + log p
        - "fixed_k1"     : BinSurv with k fixed to 1 (BIT-FOR-BIT identical at K=1)
        - "fixed_k_const": BinSurv with k fixed to const_k
        - "no_k_update"  : BinSurv using k_init without decrementing after failures (identical at K=1)
        - "power_hk"     : Linear-in-log-p power baseline log u + (h / k) * log p (identical at K=1)
        - "same_dyn"     : Val-locked dynamic risk filter (p_s >= 1 - c * k / h) on identical posterior
        - "same_dyn_c1"  : Fair zero-tuning dynamic risk filter (c = 1.0: p_s >= 1 - k / h)
        - "same_2step"   : Matched-posterior 2-step Bellman lookahead (top-6+2 dedup, 3-pt GH +-sqrt(3))
    """
    B, Np, D = X_pool.shape
    dev = X_pool.device
    if rem_h <= 0 or not avail.any():
        zero_act = torch.zeros(B, dtype=torch.long, device=dev)
        return zero_act, torch.full((B,), 0.5, device=dev), {}

    ok_mask = valid_mask & (s_ctx > 0.5)
    y_clean = torch.where(ok_mask, y_ctx, torch.zeros_like(y_ctx))
    f_joint = _fit_f_joint_cov(X_ctx, y_clean, ok_mask, X_pool, prior_var=prior_var)

    # 1. Safety posterior p_s(x)
    s_vm = ok_mask if safety_mode == "ep_no_censor" else valid_mask
    if safety_mode == "m12":
        from kelly_binsurv import fit_matern12_safety_gp_batched
        p_s = fit_matern12_safety_gp_batched(X_ctx, s_ctx, s_vm, X_pool)["p_s"]
    elif safety_mode == "ep_covsurv":
        p_s = fit_covsurv_ep(X_ctx, y_clean, s_ctx, s_vm, X_pool, f_joint, prior_var,
                             identifiable_gate=True, nigp_mode="covsurv")
    elif safety_mode == "ep_nocov":
        p_s = fit_covsurv_ep(X_ctx, y_clean, s_ctx, s_vm, X_pool, f_joint, prior_var,
                             identifiable_gate=True, nigp_mode="nocov")
    elif safety_mode == "ep_v2_nigp":
        p_s = fit_covsurv_ep(X_ctx, y_clean, s_ctx, s_vm, X_pool, f_joint, prior_var,
                             identifiable_gate=True, nigp_mode="v2_add")
    elif safety_mode == "ep_unreg":
        p_s = fit_covsurv_ep(X_ctx, y_clean, s_ctx, s_vm, X_pool, f_joint, prior_var,
                             identifiable_gate=False, nigp_mode="covsurv")
    elif safety_mode in ("ep_uncoupled", "ep_no_censor"):
        p_s = fit_covsurv_ep(X_ctx, y_clean, s_ctx, s_vm, X_pool, f_joint, prior_var,
                             identifiable_gate=True, nigp_mode="none")
    else:
        raise ValueError(f"Unknown safety_mode: {safety_mode}")

    # 2. Safe-Domain Utility log u(x) (scale-invariant in y!)
    if task_type == "bo":
        var_floor = max(float(prior_var), 1e-30) * 1e-12
        log_u_raw = log_normal_ei_stable(f_joint["mu_f"], f_joint["var_f"].clamp(min=var_floor).sqrt(), y_inc)
        u_max = log_u_raw.masked_fill(~avail, -1e18).max(dim=1, keepdim=True).values
        log_u = torch.where(torch.isfinite(u_max), log_u_raw - u_max, torch.zeros_like(log_u_raw))
        u_pos = torch.exp(log_u_raw.clamp(min=-80.0, max=80.0))
    elif task_type == "al":
        if use_safe_eig:
            u = safe_set_eig_batched(f_joint["Sigma_f"], f_joint["noise_var"], p_s, avail)
        else:
            u = f_joint["diag_f"].clamp(min=0.0)
        u_max = u.masked_fill(~avail, 0.0).max(dim=1, keepdim=True).values
        all_zero = u_max <= 1e-30
        log_u = torch.where(all_zero, torch.zeros_like(u), torch.log((u / u_max.clamp(min=1e-30)).clamp(min=1e-12)))
        u_pos = u.clamp(min=0.0)
    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    # 3. Matched-Posterior 2-Step Lookahead (EXACT SAME CovSurv-EP safety posterior & Safe-EIG/LogEI!)
    if acq_mode == "same_2step":
        b_idx = torch.arange(B, device=dev)
        if rem_h <= 1:
            act = (log_u + torch.log(p_s.clamp(1e-6, 1.0 - 1e-6))).masked_fill(~avail, -1e18).argmax(dim=1)
            return act, p_s[b_idx, act], {"p_s": p_s, "log_u": log_u}
        M_c = min(8, Np)
        m1 = max(1, M_c - 2)
        idx1 = torch.topk((p_s * u_pos).masked_fill(~avail, -1e18), k=m1, dim=1).indices
        av_rem = avail.clone()
        av_rem.scatter_(1, idx1, False)
        idx2 = torch.topk((p_s * (u_pos.clamp(min=1e-12) ** 0.3)).masked_fill(~av_rem, -1e18), k=M_c - m1, dim=1).indices
        cand = torch.cat([idx1, idx2], dim=1)
        b_exp = b_idx.unsqueeze(1).expand(B, M_c)
        BM = B * M_c
        x_a = X_pool[b_exp, cand].unsqueeze(2)
        cx_e = torch.cat([X_ctx.unsqueeze(1).expand(B, M_c, -1, -1), x_a], dim=2).reshape(BM, -1, D)
        vm_e = torch.cat([valid_mask.unsqueeze(1).expand(B, M_c, -1), torch.ones(B, M_c, 1, dtype=torch.bool, device=dev)], dim=2).reshape(BM, -1)
        xp_e = X_pool.unsqueeze(1).expand(B, M_c, Np, D).reshape(BM, Np, D)
        av_e = avail.unsqueeze(1).expand(B, M_c, Np).clone()
        av_e[b_exp, torch.arange(M_c, device=dev).unsqueeze(0).expand(B, M_c), cand] = False
        av_flat = av_e.reshape(BM, Np)

        cs_pos = torch.cat([s_ctx.unsqueeze(1).expand(B, M_c, -1), torch.ones(B, M_c, 1, device=dev)], dim=2).reshape(BM, -1)
        ok_pos = vm_e & (cs_pos > 0.5)
        chunk = 256
        if task_type == "bo":
            gh_z = (-1.7320508075688772, 0.0, 1.7320508075688772)
            gh_w = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
            mu_a = f_joint["mu_f"][b_exp, cand].reshape(BM, 1)
            sd_a = f_joint["var_f"][b_exp, cand].clamp(min=max(float(prior_var), 1e-30) * 1e-7).sqrt().reshape(BM, 1)
            yi_e = y_inc.unsqueeze(1).expand(B, M_c, 1).reshape(BM, 1)
            y_base = y_clean.unsqueeze(1).expand(B, M_c, -1).reshape(BM, -1)
            v_pos = torch.zeros(BM, device=dev)
            for st in range(0, BM, chunk):
                ed = min(BM, st + chunk)
                for z_gh, w_gh in zip(gh_z, gh_w):
                    y_fant = mu_a[st:ed] + z_gh * sd_a[st:ed]
                    cy_pos = torch.cat([y_base[st:ed], y_fant], dim=1)
                    f_n = _fit_f_joint_cov(cx_e[st:ed], cy_pos, ok_pos[st:ed], xp_e[st:ed], prior_var=prior_var)
                    ps_n = fit_covsurv_ep(cx_e[st:ed], cy_pos, cs_pos[st:ed], vm_e[st:ed], xp_e[st:ed], f_n, prior_var)
                    yi_n = torch.maximum(yi_e[st:ed], y_fant)
                    ei_n = torch.exp(log_normal_ei_stable(f_n["mu_f"], f_n["var_f"].clamp(min=max(float(prior_var), 1e-30) * 1e-12).sqrt(), yi_n).clamp(min=-80.0, max=80.0))
                    v_pos[st:ed] = v_pos[st:ed] + w_gh * (ps_n * ei_n).masked_fill(~av_flat[st:ed], -1e18).max(dim=1).values.clamp(min=0.0)
        else:
            cy_pos_all = torch.cat([y_clean.unsqueeze(1).expand(B, M_c, -1).reshape(BM, -1), f_joint["mu_f"][b_exp, cand].reshape(BM, 1)], dim=1)
            v_pos = torch.zeros(BM, device=dev)
            for st in range(0, BM, chunk):
                ed = min(BM, st + chunk)
                f_n = _fit_f_joint_cov(cx_e[st:ed], cy_pos_all[st:ed], ok_pos[st:ed], xp_e[st:ed], prior_var=prior_var)
                ps_n = fit_covsurv_ep(cx_e[st:ed], cy_pos_all[st:ed], cs_pos[st:ed], vm_e[st:ed], xp_e[st:ed], f_n, prior_var)
                u_n = safe_set_eig_batched(f_n["Sigma_f"], f_n["noise_var"], ps_n, av_flat[st:ed]) if use_safe_eig else f_n["diag_f"].clamp(min=0.0)
                v_pos[st:ed] = (ps_n * u_n).masked_fill(~av_flat[st:ed], -1e18).max(dim=1).values.clamp(min=0.0)
        v_pos = v_pos.view(B, M_c)

        cs_neg = torch.cat([s_ctx.unsqueeze(1).expand(B, M_c, -1), torch.zeros(B, M_c, 1, device=dev)], dim=2).reshape(BM, -1)
        ok_neg = vm_e & (cs_neg > 0.5)
        cy_neg = torch.cat([y_clean.unsqueeze(1).expand(B, M_c, -1).reshape(BM, -1), torch.zeros(BM, 1, device=dev)], dim=1)
        u_neg_all = u_pos.unsqueeze(1).expand(B, M_c, Np).reshape(BM, Np)
        v_neg = torch.zeros(BM, device=dev)
        for st in range(0, BM, chunk):
            ed = min(BM, st + chunk)
            f_neg = _fit_f_joint_cov(cx_e[st:ed], cy_neg[st:ed], ok_neg[st:ed], xp_e[st:ed], prior_var=prior_var)
            ps_neg = fit_covsurv_ep(cx_e[st:ed], cy_neg[st:ed], cs_neg[st:ed], vm_e[st:ed], xp_e[st:ed], f_neg, prior_var)
            v_neg[st:ed] = (ps_neg * u_neg_all[st:ed]).masked_fill(~av_flat[st:ed], -1e18).max(dim=1).values.clamp(min=0.0)
        v_neg = v_neg.view(B, M_c)
        alive_neg = (k_rem > 1.5).float().unsqueeze(1)

        ps_c = p_s[b_exp, cand]
        u_c = u_pos[b_exp, cand]
        av_c = avail[b_exp, cand]
        q2 = (ps_c * (u_c + v_pos) + (1.0 - ps_c) * alive_neg * v_neg).masked_fill(~av_c, -1e18)
        act = cand[b_idx, q2.argmax(dim=1)]
        return act, p_s[b_idx, act], {"p_s": p_s, "log_u": log_u}

    # 4. Stopping-Time Acquisition Score
    lp = torch.log(p_s.clamp(1e-6, 1.0 - 1e-6))
    k_eff = k_rem.clamp(min=1.0)
    if acq_mode == "binsurv":
        score = log_u + log_binsurv_weight(p_s, k_eff, rem_h)
    elif acq_mode == "dual_yield":
        score = log_u + log_dual_yield_surv(p_s, k_eff, rem_h)
    elif acq_mode == "myopic":
        score = log_u + lp
    elif acq_mode == "fixed_k1":
        score = log_u + log_binsurv_weight(p_s, torch.ones_like(k_eff), rem_h)
    elif acq_mode == "fixed_k_const":
        score = log_u + log_binsurv_weight(p_s, torch.full_like(k_eff, float(const_k)), rem_h)
    elif acq_mode == "no_k_update":
        assert k_init is not None, "k_init required for acq_mode='no_k_update'"
        score = log_u + log_binsurv_weight(p_s, k_init.clamp(min=1.0), rem_h)
    elif acq_mode == "power_hk":
        if rem_h <= 1:
            w_pow = log_binsurv_weight(p_s, k_eff, rem_h)
        else:
            exp_p = torch.where(k_eff >= float(rem_h), torch.ones_like(k_eff), float(rem_h) / k_eff)
            w_pow = exp_p.unsqueeze(1) * lp
            is_k1 = (k_eff.round().long() == 1).unsqueeze(1)
            if is_k1.any():
                w_pow = torch.where(is_k1, log_binsurv_weight(p_s, k_eff, rem_h), w_pow)
        score = log_u + w_pow
    elif acq_mode in ("same_dyn", "same_dyn_c1"):
        c_val = 1.0 if acq_mode == "same_dyn_c1" else float(dyn_c)
        if rem_h <= 1:
            cap = torch.ones(B, 1, device=dev)
        else:
            cap = (c_val * k_eff.unsqueeze(1) / float(rem_h)).clamp(0.02, 0.50)
        safe_set = avail & (p_s >= (1.0 - cap))
        act_safe = (log_u + lp).masked_fill(~safe_set, -1e18).argmax(dim=1)
        act_fb = p_s.masked_fill(~avail, -1e18).argmax(dim=1)
        act = torch.where(safe_set.any(dim=1), act_safe, act_fb)
        b_idx = torch.arange(B, device=dev)
        return act, p_s[b_idx, act], {"p_s": p_s, "log_u": log_u}
    else:
        raise ValueError(f"Unknown acq_mode: {acq_mode}")

    # Deterministic tie-breaking (PyTorch argmax returns first maximum index)
    has_avail = avail.any(dim=1)
    act = score.masked_fill(~avail, -1e18).argmax(dim=1)
    act = torch.where(has_avail, act, torch.zeros_like(act))
    b_idx = torch.arange(B, device=dev)
    return act, p_s[b_idx, act], {"p_s": p_s, "log_u": log_u, "score": score}


# Backward-compatible alias
dualsurv_ep_select = covsurv_ep_select


# =============================================================================
# 4. Second Neutral External Evaluator: Exact Type-II MAP Matern-5/2 GP
# =============================================================================
@torch.no_grad()
def batched_exact_map_gp_predict_matern52(
    X_ctx: torch.Tensor,
    y_ctx: torch.Tensor,
    ok_mask: torch.Tensor,
    X_te: torch.Tensor,
    prior_var: float = 1.0,
):
    """
    Model-agnostic Type-II MAP Exact GP evaluator using a Matern-5/2 kernel
    (same 25-point hyperparameter grid & hyperprior as batched_exact_map_gp_predict RBF).
    """
    B, M, D = X_ctx.shape
    Te = X_te.shape[1]
    dev = X_ctx.device
    mf = ok_mask.float()
    N = mf.sum(dim=1)
    N_safe = N.clamp(min=1.0)
    y_mean = (y_ctx * mf).sum(dim=1, keepdim=True) / N_safe.unsqueeze(1)
    yc = (y_ctx - y_mean) * mf
    emp_var = (yc ** 2).sum(dim=1) / N_safe

    base_ls = math.sqrt(float(D)) * 0.35
    ls_grid = torch.tensor([0.35, 0.65, 1.0, 1.5, 2.3], device=dev) * base_ls
    nr_grid = torch.tensor([0.015, 0.05, 0.12, 0.30, 0.65], device=dev)
    ls_v = ls_grid.repeat_interleave(5)
    nr_v = nr_grid.repeat(5)
    G = 25

    d_tt = torch.cdist(X_ctx, X_ctx, compute_mode="donot_use_mm_for_euclid_dist")
    pair_ok = (ok_mask.unsqueeze(2) & ok_mask.unsqueeze(1)).float()
    eye = torch.eye(M, device=dev).view(1, 1, M, M)
    pad_diag = (1.0 - mf).unsqueeze(1).unsqueeze(3) * eye

    r_tt = math.sqrt(5.0) * d_tt.unsqueeze(1) / ls_v.view(1, G, 1, 1)
    K_corr = (1.0 + r_tt + (r_tt * r_tt) / 3.0) * torch.exp(-r_tt) * pair_ok.unsqueeze(1)
    diag_noise = ((nr_v.view(1, G, 1, 1) + 1e-5) * mf.unsqueeze(1).unsqueeze(3)) * eye
    K_mat = K_corr + diag_noise + pad_diag
    L = torch.linalg.cholesky(K_mat)

    yc_exp = yc.unsqueeze(1).unsqueeze(-1).expand(B, G, M, 1)
    alpha = torch.cholesky_solve(yc_exp, L)
    quad = (yc_exp * alpha).sum(dim=(2, 3)).clamp(min=1e-8)

    w_prior = 4.0 / (N_safe ** 2).unsqueeze(1)
    sig2_raw = (quad + w_prior * float(prior_var)) / (N_safe.unsqueeze(1) + w_prior)
    sig2_min = (1e-4 * emp_var.clamp(min=1e-4)).clamp(min=1e-5).unsqueeze(1)
    sig2_max = (20.0 * emp_var.clamp(min=float(prior_var))).unsqueeze(1)
    sig2 = torch.minimum(torch.maximum(sig2_raw, sig2_min), sig2_max)

    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(dim=-1) + N_safe.unsqueeze(1) * torch.log(sig2)
    hp_prior = (
        (float(prior_var) / sig2 + torch.log(sig2))
        + 2.0 * (torch.log(ls_v / base_ls) ** 2).unsqueeze(0)
        + 1.0 * (torch.log(nr_v / 0.12) ** 2).unsqueeze(0)
    )
    mll = -0.5 * (quad / sig2 + logdet) - 0.5 * w_prior * hp_prior
    best_g = mll.argmax(dim=1)

    b_idx = torch.arange(B, device=dev)
    best_ls = ls_v[best_g]
    best_nr = nr_v[best_g]
    best_sig2 = sig2[b_idx, best_g]
    L_best = L[b_idx, best_g]
    alpha_best = alpha[b_idx, best_g, :, 0]

    d_et = torch.cdist(X_te, X_ctx, compute_mode="donot_use_mm_for_euclid_dist")
    r_et = math.sqrt(5.0) * d_et / best_ls.view(B, 1, 1)
    K_et = (1.0 + r_et + (r_et * r_et) / 3.0) * torch.exp(-r_et) * mf.unsqueeze(1)
    mu_te = y_mean + torch.bmm(K_et, alpha_best.unsqueeze(-1)).squeeze(-1)
    v = torch.linalg.solve_triangular(L_best, K_et.transpose(1, 2), upper=False)
    var_te = (best_sig2.unsqueeze(1) * (1.0 + best_nr.unsqueeze(1) - (v ** 2).sum(dim=1))).clamp(min=1e-5)

    zero_m = (N < 0.5).unsqueeze(1)
    one_m = ((N >= 0.5) & (N < 1.5)).unsqueeze(1)
    mu_te = torch.where(zero_m, torch.zeros_like(mu_te), torch.where(one_m, y_mean.expand(B, Te), mu_te))
    var_te = torch.where(zero_m | one_m, torch.full_like(var_te, float(prior_var)), var_te)
    return mu_te, var_te


# =============================================================================
# 5. Complete 12-Point Gate-3 Mathematical, PSD, Concavity & Invariance Suite
# =============================================================================
@torch.no_grad()
def run_gate3_dualsurv_tests(device: str = "cuda") -> bool:
    """
    Runs all 12 Gate-3 mathematical identity, global concavity, PSD, comparative-statics,
    Theorem 1 exact-vs-EP contrast, numerical-stability, and invariance unit tests.
    Uses an isolated CPU generator so caller RNG state is NEVER mutated.
    """
    g = torch.Generator(device="cpu").manual_seed(202703)

    # Test 1: Exact h = 1 myopic boundary for BOTH BinSurv and Dual-Yield (0.00e+00)
    p = torch.linspace(0.05, 0.98, 20, device=device).unsqueeze(0)
    for k in (1, 2, 4):
        kv = torch.tensor([float(k)], device=device)
        assert (log_binsurv_weight(p, kv, rem_h=1) - torch.log(p)).abs().max().item() < 1e-6, f"Test 1a BinSurv h=1 failed (k={k})"
        assert (log_dual_yield_surv(p, kv, rem_h=1) - torch.log(p)).abs().max().item() < 1e-6, f"Test 1b DualYield h=1 failed (k={k})"

    # Test 2: Exact k >= h saturation boundary & k = 1 exact power identity
    for h in (2, 5, 10, 20):
        hv = torch.tensor([float(h)], device=device)
        assert (log_binsurv_weight(p, hv, rem_h=h) - torch.log(p)).abs().max().item() < 1e-6, f"Test 2a BinSurv k=h failed (h={h})"
        assert (log_dual_yield_surv(p, hv, rem_h=h) - torch.log(p)).abs().max().item() < 1e-6, f"Test 2b DualYield k=h failed (h={h})"
        k1_v = torch.tensor([1.0], device=device)
        err_k1 = (log_binsurv_weight(p, k1_v, rem_h=h) - float(h) * torch.log(p)).abs().max().item()
        assert err_k1 < 1e-5, f"Test 2c BinSurv k=1 != h*log(p) (h={h}): err={err_k1}"

    # Test 3: Theorem 2a — Global Strict Concavity of Exact BinSurv W_BS(p; h, k) on (0, 1) (ZERO counterexamples!)
    #         + dense LogEI monotonicity
    p_grid = torch.linspace(0.01, 0.99, 99, device=device, dtype=torch.float64)
    dp = 1e-5
    p_m = (p_grid - dp).unsqueeze(0)
    p_0 = p_grid.unsqueeze(0)
    p_p = (p_grid + dp).unsqueeze(0)
    concavity_violations = 0
    for h in (1, 2, 3, 5, 10, 20):
        for k in range(1, h + 1):
            kv = torch.tensor([float(k)], device=device)
            # Compute W_BS in double precision directly for exact 2nd-difference test
            def _wbs64(p_in):
                p64 = p_in.double()
                lp = torch.log(p64)
                if h <= 1 or k >= h:
                    return lp
                l1p = torch.log1p(-p64)
                j = torch.arange(h, device=device, dtype=torch.float64)
                log_c = (
                    torch.lgamma(torch.tensor(float(h), device=device, dtype=torch.float64))
                    - torch.lgamma(j + 1.0)
                    - torch.lgamma(float(h) - j)
                )
                lpmf = log_c.view(1, 1, -1) + j.view(1, 1, -1) * l1p.unsqueeze(-1) + (float(h - 1) - j.view(1, 1, -1)) * lp.unsqueeze(-1)
                mk = j.view(1, 1, -1) < float(k)
                return lp + torch.logsumexp(lpmf.masked_fill(~mk, -1e30), dim=-1)
            d2 = (_wbs64(p_p) - 2.0 * _wbs64(p_0) + _wbs64(p_m)) / (dp * dp)
            concavity_violations += int((d2 >= 0.0).sum().item())
    assert concavity_violations == 0, f"Test 3a Theorem 2a Global Strict Concavity violated {concavity_violations} times!"

    z_dense = torch.linspace(-30.0, 5.0, 35001, device=device)
    lei_dense = log_normal_ei_stable(z_dense, torch.ones_like(z_dense), torch.zeros_like(z_dense))
    drops = int((lei_dense[1:] < lei_dense[:-1]).sum().item())
    assert drops == 0 and torch.isfinite(lei_dense).all(), f"Test 3b LogEI non-monotone drops={drops}"

    # Test 4: Theorem 2b — Discrete-Pool Monotone Risk Sorting & Exact Action Reversal for BinSurv
    p_pool = torch.tensor([[0.95, 0.88, 0.78, 0.65, 0.50]], device=device)
    u_pool = torch.tensor([[1.0, 1.4, 2.2, 3.8, 7.0]], device=device)
    h_test = 20
    prev_risk = -1.0
    acts_k = []
    for k in range(1, h_test + 1):
        sc = torch.log(u_pool) + log_binsurv_weight(p_pool, torch.tensor([float(k)], device=device), rem_h=h_test)
        a_k = int(sc.argmax(dim=1).item())
        risk_k = 1.0 - float(p_pool[0, a_k].item())
        assert risk_k >= prev_risk - 1e-9, f"Test 4a risk monotonicity violated at k={k}: {risk_k} < {prev_risk}"
        prev_risk = risk_k
        acts_k.append(a_k)
    assert acts_k[0] < acts_k[-1], f"Test 4a failed strict action reversal: acts={acts_k}"

    pS, pR = 0.92, 0.72
    wS1 = log_binsurv_weight(torch.tensor([[pS]], device=device), torch.tensor([1.0], device=device), rem_h=h_test).item()
    wR1 = log_binsurv_weight(torch.tensor([[pR]], device=device), torch.tensor([1.0], device=device), rem_h=h_test).item()
    u_mid = math.sqrt((pS / pR) * math.exp(wS1 - wR1))
    sc_k1 = torch.log(torch.tensor([[1.0, u_mid]], device=device)) + log_binsurv_weight(
        torch.tensor([[pS, pR]], device=device), torch.tensor([1.0], device=device), rem_h=h_test
    )
    sc_kh = torch.log(torch.tensor([[1.0, u_mid]], device=device)) + log_binsurv_weight(
        torch.tensor([[pS, pR]], device=device), torch.tensor([float(h_test)], device=device), rem_h=h_test
    )
    assert int(sc_k1.argmax(1).item()) == 0 and int(sc_kh.argmax(1).item()) == 1, "Test 4b exact reversal boundary failed!"

    # Test 5: Equal-risk tie transparency
    p_eq = torch.tensor([[0.75, 0.75]], device=device)
    u_eq = torch.tensor([[1.0, 1.0]], device=device)
    for k in (1, 2, 5):
        sc_eq = torch.log(u_eq) + log_binsurv_weight(p_eq, torch.tensor([float(k)], device=device), rem_h=10)
        assert abs(sc_eq[0, 0].item() - sc_eq[0, 1].item()) == 0.0, "Test 5 equal-risk tie broken!"

    # Test 6: Proposition 1a — Exact Joint PSD Guarantee on K_resp over [X_ctx, X_pool]
    B_t, M_t, Np_t, D_t = 8, 6, 32, 3
    Xc = torch.rand(B_t, M_t, D_t, generator=g).to(device)
    yc = torch.randn(B_t, M_t, generator=g).to(device)
    Xp = torch.rand(B_t, Np_t, D_t, generator=g).to(device)
    vm = torch.ones(B_t, M_t, dtype=torch.bool, device=device)
    for n_ok_case in (1, 2, 4):
        sc_psd = torch.zeros(B_t, M_t, device=device)
        sc_psd[:, :n_ok_case] = 1.0
        ok_psd = vm & (sc_psd > 0.5)
        yc_psd = torch.where(ok_psd, yc, torch.zeros_like(yc))
        fj = _fit_f_joint_cov(Xc, yc_psd, ok_psd, Xp, prior_var=1.0)
        # Construct FULL joint (M+Np) x (M+Np) K_resp matrix and check eigenvalues >= -1e-4
        idx_all = torch.arange(B_t, device=device)
        Kr_tt, Kr_pt, _ = _compute_covsurv_response_kernel(yc_psd, ok_psd, vm, fj, idx_all, prior_var=1.0, include_cov=True)
        # Build Kr_pp directly with identical formula
        ok_f = ok_psd.float()
        ym = (yc_psd * ok_f).sum(1, keepdim=True) / ok_f.sum(1, keepdim=True).clamp(min=1.0)
        yv = (((yc_psd - ym) ** 2) * ok_f).sum(1, keepdim=True) / (ok_f.sum(1, keepdim=True) - 1.0).clamp(min=1.0)
        yv = yv.clamp(min=1e-6)
        mu_tp = ((fj["mu_p"] - ym) / torch.sqrt(yv)).clamp(-3.5, 3.5)
        dc_max = torch.diagonal(fj["Sig_cc"], dim1=1, dim2=2).clamp(min=0.0).max(1, keepdim=True).values
        dp_max = fj["diag_f"].clamp(min=0.0).max(1, keepdim=True).values
        cd = torch.maximum(yv, torch.maximum(dc_max, dp_max) / 4.0)
        Kr_pp = mu_tp.unsqueeze(2) * mu_tp.unsqueeze(1) + fj["Sigma_f"] / cd.unsqueeze(-1)
        K_joint = torch.cat([
            torch.cat([Kr_tt, Kr_pt.transpose(1, 2)], dim=2),
            torch.cat([Kr_pt, Kr_pp], dim=2),
        ], dim=1)
        K_joint = 0.5 * (K_joint + K_joint.transpose(1, 2))
        min_eig = torch.linalg.eigvalsh(K_joint).min().item()
        assert min_eig >= -1e-4, f"Test 6 joint K_resp PSD violated (n_ok={n_ok_case}): min_eig={min_eig}"

    # Test 7: Proposition 1b — Exact 0.00e+00 Zero-Failure Identity & K=1 Exact Ablation Identities
    sc_all1 = torch.ones(B_t, M_t, device=device)
    av = torch.ones(B_t, Np_t, dtype=torch.bool, device=device)
    yi = yc.max(dim=1, keepdim=True).values
    k1 = torch.ones(B_t, device=device)

    for tt in ("bo", "al"):
        a_full, _, d_full = covsurv_ep_select(Xc, yc, sc_all1, vm, Xp, av, yi, k1, 15, tt, prior_var=1.0,
                                              safety_mode="ep_covsurv", acq_mode="binsurv")
        for sm in ("ep_uncoupled", "ep_nocov", "ep_v2_nigp"):
            a_c, _, d_c = covsurv_ep_select(Xc, yc, sc_all1, vm, Xp, av, yi, k1, 15, tt, prior_var=1.0,
                                            safety_mode=sm, acq_mode="binsurv")
            assert (d_full["p_s"] - d_c["p_s"]).abs().max().item() == 0.0, f"Test 7a zero-fail p_s mismatch vs {sm} ({tt})"
            assert torch.equal(a_full, a_c), f"Test 7b zero-fail action mismatch vs {sm} ({tt})"
        for am, kw in [("fixed_k1", {}), ("no_k_update", {"k_init": k1}), ("power_hk", {})]:
            a_m, _, _ = covsurv_ep_select(Xc, yc, sc_all1, vm, Xp, av, yi, k1, 15, tt, prior_var=1.0,
                                          safety_mode="ep_covsurv", acq_mode=am, **kw)
            assert torch.equal(a_full, a_m), f"Test 7c K=1 full vs {am} mismatch ({tt})"

    sc_mix = sc_all1.clone()
    sc_mix[4:, -2:] = 0.0
    _, _, d_mix = covsurv_ep_select(Xc, yc, sc_mix, vm, Xp, av, yi, torch.full((B_t,), 2.0, device=device), 15, "bo",
                                    prior_var=1.0, safety_mode="ep_covsurv", acq_mode="binsurv")
    _, _, d_unc_m = covsurv_ep_select(Xc, yc, sc_mix, vm, Xp, av, yi, torch.full((B_t,), 2.0, device=device), 15, "bo",
                                      prior_var=1.0, safety_mode="ep_uncoupled", acq_mode="binsurv")
    assert (d_mix["p_s"][:4] - d_unc_m["p_s"][:4]).abs().max().item() == 0.0, "Test 7d mixed-batch zero-fail leaked!"
    sc_all0 = torch.zeros_like(sc_all1)
    _, _, d_all0 = covsurv_ep_select(Xc[:2], yc[:2], sc_all0[:2], vm[:2], Xp[:2], av[:2], yi[:2], k1[:2], 10, "al",
                                     prior_var=1.0, safety_mode="ep_covsurv", acq_mode="binsurv")
    assert torch.isfinite(d_all0["p_s"]).all() and (d_all0["p_s"] < 0.5).all(), "Test 7e all-failure gate failed!"

    # Test 8: Proposition 1c — Exact 0.00e+00 Masked Failure-y Invariance (+1e6 and NaN)
    yc_corrupt = yc.clone()
    yc_corrupt[4:, -2] = 1e6
    yc_corrupt[4:, -1] = float("nan")
    yi_safe = yc.masked_fill(sc_mix < 0.5, -1e9).max(dim=1, keepdim=True).values
    for tt in ("bo", "al"):
        a1, _, d1 = covsurv_ep_select(Xc, yc, sc_mix, vm, Xp, av, yi_safe, torch.full((B_t,), 2.0, device=device), 15, tt, prior_var=1.0)
        a2, _, d2 = covsurv_ep_select(Xc, yc_corrupt, sc_mix, vm, Xp, av, yi_safe, torch.full((B_t,), 2.0, device=device), 15, tt, prior_var=1.0)
        assert (d1["p_s"] - d2["p_s"]).abs().max().item() == 0.0, f"Test 8a failure-y leaked into p_s ({tt})"
        assert torch.equal(a1, a2), f"Test 8b failure-y leaked into actions ({tt})"

    # Test 9: Proposition 1d — Strict 64-History Positive Affine y-Scale Equivariance (y -> a*y + b, prior_var -> a^2*prior_var)
    B_aff = 64
    Xc_aff = torch.rand(B_aff, M_t, D_t, generator=g).to(device)
    yc_aff = torch.randn(B_aff, M_t, generator=g).to(device)
    Xp_aff = torch.rand(B_aff, Np_t, D_t, generator=g).to(device)
    vm_aff = torch.ones(B_aff, M_t, dtype=torch.bool, device=device)
    av_aff = torch.ones(B_aff, Np_t, dtype=torch.bool, device=device)
    sc_aff = torch.ones(B_aff, M_t, device=device)
    sc_aff[16:, -2:] = 0.0
    yi_aff = yc_aff.masked_fill(sc_aff < 0.5, -1e9).max(dim=1, keepdim=True).values
    k_aff = torch.full((B_aff,), 2.0, device=device)
    for sc_fac, shift_rel in ((1e-3, 0.0), (0.01, -5.0), (10.0, 5.0), (100.0, -3.0)):
        shift = shift_rel * sc_fac
        for tt in ("bo", "al"):
            a0, _, d0 = covsurv_ep_select(Xc_aff, yc_aff, sc_aff, vm_aff, Xp_aff, av_aff, yi_aff, k_aff, 15, tt, prior_var=1.0)
            as_, _, ds = covsurv_ep_select(
                Xc_aff, yc_aff * sc_fac + shift, sc_aff, vm_aff, Xp_aff, av_aff, yi_aff * sc_fac + shift,
                k_aff, 15, tt, prior_var=1.0 * (sc_fac ** 2),
            )
            ps_diff = (d0["p_s"] - ds["p_s"]).abs().max().item()
            assert ps_diff < 2e-5, f"Test 9a affine equivariance p_s diff={ps_diff} (scale={sc_fac}, shift={shift}, {tt})"
            assert torch.equal(a0, as_), f"Test 9b affine equivariance action mismatch (scale={sc_fac}, shift={shift}, {tt})"

    # Test 10: Edge cases & norm_inv_mills exact tail at z = -6.01
    _, ps_empty, _ = covsurv_ep_select(Xc[:2], yc[:2], sc_all1[:2], vm[:2], Xp[:2], torch.zeros(2, Np_t, dtype=torch.bool, device=device),
                                       yi[:2], k1[:2], 10, "al", prior_var=1.0)
    assert torch.isfinite(ps_empty).all()
    _, ps_h0, _ = covsurv_ep_select(Xc[:2], yc[:2], sc_all1[:2], vm[:2], Xp[:2], av[:2], yi[:2], k1[:2], 0, "bo", prior_var=1.0)
    assert torch.isfinite(ps_h0).all()
    k0_1 = log_binsurv_weight(torch.tensor([[0.5]], device=device), torch.tensor([0.0], device=device), rem_h=1)
    k0_10 = log_binsurv_weight(torch.tensor([[0.5]], device=device), torch.tensor([0.0], device=device), rem_h=10)
    assert k0_1.item() <= -1e8 and k0_10.item() <= -1e8, f"Test 10c k=0 guard failed: {k0_1}, {k0_10}"
    z_m = torch.tensor([-6.01], dtype=torch.float64, device=device)
    im_val = norm_inv_mills(z_m).item()
    assert abs(im_val - 6.1682428576) / 6.1682428576 < 1e-6, f"Test 10d norm_inv_mills(-6.01) inaccurate: {im_val}"

    # Test 11: Dual-Kernel Evaluator (Matern-5/2) & matched-posterior same_2step h=1 identity
    mu_m52, var_m52 = batched_exact_map_gp_predict_matern52(Xc, yc, vm & (sc_mix > 0.5), Xp, prior_var=1.0)
    assert mu_m52.shape == (B_t, Np_t) and torch.isfinite(mu_m52).all() and (var_m52 > 0).all()
    for tt in ("bo", "al"):
        a_2s_h1, _, _ = covsurv_ep_select(Xc[:2], yc[:2], sc_mix[:2], vm[:2], Xp[:2], av[:2], yi_safe[:2], k1[:2], 1, tt, prior_var=1.0, acq_mode="same_2step")
        a_my_h1, _, _ = covsurv_ep_select(Xc[:2], yc[:2], sc_mix[:2], vm[:2], Xp[:2], av[:2], yi_safe[:2], k1[:2], 1, tt, prior_var=1.0, acq_mode="myopic")
        assert torch.equal(a_2s_h1, a_my_h1), f"Test 11b same_2step h=1 != myopic ({tt})"

    # Test 12: Theorem 1 Exact Gaussian Orthant Monotonicity vs Finite-Sweep EP Non-Monotonicity
    #   (12a) Exact 2-point Gaussian orthant prob P(f1+e1>0, f2+e2>0) = 1/4 + arcsin(rho)/(2*pi) increases strictly in ell!
    amp2_t, sl2_t = 4.0, 0.04
    d_pair = 0.5
    exact_orthant = []
    for ell in (0.18, 0.28, 0.42, 10.0, 1000.0):
        k12 = amp2_t * math.exp(-0.5 * (d_pair / ell) ** 2)
        rho_12 = k12 / (amp2_t + sl2_t)
        exact_orthant.append(0.25 + math.asin(rho_12) / (2.0 * math.pi))
    assert all(exact_orthant[i + 1] > exact_orthant[i] for i in range(len(exact_orthant) - 1)), "Test 12a exact orthant failed!"
    #   (12b) Verify damped 5-sweep EP on 20 diagonal all-safe points is non-monotone (justifying One-Class Gate!)
    pts20 = torch.linspace(0.0, 0.05, 20, device=device)
    X_diag = torch.stack([pts20, pts20], dim=-1).unsqueeze(0)
    d_diag = torch.cdist(X_diag, X_diag, compute_mode="donot_use_mm_for_euclid_dist")
    iso_d, _ = _build_spatial_iso_kernels(d_diag, d_diag, 2, ("rbf",), (0.18, 0.28, 0.42))
    K_diag = 4.0 * iso_d[0]
    _, lml_diag = _run_probit_ep_stack(K_diag, K_diag, torch.full((3, 1, 20), 4.0, device=device),
                                       torch.ones(1, 20, device=device), torch.ones(1, 20, dtype=torch.bool, device=device))
    assert lml_diag[2, 0].item() < lml_diag[0, 0].item(), "Test 12b finite-sweep EP contrast check changed!"

    print("[GATE-3 PASS] All 12 CovSurv-EP mathematical, concavity, PSD, Theorem 1/2, and invariance unit tests PASSED!", flush=True)
    return True
