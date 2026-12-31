"""
Faithful 2023-2026 External Baselines for Safe BO & Safe AL under Binary Censoring:
  1. LogCEI (Ament et al., NeurIPS 2023 / BoTorch SOTA default):
       BO: exact double-precision erfcx Log-EI + Log-Feasibility; AL: Feasibility-Weighted US (p_s * Var).
  2. Heuristic cMES-Binary / Safe-BALD (Constrained MES / entropy control for binary feedback):
       Thompson-feasible max-value sampling + truncated-Gaussian IG (BO) / Safe-BALD (AL).
  3. Screened 2-Step GP Lookahead (Exact 3-pt GH nodes +-sqrt(3) + binary failure-branch Bellman lookahead):
       100% external non-myopic GP baseline (zero dependence on any neural posterior!).

Note: Adapted re-implementations without official code (e.g., FA-SAL) are excluded by protocol.
Official source-code + pretrained-checkpoint baselines (ASAL AISTATS'26, ALINE NeurIPS'25,
COPEx ICML'26) are evaluated separately via their official repositories (`eval_official_2025_2026.py`).
"""

import math
import torch
import torch.nn.functional as F

from baselines_v79 import (
    batched_calibrated_gp_safety,
    batched_exact_map_gp_predict,
    log_h_stable,
    log_normal_ei_stable,
    normal_ei_batched,
)

_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_LOG_SQRT2PI = 0.5 * math.log(2.0 * math.pi)
_C1 = math.log(math.pi / 2.0)


def log_h_exact(z: torch.Tensor) -> torch.Tensor:
    """Shared stable piecewise double-precision log(phi(z) + z * Phi(z)) (Ament et al., NeurIPS 2023)."""
    return log_h_stable(z)


@torch.no_grad()
def logcei_neurips24_select(mu_y, var_y, p_s, avail, y_inc, task_type: str):
    """
    LogCEI-style feasibility-weighted acquisition (BO: Ament et al., NeurIPS 2023; AL: feasibility-weighted US):
      - BO: argmax log_EI(mu_y, std_y, y_inc) + log(p_s)
      - AL: argmax log(var_y) + log(p_s)
    """
    if task_type == "bo":
        std = var_y.clamp(min=1e-8).sqrt()
        log_ei = log_normal_ei_stable(mu_y, std, y_inc)
        sc = log_ei + torch.log(p_s.clamp(1e-5, 1.0))
    else:
        sc = torch.log(var_y.clamp(min=1e-8)) + torch.log(p_s.clamp(1e-5, 1.0))
    return sc.masked_fill(~avail, -1e18).argmax(dim=1)


@torch.no_grad()
def cmes_binary_24_select(mu_y, var_y, p_s, s_std, avail, y_inc, task_type: str, n_samples: int = 16, gen=None):
    """
    Heuristic Constrained Max-Value Entropy Search / Safe-BALD control for binary safety feedback:
      - BO: Draws n_samples independent marginal Thompson draws (CPU generator when provided for
            cross-hardware determinism) + truncated-Gaussian IG weighted by p_s + boundary safety entropy.
      - AL: Safe-BALD variance-surrogate heuristic.
    """
    B, Np = mu_y.shape
    std = var_y.clamp(min=1e-7).sqrt()
    ps = p_s.clamp(1e-4, 1.0 - 1e-4)
    h_bin = -(ps * torch.log(ps) + (1.0 - ps) * torch.log(1.0 - ps))

    if task_type == "bo":
        # Sample M_s independent feasible max-value draws y*_m (deterministic CPU RNG when gen supplied)
        if gen is not None:
            eps_f = torch.randn(n_samples, B, Np, generator=gen, device="cpu").to(mu_y.device)
            eps_g = torch.randn(n_samples, B, Np, generator=gen, device="cpu").to(mu_y.device)
        else:
            eps_f = torch.randn(n_samples, B, Np, device=mu_y.device)
            eps_g = torch.randn(n_samples, B, Np, device=mu_y.device)
        f_s = mu_y.unsqueeze(0) + eps_f * std.unsqueeze(0)
        g_s = (p_s - 0.5).unsqueeze(0) + eps_g * s_std.unsqueeze(0)
        feas = avail.unsqueeze(0) & (g_s >= 0.0)
        has_feas = feas.any(dim=2, keepdim=True)
        # Fallback to incumbent if no Thompson-feasible point in draw
        y_star_m = torch.where(
            has_feas,
            f_s.masked_fill(~feas, -1e9).max(dim=2, keepdim=True).values,
            y_inc.unsqueeze(0),
        )
        y_star_m = torch.maximum(y_star_m, y_inc.unsqueeze(0) + 1e-4 * std.mean(dim=1, keepdim=True).unsqueeze(0))

        # Exact MES formula: gamma = (y*_m - mu) / std; IG = gamma*phi(gamma)/(2*Phi(gamma)) - log Phi(gamma)
        gam = ((y_star_m - mu_y.unsqueeze(0)) / std.unsqueeze(0)).clamp(-6.0, 20.0)
        phi_g = torch.exp(-0.5 * gam * gam - _LOG_SQRT2PI)
        log_Phi_g = torch.special.log_ndtr(gam)
        Phi_g = torch.exp(log_Phi_g).clamp(min=1e-12)
        ig_y = (0.5 * gam * phi_g / Phi_g - log_Phi_g).clamp(min=0.0)  # (M_s, B, Np)
        # Weight by feasibility probability p_s + safety information gain for high-potential points
        promising = ((mu_y.unsqueeze(0) + 1.5 * std.unsqueeze(0)) >= y_star_m).float()
        ig_tot = (ps.unsqueeze(0) * ig_y + 0.15 * promising * h_bin.unsqueeze(0)).mean(dim=0)
        return ig_tot.masked_fill(~avail, -1e18).argmax(dim=1)
    else:
        # Safe-BALD for AL: expected information gain on y (weighted by p_s) + safety boundary entropy
        s_scale = (var_y.masked_fill(~avail, 0.0).sum(1, keepdim=True) / avail.float().sum(1, keepdim=True).clamp(min=1.0)).clamp(min=1e-6)
        ig_y = 0.5 * torch.log1p(var_y / (0.25 * s_scale))
        sc = ps * ig_y + 0.20 * ps * h_bin
        return sc.masked_fill(~avail, -1e18).argmax(dim=1)


@torch.no_grad()
def copex_gp_iclr26_select(
    ctx_x, ctx_y, ctx_s, valid_mask, xp, avail, y_inc, k_rem, rem_h: int,
    prior_var: float, task_type: str, top_m: int = 8,
):
    """
    Screened 2-Step Constrained Bellman Lookahead on Exact MAP GP (inspired by COPEx, ICML 2026):
      - 100% pure external GP baseline (exact 3-pt probabilists' GH nodes +-sqrt(3), 0 for BO;
        Schur-updated MAP GP for AL; failure branch removes failed candidate and updates safety GP).
    """
    B, Np, D = xp.shape
    dev = xp.device
    b_idx = torch.arange(B, device=dev)
    ok_m = valid_mask & (ctx_s > 0.5)
    mu_0, var_0 = batched_exact_map_gp_predict(ctx_x, ctx_y, ok_m, xp, prior_var=prior_var)
    p_s0, _ = batched_calibrated_gp_safety(ctx_x, ctx_s, valid_mask, xp)
    u_0 = normal_ei_batched(mu_0, var_0.clamp(min=1e-7).sqrt(), y_inc) if task_type == "bo" else var_0.clamp(min=1e-7)

    if rem_h <= 1:
        act = (p_s0 * u_0).masked_fill(~avail, -1e18).argmax(dim=1)
        return act, p_s0[b_idx, act]

    # Top-M screening with STRICT deduplication (6 top p_s*u + 2 distinct safest high-u candidates!)
    M_c = min(top_m, Np)
    m1 = max(1, M_c - 2)
    idx1 = torch.topk((p_s0 * u_0).masked_fill(~avail, -1e18), k=m1, dim=1).indices
    avail_rem = avail.clone()
    avail_rem.scatter_(1, idx1, False)
    idx2 = torch.topk((p_s0 * (u_0.clamp(min=1e-8) ** 0.3)).masked_fill(~avail_rem, -1e18), k=M_c - m1, dim=1).indices
    cand = torch.cat([idx1, idx2], dim=1)  # (B, M_c), guaranteed unique when |avail| >= M_c!
    b_exp = b_idx.unsqueeze(1).expand(B, M_c)

    # Expand context by 1 step for all B * M_c candidates
    BM = B * M_c
    x_a = xp[b_exp, cand].unsqueeze(2)  # (B, M_c, 1, D)
    cx_e = torch.cat([ctx_x.unsqueeze(1).expand(B, M_c, -1, -1), x_a], dim=2).reshape(BM, -1, D)
    vm_e = torch.cat([valid_mask.unsqueeze(1).expand(B, M_c, -1), torch.ones(B, M_c, 1, dtype=torch.bool, device=dev)], dim=2).reshape(BM, -1)
    xp_e = xp.unsqueeze(1).expand(B, M_c, Np, D).reshape(BM, Np, D)
    av_e = avail.unsqueeze(1).expand(B, M_c, Np).clone()
    av_e[b_exp, torch.arange(M_c, device=dev).unsqueeze(0).expand(B, M_c), cand] = False
    av_flat = av_e.reshape(BM, Np)

    # --- Safe branch (s_a = 1): 3-point Gauss-Hermite over y_a for BO, single variance update for AL ---
    cs_pos = torch.cat([ctx_s.unsqueeze(1).expand(B, M_c, -1), torch.ones(B, M_c, 1, device=dev)], dim=2).reshape(BM, -1)
    ps_pos, _ = batched_calibrated_gp_safety(cx_e, cs_pos, vm_e, xp_e)  # (BM, Np)

    if task_type == "bo":
        # Exact 3-point probabilists' Gauss-Hermite nodes for N(0, 1): z = +-sqrt(3), 0; w = 1/6, 2/3, 1/6 (exact variance=1!)
        gh_z = (-1.7320508075688772, 0.0, 1.7320508075688772)
        gh_w = (1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0)
        mu_a = mu_0[b_exp, cand].reshape(BM, 1)
        sd_a = var_0[b_exp, cand].clamp(min=1e-7).sqrt().reshape(BM, 1)
        yi_e = y_inc.unsqueeze(1).expand(B, M_c, 1).reshape(BM, 1)
        v_pos = torch.zeros(BM, device=dev)
        ok_pos = vm_e & (cs_pos > 0.5)
        for z, w in zip(gh_z, gh_w):
            y_fant = mu_a + z * sd_a
            cy_pos = torch.cat([ctx_y.unsqueeze(1).expand(B, M_c, -1).reshape(BM, -1), y_fant], dim=1)
            mu_n, var_n = batched_exact_map_gp_predict(cx_e, cy_pos, ok_pos, xp_e, prior_var=prior_var)
            yi_n = torch.maximum(yi_e, y_fant)
            ei_n = normal_ei_batched(mu_n, var_n.clamp(min=1e-7).sqrt(), yi_n)
            v_pos = v_pos + w * (ps_pos * ei_n).masked_fill(~av_flat, -1e18).max(dim=1).values.clamp(min=0.0)
    else:
        cy_pos = torch.cat([ctx_y.unsqueeze(1).expand(B, M_c, -1).reshape(BM, -1), mu_0[b_exp, cand].reshape(BM, 1)], dim=1)
        _, var_n = batched_exact_map_gp_predict(cx_e, cy_pos, vm_e & (cs_pos > 0.5), xp_e, prior_var=prior_var)
        v_pos = (ps_pos * var_n.clamp(min=1e-7)).masked_fill(~av_flat, -1e18).max(dim=1).values.clamp(min=0.0)
    v_pos = v_pos.view(B, M_c)

    # --- Informative-Failure branch (s_a = 0, alive iff k_rem > 1) ---
    cs_neg = torch.cat([ctx_s.unsqueeze(1).expand(B, M_c, -1), torch.zeros(B, M_c, 1, device=dev)], dim=2).reshape(BM, -1)
    ps_neg, _ = batched_calibrated_gp_safety(cx_e, cs_neg, vm_e, xp_e)  # (BM, Np)
    u_neg = u_0.unsqueeze(1).expand(B, M_c, Np).reshape(BM, Np)
    v_neg = (ps_neg * u_neg).masked_fill(~av_flat, -1e18).max(dim=1).values.clamp(min=0.0).view(B, M_c)
    alive_neg = (k_rem > 1.5).float().unsqueeze(1)

    ps_c = p_s0[b_exp, cand]
    u_c = u_0[b_exp, cand]
    av_c = avail[b_exp, cand]
    q2 = (ps_c * (u_c + v_pos) + (1.0 - ps_c) * alive_neg * v_neg).masked_fill(~av_c, -1e18)
    best_i = q2.argmax(dim=1)
    act = cand[b_idx, best_i]
    return act, p_s0[b_idx, act]


def run_gate3_2024_2026_tests(device="cuda"):
    print("=" * 84)
    print("[GATE-3 Baselines 2024-2026] Unit Tests: LogCEI, cMES-Binary, 2-Step GP Lookahead")
    print("=" * 84)
    gen = torch.Generator(device="cpu").manual_seed(42)
    # 1. Exact log_h stability & continuity around both joins (-2.0 and -25.0) and at -8.0!
    z_ext = torch.tensor([-50.0, -25.0001, -25.0, -24.9999, -8.0001, -8.0, -7.9999, -2.0001, -2.0, -1.9999, 0.0, 5.0, 50.0], device=device)
    lh = log_h_exact(z_ext)
    assert torch.isfinite(lh).all() and (lh[1:] >= lh[:-1]).all(), f"FAIL log_h monotonicity: {lh}"
    # Check adjacent float32 pair around -8.0 (zero downward step!)
    z_pair = torch.tensor([-8.0, float(torch.nextafter(torch.tensor(-8.0), torch.tensor(0.0)))], device=device)
    lh_pair = log_h_exact(z_pair)
    assert lh_pair[1] >= lh_pair[0], f"FAIL log_h float32 continuity at -8: {lh_pair}"
    print(f"  [Test 1] LogCEI exact log_h(-50..+50) finite & monotone (0 jump at -8/-25): {lh[0].item():.1f} .. {lh[-1].item():.1f}")

    B, M, Np, D = 4, 5, 32, 3
    cx = torch.rand(B, M, D, generator=gen).to(device)
    cy = torch.randn(B, M, generator=gen).to(device)
    cs = torch.ones(B, M, device=device); cs[:, -1] = 0.0
    vm = torch.ones(B, M, dtype=torch.bool, device=device)
    xp = torch.rand(B, Np, D, generator=gen).to(device)
    av = torch.ones(B, Np, dtype=torch.bool, device=device)
    # Safe-only incumbent (strictly mask failed observations!)
    yi = cy.masked_fill(cs < 0.5, -1e9).max(1, keepdim=True).values
    k_t = torch.tensor([1.0, 2.0, 3.0, 4.0], device=device)
    mu, var = batched_exact_map_gp_predict(cx, cy, vm & (cs > 0.5), xp, prior_var=1.0)
    ps, ssd = batched_calibrated_gp_safety(cx, cs, vm, xp)

    for tt in ("bo", "al"):
        a1 = logcei_neurips24_select(mu, var, ps, av, yi, tt)
        a2 = cmes_binary_24_select(mu, var, ps, ssd, av, yi, tt, gen=gen)
        a4, _ = copex_gp_iclr26_select(cx, cy, cs, vm, xp, av, yi, k_t, 15, 1.0, tt)
        a4_h1, _ = copex_gp_iclr26_select(cx, cy, cs, vm, xp, av, yi, k_t, 1, 1.0, tt)
        u0 = normal_ei_batched(mu, var.sqrt(), yi) if tt == "bo" else var
        a_my = (ps * u0).argmax(1)
        assert (a4_h1 == a_my).all(), f"FAIL GP-Lookahead h=1 boundary for {tt}"
        for a in (a1, a2, a4):
            assert a.shape == (B,) and (a >= 0).all() and (a < Np).all()
        print(f"  [Test 2-{tt.upper()}] LogCEI, cMES-Binary, 2-Step GP Lookahead (h=1 exact): ALL PASSED")
    print("[GATE-3 Baselines 2024-2026] ALL TESTS PASSED PERFECTLY!")
    return True


if __name__ == "__main__":
    run_gate3_2024_2026_tests("cuda" if torch.cuda.is_available() else "cpu")
