"""
Real-Data Benchmark R1 (v7.1): Google Research PD1 — Survival-BO (Primary) + Global Safe AL (Secondary)
  Upgraded with StateValueBellmanPolicyV71 (Exact State-Baseline Survival-Bellman Decomposition):
    - ZERO 128-candidate winner's curse! Strict (p_s, r_imm^+) Pareto dominance!
    - 3-Round Counterfactual Multi-k Amortized Value/Policy Iteration (API):
      Every prefix simultaneously rolls out ALL k in {1, 2, 3, 4} on the EXACT SAME prefix state H_t,
      directly supervising BOTH V_phi(H_t, k, h-1) AND exact paired shadow prices
      lambda_phi(H_t, k, h-1) = G(H_t, k, h-1) - G(H_t, k-1, h-1)!
    - Zero target X_tgt leakage, unbiased 70/30 pool/target partition, full per-episode .npz raw arrays,
      exact paired bootstrap 95% CIs vs ALL external baselines & internal ablations!
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from exp_r1_pd1_real import (
    META_TRAIN_WORKLOADS,
    META_VAL_WORKLOADS,
    META_TEST_WORKLOADS,
    load_or_build_pd1_cache,
    set_all_seeds,
)
from survival_aline_v2 import PredictiveGMMHeadV2
from survival_aline_v5 import exact_map_gp_predict
from survival_aline_v7 import (
    JointFailurePosteriorV7,
    StateValueBellmanPolicyV71,
    gmm_expected_improvement,
    gmm_stats,
    run_gate3_unit_tests,
    shared_posterior_2step_bellman_bo,
)

PD1_PRIOR_VAR = 0.04


def compute_calibration_np(probs, labels, n_bins=10):
    p = np.asarray(probs, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if p.size == 0:
        return float("nan"), float("nan")
    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(m):
            ece += (np.sum(m) / p.size) * abs(float(np.mean(p[m])) - float(np.mean(y[m])))
    return float(ece), brier


def fit_calibrated_gp_safety(X_obs, s_obs, X_cand, lengthscale=0.25, reg=0.12):
    if X_obs.shape[0] == 0:
        return torch.full((X_cand.shape[0],), 0.70, device=X_cand.device)
    n = float(X_obs.shape[0])
    p0 = (s_obs.sum() + 3.0 * 0.70) / (n + 3.0)
    d_tt = torch.cdist(X_obs, X_obs) ** 2
    K_tt = torch.exp(-0.5 * d_tt / (lengthscale ** 2)) + reg * torch.eye(X_obs.shape[0], device=X_obs.device)
    d_ct = torch.cdist(X_cand, X_obs) ** 2
    K_ct = torch.exp(-0.5 * d_ct / (lengthscale ** 2))
    L = torch.linalg.cholesky(K_tt + 1e-5 * torch.eye(X_obs.shape[0], device=X_obs.device))
    alpha = torch.cholesky_solve((s_obs - p0).unsqueeze(-1), L).squeeze(-1)
    return (p0 + K_ct @ alpha).clamp(0.02, 0.99)


def normal_ei_1d(mu, std, y_inc):
    sd = std.clamp(min=1e-6)
    z = (mu - y_inc) / sd
    cdf = 0.5 * (1.0 + torch.erf(z * 0.7071067811865475))
    pdf = torch.exp(-0.5 * (z * z).clamp(max=80.0)) * 0.3989422804014327
    return ((mu - y_inc) * cdf + sd * pdf).clamp(min=0.0)


# =============================================================================
# 1. Data Samplers (Unbiased 70/30 Pool/Holdout Partition, Zero Target Leakage)
# =============================================================================
@torch.no_grad()
def sample_coupled_gp_prior_4d(B, n_init=2, n_pool=64, n_tgt=32, device="cuda"):
    N_tot = n_init + n_pool + n_tgt + 40
    D = 4
    X = torch.rand(B, N_tot, D, device=device)
    ls = torch.empty(B, 1, 1, device=device).uniform_(0.18, 0.55)
    d2 = torch.cdist(X, X) ** 2
    K = torch.exp(-0.5 * d2 / (ls ** 2)) + 1e-4 * torch.eye(N_tot, device=device).unsqueeze(0)
    L = torch.linalg.cholesky(K)
    f = torch.bmm(L, torch.randn(B, N_tot, 2, device=device))
    f1, f2 = f[:, :, 0], f[:, :, 1]
    rho = torch.empty(B, 1, device=device).uniform_(-0.85, 0.85)
    z_safe = rho * f1 + torch.sqrt((1.0 - rho ** 2).clamp(min=1e-4)) * f2
    y_scale = torch.exp(torch.empty(B, 1, device=device).uniform_(math.log(0.03), math.log(0.45)))
    noise = torch.empty(B, 1, device=device).uniform_(0.01, 0.08) * y_scale
    y_all = f1 * y_scale + torch.randn_like(f1) * noise

    fail_q = torch.empty(B, 1, device=device).uniform_(0.12, 0.45)
    z_sorted, _ = torch.sort(z_safe, dim=1)
    thr = torch.gather(z_sorted, 1, (fail_q * (N_tot - 1)).long().clamp(1, N_tot - 2))
    s_all = (z_safe >= thr).float()

    perm_all = torch.argsort(torch.rand(B, N_tot, device=device), dim=1)
    cut = int(0.70 * N_tot)
    pool_part, hold_part = perm_all[:, :cut], perm_all[:, cut:]

    sp_p = torch.gather(s_all, 1, pool_part)
    ok_p = torch.argsort(sp_p + torch.rand_like(sp_p) * 0.5, dim=1, descending=True)
    init_idx = torch.gather(pool_part, 1, ok_p[:, :n_init])
    rem_p = torch.gather(pool_part, 1, ok_p[:, n_init:])
    pool_idx = torch.gather(rem_p, 1, torch.argsort(torch.rand(B, rem_p.shape[1], device=device), dim=1)[:, :n_pool])

    sp_h = torch.gather(s_all, 1, hold_part)
    ok_h = torch.argsort(sp_h + torch.rand_like(sp_h) * 0.5, dim=1, descending=True)
    tgt_idx = torch.gather(hold_part, 1, ok_h[:, :n_tgt])

    def g_xy(idx):
        return (
            torch.gather(X, 1, idx.unsqueeze(-1).expand(-1, -1, D)),
            torch.gather(y_all, 1, idx).unsqueeze(-1),
            torch.gather(s_all, 1, idx).unsqueeze(-1),
        )

    xi, yi, _ = g_xy(init_idx)
    xp, yp, sp = g_xy(pool_idx)
    xt, yt, _ = g_xy(tgt_idx)
    mu0 = yi.mean(dim=1, keepdim=True)
    return xi, yi - mu0, xp, (yp - mu0) * sp, sp, xt, yt - mu0


def sample_pd1_unbiased_batch(pd1_data, workload_names, B, n_init=2, n_pool=128, n_tgt=128, train_mode=False, rng=None, device="cuda"):
    X_init = torch.empty(B, n_init, 4)
    y_init = torch.empty(B, n_init, 1)
    X_pool = torch.empty(B, n_pool, 4)
    y_pool = torch.empty(B, n_pool, 1)
    s_pool = torch.empty(B, n_pool, 1)
    X_tgt = torch.empty(B, n_tgt, 4)
    y_tgt = torch.empty(B, n_tgt, 1)

    for b in range(B):
        wk = workload_names[int(rng.integers(0, len(workload_names)))] if rng is not None else random.choice(workload_names)
        d = pd1_data[wk]
        X_all, y_all, s_all = d["X"], d["y"], d["safe"]
        N = len(y_all)
        perm_all = rng.permutation(N) if rng is not None else np.random.permutation(N)
        cut = int(0.70 * N)
        pool_part, hold_part = perm_all[:cut], perm_all[cut:]

        ok_pool = pool_part[s_all[pool_part].numpy() > 0.5]
        fl_pool = pool_part[s_all[pool_part].numpy() < 0.5]
        ok_hold = hold_part[s_all[hold_part].numpy() > 0.5]

        i_sel = (rng.choice if rng is not None else np.random.choice)(ok_pool, size=n_init, replace=(len(ok_pool) < n_init))
        i_set = set(i_sel.tolist())
        rem_ok_pool = np.array([idx for idx in ok_pool if idx not in i_set], dtype=np.int64)

        if train_mode and len(fl_pool) >= 8:
            p_div = float(rng.uniform(0.12, 0.45)) if rng is not None else random.uniform(0.12, 0.45)
            n_div = max(4, min(n_pool - 16, int(round(n_pool * p_div))))
            n_ok_p = n_pool - n_div
            ch = rng.choice if rng is not None else np.random.choice
            pm = rng.permutation if rng is not None else np.random.permutation
            p_sel = pm(np.concatenate([ch(rem_ok_pool, size=n_ok_p, replace=(len(rem_ok_pool) < n_ok_p)),
                                       ch(fl_pool, size=n_div, replace=(len(fl_pool) < n_div))]))
        else:
            rem_pool = np.concatenate([rem_ok_pool, fl_pool])
            p_sel = (rng.choice if rng is not None else np.random.choice)(rem_pool, size=n_pool, replace=(len(rem_pool) < n_pool))

        t_sel = (rng.choice if rng is not None else np.random.choice)(ok_hold, size=n_tgt, replace=(len(ok_hold) < n_tgt))

        yi, yp, sp, yt = y_all[i_sel].clone(), y_all[p_sel].clone(), s_all[p_sel].clone(), y_all[t_sel].clone()
        if train_mode:
            sc = math.exp(float(rng.uniform(math.log(0.08), math.log(1.6))) if rng is not None else random.uniform(math.log(0.08), math.log(1.6)))
            yi, yp, yt = yi * sc, yp * sc, yt * sc

        mu0 = yi.mean()
        X_init[b] = X_all[i_sel]; y_init[b, :, 0] = yi - mu0
        X_pool[b] = X_all[p_sel]; y_pool[b, :, 0] = (yp - mu0) * sp; s_pool[b, :, 0] = sp
        X_tgt[b] = X_all[t_sel];  y_tgt[b, :, 0] = yt - mu0

    return (X_init.to(device), y_init.to(device), X_pool.to(device), y_pool.to(device), s_pool.to(device), X_tgt.to(device), y_tgt.to(device))


def sample_train_mix_pd1(pd1_data, B, n_init=2, n_pool=64, n_tgt=32, gp_frac=0.35, device="cuda"):
    B_gp = int(round(B * gp_frac))
    B_r = B - B_gp
    r_b = sample_pd1_unbiased_batch(pd1_data, META_TRAIN_WORKLOADS, B_r, n_init, n_pool, n_tgt, train_mode=True, device=device)
    if B_gp == 0:
        return r_b
    g_b = sample_coupled_gp_prior_4d(B_gp, n_init, n_pool, n_tgt, device=device)
    return tuple(torch.cat([a, b], dim=0) for a, b in zip(r_b, g_b))


# =============================================================================
# 2. Stage-1 & Stage-1.5 + Gate-7c Part 1 Falsification
# =============================================================================
def train_stage1_and_15_pd1(posterior: JointFailurePosteriorV7, pd1_data, s1_steps=1600, s15_steps=900, B=128, T=20, device="cuda"):
    opt1 = torch.optim.AdamW(posterior.base_params(), lr=1.2e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=s1_steps, eta_min=5e-5)
    t0 = time.time()
    posterior.train()
    for step in range(1, s1_steps + 1):
        xi, yi, xp, yp, sp, xt, yt = sample_train_mix_pd1(pd1_data, B, n_init=2, n_pool=64, n_tgt=32, device=device)
        t_ctx = random.randint(0, T)
        if t_ctx > 0:
            ctx_x = torch.cat([xi, xp[:, :t_ctx]], 1); ctx_y = torch.cat([yi, yp[:, :t_ctx]], 1)
            ctx_s = torch.cat([torch.ones(B, 2, 1, device=device), sp[:, :t_ctx]], 1)
            q_x, q_y, q_s = xp[:, t_ctx:t_ctx+32], yp[:, t_ctx:t_ctx+32], sp[:, t_ctx:t_ctx+32, 0]
        else:
            ctx_x, ctx_y, ctx_s = xi, yi, torch.ones(B, 2, 1, device=device)
            q_x, q_y, q_s = xp[:, :32], yp[:, :32], sp[:, :32, 0]

        sl_q, (mq, sdq, wq), _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, q_x, False, False)
        _, (mt, sdt, wt), _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, xt, False, False)
        bce = F.binary_cross_entropy_with_logits(sl_q, q_s)
        nll_t = -PredictiveGMMHeadV2.log_prob(yt, mt, sdt, wt).mean()
        nll_q = -(PredictiveGMMHeadV2.log_prob(q_y, mq, sdq, wq) * q_s).sum() / q_s.sum().clamp(min=1.0)
        loss = 0.5 * nll_t + 0.5 * nll_q + 2.0 * bce
        opt1.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(posterior.base_params(), 2.0); opt1.step(); sched1.step()
        if step == 1 or step % max(1, s1_steps // 4) == 0:
            rmse = torch.sqrt(((PredictiveGMMHeadV2.pred_mean(mt, wt) - yt.squeeze(-1)) ** 2).mean()).item()
            print(f"[S1 PD1-v71] step {step:4d}/{s1_steps} | nll_t={nll_t.item():+.3f} | bce={bce.item():.3f} | rmse={rmse:.4f} | {time.time()-t0:.1f}s", flush=True)

    for p in posterior.base_params():
        p.requires_grad_(False)

    # Regularized Stage-1.5: higher weight decay on y_res + 50% GP-prior mix to prevent 11-CNN y_res overfitting!
    y_res_ids = {id(p) for p in list(posterior.failure_if.y_pair_net.parameters()) + list(posterior.failure_if.y_res_net.parameters())}
    safe_f_params = [p for p in posterior.failure_params() if id(p) not in y_res_ids]
    y_f_params = [p for p in posterior.failure_params() if id(p) in y_res_ids]
    opt15 = torch.optim.AdamW([
        {"params": safe_f_params, "lr": 1.5e-3, "weight_decay": 1e-4},
        {"params": y_f_params, "lr": 8.0e-4, "weight_decay": 2e-2},
    ])
    sched15 = torch.optim.lr_scheduler.CosineAnnealingLR(opt15, T_max=s15_steps, eta_min=5e-5)
    t1 = time.time()
    for step in range(1, s15_steps + 1):
        xi, yi, xp, yp, sp, xt, yt = sample_train_mix_pd1(pd1_data, B, n_init=2, n_pool=64, n_tgt=32, gp_frac=0.50, device=device)
        n_ok_add, n_fl_add = random.randint(0, 14), random.randint(1, 5)
        is_fl = (sp.squeeze(-1) < 0.5).float()
        fl_idx = torch.argsort(is_fl + torch.rand_like(is_fl) * 0.5, dim=1, descending=True)[:, :n_fl_add]
        ok_idx = torch.argsort((1.0 - is_fl) + torch.rand_like(is_fl) * 0.5, dim=1, descending=True)[:, :n_ok_add]
        ctx_p_idx = torch.cat([ok_idx, fl_idx], dim=1) if n_ok_add > 0 else fl_idx

        def g3(t, idx):
            return torch.gather(t, 1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))

        ctx_x = torch.cat([xi, g3(xp, ctx_p_idx)], 1)
        ctx_y = torch.cat([yi, g3(yp, ctx_p_idx)], 1)
        ctx_s = torch.cat([torch.ones(B, 2, 1, device=device), g3(sp, ctx_p_idx)], 1)

        used = torch.zeros(B, xp.shape[1], dtype=torch.bool, device=device)
        used.scatter_(1, ctx_p_idx, True)
        q_order = torch.argsort((~used).float() + torch.rand(B, xp.shape[1], device=device) * 0.5, dim=1, descending=True)[:, :32]
        q_x, q_y, q_s = g3(xp, q_order), g3(yp, q_order), g3(sp, q_order).squeeze(-1)

        sl_q, (mq, sdq, wq), _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, q_x, True, True)
        _, (mt, sdt, wt), _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, xt, True, True)
        bce = F.binary_cross_entropy_with_logits(sl_q, q_s)
        nll_t = -PredictiveGMMHeadV2.log_prob(yt, mt, sdt, wt).mean()
        nll_q = -(PredictiveGMMHeadV2.log_prob(q_y, mq, sdq, wq) * q_s).sum() / q_s.sum().clamp(min=1.0)
        loss = 0.5 * nll_t + 0.5 * nll_q + 2.0 * bce
        opt15.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(posterior.failure_params(), 2.0); opt15.step(); sched15.step()
        if step == 1 or step % max(1, s15_steps // 3) == 0:
            with torch.no_grad():
                sl_b, _, _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, q_x, False, False)
                _, (mt0, sdt0, wt0), _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, xt, False, False)
            print(f"[S1.5 PD1-v71] step {step:4d}/{s15_steps} | bce {F.binary_cross_entropy_with_logits(sl_b, q_s).item():.3f}->{bce.item():.3f} | y_nll {-PredictiveGMMHeadV2.log_prob(yt, mt0, sdt0, wt0).mean().item():+.3f}->{nll_t.item():+.3f} | {time.time()-t1:.1f}s", flush=True)

    posterior.eval()
    for p in posterior.parameters():
        p.requires_grad_(False)


@torch.no_grad()
def run_gate7c_failure_y_falsification(posterior: JointFailurePosteriorV7, test_batches: dict, device="cuda"):
    print("\n" + "=" * 96)
    print("[GATE-7c PART 1] HELD-OUT |F|>=1 INFORMATIVE-FAILURE FALSIFICATION TEST (Same Histories)")
    print("=" * 96)
    out = {}
    for name, batch in test_batches.items():
        xi, yi, xp, yp, sp, xt, yt = batch
        B = xi.shape[0]
        n0, nP, nT, b0, bP, bT = [], [], [], [], [], []
        for b in range(B):
            fl_ids = torch.where(sp[b, :, 0] < 0.5)[0]
            ok_ids = torch.where(sp[b, :, 0] > 0.5)[0]
            if len(fl_ids) < 2 or len(ok_ids) < 12:
                continue
            nf = min(3, len(fl_ids))
            f_sel, o_sel, p_fake = fl_ids[:nf], ok_ids[:4], ok_ids[4:4+nf]
            q_rem = torch.cat([ok_ids[4+nf:20+nf], fl_ids[nf:nf+16]], dim=0)
            if len(q_rem) < 8:
                continue
            cx_T = torch.cat([xi[b], xp[b, o_sel], xp[b, f_sel]], 0).unsqueeze(0)
            cy_T = torch.cat([yi[b], yp[b, o_sel], torch.zeros(nf, 1, device=device)], 0).unsqueeze(0)
            cs_T = torch.cat([torch.ones(xi.shape[1]+len(o_sel), 1, device=device), torch.zeros(nf, 1, device=device)], 0).unsqueeze(0)
            cx_P = torch.cat([xi[b], xp[b, o_sel], xp[b, p_fake]], 0).unsqueeze(0)
            qx, qs, x_t, y_t = xp[b, q_rem].unsqueeze(0), sp[b, q_rem, 0], xt[b:b+1], yt[b:b+1]

            sl0, _, _ = posterior.forward_posterior(cx_T, cy_T, cs_T, qx, False, False)
            slP, _, _ = posterior.forward_posterior(cx_P, cy_T, cs_T, qx, True, False)
            slT, _, _ = posterior.forward_posterior(cx_T, cy_T, cs_T, qx, True, False)
            _, (m0, sd0, w0), _ = posterior.forward_posterior(cx_T, cy_T, cs_T, x_t, False, False)
            _, (mP, sdP, wP), _ = posterior.forward_posterior(cx_P, cy_T, cs_T, x_t, True, True)
            _, (mT, sdT, wT), _ = posterior.forward_posterior(cx_T, cy_T, cs_T, x_t, True, True)

            n0.append(-PredictiveGMMHeadV2.log_prob(y_t, m0, sd0, w0).mean().item())
            nP.append(-PredictiveGMMHeadV2.log_prob(y_t, mP, sdP, wP).mean().item())
            nT.append(-PredictiveGMMHeadV2.log_prob(y_t, mT, sdT, wT).mean().item())
            b0.append(((torch.sigmoid(sl0[0]) - qs) ** 2).mean().item())
            bP.append(((torch.sigmoid(slP[0]) - qs) ** 2).mean().item())
            bT.append(((torch.sigmoid(slT[0]) - qs) ** 2).mean().item())
        a0, aP, aT = np.array(n0), np.array(nP), np.array(nT)
        d0 = aT - a0
        ci = np.percentile(np.mean(np.random.default_rng(0).choice(d0, (1000, len(d0))), axis=1), [2.5, 97.5]) if len(d0) > 1 else [0, 0]
        print(f"  {name:<30} | y_NLL: 0={a0.mean():+.3f}, P={aP.mean():+.3f}, T={aT.mean():+.3f} | d(T-0)={d0.mean():+.4f} [{ci[0]:+.4f},{ci[1]:+.4f}] | Brier: {np.mean(b0):.3f}->{np.mean(bT):.3f}")
        out[name] = {"y_nll_0": float(a0.mean()), "y_nll_P": float(aP.mean()), "y_nll_T": float(aT.mean()), "d_T0": float(d0.mean()), "ci95": [float(ci[0]), float(ci[1])], "brier_0": float(np.mean(b0)), "brier_T": float(np.mean(bT))}
    return out


# =============================================================================
# 3. Part B (v7.1): Clean 3-Round Counterfactual Multi-k State-Value API Trainer
#    NO probe-action noise! Every prefix H_t rolls out ALL k in {1,2,3,4} simultaneously!
# =============================================================================
@torch.no_grad()
def select_rollout_action_v71(
    policy: StateValueBellmanPolicyV71,
    posterior: JointFailurePosteriorV7,
    ctx_x, ctx_y, ctx_s, xp, avail, y_inc, k_rem, h_rem,
    task_type: str, apply_safe_res: bool, apply_y_res: bool,
):
    if policy is not None:
        q_val, _, _ = policy(posterior, ctx_x, ctx_y, ctx_s, xp, avail, y_inc, k_rem, h_rem, apply_safe_res, apply_y_res)
        return q_val.argmax(dim=1)
    # Initial base rollout policy pi^(0): shared-posterior dynamic survival schedule (c=1.2*k/h)
    sl, (m, sd, w), _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, xp, apply_safe_res, apply_y_res)
    p_s = torch.sigmoid(sl)
    pf = 1.0 - p_s
    if task_type == "bo":
        u = gmm_expected_improvement(m, sd, w, y_inc)
    else:
        _, std_y = gmm_stats(m, sd, w)
        u = std_y
    is_last = (h_rem <= 1.5).unsqueeze(1)
    cap = torch.where(is_last, torch.ones_like(pf), (1.2 * k_rem.unsqueeze(1) / h_rem.unsqueeze(1).clamp(min=1.0)).clamp(0.02, 1.0))
    ok = avail & (pf <= cap)
    return torch.where(ok.any(dim=1), u.masked_fill(~ok, -1e9).argmax(dim=1), pf.masked_fill(~avail, 1e9).argmin(dim=1))


@torch.no_grad()
def calibrate_al_imm_scale(sample_fn, posterior: JointFailurePosteriorV7, apply_safe_res, apply_y_res, n_batches=12, B=128, T=20, device="cuda"):
    """
    Measures ONE pure-nat scalar `al_step1_nats` ([nats]): the average true 1-step NLL reduction
    achieved by taking the 1-step myopic best action argmax_a [p_s(a) * imm(a)] on safe outcomes.
    Strictly [nats] (NEVER multiplied by y-scale-dependent std_y!), so G_AL / al_step1_nats is exact [nats]/[nats] = [1]!
    """
    gains = []
    for _ in range(n_batches):
        xi, yi, xp, yp, sp, xt, yt = sample_fn(B)
        n_init, Np = xi.shape[1], xp.shape[1]
        t_pre = random.randint(0, T - 2)
        ctx_x, ctx_y, ctx_s = xi.clone(), yi.clone(), torch.ones(B, n_init, 1, device=device)
        avail = torch.ones(B, Np, dtype=torch.bool, device=device)
        y_inc = yi.max(dim=1).values
        b_idx = torch.arange(B, device=device)
        for t in range(t_pre):
            h_cur = torch.full((B,), float(T - t), device=device)
            act = select_rollout_action_v71(None, posterior, ctx_x, ctx_y, ctx_s, xp, avail, y_inc, torch.full((B,), 3.0, device=device), h_cur, "al", apply_safe_res, apply_y_res)
            avail[b_idx, act] = False
            ctx_x = torch.cat([ctx_x, xp[b_idx, act].unsqueeze(1)], 1)
            ctx_y = torch.cat([ctx_y, yp[b_idx, act].unsqueeze(1)], 1)
            ctx_s = torch.cat([ctx_s, sp[b_idx, act].unsqueeze(1)], 1)

        ext = StateValueBellmanPolicyV71.extract_state_and_pool(
            posterior, ctx_x, ctx_y, ctx_s, xp, avail, y_inc, torch.full((B,), float(T - t_pre), device=device),
            "al", T_max=float(T), apply_safe_res=apply_safe_res, apply_y_res=apply_y_res,
        )
        ok_av = avail & (sp.squeeze(-1) > 0.5)
        has_ok = ok_av.any(dim=1)
        if has_ok.sum() < 8:
            continue
        act = ext["u_norm"].masked_fill(~ok_av, -1e9).argmax(dim=1)
        _, (m0, sd0, w0), _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, xt, True, True)
        u0 = PredictiveGMMHeadV2.log_prob(yt, m0, sd0, w0).mean(dim=-1)
        cx1 = torch.cat([ctx_x, xp[b_idx, act].unsqueeze(1)], 1)
        cy1 = torch.cat([ctx_y, yp[b_idx, act].unsqueeze(1)], 1)
        cs1 = torch.cat([ctx_s, sp[b_idx, act].unsqueeze(1)], 1)
        _, (m1, sd1, w1), _ = posterior.forward_posterior(cx1, cy1, cs1, xt, True, True)
        u1 = PredictiveGMMHeadV2.log_prob(yt, m1, sd1, w1).mean(dim=-1)
        du = (u1 - u0)[has_ok].clamp(min=0.0)
        gains.append(du)
    return float(torch.cat(gains).mean().clamp(0.03, 1.0).item())


@torch.no_grad()
def collect_state_value_records_v71(
    sample_fn,
    posterior: JointFailurePosteriorV7,
    rollout_policy: StateValueBellmanPolicyV71,
    task_type: str,
    n_batches: int,
    B: int,
    T: int,
    apply_safe_res: bool,
    apply_y_res: bool,
    k_grid=(1, 2, 3, 4),
    device="cuda",
    al_scale=0.20,
):
    """
    Collects exact Counterfactual Multi-k State Continuation Values G(H_t, k, h_rem_next):
      At each prefix H_t with h_pre in [2..T] (so remaining continuation horizon h_cont = h_pre - 1 in [1..T-1]):
      Rolls out rollout_policy simultaneously for ALL k in k_grid for h_cont steps from the EXACT SAME H_t!
      Returns paired tensor of (state_feat, h_pre, G_norm[Ba, nK], deltaG_norm[Ba, nK])!
    """
    K_list = list(k_grid)
    nK = len(K_list)
    sf_list, h_list, G_list = [], [], []

    for _ in range(n_batches):
        xi, yi, xp, yp, sp, xt, yt = sample_fn(B)
        n_init, Np = xi.shape[1], xp.shape[1]
        b_idx = torch.arange(B, device=device)

        # Prefix step t_pre in [0..T-2] -> decision horizon h_pre = T - t_pre in [2..T], continuation h_cont = h_pre - 1 in [1..T-1]
        t_pre = random.randint(0, T - 2)
        h_pre = T - t_pre
        h_cont = h_pre - 1

        k_pre = torch.tensor(K_list, device=device, dtype=torch.float32)[torch.randint(0, nK, (B,), device=device)]
        ctx_x, ctx_y = xi.clone(), yi.clone()
        ctx_s = torch.ones(B, n_init, 1, device=device)
        avail = torch.ones(B, Np, dtype=torch.bool, device=device)
        y_inc = yi.max(dim=1).values

        for t in range(t_pre):
            active = k_pre > 0.5
            if not active.any():
                break
            h_cur = torch.full((B,), float(T - t), device=device)
            act = select_rollout_action_v71(
                rollout_policy, posterior, ctx_x, ctx_y, ctx_s, xp, avail, y_inc, k_pre, h_cur,
                task_type, apply_safe_res, apply_y_res,
            )
            avail = avail.clone()
            avail[b_idx, act] = torch.where(active, torch.zeros_like(avail[b_idx, act]), avail[b_idx, act])
            xt_s, yt_s, st_s = xp[b_idx, act].unsqueeze(1), yp[b_idx, act].unsqueeze(1), sp[b_idx, act].unsqueeze(1)
            ctx_x, ctx_y, ctx_s = torch.cat([ctx_x, xt_s], 1), torch.cat([ctx_y, yt_s], 1), torch.cat([ctx_s, st_s], 1)
            sf = st_s.view(-1)
            y_inc = torch.where((active & (sf > 0.5)).unsqueeze(1), torch.maximum(y_inc, yt_s.squeeze(-1)), y_inc)
            k_pre = k_pre - (1.0 - sf) * active.float()

        alive = (k_pre > 0.5) & (avail.sum(dim=1) > 1)
        if alive.sum() < 8:
            continue
        ctx_x, ctx_y, ctx_s = ctx_x[alive], ctx_y[alive], ctx_s[alive]
        xp, yp, sp, avail, y_inc = xp[alive], yp[alive], sp[alive], avail[alive], y_inc[alive]
        xt, yt = xt[alive], yt[alive]
        Ba = ctx_x.shape[0]

        h_pre_ten = torch.full((Ba,), float(h_pre), device=device)
        ext = StateValueBellmanPolicyV71.extract_state_and_pool(
            posterior, ctx_x, ctx_y, ctx_s, xp, avail, y_inc, h_pre_ten,
            task_type=task_type, T_max=float(T), apply_safe_res=apply_safe_res, apply_y_res=apply_y_res,
        )

        if task_type == "al":
            _, (m0, sd0, w0), _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, xt, True, True)
            u_pre = PredictiveGMMHeadV2.log_prob(yt, m0, sd0, w0).mean(dim=-1)

        # Roll out ALL k in K_list simultaneously for h_cont steps from EXACT SAME state H_t!
        k_rem = torch.tensor(K_list, device=device, dtype=torch.float32).repeat(Ba)
        cx_r = ctx_x.repeat_interleave(nK, dim=0)
        cy_r = ctx_y.repeat_interleave(nK, dim=0)
        cs_r = ctx_s.repeat_interleave(nK, dim=0)
        xp_r = xp.repeat_interleave(nK, dim=0)
        yp_r = yp.repeat_interleave(nK, dim=0)
        sp_r = sp.repeat_interleave(nK, dim=0)
        av_r = avail.repeat_interleave(nK, dim=0)
        yi_r = y_inc.repeat_interleave(nK, dim=0)
        BR = Ba * nK
        br_idx = torch.arange(BR, device=device)

        if task_type == "al":
            xt_r = xt.repeat_interleave(nK, dim=0)
            yt_r = yt.repeat_interleave(nK, dim=0)
            u_final = u_pre.repeat_interleave(nK).clone()

        for step_c in range(h_cont):
            active = (k_rem > 0.5) & av_r.any(dim=1)
            if not active.any():
                break
            h_cur = torch.full((BR,), float(h_cont - step_c), device=device)
            act = select_rollout_action_v71(
                rollout_policy, posterior, cx_r, cy_r, cs_r, xp_r, av_r, yi_r, k_rem, h_cur,
                task_type, apply_safe_res, apply_y_res,
            )
            av_r = av_r.clone()
            av_r[br_idx, act] = torch.where(active, torch.zeros_like(av_r[br_idx, act]), av_r[br_idx, act])
            xt_s, yt_s, st_s = xp_r[br_idx, act].unsqueeze(1), yp_r[br_idx, act].unsqueeze(1), sp_r[br_idx, act].unsqueeze(1)
            sf = st_s.view(-1)
            cx_r, cy_r, cs_r = torch.cat([cx_r, xt_s], 1), torch.cat([cy_r, yt_s], 1), torch.cat([cs_r, st_s], 1)
            yi_r = torch.where((active & (sf > 0.5)).unsqueeze(1), torch.maximum(yi_r, yt_s.squeeze(-1)), yi_r)
            k_next = k_rem - (1.0 - sf) * active.float()
            if task_type == "al":
                just_died = active & (k_next <= 0.5)
                if just_died.any():
                    _, (mf, sdf, wf), _ = posterior.forward_posterior(cx_r[just_died], cy_r[just_died], cs_r[just_died], xt_r[just_died], True, True)
                    u_final[just_died] = PredictiveGMMHeadV2.log_prob(yt_r[just_died], mf, sdf, wf).mean(dim=-1)
            k_rem = k_next

        if task_type == "bo":
            # Exact Dimensionless Continuation Value: G(H_t, k, h-1) / V_1(H_t), where V_1 = max_a [p_s(a)*EI(a)]!
            # Exact [y] / [y] = [1] dimensional match, 100% immune to p_s~0 outliers!
            g_raw = (yi_r - y_inc.repeat_interleave(nK, dim=0)).squeeze(1).clamp(min=0.0)
            g_norm = (g_raw / ext["v1"].repeat_interleave(nK).clamp(min=1e-6)).clamp(0.0, 25.0).view(Ba, nK)
        else:
            still_alive = k_rem > 0.5
            if still_alive.any():
                _, (mf, sdf, wf), _ = posterior.forward_posterior(cx_r[still_alive], cy_r[still_alive], cs_r[still_alive], xt_r[still_alive], True, True)
                u_final[still_alive] = PredictiveGMMHeadV2.log_prob(yt_r[still_alive], mf, sdf, wf).mean(dim=-1)
            # Exact Dimensionless AL Continuation Value: G_AL(H_t, k, h-1) [nats] / al_step1_nats [nats]!
            # Strictly [nats] / [nats] = [1] (NEVER divided by std_y!)
            g_raw_al = (u_final - u_pre.repeat_interleave(nK)).clamp(min=0.0)
            step1_nats = max(float(rollout_policy.al_imm_scale.item()) if rollout_policy is not None else al_scale, 0.03)
            g_norm = (g_raw_al / step1_nats).clamp(0.0, 25.0).view(Ba, nK)

        sf_list.append(ext["state_feat"].detach())
        h_list.append(h_pre_ten.detach())
        G_list.append(g_norm.detach())

    return {
        "state_feat": torch.cat(sf_list, dim=0),  # (N, 24)
        "h_pre": torch.cat(h_list, dim=0),        # (N,)
        "G": torch.cat(G_list, dim=0),            # (N, nK)
        "k_grid": K_list,
    }


def fit_state_value_policy_v71(policy: StateValueBellmanPolicyV71, data: dict, epochs=60, bs=256, lr=2e-3, device="cuda", tag=""):
    X = data["state_feat"].to(device)
    H = data["h_pre"].to(device)
    G = data["G"].to(device)  # (N, nK)
    K_list = data["k_grid"]
    N = X.shape[0]

    # Exact paired marginal shadow-price targets DeltaG_k = max(0, G(k) - G(k-1))!
    # For k_grid = (1, 2, 3, 4): dG[:, 0] = G(1) - 0, dG[:, 1] = G(2) - G(1), ...
    # For fixed_k2 (k_grid = (2,)): train V(2) directly and share shadow price cleanly!
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    policy.train()
    t0 = time.time()

    for ep in range(1, epochs + 1):
        perm = torch.randperm(N, device=device)
        tot_l, steps = 0.0, 0
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            xb, hb, gb = X[idx], H[idx], G[idx]
            lams, V_cum = policy.predict_shadow_prices(xb, hb)

            if policy.variant == "bellman":
                if K_list == [1, 2, 3, 4]:
                    # Exact Bellman Expectation MSE (NOT Huber/L1, which collapses right-skewed zero-inflated BO gains to median ~0!)
                    v_pred = V_cum[:, :4]
                    lam_pred = lams[:, :4]
                    g_prev = torch.cat([torch.zeros(len(idx), 1, device=device), gb[:, :-1]], dim=1)
                    dG_true = (gb - g_prev).clamp(min=0.0)
                    loss_v = F.mse_loss(v_pred, gb)
                    loss_d = F.mse_loss(lam_pred, dG_true)
                    loss_k5 = 0.1 * F.mse_loss(lams[:, 4], 0.5 * lams[:, 3].detach())
                    loss = loss_v + 2.0 * loss_d + loss_k5
                else:
                    v_k2 = V_cum[:, 1]
                    loss = F.mse_loss(v_k2, gb[:, 0]) + 0.5 * F.mse_loss(lams[:, 0], lams[:, 1]) + 0.5 * F.mse_loss(lams[:, 2], lams[:, 1]) + 0.5 * F.mse_loss(lams[:, 3], lams[:, 1]) + 0.5 * F.mse_loss(lams[:, 4], lams[:, 1])
            else:
                g_prev = torch.cat([torch.zeros(len(idx), 1, device=device), gb[:, :-1]], dim=1)
                dG_true = (gb - g_prev).clamp(min=0.0)
                lam_blind = lams.expand(-1, dG_true.shape[1])
                loss = F.mse_loss(lam_blind, dG_true)

            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0); opt.step()
            tot_l += loss.item(); steps += 1
        sched.step()
    policy.eval()
    with torch.no_grad():
        lams_all, V_all = policy.predict_shadow_prices(X[:512], H[:512])
        if policy.variant == "bellman":
            lm = lams_all.mean(dim=0).cpu().numpy()
            print(f"    [API-v71 {tag:<28}] N={N:5d} | loss={tot_l/max(steps,1):.4f} | mean lam(K1..5)=[{lm[0]:.3f}, {lm[1]:.3f}, {lm[2]:.3f}, {lm[3]:.3f}, {lm[4]:.3f}] | {time.time()-t0:.1f}s", flush=True)
        else:
            print(f"    [API-v71 {tag:<28}] N={N:5d} | loss={tot_l/max(steps,1):.4f} | mean lam_blind={lams_all.mean().item():.3f} | {time.time()-t0:.1f}s", flush=True)


def train_3round_api_v71(
    sample_fn,
    posterior: JointFailurePosteriorV7,
    task_type: str,
    variant: str,
    apply_safe_res: bool,
    apply_y_res: bool,
    k_grid=(1, 2, 3, 4),
    n_batches_per_round=16,
    B=384,
    T=20,
    device="cuda",
    tag="",
    al_scale=0.20,
):
    pol = StateValueBellmanPolicyV71(task_type=task_type, variant=variant, T_max=T, K_max=5).to(device)
    pol.al_imm_scale.fill_(al_scale)
    t0 = time.time()

    all_sf, all_h, all_G = [], [], []
    rollout_pol = None
    for rnd in range(1, 4):
        d_r = collect_state_value_records_v71(
            sample_fn, posterior, rollout_pol, task_type,
            n_batches=n_batches_per_round, B=B, T=T,
            apply_safe_res=apply_safe_res, apply_y_res=apply_y_res,
            k_grid=k_grid, device=device, al_scale=al_scale,
        )
        # Keep latest 2 rounds for smooth convergence without stale pi^(0) bias in Round 3!
        all_sf.append(d_r["state_feat"]); all_h.append(d_r["h_pre"]); all_G.append(d_r["G"])
        keep = slice(-2, None) if rnd == 3 else slice(None)
        merged = {
            "state_feat": torch.cat(all_sf[keep], 0),
            "h_pre": torch.cat(all_h[keep], 0),
            "G": torch.cat(all_G[keep], 0),
            "k_grid": list(k_grid),
        }
        fit_state_value_policy_v71(pol, merged, epochs=60, bs=512, lr=(2e-3 if rnd == 1 else 1e-3), device=device, tag=f"{tag}_R{rnd}")
        rollout_pol = pol
    print(f"  [API-v73 DONE {tag:<26}] total={time.time()-t0:.1f}s", flush=True)
    return pol


# =============================================================================
# 4. Unified Evaluator & Diagnostics (BO & AL)
# =============================================================================
@torch.no_grad()
def evaluate_policy_batch(
    method_name: str,
    batch_data,
    K_init: int,
    T: int,
    task_type: str,
    posterior: JointFailurePosteriorV7,
    prior_var: float = PD1_PRIOR_VAR,
    policy: StateValueBellmanPolicyV71 = None,
    apply_safe_res: bool = True,
    apply_y_res: bool = True,
    risk_cfg: dict = None,
    gp_mode: str = None,
    use_2step_bellman: bool = False,
):
    xi, yi, xp, yp, sp, xt, yt = batch_data
    B, Np, _ = xp.shape
    device = xp.device
    n_init = xi.shape[1]

    k_rem = torch.full((B,), float(K_init), device=device)
    ctx_x, ctx_y = xi.clone(), yi.clone()
    ctx_s = torch.ones(B, n_init, 1, device=device)
    avail = torch.ones(B, Np, dtype=torch.bool, device=device)
    y_inc = yi.max(dim=1).values
    steps_done = torch.zeros(B, dtype=torch.long, device=device)
    pred_safe_all, actual_safe_all, lam_trace = [], [], []

    y_pool_ok = yp.squeeze(-1).masked_fill(sp.squeeze(-1) < 0.5, -1e9)
    y_star = torch.maximum(y_inc.squeeze(1), y_pool_ok.max(dim=1).values)

    for t in range(T):
        active = k_rem > 0.5
        if not active.any():
            break
        rem_h = T - t
        h_rem = torch.full((B,), float(rem_h), device=device)
        p_safe_sel = None

        if method_name == "random_pool":
            act = torch.rand(B, Np, device=device).masked_fill(~avail, -1e9).argmax(dim=1)
        elif gp_mode is not None:
            act = torch.zeros(B, dtype=torch.long, device=device)
            p_safe_sel = torch.ones(B, device=device)
            for b in range(B):
                if not active[b]:
                    continue
                ok_m = ctx_s[b, :, 0] > 0.5
                mu_c, var_c = exact_map_gp_predict(ctx_x[b, ok_m], ctx_y[b, ok_m, 0], xp[b], prior_var=prior_var)
                p_s_b = fit_calibrated_gp_safety(ctx_x[b], ctx_s[b, :, 0], xp[b])
                pf_b = 1.0 - p_s_b
                if task_type == "bo":
                    u_b = (mu_c + 2.0 * var_c.sqrt()) if gp_mode == "ucb" else normal_ei_1d(mu_c, var_c.sqrt(), float(y_inc[b, 0].item()))
                    if gp_mode == "cei":
                        a_b = int((p_s_b * u_b).masked_fill(~avail[b], -1e9).argmax().item())
                    elif risk_cfg is not None:
                        cap = risk_cfg["delta"] if risk_cfg["type"] == "fixed" else (
                            1.0 if rem_h == 1 else max(0.01, min(1.0, risk_cfg["c"] * float(k_rem[b].item()) / float(rem_h)))
                        )
                        ok = avail[b] & (pf_b <= cap)
                        a_b = int(u_b.masked_fill(~ok, -1e9).argmax().item()) if ok.any() else int(pf_b.masked_fill(~avail[b], 1e9).argmin().item())
                    else:
                        a_b = int(u_b.masked_fill(~avail[b], -1e9).argmax().item())
                else:
                    u_b = var_c
                    if risk_cfg is not None:
                        cap = risk_cfg["delta"] if risk_cfg["type"] == "fixed" else (
                            1.0 if rem_h == 1 else max(0.01, min(1.0, risk_cfg["c"] * float(k_rem[b].item()) / float(rem_h)))
                        )
                        ok = avail[b] & (pf_b <= cap)
                        a_b = int(u_b.masked_fill(~ok, -1e9).argmax().item()) if ok.any() else int(pf_b.masked_fill(~avail[b], 1e9).argmin().item())
                    else:
                        a_b = int(u_b.masked_fill(~avail[b], -1e9).argmax().item())
                act[b] = a_b
                p_safe_sel[b] = p_s_b[a_b]
        elif use_2step_bellman:
            act = torch.zeros(B, dtype=torch.long, device=device)
            p_safe_sel = torch.ones(B, device=device)
            for b in range(B):
                if not active[b]:
                    continue
                a_b, ps_b = shared_posterior_2step_bellman_bo(
                    posterior, ctx_x[b:b+1], ctx_y[b:b+1], ctx_s[b:b+1], xp[b:b+1], avail[b:b+1],
                    float(y_inc[b, 0].item()), int(round(k_rem[b].item())), rem_h,
                    top_m=12, n_gh=3, apply_safe_res=apply_safe_res, apply_y_res=apply_y_res,
                )
                act[b] = a_b
                p_safe_sel[b] = ps_b
        elif policy is not None:
            q_val, ext, lam_u = policy(posterior, ctx_x, ctx_y, ctx_s, xp, avail, y_inc, k_rem, h_rem, apply_safe_res, apply_y_res)
            act = q_val.argmax(dim=1)
            p_safe_sel = ext["p_s"][torch.arange(B, device=device), act]
            lam_trace.append(lam_u[active].mean().item())
        else:
            sl, (m, sd, w), _ = posterior.forward_posterior(ctx_x, ctx_y, ctx_s, xp, apply_safe_res, apply_y_res)
            p_s = torch.sigmoid(sl)
            pf = 1.0 - p_s
            if task_type == "bo":
                u = gmm_expected_improvement(m, sd, w, y_inc)
                if risk_cfg is None:
                    act = (p_s * u).masked_fill(~avail, -1e9).argmax(dim=1)
                else:
                    cap = torch.full((B, 1), risk_cfg["delta"], device=device) if risk_cfg["type"] == "fixed" else (
                        torch.ones((B, 1), device=device) if rem_h == 1 else (risk_cfg["c"] * k_rem.unsqueeze(1) / float(rem_h)).clamp(0.01, 1.0)
                    )
                    ok = avail & (pf <= cap)
                    act = torch.where(ok.any(dim=1), u.masked_fill(~ok, -1e9).argmax(dim=1), pf.masked_fill(~avail, 1e9).argmin(dim=1))
            else:
                _, std_y = gmm_stats(m, sd, w)
                u = std_y
                if risk_cfg is None:
                    act = u.masked_fill(~avail, -1e9).argmax(dim=1)
                else:
                    cap = torch.full((B, 1), risk_cfg["delta"], device=device) if risk_cfg["type"] == "fixed" else (
                        torch.ones((B, 1), device=device) if rem_h == 1 else (risk_cfg["c"] * k_rem.unsqueeze(1) / float(rem_h)).clamp(0.01, 1.0)
                    )
                    ok = avail & (pf <= cap)
                    act = torch.where(ok.any(dim=1), u.masked_fill(~ok, -1e9).argmax(dim=1), pf.masked_fill(~avail, 1e9).argmin(dim=1))
            p_safe_sel = p_s[torch.arange(B, device=device), act]

        b_idx = torch.arange(B, device=device)
        avail[b_idx, act] = torch.where(active, torch.zeros_like(avail[b_idx, act]), avail[b_idx, act])
        x_t, y_t, s_t = xp[b_idx, act].unsqueeze(1), yp[b_idx, act].unsqueeze(1), sp[b_idx, act].unsqueeze(1)
        sf = s_t.view(-1)
        if p_safe_sel is not None:
            pred_safe_all.append(p_safe_sel[active].detach().cpu().numpy())
            actual_safe_all.append(sf[active].detach().cpu().numpy())
        steps_done = steps_done + active.long()
        y_inc = torch.where((active & (sf > 0.5)).unsqueeze(1), torch.maximum(y_inc, y_t.squeeze(-1)), y_inc)
        k_rem = k_rem - (1.0 - sf) * active.float()
        ctx_x, ctx_y, ctx_s = torch.cat([ctx_x, x_t], 1), torch.cat([ctx_y, y_t], 1), torch.cat([ctx_s, s_t], 1)

    regrets = (y_star - y_inc.squeeze(1)).clamp(min=0.0).detach().cpu().numpy()
    gp_nlls, gp_rmses, top20_rmses = [], [], []
    for b in range(B):
        n_c = n_init + int(steps_done[b].item())
        ok_m = ctx_s[b, :n_c, 0] > 0.5
        mu_e, var_e = exact_map_gp_predict(ctx_x[b, :n_c][ok_m], ctx_y[b, :n_c, 0][ok_m], xt[b], prior_var=prior_var)
        yt_b = yt[b, :, 0]
        gp_nlls.append(0.5 * (torch.log(2.0 * math.pi * var_e) + ((yt_b - mu_e) ** 2) / var_e).mean().item())
        gp_rmses.append(torch.sqrt(((yt_b - mu_e) ** 2).mean()).item())
        q80 = torch.quantile(yt_b, 0.80)
        t20 = yt_b >= q80
        top20_rmses.append(torch.sqrt(((yt_b[t20] - mu_e[t20]) ** 2).mean()).item() if t20.any() else gp_rmses[-1])

    surv = (k_rem > 0.5).float().detach().cpu().numpy()
    steps_np = steps_done.float().detach().cpu().numpy()
    early_cr = ((k_rem <= 0.5) & (steps_done <= 5)).float().detach().cpu().numpy()
    ece, brier = compute_calibration_np(np.concatenate(pred_safe_all), np.concatenate(actual_safe_all)) if pred_safe_all else (float("nan"), float("nan"))

    raw = {"regret": regrets, "gp_nll": np.array(gp_nlls), "gp_rmse": np.array(gp_rmses), "top20_rmse": np.array(top20_rmses), "surv": surv, "steps": steps_np, "early_crash": early_cr}
    summ = {
        "regret": float(np.mean(regrets)), "gp_nll": float(np.mean(gp_nlls)), "gp_rmse": float(np.mean(gp_rmses)),
        "top20_rmse": float(np.mean(top20_rmses)), "survival_rate": float(np.mean(surv)), "mean_steps": float(np.mean(steps_np)),
        "early_crash_le5": float(np.mean(early_cr)), "ece": float(ece), "brier": float(brier),
        "mean_lam": float(np.mean(lam_trace)) if lam_trace else 0.0,
    }
    return summ, raw


def tune_risk_cfg_on_val(val_batch, task_type, posterior, prior_var=PD1_PRIOR_VAR, is_gp=False, gp_mode=None):
    best_fix, bf = {"type": "fixed", "delta": 0.15}, 1e18
    for d in [0.05, 0.10, 0.18, 0.28, 0.40]:
        m = float(np.mean([evaluate_policy_batch("vf", val_batch, K, 20, task_type, posterior, prior_var=prior_var,
                                                 gp_mode=(gp_mode if is_gp else None), risk_cfg={"type": "fixed", "delta": d})[0]["regret" if task_type == "bo" else "gp_nll"]
                           for K in [1, 2, 3, 4]]))
        if m < bf:
            bf, best_fix = m, {"type": "fixed", "delta": d}
    best_dyn, bd = {"type": "dynamic", "c": 1.5}, 1e18
    for c in [0.6, 1.0, 1.5, 2.5, 4.0]:
        m = float(np.mean([evaluate_policy_batch("vd", val_batch, K, 20, task_type, posterior, prior_var=prior_var,
                                                 gp_mode=(gp_mode if is_gp else None), risk_cfg={"type": "dynamic", "c": c})[0]["regret" if task_type == "bo" else "gp_nll"]
                           for K in [1, 2, 3, 4]]))
        if m < bd:
            bd, best_dyn = m, {"type": "dynamic", "c": c}
    return best_fix, best_dyn


@torch.no_grad()
def run_common_prefix_reversal_v71(policy: StateValueBellmanPolicyV71, posterior: JointFailurePosteriorV7, test_batches: dict, device="cuda"):
    switches, ps1, ps4, ei1, ei4, l1, l4 = [], [], [], [], [], [], []
    for wk, batch in test_batches.items():
        xi, yi, xp, yp, sp, _, _ = batch
        B, Np, _ = xp.shape
        ctx_s = torch.ones(B, xi.shape[1], 1, device=device)
        avail = torch.ones(B, Np, dtype=torch.bool, device=device)
        y_inc = yi.max(dim=1).values
        h_rem = torch.full((B,), 18.0, device=device)
        ext = StateValueBellmanPolicyV71.extract_state_and_pool(posterior, xi, yi, ctx_s, xp, avail, y_inc, h_rem, "bo", 20.0, 5.0, True, True)
        q1, lam1 = policy.score_from_extracted(ext, torch.ones(B, device=device))
        q4, lam4 = policy.score_from_extracted(ext, torch.full((B,), 4.0, device=device))
        a1, a4 = q1.argmax(dim=1), q4.argmax(dim=1)
        b_idx = torch.arange(B, device=device)
        switches.extend((a1 != a4).float().cpu().tolist())
        ps1.extend(ext["p_s"][b_idx, a1].cpu().tolist()); ps4.extend(ext["p_s"][b_idx, a4].cpu().tolist())
        ei1.extend(ext["ei"][b_idx, a1].cpu().tolist());  ei4.extend(ext["ei"][b_idx, a4].cpu().tolist())
        l1.extend(lam1.cpu().tolist()); l4.extend(lam4.cpu().tolist())
    return {
        "switch_rate_k1_vs_k4": float(np.mean(switches)),
        "mean_ps_k1": float(np.mean(ps1)), "mean_ps_k4": float(np.mean(ps4)),
        "mean_ei_k1": float(np.mean(ei1)), "mean_ei_k4": float(np.mean(ei4)),
        "mean_lam_k1": float(np.mean(l1)), "mean_lam_k4": float(np.mean(l4)),
    }


def paired_bootstrap_ci(a_ours, a_base, n_boot=2000, seed=0):
    diff = np.asarray(a_ours, dtype=np.float64) - np.asarray(a_base, dtype=np.float64)
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(n_boot, len(diff)))
    lo, hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-test-per-wk", type=int, default=50)
    p.add_argument("--n-val", type=int, default=40)
    p.add_argument("--s1-steps", type=int, default=800)
    p.add_argument("--s15-steps", type=int, default=450)
    p.add_argument("--api-batches", type=int, default=16)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--out-dir", type=str, default="/data/xh/results/paper3_r1_pd1_v73_smoke")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_all_seeds(args.seed)
    assert run_gate3_unit_tests(device=device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd1_data = load_or_build_pd1_cache()

    val_batch = sample_pd1_unbiased_batch(pd1_data, META_VAL_WORKLOADS, args.n_val, 2, 128, 128, False, np.random.default_rng(77001), device)
    test_batches = {wk: sample_pd1_unbiased_batch(pd1_data, [wk], args.n_test_per_wk, 2, 128, 128, False, np.random.default_rng(99001 + i * 137), device)
                    for i, wk in enumerate(META_TEST_WORKLOADS)}

    set_all_seeds(args.seed)
    posterior = JointFailurePosteriorV7(dim_x=4, d_model=128, nhead=4, num_layers=3).to(device)
    train_stage1_and_15_pd1(posterior, pd1_data, s1_steps=args.s1_steps, s15_steps=args.s15_steps, B=256, T=args.T, device=device)
    torch.save(posterior.state_dict(), out_dir / f"posterior_pd1_v71_s{args.seed}.pt")

    gate7c_y = run_gate7c_failure_y_falsification(posterior, test_batches, device=device)

    print("\n[VAL] Tuning baseline risk thresholds on META_VAL_WORKLOADS (BO & AL)...", flush=True)
    gp_bo_fix, gp_bo_dyn = tune_risk_cfg_on_val(val_batch, "bo", posterior, PD1_PRIOR_VAR, True, "ei")
    _, gp_ucb_dyn = tune_risk_cfg_on_val(val_batch, "bo", posterior, PD1_PRIOR_VAR, True, "ucb")
    sh_bo_fix, sh_bo_dyn = tune_risk_cfg_on_val(val_batch, "bo", posterior, PD1_PRIOR_VAR, False)
    gp_al_fix, gp_al_dyn = tune_risk_cfg_on_val(val_batch, "al", posterior, PD1_PRIOR_VAR, True, "us")
    sh_al_fix, sh_al_dyn = tune_risk_cfg_on_val(val_batch, "al", posterior, PD1_PRIOR_VAR, False)
    print(f"  [VAL BO] gp_ei={gp_bo_fix}/{gp_bo_dyn} | gp_ucb={gp_ucb_dyn} | shared_ei={sh_bo_fix}/{sh_bo_dyn}")
    print(f"  [VAL AL] gp_us={gp_al_fix}/{gp_al_dyn} | shared_us={sh_al_fix}/{sh_al_dyn}")

    sample_fn = lambda B: sample_train_mix_pd1(pd1_data, B, 2, 64, 32, gp_frac=0.35, device=device)

    # Calibrate single AL scalar slope (zero test peeking!)
    al_scale = calibrate_al_imm_scale(sample_fn, posterior, True, True, n_batches=12, B=96, T=args.T, device=device)
    print(f"  [AL-CAL] Calibrated 1-point IG -> avg-target nat slope: {al_scale:.4f}", flush=True)

    print("\n[TRAIN PART B v7.1] Survival-BO 3-Round Counterfactual Multi-k State-Value API...", flush=True)
    bo_specs = [
        ("ours_v71_bellman",          "bellman", True,  True,  (1, 2, 3, 4)),
        ("ours_v71_no_k",             "no_k",    True,  True,  (1, 2, 3, 4)),
        ("ours_v71_no_censor",        "bellman", False, False, (1, 2, 3, 4)),
        ("ours_v71_safe_only_censor", "bellman", True,  False, (1, 2, 3, 4)),
        ("ours_v71_fixed_k2",         "bellman", True,  True,  (2,)),
    ]
    bo_policies = {}
    for idx, (name, var, sr, yr, kg) in enumerate(bo_specs):
        set_all_seeds(args.seed + 100 + idx)
        bo_policies[name] = (
            train_3round_api_v71(sample_fn, posterior, "bo", var, sr, yr, kg, args.api_batches, 384, args.T, device, name),
            sr, yr,
        )

    print("\n[TRAIN PART B v7.3] Safe Global AL 3-Round Counterfactual Multi-k State-Value API...", flush=True)
    al_specs = [
        ("ours_v71_al_bellman",   "bellman", True,  True,  (1, 2, 3, 4)),
        ("ours_v71_al_no_k",      "no_k",    True,  True,  (1, 2, 3, 4)),
        ("ours_v71_al_no_censor", "bellman", False, False, (1, 2, 3, 4)),
        ("ours_v71_al_fixed_k2",  "bellman", True,  True,  (2,)),
    ]
    al_policies = {}
    for idx, (name, var, sr, yr, kg) in enumerate(al_specs):
        set_all_seeds(args.seed + 200 + idx)
        al_policies[name] = (
            train_3round_api_v71(sample_fn, posterior, "al", var, sr, yr, kg, max(10, args.api_batches // 2), 256, args.T, device, name, al_scale=al_scale),
            sr, yr,
        )

    rev_diag = run_common_prefix_reversal_v71(bo_policies["ours_v71_bellman"][0], posterior, test_batches, device=device)
    print(f"\n[GATE-7c PART 2] Common-Prefix Reversal K=1->K=4: switch={100*rev_diag['switch_rate_k1_vs_k4']:.1f}% | p_s: {rev_diag['mean_ps_k1']:.3f}->{rev_diag['mean_ps_k4']:.3f} | EI: {rev_diag['mean_ei_k1']:.4f}->{rev_diag['mean_ei_k4']:.4f} | lam: {rev_diag['mean_lam_k1']:.4f}->{rev_diag['mean_lam_k4']:.4f}")

    K_eval = [1, 2, 3, 4, 5]
    raw_arrays = {}
    results = {"meta": vars(args), "al_scale": al_scale, "gate7c_y": gate7c_y, "rev_diag": rev_diag, "bo": {}, "al": {}}

    bo_eval_list = [
        ("random_pool",              dict()),
        ("gp_ei_uncon",              dict(gp_mode="ei")),
        ("gp_cei",                   dict(gp_mode="cei")),
        ("gp_safe_ei_fixed",         dict(gp_mode="ei", risk_cfg=gp_bo_fix)),
        ("gp_safe_ei_dyn",           dict(gp_mode="ei", risk_cfg=gp_bo_dyn)),
        ("gp_ucb_safe_dyn",          dict(gp_mode="ucb", risk_cfg=gp_ucb_dyn)),
        ("shared_cei",               dict(apply_safe_res=True, apply_y_res=True)),
        ("shared_ei_fixed",          dict(apply_safe_res=True, apply_y_res=True, risk_cfg=sh_bo_fix)),
        ("shared_ei_dyn",            dict(apply_safe_res=True, apply_y_res=True, risk_cfg=sh_bo_dyn)),
        ("shared_2step_bellman",     dict(apply_safe_res=True, apply_y_res=True, use_2step_bellman=True)),
    ] + [(n, dict(policy=pol, apply_safe_res=sr, apply_y_res=yr)) for n, (pol, sr, yr) in bo_policies.items()]

    al_eval_list = [
        ("random_pool",              dict()),
        ("gp_us_uncon",              dict(gp_mode="us")),
        ("gp_us_fixed",              dict(gp_mode="us", risk_cfg=gp_al_fix)),
        ("gp_us_dyn",                dict(gp_mode="us", risk_cfg=gp_al_dyn)),
        ("shared_us_fixed",          dict(apply_safe_res=True, apply_y_res=True, risk_cfg=sh_al_fix)),
        ("shared_us_dyn",            dict(apply_safe_res=True, apply_y_res=True, risk_cfg=sh_al_dyn)),
    ] + [(n, dict(policy=pol, apply_safe_res=sr, apply_y_res=yr)) for n, (pol, sr, yr) in al_policies.items()]

    for track_name, eval_list in [("bo", bo_eval_list), ("al", al_eval_list)]:
        print("\n" + "=" * 108)
        print(f"EVALUATION TRACK: PD1 {track_name.upper()} (v7.1 | 4 Unseen Workloads x {args.n_test_per_wk} ep)")
        print("=" * 108)
        for K in K_eval:
            k_tag = f"K={K}" if K <= 4 else f"K={K}(OOD)"
            results[track_name][k_tag] = {"overall": {}, "by_workload": {wk: {} for wk in META_TEST_WORKLOADS}}
            print(f"\n--- PD1 {track_name.upper()} | {k_tag} ---")
            for m_name, kw in eval_list:
                wk_raws = []
                for wk in META_TEST_WORKLOADS:
                    summ, raw = evaluate_policy_batch(m_name, test_batches[wk], K, args.T, track_name, posterior, PD1_PRIOR_VAR, **kw)
                    results[track_name][k_tag]["by_workload"][wk][m_name] = summ
                    wk_raws.append(raw)
                cat_raw = {k: np.concatenate([r[k] for r in wk_raws]) for k in wk_raws[0]}
                for mk, arr in cat_raw.items():
                    raw_arrays[f"{track_name}__{k_tag}__{m_name}__{mk}"] = arr
                ov = {k: float(np.mean([results[track_name][k_tag]["by_workload"][wk][m_name][k] for wk in META_TEST_WORKLOADS]))
                      for k in results[track_name][k_tag]["by_workload"][META_TEST_WORKLOADS[0]][m_name]}
                results[track_name][k_tag]["overall"][m_name] = ov
                print(f"  {m_name:<25} | Reg={ov['regret']:.4f} | GP_NLL={ov['gp_nll']:+.3f} | RMSE={ov['gp_rmse']:.4f} | Top20={ov['top20_rmse']:.4f} | Surv={100*ov['survival_rate']:5.1f}% | St={ov['mean_steps']:4.1f} | Cr5={100*ov['early_crash_le5']:4.1f}% | ECE={ov['ece']:.3f} | lam={ov['mean_lam']:.3f}")

        ours_key = "ours_v71_bellman" if track_name == "bo" else "ours_v71_al_bellman"
        metric = "regret" if track_name == "bo" else "gp_nll"
        ours_all_4k = np.concatenate([raw_arrays[f"{track_name}__K={K}__{ours_key}__{metric}"] for K in [1, 2, 3, 4]])
        print(f"\n>>> [{track_name.upper()} GATE-7 SUMMARY: K=1..4 Mean {metric} & Paired 95% CI (Ours - Base < 0 = Win!)] <<<")
        for m_name, _ in eval_list:
            m_all = np.concatenate([raw_arrays[f"{track_name}__K={K}__{m_name}__{metric}"] for K in [1, 2, 3, 4]])
            if m_name == ours_key:
                print(f"  {m_name:<25} | mean={m_all.mean():.4f}  <-- OURS")
            else:
                d, lo, hi = paired_bootstrap_ci(ours_all_4k, m_all)
                rel = 100.0 * (m_all.mean() - ours_all_4k.mean()) / max(abs(m_all.mean()), 1e-8)
                flag = "WIN (CI<0)" if hi < 0 else ("LOSE (CI>0)" if lo > 0 else "TIE")
                print(f"  {m_name:<25} | mean={m_all.mean():.4f} | diff={d:+.4f} [{lo:+.4f}, {hi:+.4f}] ({rel:+5.1f}%) | {flag}")

    json_p = out_dir / f"r1_pd1_v71_s{args.seed}.json"
    npz_p = out_dir / f"r1_pd1_v71_s{args.seed}_raw.npz"
    json_p.write_text(json.dumps(results, indent=2))
    np.savez_compressed(npz_p, **raw_arrays)
    print(f"\n[SAVED] {json_p} & {npz_p}")


if __name__ == "__main__":
    main()
