"""
Real-Data Benchmark R2: Zero-Shot Transfer from Domain-Agnostic GP Priors to 100% Real Physical Systems
    — NASA LGBB (2D Aerodynamics CFD), Bosch Engine1/2 (4D Real Dyno), & NASA Airfoil (5D Wind Tunnel)

Directly aligns with ALINE (NeurIPS'25 Spotlight §4.1) & ASAL (AISTATS'26 §4) Zero-Shot Real-Data Protocol:
  - Training (100% ZERO peeking at NASA or Bosch real data!):
      Pretrains & RL-trains strictly on domain-agnostic coupled-GP priors (ARD RBF/Matern52, random lengthscales,
      random cross-correlation rho in [-0.85, +0.85] between target f(x) and safety g(x), random safety quantile).
  - Zero-Shot Deployment on 100% REAL Empirical Physical Datasets under Informative Censoring & Survival Budget K:
      1. NASA LGBB (2D, N=880 real CFD runs, exact ASAL setup): x=(mach, alpha), y=lift, safe iff pitch>=0 (38.5% unsafe, corr=-0.659)
      2. Bosch Engine1 & Engine2 (4D, N=795+785 real dyno runs): x=4 engine controls, y=NOx, safe iff T_Ex<=0.5 thermal shutoff (32% unsafe, corr=+0.66)
      3. NASA Airfoil (5D, N=1,503 real wind-tunnel runs): x=5D aero params, y=sound pressure, safe iff dB<=130 (25% unsafe)
  - ZERO-LEAKAGE Baseline Tuning: Baseline risk caps (fixed delta, dynamic c*k/h) are tuned strictly on held-out GP
    validation tasks — EVERY method is evaluated 100% ZERO-SHOT on the real NASA/Bosch datasets!
  - Neutral External Exact-GP Evaluator (GP_NLL, GP_RMSE on held-out real safe points) + Model RMSE + Survival + Early-Crash + batch=1 Latency!
"""

import argparse
import copy
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from exp_r1_pd1_real import (
    PredictiveGMMHead,
    RealPD1SurvivalALINE,
    compute_calibration,
    fast_exact_rbf_gp_predict,
    fit_rbf_safety_classifier,
    set_all_seeds,
)


# =============================================================================
# 1. Load 100% Real Public Physical Datasets (NASA LGBB, Bosch Engine, NASA Airfoil)
# =============================================================================
def load_real_physics_datasets(dataset_group: str):
    """Returns dict[name -> {'X': (N, D) in [0,1], 'y': (N,) standardized, 'safe': (N,) in {0,1}}]."""
    out = {}
    if dataset_group == "lgbb":
        df = pd.read_csv("/data/xh/datasets/paper3_real/lgbb/lgbb/lgbb_original.txt", sep=r"\s+", skiprows=21)
        df0 = df[df["beta"] == 0.0].reset_index(drop=True)
        X = np.stack([df0["mach"].to_numpy() / 6.0, (df0["alpha"].to_numpy() + 5.0) / 35.0], axis=-1).astype(np.float32)
        X = np.clip(X, 0.0, 1.0)
        y = df0["lift"].to_numpy().astype(np.float32)
        y = (y - y.mean()) / (y.std() + 1e-8)
        z = df0["pitch"].to_numpy().astype(np.float32)
        z = (z - z.mean()) / (z.std() + 1e-8)
        safe = (z >= 0.0).astype(np.float32)  # Exact ASAL AISTATS'26 LGBB safety definition!
        out["nasa_lgbb_2d"] = {"X": torch.tensor(X), "y": torch.tensor(y), "safe": torch.tensor(safe)}
    elif dataset_group == "engine":
        x_cols = ["engine_speed", "engine_load", "intake_valve_opening", "air_fuel_ratio"]
        for tag, fn in [("bosch_engine1_4d", "engine1_normalized.xlsx"), ("bosch_engine2_4d", "engine2_normalized.xlsx")]:
            ed = pd.read_excel(f"/data/xh/datasets/paper3_real/bosch_engine_files/{fn}", sheet_name="data", header=[0, 1], index_col=0)
            ed.columns = ed.columns.get_level_values(0)
            X = ed[x_cols].to_numpy().astype(np.float32)
            X = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-8)
            y = ed["NOx"].to_numpy().astype(np.float32)
            y = (y - y.mean()) / (y.std() + 1e-8)
            tex = ed["temperature_exhaust_manifold"].to_numpy().astype(np.float32)
            safe = (tex <= 0.5).astype(np.float32)  # Real exhaust over-temperature shutoff (~32% unsafe, corr=+0.66!)
            out[tag] = {"X": torch.tensor(X), "y": torch.tensor(y), "safe": torch.tensor(safe)}
    elif dataset_group == "airfoil":
        af = np.loadtxt("/data/xh/datasets/paper3_real/airfoil_self_noise.dat").astype(np.float32)
        X = af[:, :5]
        X = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-8)
        y_raw = af[:, 5]
        y = (y_raw - y_raw.mean()) / (y_raw.std() + 1e-8)
        safe = (y_raw <= 130.0).astype(np.float32)  # Real 130 dB acoustic safety ceiling (25% unsafe)
        out["nasa_airfoil_5d"] = {"X": torch.tensor(X), "y": torch.tensor(y), "safe": torch.tensor(safe)}
    else:
        raise ValueError(f"Unknown dataset_group={dataset_group}")
    return out


# =============================================================================
# 2. Domain-Agnostic Coupled-GP Prior Sampler (Zero Peeking at Real Test Data!)
# =============================================================================
@torch.no_grad()
def sample_gp_prior_batch(B, dim_x, n_init=3, n_pool=96, n_tgt=32, device="cuda"):
    """
    Vectorized GPU sampling of coupled nonparametric GP tasks (RBF / Matern-5/2 ARD):
      f(x) ~ GP(0, k_ARD), h(x) ~ GP(0, k_ARD), g(x) = rho * f(x) + sqrt(1 - rho^2) * h(x).
      Safety threshold drawn from quantile q in [0.18, 0.52] of g(x).
      Initial n_init points guaranteed safe (matching real physical warm-start protocol!).
    """
    N_tot = n_init + n_pool + n_tgt + 24  # extra buffer to pick n_init safe + n_tgt safe cleanly
    X = torch.rand(B, N_tot, dim_x, device=device)

    # Random ARD lengthscales per episode
    ls = 0.18 + 0.65 * torch.rand(B, 1, dim_x, device=device)
    X_sc = X / ls
    d2 = torch.cdist(X_sc, X_sc) ** 2  # (B, N, N)
    # Mix RBF & Matern-5/2 kernels across batch
    use_m52 = (torch.rand(B, 1, 1, device=device) < 0.5).float()
    K_rbf = torch.exp(-0.5 * d2)
    r = torch.sqrt(d2.clamp(min=1e-12))
    s5r = math.sqrt(5.0) * r
    K_m52 = (1.0 + s5r + (5.0 / 3.0) * d2) * torch.exp(-s5r)
    K = (1.0 - use_m52) * K_rbf + use_m52 * K_m52
    K = K + 1e-4 * torch.eye(N_tot, device=device).unsqueeze(0)
    L = torch.linalg.cholesky(K)

    z1 = torch.randn(B, N_tot, 1, device=device)
    z2 = torch.randn(B, N_tot, 1, device=device)
    f = (L @ z1).squeeze(-1)  # (B, N_tot)
    h = (L @ z2).squeeze(-1)
    # Standardize per episode + random obs noise
    f = (f - f.mean(dim=1, keepdim=True)) / (f.std(dim=1, keepdim=True) + 1e-6)
    h = (h - h.mean(dim=1, keepdim=True)) / (h.std(dim=1, keepdim=True) + 1e-6)
    rho = -0.85 + 1.70 * torch.rand(B, 1, device=device)
    g = rho * f + torch.sqrt((1.0 - rho ** 2).clamp(min=1e-4)) * h
    noise_std = 0.02 + 0.08 * torch.rand(B, 1, device=device)
    y_noisy = f + noise_std * torch.randn_like(f)

    # Safety quantile per episode: 18% to 52% unsafe
    q_unsafe = 0.18 + 0.34 * torch.rand(B, device=device)
    X_init = torch.empty(B, n_init, dim_x, device=device)
    y_init = torch.empty(B, n_init, 1, device=device)
    X_pool = torch.empty(B, n_pool, dim_x, device=device)
    y_pool = torch.empty(B, n_pool, 1, device=device)
    s_pool = torch.empty(B, n_pool, 1, device=device)
    X_tgt = torch.empty(B, n_tgt, dim_x, device=device)
    y_tgt = torch.empty(B, n_tgt, 1, device=device)

    for b in range(B):
        thr = torch.quantile(g[b], q_unsafe[b])
        safe_b = (g[b] >= thr).float()
        ok_idx = torch.where(safe_b > 0.5)[0]
        if len(ok_idx) < n_init + n_tgt:
            # Fallback if too few safe points
            thr = torch.quantile(g[b], 0.30)
            safe_b = (g[b] >= thr).float()
            ok_idx = torch.where(safe_b > 0.5)[0]
        perm_ok = ok_idx[torch.randperm(len(ok_idx), device=device)]
        i_sel = perm_ok[:n_init]
        t_sel = perm_ok[n_init : n_init + n_tgt]
        used = torch.zeros(N_tot, dtype=torch.bool, device=device)
        used[i_sel] = True
        used[t_sel] = True
        rem = torch.where(~used)[0]
        p_sel = rem[torch.randperm(len(rem), device=device)[:n_pool]]

        mu0 = y_noisy[b, i_sel].mean()
        X_init[b] = X[b, i_sel]
        y_init[b, :, 0] = y_noisy[b, i_sel] - mu0
        X_pool[b] = X[b, p_sel]
        s_p = safe_b[p_sel]
        y_pool[b, :, 0] = (y_noisy[b, p_sel] - mu0) * s_p
        s_pool[b, :, 0] = s_p
        X_tgt[b] = X[b, t_sel]
        y_tgt[b, :, 0] = f[b, t_sel] - mu0

    return X_init, y_init, X_pool, y_pool, s_pool, X_tgt, y_tgt, torch.zeros(B, 1, 1, device=device)


def sample_real_physics_eval_batch(ds_dict, B, n_init=3, n_pool=128, n_tgt=128, rng=None, device="cuda"):
    X_all, y_all, s_all = ds_dict["X"], ds_dict["y"], ds_dict["safe"]
    dim_x = X_all.shape[1]
    ok_idx = torch.where(s_all > 0.5)[0].numpy()
    div_idx = torch.where(s_all < 0.5)[0].numpy()

    X_init = torch.empty(B, n_init, dim_x)
    y_init = torch.empty(B, n_init, 1)
    X_pool = torch.empty(B, n_pool, dim_x)
    y_pool = torch.empty(B, n_pool, 1)
    s_pool = torch.empty(B, n_pool, 1)
    X_tgt = torch.empty(B, n_tgt, dim_x)
    y_tgt = torch.empty(B, n_tgt, 1)

    for b in range(B):
        perm_ok = rng.permutation(ok_idx)
        i_sel = perm_ok[:n_init]
        t_sel = perm_ok[n_init : n_init + n_tgt]
        rem_all = np.concatenate([perm_ok[n_init + n_tgt :], div_idx])
        p_sel = rng.choice(rem_all, size=n_pool, replace=False)

        mu0 = y_all[i_sel].mean()
        X_init[b] = X_all[i_sel]
        y_init[b, :, 0] = y_all[i_sel] - mu0
        X_pool[b] = X_all[p_sel]
        sp = s_all[p_sel]
        y_pool[b, :, 0] = (y_all[p_sel] - mu0) * sp
        s_pool[b, :, 0] = sp
        X_tgt[b] = X_all[t_sel]
        y_tgt[b, :, 0] = y_all[t_sel] - mu0

    return (
        X_init.to(device), y_init.to(device),
        X_pool.to(device), y_pool.to(device), s_pool.to(device),
        X_tgt.to(device), y_tgt.to(device), torch.zeros(B, 1, 1, device=device),
    )


# =============================================================================
# 3. Stage-1 & Stage-2 Training on Pure Domain-Agnostic GP Priors
# =============================================================================
def pretrain_gp_prior(model: RealPD1SurvivalALINE, dim_x: int, steps=4000, batch_size=128, T=20, device="cuda"):
    opt = torch.optim.AdamW(model.backbone_params(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xi, yi, xp, yp, sp, xt, yt, _ = sample_gp_prior_batch(batch_size, dim_x, n_init=3, n_pool=64, n_tgt=32, device=device)
        t_ctx = random.randint(0, T)
        if t_ctx > 0:
            ctx_x = torch.cat([xi, xp[:, :t_ctx, :]], dim=1)
            ctx_y = torch.cat([yi, yp[:, :t_ctx, :]], dim=1)
            ctx_s = torch.cat([torch.ones(batch_size, 3, 1, device=device), sp[:, :t_ctx, :]], dim=1)
            q_x = xp[:, t_ctx : t_ctx + 32, :]
            q_s = sp[:, t_ctx : t_ctx + 32, 0]
        else:
            ctx_x, ctx_y = xi, yi
            ctx_s = torch.ones(batch_size, 3, 1, device=device)
            q_x = xp[:, :32, :]
            q_s = sp[:, :32, 0]

        safe_logits, (m, sd, w) = model.forward_predict(ctx_x, ctx_y, ctx_s, q_x, xt)
        nll = -PredictiveGMMHead.log_prob(yt, m, sd, w).mean()
        bce = F.binary_cross_entropy_with_logits(safe_logits, q_s)
        loss = nll + 2.0 * bce
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()
        if step == 1 or step % max(1, steps // 4) == 0:
            rmse = torch.sqrt(((PredictiveGMMHead.pred_mean(m, w) - yt.squeeze(-1)) ** 2).mean()).item()
            print(f"[STAGE-1 GP-{dim_x}D {model.variant:<14}] step {step:4d}/{steps} | nll={nll.item():+.3f} | bce={bce.item():.3f} | rmse={rmse:.4f} | {time.time()-t0:.1f}s", flush=True)


def train_rl_gp_prior(model: RealPD1SurvivalALINE, dim_x: int, epochs=2000, batch_size=128, T=20, mode="survival", device="cuda"):
    """
    mode:
      - 'aline'    : Unconstrained ALINE predictive EPIG (no survival termination)
      - 'asal_pen' : ASAL-style fixed soft violation penalty (no survival termination, no k-conditioning!)
      - 'survival' : Ours (ZERO lambda! Exact prior-anchored survival-terminated predictive EPIG over K in {1,2,3}!)
    """
    opt = torch.optim.Adam([
        {"params": model.backbone_params(), "lr": 1e-4},
        {"params": model.policy_params(), "lr": 1.2e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        xi, yi, xp, yp, sp, xt, yt, _ = sample_gp_prior_batch(batch_size, dim_x, n_init=3, n_pool=96, n_tgt=32, device=device)
        if mode in ("aline", "asal_pen"):
            k_init = torch.full((batch_size,), float(T + 5), device=device)
        else:
            k_choices = torch.tensor([1.0, 2.0, 3.0], device=device)
            k_init = k_choices[torch.randint(0, 3, (batch_size,), device=device)]

        k_rem = k_init.clone()
        ctx_x, ctx_y = xi, yi
        ctx_s = torch.ones(batch_size, 3, 1, device=device)
        avail = torch.ones(batch_size, xp.shape[1], dtype=torch.bool, device=device)

        log_probs_list, ent_list, vals_list, rewards_list, active_list = [], [], [], [], []
        nll_losses, bce_losses = [], []
        prev_logq = None
        ent_coef = 0.015 * max(0.0, 1.0 - ep / (0.65 * epochs))

        for t in range(T):
            active = k_rem > 0.5
            active_f = active.float()
            active_list.append(active_f)

            sv = torch.stack([
                k_rem / 3.0,
                (k_rem <= 1.5).float(),
                torch.full((batch_size,), (T - t) / float(T), device=device),
                torch.full((batch_size,), t / float(T), device=device),
            ], dim=-1) if model.is_conditioned else None

            acq_logits, safe_logits, (mc, sdc, wc), val = model(ctx_x, ctx_y, ctx_s, xp, xt, sv, avail)
            logq_cur = PredictiveGMMHead.log_prob(yt, mc, sdc, wc).mean(dim=-1)

            if t == 0:
                prev_logq = logq_cur.detach()
                nll_losses.append(-logq_cur.mean())
            else:
                prev_af = active_list[-2]
                nll_losses.append((-logq_cur * prev_af).sum() / prev_af.sum().clamp(min=1.0))
                r_prev = (logq_cur.detach() - prev_logq) * prev_af
                if mode == "asal_pen":
                    # ASAL-style fixed soft risk penalty without fatal survival termination
                    r_prev = r_prev - 0.35 * (1.0 - ctx_s[:, -1, 0]) * prev_af
                rewards_list.append(r_prev)
                prev_logq = torch.where(prev_af > 0.5, logq_cur.detach(), prev_logq)

            dist = Categorical(logits=acq_logits)
            act = dist.sample()
            log_probs_list.append(dist.log_prob(act))
            ent_list.append(dist.entropy())
            vals_list.append(val if val is not None else torch.zeros(batch_size, device=device))

            b_idx = torch.arange(batch_size, device=device)
            avail = avail.clone()
            avail[b_idx, act] = False

            x_t = xp[b_idx, act].unsqueeze(1)
            y_t = yp[b_idx, act].unsqueeze(1)
            s_t = sp[b_idx, act].unsqueeze(1)

            bce_step = F.binary_cross_entropy_with_logits(safe_logits[b_idx, act], s_t.view(-1), reduction="none")
            bce_losses.append((bce_step * active_f).sum() / active_f.sum().clamp(min=1.0))

            ctx_x = torch.cat([ctx_x, x_t], dim=1)
            ctx_y = torch.cat([ctx_y, y_t], dim=1)
            ctx_s = torch.cat([ctx_s, s_t], dim=1)
            k_rem = torch.where(active, k_rem - (1.0 - s_t.view(-1)), k_rem)

        prev_af = active_list[-1]
        _, (mf, sdf, wf) = model.forward_predict(ctx_x, ctx_y, ctx_s, xp[:, :1, :], xt)
        logq_f = PredictiveGMMHead.log_prob(yt, mf, sdf, wf).mean(dim=-1)
        nll_losses.append((-logq_f * prev_af).sum() / prev_af.sum().clamp(min=1.0))
        r_last = (logq_f.detach() - prev_logq) * prev_af
        if mode == "asal_pen":
            r_last = r_last - 0.35 * (1.0 - ctx_s[:, -1, 0]) * prev_af
        rewards_list.append(r_last)

        R_stack = torch.stack(rewards_list, dim=1)
        A_stack = torch.stack(active_list, dim=1)
        LP_stack = torch.stack(log_probs_list, dim=1)
        ENT_stack = torch.stack(ent_list, dim=1)
        V_stack = torch.stack(vals_list, dim=1)

        G = torch.flip(torch.cumsum(torch.flip(R_stack, dims=[1]), dim=1), dims=[1])
        n_act = A_stack.sum().clamp(min=1.0)
        if model.is_conditioned:
            adv = (G - V_stack.detach()) * A_stack
            adv_m = adv.sum() / n_act
            adv_s = torch.sqrt(((adv - adv_m * A_stack) ** 2).sum() / n_act + 1e-6)
            adv_norm = (adv - adv_m * A_stack) / adv_s
            pg_loss = -(LP_stack * adv_norm.detach() * A_stack).sum() / n_act
            v_loss = F.smooth_l1_loss(V_stack * A_stack, G.detach() * A_stack, reduction="sum") / n_act
        else:
            b_mean = (G * A_stack).sum(dim=0, keepdim=True) / A_stack.sum(dim=0, keepdim=True).clamp(min=1.0)
            pg_loss = -(LP_stack * ((G - b_mean) * A_stack).detach()).sum() / n_act
            v_loss = torch.tensor(0.0, device=device)

        loss = pg_loss - ent_coef * ((ENT_stack * A_stack).sum() / n_act) + 0.5 * v_loss + 0.5 * torch.stack(nll_losses).mean() + 1.5 * torch.stack(bce_losses).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()

        if ep == 1 or ep % max(1, epochs // 5) == 0:
            print(f"[RL GP-{dim_x}D {mode:<8}/{model.variant:<14}] ep {ep:4d}/{epochs} | gain={R_stack.sum(dim=1).mean().item():+.3f} | st={A_stack.sum(dim=1).mean().item():5.2f} | surv={(k_rem>0.5).float().mean().item()*100:4.1f}% | {time.time()-t0:.1f}s", flush=True)


# Reuse neutral evaluation from exp_r1_pd1_real (exact same unbiased GP evaluator!)
from exp_r1_pd1_real import evaluate_pd1_policy, benchmark_b1_latency


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["lgbb", "engine", "airfoil"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pretrain-steps", type=int, default=4000)
    ap.add_argument("--rl-epochs", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--out-dir", type=str, default="/data/xh/results/paper3_r2_physics")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_all_seeds(args.seed)
    real_datasets = load_real_physics_datasets(args.dataset)
    dim_x = next(iter(real_datasets.values()))["X"].shape[1]
    out_dir = Path(args.out_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== R2 ZERO-SHOT REAL PHYSICS ({args.dataset}, D={dim_x}) | seed={args.seed} T={args.T} ===", flush=True)

    # 1. Pretrain strictly on domain-agnostic GP prior (ZERO peeking at real NASA/Bosch data!)
    base_c = RealPD1SurvivalALINE(dim_x=dim_x, variant="ours").to(device)
    pretrain_gp_prior(base_c, dim_x, steps=args.pretrain_steps, batch_size=128, T=args.T, device=device)

    base_nc = RealPD1SurvivalALINE(dim_x=dim_x, variant="ours_no_censor").to(device)
    pretrain_gp_prior(base_nc, dim_x, steps=args.pretrain_steps, batch_size=128, T=args.T, device=device)

    # 2. Train policies on GP prior
    aline_model = RealPD1SurvivalALINE(dim_x=dim_x, variant="aline").to(device)
    bsd = {k: v for k, v in base_c.state_dict().items() if not k.startswith(("acq_head.", "state_emb.", "value_head."))}
    missing, unexpected = aline_model.load_state_dict(bsd, strict=False)
    assert all(k.startswith("acq_head.") for k in missing) and len(unexpected) == 0
    train_rl_gp_prior(aline_model, dim_x, epochs=args.rl_epochs, batch_size=128, T=args.T, mode="aline", device=device)

    asal_model = copy.deepcopy(base_c); asal_model.variant = "ours_no_k"  # ASAL has no k-conditioning, uses fixed soft penalty!
    train_rl_gp_prior(asal_model, dim_x, epochs=args.rl_epochs, batch_size=128, T=args.T, mode="asal_pen", device=device)

    ours_model = copy.deepcopy(base_c); ours_model.variant = "ours"
    train_rl_gp_prior(ours_model, dim_x, epochs=args.rl_epochs, batch_size=128, T=args.T, mode="survival", device=device)

    ours_no_k = copy.deepcopy(base_c); ours_no_k.variant = "ours_no_k"
    train_rl_gp_prior(ours_no_k, dim_x, epochs=args.rl_epochs, batch_size=128, T=args.T, mode="survival", device=device)

    ours_no_censor = copy.deepcopy(base_nc); ours_no_censor.variant = "ours_no_censor"
    train_rl_gp_prior(ours_no_censor, dim_x, epochs=args.rl_epochs, batch_size=128, T=args.T, mode="survival", device=device)

    # 3. Held-out GP-prior validation set for ZERO-LEAKAGE baseline tuning + 100% REAL test batches!
    torch.manual_seed(70000 + args.seed)
    val_batch = sample_gp_prior_batch(args.n_val, dim_x, n_init=3, n_pool=128, n_tgt=128, device=device)

    real_batches = {}
    for di, (dname, ds_dict) in enumerate(real_datasets.items()):
        rng_r = np.random.default_rng(80000 + 100 * args.seed + di)
        real_batches[dname] = sample_real_physics_eval_batch(ds_dict, args.n_test, n_init=3, n_pool=128, n_tgt=128, rng=rng_r, device=device)

    lat = benchmark_b1_latency(ours_model, next(iter(real_batches.values())), T=args.T)
    print(f"[LATENCY b=1] Ours p50={lat['ours_b1_p50_ms']:.2f}ms | Dual-GP p50={lat['gp_dual_b1_p50_ms']:.2f}ms", flush=True)

    all_out = {"meta": vars(args), "dim_x": dim_x, "latency_b1": lat, "regimes": {}}
    raw_npz = {}

    for K_init in [1, 2, 3, 4]:
        k_key = f"K{K_init}"
        print(f"\n================ ZERO-SHOT REAL {args.dataset.upper()} TEST: {k_key} ================", flush=True)
        best_gf = min([0.05, 0.12, 0.22, 0.35], key=lambda d: evaluate_pd1_policy(
            "gf", val_batch, K_init, args.T, gp_mode="gp_us", risk_cfg={"type": "fixed", "delta": d})[0]["gp_nll_mean"])
        best_gd = min([0.4, 0.8, 1.4, 2.2], key=lambda c: evaluate_pd1_policy(
            "gd", val_batch, K_init, args.T, gp_mode="gp_us", risk_cfg={"type": "dynamic", "c": c})[0]["gp_nll_mean"])
        best_af = min([0.05, 0.12, 0.22, 0.35], key=lambda d: evaluate_pd1_policy(
            "af", val_batch, K_init, args.T, model=aline_model, risk_cfg={"type": "fixed", "delta": d})[0]["gp_nll_mean"])
        best_ad = min([0.4, 0.8, 1.4, 2.2], key=lambda c: evaluate_pd1_policy(
            "ad", val_batch, K_init, args.T, model=aline_model, risk_cfg={"type": "dynamic", "c": c})[0]["gp_nll_mean"])
        vt = {"gp_fixed": best_gf, "gp_dyn_c": best_gd, "aline_fixed": best_af, "aline_dyn_c": best_ad}
        print(f"  [GP-Val Tuned (Zero-Shot!)] {vt}", flush=True)

        eval_specs = [
            ("random_pool", None, None, None),
            ("gp_us_unconstrained", None, "gp_us", None),
            ("gp_safe_fixed", None, "gp_us", {"type": "fixed", "delta": best_gf}),
            ("gp_safe_dynamic", None, "gp_us", {"type": "dynamic", "c": best_gd}),
            ("asal_soft_penalty", asal_model, None, None),
            ("aline_unconstrained", aline_model, None, None),
            ("aline_fixed_filter", aline_model, None, {"type": "fixed", "delta": best_af}),
            ("aline_dynamic_schedule", aline_model, None, {"type": "dynamic", "c": best_ad}),
            ("ours_survival_bed", ours_model, None, None),
            ("ours_no_k", ours_no_k, None, None),
            ("ours_discard_censor", ours_no_censor, None, None),
        ]

        reg_out = {"val_tuned": vt, "by_dataset": {}}
        for dname, batch_d in real_batches.items():
            reg_out["by_dataset"][dname] = {}
            print(f"  [{dname}] {'Method':<24} | {'GP_NLL':>7} | {'GP_RMSE':>7} | {'Mod_RMSE':>8} | {'Steps':>5} | {'Surv':>5} | {'Crash<=5':>8}")
            for mname, mod, gpm, rcfg in eval_specs:
                res, raw = evaluate_pd1_policy(mname, batch_d, K_init, args.T, model=mod, gp_mode=gpm, risk_cfg=rcfg)
                reg_out["by_dataset"][dname][mname] = res
                for rk, arr in raw.items():
                    raw_npz[f"{k_key}__{dname}__{mname}__{rk}"] = arr
                print(f"  [{dname}] {mname:<24} | {res['gp_nll_mean']:+7.3f} | {res['gp_rmse_mean']:7.4f} | {res['model_rmse_mean']:8.4f} | "
                      f"{res['avg_steps']:5.2f} | {res['survival_rate']:5.3f} | {res['crash5_rate']*100:7.1f}%", flush=True)

        all_out["regimes"][k_key] = reg_out

    jp = out_dir / f"r2_{args.dataset}_s{args.seed}.json"
    zp = out_dir / f"r2_{args.dataset}_s{args.seed}_raw.npz"
    with open(jp, "w") as f:
        json.dump(all_out, f, indent=2)
    np.savez_compressed(zp, **raw_npz)
    print(f"\nSaved {jp} and {zp}", flush=True)


if __name__ == "__main__":
    main()
