"""
Real-Data Benchmark R2 (v2): Zero-Shot Transfer from Domain-Agnostic GP Priors to 100% Real Physical Systems
    with Survival-ALINE v2 + Official Published ASAL (AISTATS 2026, Bosch) Pretrained Checkpoints!

Real Physical Benchmarks (100% ZERO peeking at NASA/Bosch data during training or baseline tuning!):
  - lgbb     : NASA LGBB (2D Real CFD, N=880) — exact ASAL setup + Official ASAL 2D Pretrained Checkpoint!
  - engine3d : Bosch Engine1 & Engine2 (3D Real Dyno, N=795+785) — exact ASAL Engine3D + Official ASAL 3D Pretrained Checkpoint!
  - engine   : Bosch Engine1 & Engine2 (4D Real Dyno, N=795+785) — full 4D controls!
  - airfoil  : NASA Airfoil (5D Real Wind-Tunnel, N=1,503)!

Core Algorithmic Features:
  - Survival-ALINE v2 (Pre-LN d_model=128 + Theorem-1 Monotonic Cumulative Shadow-Price Critic + Query Epistemic Std + Paired-GRPO G=4 + Frozen q_ref)
  - 100% FAIR matched-backbone upgraded baselines (ALINE, ASAL-SoftPenalty, Ours-NoShadow, Ours-NoK, Ours-DiscardCensor)
  - Official AISTATS 2026 ASAL pretrained checkpoint (strict=True) evaluated in BOTH matched censored & privileged continuous safety modes!
  - Neutral External Exact-GP Evaluator (GP_NLL, GP_RMSE) + Neutral Frozen-Oracle Evaluator + Survival / Early Crash<=5 / batch=1 Latency!
"""

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

from exp_r1_pd1_real import (
    compute_calibration,
    fast_exact_rbf_gp_predict,
    fit_rbf_safety_classifier,
    set_all_seeds,
)
from exp_r2_real_physics import sample_gp_prior_batch
from survival_aline_v2 import PredictiveGMMHeadV2, SurvivalALINEv2, load_official_asal_policy


# =============================================================================
# 1. Real Physical Datasets (returns X, y, safe, AND continuous safety z_cont for privileged ASAL!)
# =============================================================================
def load_real_physics_datasets_v2(dataset_group: str):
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
        safe = (z >= 0.0).astype(np.float32)  # Exact ASAL AISTATS'26 LGBB definition (38.5% unsafe, corr=-0.659)
        out["nasa_lgbb_2d"] = {"X": torch.tensor(X), "y": torch.tensor(y), "safe": torch.tensor(safe), "z_cont": torch.tensor(z)}
    elif dataset_group in ("engine3d", "engine"):
        x_cols = (["engine_speed", "engine_load", "air_fuel_ratio"] if dataset_group == "engine3d"
                  else ["engine_speed", "engine_load", "intake_valve_opening", "air_fuel_ratio"])
        suf = "3d" if dataset_group == "engine3d" else "4d"
        for tag, fn in [(f"bosch_engine1_{suf}", "engine1_normalized.xlsx"), (f"bosch_engine2_{suf}", "engine2_normalized.xlsx")]:
            ed = pd.read_excel(f"/data/xh/datasets/paper3_real/bosch_engine_files/{fn}", sheet_name="data", header=[0, 1], index_col=0)
            ed.columns = ed.columns.get_level_values(0)
            X = ed[x_cols].to_numpy().astype(np.float32)
            X = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-8)
            y = ed["NOx"].to_numpy().astype(np.float32)
            y = (y - y.mean()) / (y.std() + 1e-8)
            tex = ed["temperature_exhaust_manifold"].to_numpy().astype(np.float32)
            # Safe iff T_Ex <= 0.5 -> continuous safety margin z = (0.5 - tex) / std(tex) >= 0!
            z = (0.5 - tex) / (tex.std() + 1e-8)
            safe = (tex <= 0.5).astype(np.float32)
            out[tag] = {"X": torch.tensor(X), "y": torch.tensor(y), "safe": torch.tensor(safe), "z_cont": torch.tensor(z)}
    elif dataset_group == "airfoil":
        af = np.loadtxt("/data/xh/datasets/paper3_real/airfoil_self_noise.dat").astype(np.float32)
        X = af[:, :5]
        X = (X - X.min(0)) / (X.max(0) - X.min(0) + 1e-8)
        y_raw = af[:, 5]
        y = (y_raw - y_raw.mean()) / (y_raw.std() + 1e-8)
        z = (130.0 - y_raw) / (y_raw.std() + 1e-8)
        safe = (y_raw <= 130.0).astype(np.float32)
        out["nasa_airfoil_5d"] = {"X": torch.tensor(X), "y": torch.tensor(y), "safe": torch.tensor(safe), "z_cont": torch.tensor(z)}
    else:
        raise ValueError(f"Unknown dataset_group={dataset_group}")
    return out


def sample_real_physics_batch_v2(ds_dict, B, n_init=3, n_pool=128, n_tgt=128, rng=None, device="cuda"):
    X_all, y_all, s_all, z_all = ds_dict["X"], ds_dict["y"], ds_dict["safe"], ds_dict["z_cont"]
    dim_x = X_all.shape[1]
    ok_idx = torch.where(s_all > 0.5)[0].numpy()
    div_idx = torch.where(s_all < 0.5)[0].numpy()

    X_init = torch.empty(B, n_init, dim_x)
    y_init = torch.empty(B, n_init, 1)
    z_init = torch.empty(B, n_init, 1)
    X_pool = torch.empty(B, n_pool, dim_x)
    y_pool = torch.empty(B, n_pool, 1)
    s_pool = torch.empty(B, n_pool, 1)
    z_pool = torch.empty(B, n_pool, 1)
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
        z_init[b, :, 0] = z_all[i_sel]
        X_pool[b] = X_all[p_sel]
        sp = s_all[p_sel]
        y_pool[b, :, 0] = (y_all[p_sel] - mu0) * sp
        s_pool[b, :, 0] = sp
        z_pool[b, :, 0] = z_all[p_sel]
        X_tgt[b] = X_all[t_sel]
        y_tgt[b, :, 0] = y_all[t_sel] - mu0

    return (
        X_init.to(device), y_init.to(device),
        X_pool.to(device), y_pool.to(device), s_pool.to(device),
        X_tgt.to(device), y_tgt.to(device),
        z_init.to(device), z_pool.to(device),
    )


# =============================================================================
# 2. Stage-1 & Stage-2 (Paired-GRPO G=4 + Frozen q_ref) on Pure GP Priors!
# =============================================================================
def pretrain_v2_gp_prior(model: SurvivalALINEv2, dim_x: int, steps=2000, batch_size=128, T=20, device="cuda"):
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
        nll = -PredictiveGMMHeadV2.log_prob(yt, m, sd, w).mean()
        bce = F.binary_cross_entropy_with_logits(safe_logits, q_s)
        loss = nll + 2.0 * bce
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.backbone_params(), 2.0); opt.step(); sched.step()
        if step == 1 or step % max(1, steps // 4) == 0:
            rmse = torch.sqrt(((PredictiveGMMHeadV2.pred_mean(m, w) - yt.squeeze(-1)) ** 2).mean()).item()
            print(f"[STAGE-1 v2 GP-{dim_x}D {model.variant:<14}] step {step:4d}/{steps} | nll={nll.item():+.3f} | bce={bce.item():.3f} | rmse={rmse:.4f} | {time.time()-t0:.1f}s", flush=True)


def train_rl_v2_gp_prior(
    model: SurvivalALINEv2,
    q_ref: SurvivalALINEv2,
    dim_x: int,
    epochs=800,
    n_tasks=64,
    group_size=4,
    T=20,
    mode="survival",
    asal_lam=0.35,
    device="cuda",
):
    q_ref.eval()
    for p in q_ref.parameters():
        p.requires_grad_(False)

    param_groups = [{"params": model.backbone_params(), "lr": 1.5e-4, "weight_decay": 1e-4}]
    if model.is_conditioned:
        pol_other = [p for p in model.policy_params() if p is not model.log_shadow_scale]
        param_groups.append({"params": pol_other, "lr": 1.5e-3, "weight_decay": 1e-4})
        param_groups.append({"params": [model.log_shadow_scale], "lr": 1.5e-2, "weight_decay": 0.0})
    else:
        param_groups.append({"params": model.policy_params(), "lr": 1.5e-3, "weight_decay": 1e-4})

    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=5e-5)
    t0 = time.time()
    B = n_tasks * group_size
    b_idx = torch.arange(B, device=device)

    for ep in range(1, epochs + 1):
        xi0, yi0, xp0, yp0, sp0, xt0, yt0, _ = sample_gp_prior_batch(n_tasks, dim_x, n_init=3, n_pool=64, n_tgt=32, device=device)
        xi = xi0.repeat_interleave(group_size, dim=0)
        yi = yi0.repeat_interleave(group_size, dim=0)
        xp = xp0.repeat_interleave(group_size, dim=0)
        yp = yp0.repeat_interleave(group_size, dim=0)
        sp = sp0.repeat_interleave(group_size, dim=0)
        xt = xt0.repeat_interleave(group_size, dim=0)
        yt = yt0.repeat_interleave(group_size, dim=0)

        if mode in ("aline", "asal_pen"):
            k_init0 = torch.full((n_tasks,), float(T + 5), device=device)
        else:
            k_choices = torch.tensor([1.0, 2.0, 3.0], device=device)
            k_init0 = k_choices[torch.randint(0, 3, (n_tasks,), device=device)]
        k_rem = k_init0.repeat_interleave(group_size, dim=0)

        ctx_x, ctx_y = xi, yi
        ctx_s = torch.ones(B, 3, 1, device=device)
        avail = torch.ones(B, xp.shape[1], dtype=torch.bool, device=device)

        log_probs_list, ent_list, vals_list, rewards_list, active_list, bce_losses = [], [], [], [], [], []
        with torch.no_grad():
            _, (m0, sd0, w0) = q_ref.forward_predict(ctx_x, ctx_y, ctx_s, xp[:, :1, :], xt)
            prev_logq = PredictiveGMMHeadV2.log_prob(yt, m0, sd0, w0).mean(dim=-1)
        ent_coef = 0.001 + 0.014 * max(0.0, 1.0 - ep / (0.75 * epochs))

        for t in range(T):
            active = k_rem > 0.5
            active_f = active.float()
            active_list.append(active_f)
            h_rem = torch.full((B,), float(T - t), device=device)

            acq_logits, safe_logits, _, val, _ = model(ctx_x, ctx_y, ctx_s, xp, xt, k_rem, h_rem, avail)
            dist = Categorical(logits=acq_logits)
            act = dist.sample()
            log_probs_list.append(dist.log_prob(act))
            ent_list.append(dist.entropy())
            vals_list.append(val if val is not None else torch.zeros(B, device=device))

            avail = avail.clone()
            avail[b_idx, act] = False
            x_t = xp[b_idx, act].unsqueeze(1)
            y_t = yp[b_idx, act].unsqueeze(1)
            s_t = sp[b_idx, act].unsqueeze(1)
            s_flat = s_t.view(-1)

            bce_step = F.binary_cross_entropy_with_logits(safe_logits[b_idx, act], s_flat, reduction="none")
            bce_losses.append((bce_step * active_f).sum() / active_f.sum().clamp(min=1.0))

            ctx_x = torch.cat([ctx_x, x_t], dim=1)
            ctx_y = torch.cat([ctx_y, y_t], dim=1)
            ctx_s = torch.cat([ctx_s, s_t], dim=1)

            with torch.no_grad():
                _, (mc, sdc, wc) = q_ref.forward_predict(ctx_x, ctx_y, ctx_s, xp[:, :1, :], xt)
                logq_cur = PredictiveGMMHeadV2.log_prob(yt, mc, sdc, wc).mean(dim=-1)
                r_step = (logq_cur - prev_logq) * active_f
                if mode == "asal_pen":
                    r_step = r_step - asal_lam * (1.0 - s_flat) * active_f
                prev_logq = torch.where(active, logq_cur, prev_logq)
            rewards_list.append(r_step)
            k_rem = torch.where(active, k_rem - (1.0 - s_flat), k_rem)

        R_stack = torch.stack(rewards_list, dim=1)
        A_stack = torch.stack(active_list, dim=1)
        LP_stack = torch.stack(log_probs_list, dim=1)
        ENT_stack = torch.stack(ent_list, dim=1)
        V_stack = torch.stack(vals_list, dim=1)

        G = torch.flip(torch.cumsum(torch.flip(R_stack, dims=[1]), dim=1), dims=[1])
        n_act = A_stack.sum().clamp(min=1.0)
        G_grp = G.view(n_tasks, group_size, T)
        grp_mean = G_grp.mean(dim=1, keepdim=True)
        adv_grpo = (G_grp - grp_mean).view(B, T)

        if model.is_conditioned:
            adv = (0.5 * adv_grpo + 0.5 * (G - V_stack.detach())) * A_stack
            v_loss = F.smooth_l1_loss(V_stack * A_stack, G.detach() * A_stack, reduction="sum") / n_act
        else:
            adv = adv_grpo * A_stack
            v_loss = torch.tensor(0.0, device=device)

        adv_m = adv.sum() / n_act
        adv_s = torch.sqrt(((adv - adv_m * A_stack) ** 2).sum() / n_act + 1e-6)
        adv_norm = (adv - adv_m * A_stack) / adv_s

        pg_loss = -(LP_stack * adv_norm.detach() * A_stack).sum() / n_act
        ent_bonus = (ENT_stack * A_stack).sum() / n_act
        loss = pg_loss - ent_coef * ent_bonus + 1.0 * v_loss + 1.5 * torch.stack(bce_losses).mean()

        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0); opt.step(); sched.step()

        if ep == 1 or ep % max(1, epochs // 5) == 0:
            alpha_v = F.softplus(model.log_shadow_scale).item() if model.is_conditioned else 0.0
            print(f"[RL-v2 GP-{dim_x}D {mode:<8}/{model.variant:<14}] ep {ep:4d}/{epochs} | gain={R_stack.sum(dim=1).mean().item():+.3f} | st={A_stack.sum(dim=1).mean().item():5.2f} | surv={(k_rem>0.5).float().mean().item()*100:4.1f}% | vL={v_loss.item():.3f} | a={alpha_v:.2f} | {time.time()-t0:.1f}s", flush=True)


# =============================================================================
# 3. Unified Neutral Evaluation (supports Official ASAL Pretrained Checkpoints too!)
# =============================================================================
@torch.no_grad()
def evaluate_physics_v2(
    method_name: str,
    batch_data,
    K_init: int,
    T: int,
    q_ref_eval: SurvivalALINEv2,
    model: SurvivalALINEv2 = None,
    gp_mode: str = None,
    risk_cfg: dict = None,
    official_asal=None,
    asal_privileged: bool = False,
):
    xi, yi, xp, yp, sp, xt, yt, zi, zp = batch_data
    B, Np, _ = xp.shape
    device = xp.device
    n_init = xi.shape[1]

    k_rem = torch.full((B,), float(K_init), device=device)
    ctx_x, ctx_y = xi.clone(), yi.clone()
    ctx_s = torch.ones(B, n_init, 1, device=device)
    ctx_z_priv = zi.clone()
    avail = torch.ones(B, Np, dtype=torch.bool, device=device)
    steps_done = torch.zeros(B, dtype=torch.long, device=device)

    pred_safe_all, actual_safe_all, dv_trace = [], [], []
    final_qref_nll = torch.zeros(B, device=device)
    final_qref_rmse = torch.zeros(B, device=device)

    for t in range(T):
        active = k_rem > 0.5
        if not active.any():
            break
        rem_h = T - t
        p_safe_sel = None

        if method_name == "random_pool":
            act = torch.rand(B, Np, device=device).masked_fill(~avail, -1e9).argmax(dim=1)
        elif official_asal is not None:
            # Official AISTATS 2026 ASAL pretrained policy (nearest available pool projection, exact alef protocol!)
            T_ten = torch.full((B, 1), float(rem_h), device=device)
            Z_in = ctx_z_priv.squeeze(-1) if asal_privileged else (2.0 * ctx_s.squeeze(-1) - 1.0)
            q_cont = official_asal(T_ten, ctx_x, ctx_y.squeeze(-1), Z_in)  # (B, 1, D)
            dists = torch.cdist(q_cont, xp).squeeze(1)  # (B, Np)
            act = dists.masked_fill(~avail, 1e9).argmin(dim=1)
        elif gp_mode is not None:
            act = torch.zeros(B, dtype=torch.long, device=device)
            p_safe_sel = torch.ones(B, device=device)
            for b in range(B):
                if not active[b]:
                    continue
                ok_m = ctx_s[b, :, 0] > 0.5
                _, var_c = fast_exact_rbf_gp_predict(ctx_x[b, ok_m], ctx_y[b, ok_m, 0], xp[b])
                p_safe_b = fit_rbf_safety_classifier(ctx_x[b], ctx_s[b, :, 0], xp[b])
                pf_b = 1.0 - p_safe_b
                if risk_cfg is not None:
                    cap = risk_cfg["delta"] if risk_cfg["type"] == "fixed" else (
                        1.0 if rem_h == 1 else max(0.01, min(1.0, risk_cfg["c"] * float(k_rem[b].item()) / float(rem_h)))
                    )
                    ok = avail[b] & (pf_b <= cap)
                    a_b = var_c.masked_fill(~ok, -1e9).argmax() if ok.any() else pf_b.masked_fill(~avail[b], 1e9).argmin()
                else:
                    a_b = var_c.masked_fill(~avail[b], -1e9).argmax()
                act[b] = a_b
                p_safe_sel[b] = p_safe_b[a_b]
        else:
            h_rem = torch.full((B,), float(rem_h), device=device)
            acq_logits, safe_logits, _, _, dv = model(ctx_x, ctx_y, ctx_s, xp, xt, k_rem, h_rem, avail)
            if dv is not None and active.any():
                dv_trace.append(dv[active].mean().item())
            p_safe = torch.sigmoid(safe_logits)
            pf_bar = 1.0 - p_safe
            if risk_cfg is not None:
                if risk_cfg["type"] == "fixed":
                    cap = torch.full((B, 1), risk_cfg["delta"], device=device)
                else:
                    cap = torch.ones((B, 1), device=device) if rem_h == 1 else (risk_cfg["c"] * k_rem.unsqueeze(1) / float(rem_h)).clamp(0.01, 1.0)
                ok = avail & (pf_bar <= cap)
                has_ok = ok.any(dim=1)
                act = torch.where(has_ok, acq_logits.masked_fill(~ok, -1e9).argmax(dim=1), pf_bar.masked_fill(~avail, 1e9).argmin(dim=1))
            else:
                act = acq_logits.argmax(dim=1)
            p_safe_sel = p_safe[torch.arange(B, device=device), act]

        b_idx = torch.arange(B, device=device)
        avail[active, act[active]] = False
        x_t = xp[b_idx, act].unsqueeze(1)
        y_t = yp[b_idx, act].unsqueeze(1)
        s_t = sp[b_idx, act].unsqueeze(1)
        z_t = zp[b_idx, act].unsqueeze(1)

        if p_safe_sel is not None:
            pred_safe_all.append(p_safe_sel[active].cpu().numpy())
            actual_safe_all.append(s_t.view(-1)[active].cpu().numpy())

        ctx_x = torch.cat([ctx_x, x_t], dim=1)
        ctx_y = torch.cat([ctx_y, y_t], dim=1)
        ctx_s = torch.cat([ctx_s, s_t], dim=1)
        ctx_z_priv = torch.cat([ctx_z_priv, z_t], dim=1)
        steps_done = steps_done + active.long()
        k_rem = torch.where(active, k_rem - (1.0 - s_t.view(-1)), k_rem)

        _, (mt, sdt, wt) = q_ref_eval.forward_predict(ctx_x, ctx_y, ctx_s, xp[:, :1, :], xt)
        qnll = -PredictiveGMMHeadV2.log_prob(yt, mt, sdt, wt).mean(dim=-1)
        qrmse = torch.sqrt(((PredictiveGMMHeadV2.pred_mean(mt, wt) - yt.squeeze(-1)) ** 2).mean(dim=-1))
        final_qref_nll = torch.where(active, qnll, final_qref_nll)
        final_qref_rmse = torch.where(active, qrmse, final_qref_rmse)

    gp_rmse = torch.empty(B, device=device)
    gp_nll = torch.empty(B, device=device)
    for b in range(B):
        L_b = n_init + int(steps_done[b].item())
        ok_m = ctx_s[b, :L_b, 0] > 0.5
        mu_p, var_p = fast_exact_rbf_gp_predict(ctx_x[b, :L_b][ok_m], ctx_y[b, :L_b, 0][ok_m], xt[b])
        yt_b = yt[b, :, 0]
        gp_rmse[b] = torch.sqrt(((mu_p - yt_b) ** 2).mean())
        gp_nll[b] = (0.5 * torch.log(2 * math.pi * var_p) + 0.5 * ((yt_b - mu_p) ** 2) / var_p).mean()

    surv = (k_rem > 0.5).float()
    crash5 = ((k_rem <= 0.5) & (steps_done <= 5)).float()
    res = {
        "gp_nll_mean": float(gp_nll.mean().item()),
        "gp_rmse_mean": float(gp_rmse.mean().item()),
        "qref_nll_mean": float(final_qref_nll.mean().item()),
        "qref_rmse_mean": float(final_qref_rmse.mean().item()),
        "avg_steps": float(steps_done.float().mean().item()),
        "survival_rate": float(surv.mean().item()),
        "crash5_rate": float(crash5.mean().item()),
        "mean_shadow_price": float(np.mean(dv_trace)) if dv_trace else 0.0,
        "calibration": compute_calibration(pred_safe_all, actual_safe_all),
    }
    raw = {
        "gp_nll": gp_nll.cpu().numpy(),
        "gp_rmse": gp_rmse.cpu().numpy(),
        "qref_nll": final_qref_nll.cpu().numpy(),
        "qref_rmse": final_qref_rmse.cpu().numpy(),
        "steps": steps_done.cpu().numpy(),
        "surv": surv.cpu().numpy(),
        "crash5": crash5.cpu().numpy(),
    }
    return res, raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["lgbb", "engine3d", "engine", "airfoil"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pretrain-steps", type=int, default=2000)
    ap.add_argument("--rl-epochs", type=int, default=800)
    ap.add_argument("--n-tasks", type=int, default=64)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--n-test", type=int, default=150)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--out-dir", type=str, default="/data/xh/results/paper3_r2_physics_v2")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_all_seeds(args.seed)
    real_datasets = load_real_physics_datasets_v2(args.dataset)
    dim_x = next(iter(real_datasets.values()))["X"].shape[1]
    out_dir = Path(args.out_dir) / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"=== R2 ZERO-SHOT REAL PHYSICS v2 ({args.dataset}, D={dim_x}) | seed={args.seed} T={args.T} ===", flush=True)

    # Load Official AISTATS 2026 ASAL pretrained checkpoint if D in {2, 3}!
    official_asal, asal_ckpt_name = load_official_asal_policy(dim_x, device=device)
    if official_asal is not None:
        print(f"  [OFFICIAL AISTATS'26 ASAL LOADED STRICT=TRUE] {asal_ckpt_name}", flush=True)

    # 1. Stage-1 Supervised Pretraining on Pure Domain-Agnostic GP Priors (ZERO peeking at NASA/Bosch!)
    base_c = SurvivalALINEv2(dim_x=dim_x, d_model=128, n_head=4, d_ff=256, num_layers=4, variant="ours", T=args.T).to(device)
    pretrain_v2_gp_prior(base_c, dim_x, steps=args.pretrain_steps, batch_size=128, T=args.T, device=device)

    base_nc = SurvivalALINEv2(dim_x=dim_x, d_model=128, n_head=4, d_ff=256, num_layers=4, variant="ours_no_censor", T=args.T).to(device)
    pretrain_v2_gp_prior(base_nc, dim_x, steps=args.pretrain_steps, batch_size=128, T=args.T, device=device)

    q_ref = copy.deepcopy(base_c).eval()
    q_ref_nc = copy.deepcopy(base_nc).eval()

    def clone_from_base(src: SurvivalALINEv2, target_variant: str) -> SurvivalALINEv2:
        m = SurvivalALINEv2(dim_x=dim_x, d_model=128, n_head=4, d_ff=256, num_layers=4, variant=target_variant, T=args.T).to(device)
        bb_prefixes = ("x_emb.", "y_emb.", "censored_emb.", "prior_ctx_token", "encoder.", "final_norm.", "pred_head.", "safety_head.")
        bb_sd = {k: v for k, v in src.state_dict().items() if k.startswith(bb_prefixes)}
        missing, unexpected = m.load_state_dict(bb_sd, strict=False)
        assert len(unexpected) == 0 and all(not k.startswith(bb_prefixes) for k in missing)
        return m

    # 2. Stage-2 Paired-GRPO RL on Pure GP Priors (100% FAIR matched backbone!)
    aline_m = clone_from_base(base_c, "aline")
    train_rl_v2_gp_prior(aline_m, q_ref, dim_x, epochs=args.rl_epochs, n_tasks=args.n_tasks, group_size=args.group_size, T=args.T, mode="aline", device=device)

    asal_m = clone_from_base(base_c, "asal_pen")
    train_rl_v2_gp_prior(asal_m, q_ref, dim_x, epochs=args.rl_epochs, n_tasks=args.n_tasks, group_size=args.group_size, T=args.T, mode="asal_pen", asal_lam=0.35, device=device)

    ours_v2 = clone_from_base(base_c, "ours")
    train_rl_v2_gp_prior(ours_v2, q_ref, dim_x, epochs=args.rl_epochs, n_tasks=args.n_tasks, group_size=args.group_size, T=args.T, mode="survival", device=device)

    ours_no_shadow = clone_from_base(base_c, "ours_no_shadow")
    train_rl_v2_gp_prior(ours_no_shadow, q_ref, dim_x, epochs=args.rl_epochs, n_tasks=args.n_tasks, group_size=args.group_size, T=args.T, mode="survival", device=device)

    ours_no_k = clone_from_base(base_c, "ours_no_k")
    train_rl_v2_gp_prior(ours_no_k, q_ref, dim_x, epochs=args.rl_epochs, n_tasks=args.n_tasks, group_size=args.group_size, T=args.T, mode="survival", device=device)

    ours_no_censor = clone_from_base(base_nc, "ours_no_censor")
    train_rl_v2_gp_prior(ours_no_censor, q_ref_nc, dim_x, epochs=args.rl_epochs, n_tasks=args.n_tasks, group_size=args.group_size, T=args.T, mode="survival", device=device)

    # 3. Held-out GP Validation Batch (ZERO-LEAKAGE baseline tuning!) + 100% REAL Physics Test Batches!
    torch.manual_seed(70000 + args.seed)
    vxi, vyi, vxp, vyp, vsp, vxt, vyt, _ = sample_gp_prior_batch(args.n_val, dim_x, n_init=3, n_pool=128, n_tgt=128, device=device)
    val_batch = (vxi, vyi, vxp, vyp, vsp, vxt, vyt, torch.ones_like(vyi), 2.0 * vsp - 1.0)

    real_batches = {}
    for di, (dname, ds_dict) in enumerate(real_datasets.items()):
        rng_r = np.random.default_rng(80000 + 100 * args.seed + di)
        real_batches[dname] = sample_real_physics_batch_v2(ds_dict, args.n_test, n_init=3, n_pool=128, n_tgt=128, rng=rng_r, device=device)

    all_out = {"meta": vars(args), "dim_x": dim_x, "asal_official_ckpt": asal_ckpt_name, "regimes": {}}
    raw_npz = {}

    for K_init in [1, 2, 3, 4]:
        k_key = f"K{K_init}"
        print(f"\n================ ZERO-SHOT REAL {args.dataset.upper()} v2 TEST: {k_key} ================", flush=True)
        best_gf = min([0.05, 0.12, 0.22, 0.35], key=lambda d: evaluate_physics_v2(
            "gf", val_batch, K_init, args.T, q_ref, gp_mode="gp_us", risk_cfg={"type": "fixed", "delta": d})[0]["gp_nll_mean"])
        best_gd = min([0.4, 0.8, 1.4, 2.2], key=lambda c: evaluate_physics_v2(
            "gd", val_batch, K_init, args.T, q_ref, gp_mode="gp_us", risk_cfg={"type": "dynamic", "c": c})[0]["gp_nll_mean"])
        best_af = min([0.05, 0.12, 0.22, 0.35], key=lambda d: evaluate_physics_v2(
            "af", val_batch, K_init, args.T, q_ref, model=aline_m, risk_cfg={"type": "fixed", "delta": d})[0]["gp_nll_mean"])
        best_ad = min([0.4, 0.8, 1.4, 2.2], key=lambda c: evaluate_physics_v2(
            "ad", val_batch, K_init, args.T, q_ref, model=aline_m, risk_cfg={"type": "dynamic", "c": c})[0]["gp_nll_mean"])
        vt = {"gp_fixed": best_gf, "gp_dyn_c": best_gd, "aline_fixed": best_af, "aline_dyn_c": best_ad}
        print(f"  [GP-Val Tuned (Zero-Shot!)] {vt}", flush=True)

        eval_specs = [
            ("random_pool", None, None, None, None, False),
            ("gp_us_unconstrained", None, "gp_us", None, None, False),
            ("gp_safe_fixed", None, "gp_us", {"type": "fixed", "delta": best_gf}, None, False),
            ("gp_safe_dynamic", None, "gp_us", {"type": "dynamic", "c": best_gd}, None, False),
        ]
        if official_asal is not None:
            eval_specs.append(("asal_official_censored", None, None, None, official_asal, False))
            eval_specs.append(("asal_official_privileged", None, None, None, official_asal, True))
        eval_specs += [
            ("asal_soft_penalty", asal_m, None, None, None, False),
            ("aline_unconstrained", aline_m, None, None, None, False),
            ("aline_fixed_filter", aline_m, None, {"type": "fixed", "delta": best_af}, None, False),
            ("aline_dynamic_schedule", aline_m, None, {"type": "dynamic", "c": best_ad}, None, False),
            ("ours_v2_shadow", ours_v2, None, None, None, False),
            ("ours_no_shadow", ours_no_shadow, None, None, None, False),
            ("ours_no_k", ours_no_k, None, None, None, False),
            ("ours_discard_censor", ours_no_censor, None, None, None, False),
        ]

        reg_out = {"val_tuned": vt, "by_dataset": {}}
        for dname, batch_d in real_batches.items():
            reg_out["by_dataset"][dname] = {}
            print(f"  [{dname}] {'Method':<24} | {'GP_NLL':>7} | {'GP_RMSE':>7} | {'qRefNLL':>7} | {'Steps':>5} | {'Surv':>5} | {'Crash<=5':>8} | {'dV':>5}")
            for mname, mod, gpm, rcfg, oasal, apriv in eval_specs:
                res, raw = evaluate_physics_v2(mname, batch_d, K_init, args.T, q_ref, model=mod, gp_mode=gpm, risk_cfg=rcfg, official_asal=oasal, asal_privileged=apriv)
                reg_out["by_dataset"][dname][mname] = res
                for rk, arr in raw.items():
                    raw_npz[f"{k_key}__{dname}__{mname}__{rk}"] = arr
                print(f"  [{dname}] {mname:<24} | {res['gp_nll_mean']:+7.3f} | {res['gp_rmse_mean']:7.4f} | {res['qref_nll_mean']:+7.3f} | "
                      f"{res['avg_steps']:5.2f} | {res['survival_rate']:5.3f} | {res['crash5_rate']*100:7.1f}% | {res['mean_shadow_price']:5.2f}", flush=True)

        all_out["regimes"][k_key] = reg_out

    jp = out_dir / f"r2_{args.dataset}_v2_s{args.seed}.json"
    zp = out_dir / f"r2_{args.dataset}_v2_s{args.seed}_raw.npz"
    with open(jp, "w") as f:
        json.dump(all_out, f, indent=2)
    np.savez_compressed(zp, **raw_npz)
    print(f"\nSaved {jp} and {zp}", flush=True)


if __name__ == "__main__":
    main()
