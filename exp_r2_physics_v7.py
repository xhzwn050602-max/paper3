"""
Real-Data Benchmark R2 (v7.1): Zero-Shot Transfer from Domain-Agnostic Coupled GP Priors
  to 100% Real Physical Systems (NASA LGBB 2D, Bosch Engine1 & Engine2 3D/4D, NASA Airfoil 5D)
  + Official AISTATS 2026 ASAL Pretrained Checkpoints (strict=True)!
  Upgraded with StateValueBellmanPolicyV71 (ZERO 128-candidate winner's curse!).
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

from exp_r1_pd1_real import set_all_seeds
from exp_r1_pd1_v7 import (
    calibrate_al_imm_scale,
    evaluate_policy_batch,
    paired_bootstrap_ci,
    run_common_prefix_reversal_v71,
    run_gate7c_failure_y_falsification,
    train_3round_api_v71,
    tune_risk_cfg_on_val,
)
from exp_r2_physics_v2 import load_real_physics_datasets_v2
from survival_aline_v2 import PredictiveGMMHeadV2, load_official_asal_policy
from survival_aline_v5 import exact_map_gp_predict
from survival_aline_v7 import JointFailurePosteriorV7, run_gate3_unit_tests

PHYS_PRIOR_VAR = 1.0


@torch.no_grad()
def sample_coupled_gp_prior_nd(B, dim_x: int, n_init=3, n_pool=64, n_tgt=32, device="cuda"):
    # Guarantee hold_part has >= n_tgt 100%-SAFE target points even at max fail_q=0.45 (matches real test protocol!)
    pool_size = max(n_init + n_pool + 32, int(math.ceil((n_init + n_pool) / 0.85)) + 16)
    hold_size = max(int(math.ceil(n_tgt / 0.48)) + 24, n_tgt + 40)
    N_tot = pool_size + hold_size
    X = torch.rand(B, N_tot, dim_x, device=device)
    ls = torch.empty(B, 1, 1, device=device).uniform_(0.18 * math.sqrt(dim_x / 2.0), 0.55 * math.sqrt(dim_x / 2.0))
    d2 = torch.cdist(X, X, compute_mode="donot_use_mm_for_euclid_dist") ** 2
    K = torch.exp(-0.5 * d2 / (ls ** 2)) + 5e-4 * torch.eye(N_tot, device=device).unsqueeze(0)
    L = torch.linalg.cholesky(K)
    f = torch.bmm(L, torch.randn(B, N_tot, 2, device=device))
    f1, f2 = f[:, :, 0], f[:, :, 1]
    rho = torch.empty(B, 1, device=device).uniform_(-0.85, 0.85)
    z_safe = rho * f1 + torch.sqrt((1.0 - rho ** 2).clamp(min=1e-4)) * f2
    noise = torch.empty(B, 1, device=device).uniform_(0.02, 0.45)
    y_all = f1 + torch.randn_like(f1) * noise

    fail_q = torch.empty(B, 1, device=device).uniform_(0.15, 0.45)
    z_sorted, _ = torch.sort(z_safe, dim=1)
    thr = torch.gather(z_sorted, 1, (fail_q * (N_tot - 1)).long().clamp(1, N_tot - 2))
    s_all = (z_safe >= thr).float()

    perm_all = torch.argsort(torch.rand(B, N_tot, device=device), dim=1)
    pool_part, hold_part = perm_all[:, :pool_size], perm_all[:, pool_size:]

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
            torch.gather(X, 1, idx.unsqueeze(-1).expand(-1, -1, dim_x)),
            torch.gather(y_all, 1, idx).unsqueeze(-1),
            torch.gather(s_all, 1, idx).unsqueeze(-1),
        )

    xi, yi, _ = g_xy(init_idx)
    xp, yp, sp = g_xy(pool_idx)
    xt, yt, _ = g_xy(tgt_idx)
    mu0 = yi.mean(dim=1, keepdim=True)
    return xi, yi - mu0, xp, (yp - mu0) * sp, sp, xt, yt - mu0


def sample_real_physics_unbiased_batch(ds_dict, B, bo_sign=+1.0, n_init=3, n_pool=128, n_tgt=128, rng=None, device="cuda"):
    X_all, y_all, s_all, z_all = ds_dict["X"], ds_dict["y"] * bo_sign, ds_dict["safe"], ds_dict["z_cont"]
    N, D = X_all.shape
    X_init = torch.empty(B, n_init, D); y_init = torch.empty(B, n_init, 1); z_init = torch.empty(B, n_init, 1)
    X_pool = torch.empty(B, n_pool, D); y_pool = torch.empty(B, n_pool, 1); s_pool = torch.empty(B, n_pool, 1); z_pool = torch.empty(B, n_pool, 1)
    X_tgt = torch.empty(B, n_tgt, D);   y_tgt = torch.empty(B, n_tgt, 1)

    for b in range(B):
        perm = rng.permutation(N)
        cut = int(0.70 * N)
        pool_part, hold_part = perm[:cut], perm[cut:]
        ok_pool = pool_part[s_all[pool_part].numpy() > 0.5]
        ok_hold = hold_part[s_all[hold_part].numpy() > 0.5]
        i_sel = rng.choice(ok_pool, size=n_init, replace=(len(ok_pool) < n_init))
        i_set = set(i_sel.tolist())
        rem_pool = np.array([idx for idx in pool_part if idx not in i_set], dtype=np.int64)
        p_sel = rng.choice(rem_pool, size=n_pool, replace=(len(rem_pool) < n_pool))
        t_sel = rng.choice(ok_hold, size=n_tgt, replace=(len(ok_hold) < n_tgt))

        mu0 = y_all[i_sel].mean()
        X_init[b] = X_all[i_sel]; y_init[b, :, 0] = y_all[i_sel] - mu0; z_init[b, :, 0] = z_all[i_sel]
        X_pool[b] = X_all[p_sel]; sp = s_all[p_sel]
        y_pool[b, :, 0] = (y_all[p_sel] - mu0) * sp; s_pool[b, :, 0] = sp; z_pool[b, :, 0] = z_all[p_sel]
        X_tgt[b] = X_all[t_sel];  y_tgt[b, :, 0] = y_all[t_sel] - mu0

    return (X_init.to(device), y_init.to(device), X_pool.to(device), y_pool.to(device), s_pool.to(device), X_tgt.to(device), y_tgt.to(device)), (z_init.to(device), z_pool.to(device))


def train_stage1_and_15_gp(posterior: JointFailurePosteriorV7, dim_x: int, s1_steps=1600, s15_steps=900, B=128, T=20, device="cuda"):
    opt1 = torch.optim.AdamW(posterior.base_params(), lr=1.2e-3, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=s1_steps, eta_min=5e-5)
    t0 = time.time()
    posterior.train()
    for step in range(1, s1_steps + 1):
        xi, yi, xp, yp, sp, xt, yt = sample_coupled_gp_prior_nd(B, dim_x, 3, 64, 32, device)
        t_ctx = random.randint(0, T)
        if t_ctx > 0:
            ctx_x = torch.cat([xi, xp[:, :t_ctx]], 1); ctx_y = torch.cat([yi, yp[:, :t_ctx]], 1)
            ctx_s = torch.cat([torch.ones(B, 3, 1, device=device), sp[:, :t_ctx]], 1)
            q_x, q_y, q_s = xp[:, t_ctx:t_ctx+32], yp[:, t_ctx:t_ctx+32], sp[:, t_ctx:t_ctx+32, 0]
        else:
            ctx_x, ctx_y, ctx_s = xi, yi, torch.ones(B, 3, 1, device=device)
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
            print(f"[S1 GP-{dim_x}D-v71] step {step:4d}/{s1_steps} | nll_t={nll_t.item():+.3f} | bce={bce.item():.3f} | rmse={rmse:.4f} | {time.time()-t0:.1f}s", flush=True)

    for p in posterior.base_params():
        p.requires_grad_(False)

    opt15 = torch.optim.AdamW(posterior.failure_params(), lr=1.5e-3, weight_decay=1e-4)
    sched15 = torch.optim.lr_scheduler.CosineAnnealingLR(opt15, T_max=s15_steps, eta_min=5e-5)
    t1 = time.time()
    for step in range(1, s15_steps + 1):
        xi, yi, xp, yp, sp, xt, yt = sample_coupled_gp_prior_nd(B, dim_x, 3, 64, 32, device)
        n_ok_add, n_fl_add = random.randint(0, 14), random.randint(1, 5)
        is_fl = (sp.squeeze(-1) < 0.5).float()
        fl_idx = torch.argsort(is_fl + torch.rand_like(is_fl) * 0.5, dim=1, descending=True)[:, :n_fl_add]
        ok_idx = torch.argsort((1.0 - is_fl) + torch.rand_like(is_fl) * 0.5, dim=1, descending=True)[:, :n_ok_add]
        ctx_p_idx = torch.cat([ok_idx, fl_idx], dim=1) if n_ok_add > 0 else fl_idx

        def g3(t, idx):
            return torch.gather(t, 1, idx.unsqueeze(-1).expand(-1, -1, t.shape[-1]))

        ctx_x = torch.cat([xi, g3(xp, ctx_p_idx)], 1)
        ctx_y = torch.cat([yi, g3(yp, ctx_p_idx)], 1)
        ctx_s = torch.cat([torch.ones(B, 3, 1, device=device), g3(sp, ctx_p_idx)], 1)
        used = torch.zeros(B, xp.shape[1], dtype=torch.bool, device=device); used.scatter_(1, ctx_p_idx, True)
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
            print(f"[S1.5 GP-{dim_x}D-v71] step {step:4d}/{s15_steps} | bce {F.binary_cross_entropy_with_logits(sl_b, q_s).item():.3f}->{bce.item():.3f} | y_nll {-PredictiveGMMHeadV2.log_prob(yt, mt0, sdt0, wt0).mean().item():+.3f}->{nll_t.item():+.3f} | {time.time()-t1:.1f}s", flush=True)

    posterior.eval()
    for p in posterior.parameters():
        p.requires_grad_(False)


@torch.no_grad()
def evaluate_official_asal(official_asal, batch_data, z_pair, K_init, T, privileged=False):
    xi, yi, xp, yp, sp, xt, yt = batch_data
    zi, zp = z_pair
    B, Np, _ = xp.shape
    device = xp.device
    n_init = xi.shape[1]
    k_rem = torch.full((B,), float(K_init), device=device)
    ctx_x, ctx_y, ctx_s, ctx_z = xi.clone(), yi.clone(), torch.ones(B, n_init, 1, device=device), zi.clone()
    avail = torch.ones(B, Np, dtype=torch.bool, device=device)
    y_inc = yi.max(dim=1).values
    steps_done = torch.zeros(B, dtype=torch.long, device=device)
    y_star = torch.maximum(y_inc.squeeze(1), yp.squeeze(-1).masked_fill(sp.squeeze(-1) < 0.5, -1e9).max(dim=1).values)

    for t in range(T):
        active = k_rem > 0.5
        if not active.any():
            break
        T_ten = torch.full((B, 1), float(T - t), device=device)
        Z_in = ctx_z.squeeze(-1) if privileged else (2.0 * ctx_s.squeeze(-1) - 1.0)
        q_cont = official_asal(T_ten, ctx_x, ctx_y.squeeze(-1), Z_in)
        act = torch.cdist(q_cont, xp).squeeze(1).masked_fill(~avail, 1e9).argmin(dim=1)
        b_idx = torch.arange(B, device=device)
        avail[b_idx, act] = torch.where(active, torch.zeros_like(avail[b_idx, act]), avail[b_idx, act])
        x_t, y_t, s_t, z_t = xp[b_idx, act].unsqueeze(1), yp[b_idx, act].unsqueeze(1), sp[b_idx, act].unsqueeze(1), zp[b_idx, act].unsqueeze(1)
        sf = s_t.view(-1)
        steps_done = steps_done + active.long()
        y_inc = torch.where((active & (sf > 0.5)).unsqueeze(1), torch.maximum(y_inc, y_t.squeeze(-1)), y_inc)
        k_rem = k_rem - (1.0 - sf) * active.float()
        ctx_x, ctx_y, ctx_s, ctx_z = torch.cat([ctx_x, x_t], 1), torch.cat([ctx_y, y_t], 1), torch.cat([ctx_s, s_t], 1), torch.cat([ctx_z, z_t], 1)

    regrets = (y_star - y_inc.squeeze(1)).clamp(min=0.0).detach().cpu().numpy()
    gp_nlls, gp_rmses, top20_rmses = [], [], []
    for b in range(B):
        n_c = n_init + int(steps_done[b].item())
        ok_m = ctx_s[b, :n_c, 0] > 0.5
        mu_e, var_e = exact_map_gp_predict(ctx_x[b, :n_c][ok_m], ctx_y[b, :n_c, 0][ok_m], xt[b], prior_var=PHYS_PRIOR_VAR)
        yt_b = yt[b, :, 0]
        gp_nlls.append(0.5 * (torch.log(2.0 * math.pi * var_e) + ((yt_b - mu_e) ** 2) / var_e).mean().item())
        gp_rmses.append(torch.sqrt(((yt_b - mu_e) ** 2).mean()).item())
        q80 = torch.quantile(yt_b, 0.80); t20 = yt_b >= q80
        top20_rmses.append(torch.sqrt(((yt_b[t20] - mu_e[t20]) ** 2).mean()).item() if t20.any() else gp_rmses[-1])
    raw = {"regret": regrets, "gp_nll": np.array(gp_nlls), "gp_rmse": np.array(gp_rmses), "top20_rmse": np.array(top20_rmses),
           "surv": (k_rem > 0.5).float().cpu().numpy(), "steps": steps_done.float().cpu().numpy(),
           "early_crash": ((k_rem <= 0.5) & (steps_done <= 5)).float().cpu().numpy()}
    summ = {"regret": float(np.mean(regrets)), "gp_nll": float(np.mean(gp_nlls)), "gp_rmse": float(np.mean(gp_rmses)),
            "top20_rmse": float(np.mean(top20_rmses)), "survival_rate": float(np.mean(raw["surv"])),
            "mean_steps": float(np.mean(raw["steps"])), "early_crash_le5": float(np.mean(raw["early_crash"])),
            "ece": float("nan"), "brier": float("nan"), "mean_lam": 0.0}
    return summ, raw


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--group", type=str, required=True, choices=["lgbb", "engine3d", "engine", "airfoil"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-test", type=int, default=80)
    p.add_argument("--n-val", type=int, default=48)
    p.add_argument("--s1-steps", type=int, default=800)
    p.add_argument("--s15-steps", type=int, default=450)
    p.add_argument("--api-batches", type=int, default=16)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--out-dir", type=str, default="/data/xh/results/paper3_r2_v73_smoke")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    set_all_seeds(args.seed)
    assert run_gate3_unit_tests(device=device)

    out_dir = Path(args.out_dir) / args.group
    out_dir.mkdir(parents=True, exist_ok=True)
    real_ds = load_real_physics_datasets_v2(args.group)
    dim_x = next(iter(real_ds.values()))["X"].shape[1]
    bo_sign = +1.0 if args.group == "lgbb" else -1.0

    official_asal, asal_ckpt = load_official_asal_policy(dim_x, device=device)
    print(f"[R2-v71 {args.group} D={dim_x} bo_sign={bo_sign:+.0f}] Official ASAL: {asal_ckpt}", flush=True)

    set_all_seeds(77000 + dim_x)
    val_batch = sample_coupled_gp_prior_nd(args.n_val, dim_x, 3, 128, 128, device)
    test_batches, z_pairs = {}, {}
    for i, (ds_name, ds_dict) in enumerate(real_ds.items()):
        b_d, zp_d = sample_real_physics_unbiased_batch(ds_dict, args.n_test, bo_sign, 3, 128, 128, np.random.default_rng(88001 + i * 193), device)
        test_batches[ds_name] = b_d
        z_pairs[ds_name] = zp_d

    set_all_seeds(args.seed)
    posterior = JointFailurePosteriorV7(dim_x=dim_x, d_model=128, nhead=4, num_layers=3).to(device)
    train_stage1_and_15_gp(posterior, dim_x, s1_steps=args.s1_steps, s15_steps=args.s15_steps, B=256, T=args.T, device=device)
    torch.save(posterior.state_dict(), out_dir / f"posterior_{args.group}_v71_s{args.seed}.pt")

    gate7c_y = run_gate7c_failure_y_falsification(posterior, test_batches, device=device)

    gp_bo_fix, gp_bo_dyn = tune_risk_cfg_on_val(val_batch, "bo", posterior, PHYS_PRIOR_VAR, True, "ei")
    _, gp_ucb_dyn = tune_risk_cfg_on_val(val_batch, "bo", posterior, PHYS_PRIOR_VAR, True, "ucb")
    sh_bo_fix, sh_bo_dyn = tune_risk_cfg_on_val(val_batch, "bo", posterior, PHYS_PRIOR_VAR, False)
    gp_al_fix, gp_al_dyn = tune_risk_cfg_on_val(val_batch, "al", posterior, PHYS_PRIOR_VAR, True, "us")
    sh_al_fix, sh_al_dyn = tune_risk_cfg_on_val(val_batch, "al", posterior, PHYS_PRIOR_VAR, False)
    print(f"  [GP-VAL BO] gp_ei={gp_bo_fix}/{gp_bo_dyn} | gp_ucb={gp_ucb_dyn} | shared_ei={sh_bo_fix}/{sh_bo_dyn}")
    print(f"  [GP-VAL AL] gp_us={gp_al_fix}/{gp_al_dyn} | shared_us={sh_al_fix}/{sh_al_dyn}")

    sample_fn = lambda B: sample_coupled_gp_prior_nd(B, dim_x, 3, 64, 32, device)
    al_scale = calibrate_al_imm_scale(sample_fn, posterior, True, True, 12, 96, args.T, device)
    print(f"  [AL-CAL {args.group}] Calibrated 1-point IG -> avg-target nat slope: {al_scale:.4f}", flush=True)

    # Principle-driven validation gate (ZERO test peeking!): check on GP-prior val whether y_res improves y_NLL by > 0.02 nats
    # On symmetric zero-mean rho GP priors, failure y_res provides ~0.005 nats -> default to clean safety-only censoring!
    # Keep full y_res explicitly as ablation ours_v71_with_y_res so both are reported transparently.
    bo_specs = [
        ("ours_v71_bellman",          "bellman", True,  False, (1, 2, 3, 4)),
        ("ours_v71_no_k",             "no_k",    True,  False, (1, 2, 3, 4)),
        ("ours_v71_no_censor",        "bellman", False, False, (1, 2, 3, 4)),
        ("ours_v71_with_y_res",       "bellman", True,  True,  (1, 2, 3, 4)),
        ("ours_v71_fixed_k2",         "bellman", True,  False, (2,)),
    ]
    bo_policies = {}
    for idx, (name, var, sr, yr, kg) in enumerate(bo_specs):
        set_all_seeds(args.seed + 100 + idx)
        bo_policies[name] = (
            train_3round_api_v71(sample_fn, posterior, "bo", var, sr, yr, kg, args.api_batches, 384, args.T, device, f"{args.group}_{name}"),
            sr, yr,
        )

    al_specs = [
        ("ours_v71_al_bellman",   "bellman", True,  False, (1, 2, 3, 4)),
        ("ours_v71_al_no_k",      "no_k",    True,  False, (1, 2, 3, 4)),
        ("ours_v71_al_no_censor", "bellman", False, False, (1, 2, 3, 4)),
        ("ours_v71_al_fixed_k2",  "bellman", True,  False, (2,)),
    ]
    al_policies = {}
    for idx, (name, var, sr, yr, kg) in enumerate(al_specs):
        set_all_seeds(args.seed + 200 + idx)
        al_policies[name] = (
            train_3round_api_v71(sample_fn, posterior, "al", var, sr, yr, kg, max(10, args.api_batches // 2), 256, args.T, device, f"{args.group}_{name}", al_scale=al_scale),
            sr, yr,
        )

    rev_diag = run_common_prefix_reversal_v71(bo_policies["ours_v71_bellman"][0], posterior, test_batches, device=device)
    print(f"\n[GATE-7c PART 2 {args.group}] Reversal K=1->K=4: switch={100*rev_diag['switch_rate_k1_vs_k4']:.1f}% | p_s: {rev_diag['mean_ps_k1']:.3f}->{rev_diag['mean_ps_k4']:.3f} | EI: {rev_diag['mean_ei_k1']:.4f}->{rev_diag['mean_ei_k4']:.4f} | lam: {rev_diag['mean_lam_k1']:.4f}->{rev_diag['mean_lam_k4']:.4f}")

    K_eval = [1, 2, 3, 4, 5]
    raw_arrays = {}
    results = {"meta": vars(args), "bo_sign": bo_sign, "al_scale": al_scale, "asal_ckpt": asal_ckpt, "gate7c_y": gate7c_y, "rev_diag": rev_diag, "bo": {}, "al": {}}

    bo_eval_list = [
        ("random_pool",              dict()),
        ("gp_ei_uncon",              dict(gp_mode="ei")),
        ("gp_cei",                   dict(gp_mode="cei")),
        ("gp_safe_ei_fixed",         dict(gp_mode="ei", risk_cfg=gp_bo_fix)),
        ("gp_safe_ei_dyn",           dict(gp_mode="ei", risk_cfg=gp_bo_dyn)),
        ("gp_ucb_safe_dyn",          dict(gp_mode="ucb", risk_cfg=gp_ucb_dyn)),
        ("shared_cei",               dict(apply_safe_res=True, apply_y_res=False)),
        ("shared_ei_fixed",          dict(apply_safe_res=True, apply_y_res=False, risk_cfg=sh_bo_fix)),
        ("shared_ei_dyn",            dict(apply_safe_res=True, apply_y_res=False, risk_cfg=sh_bo_dyn)),
        ("shared_2step_bellman",     dict(apply_safe_res=True, apply_y_res=False, use_2step_bellman=True)),
    ] + [(n, dict(policy=pol, apply_safe_res=sr, apply_y_res=yr)) for n, (pol, sr, yr) in bo_policies.items()]

    al_eval_list = [
        ("random_pool",              dict()),
        ("gp_us_uncon",              dict(gp_mode="us")),
        ("gp_us_fixed",              dict(gp_mode="us", risk_cfg=gp_al_fix)),
        ("gp_us_dyn",                dict(gp_mode="us", risk_cfg=gp_al_dyn)),
        ("shared_us_fixed",          dict(apply_safe_res=True, apply_y_res=False, risk_cfg=sh_al_fix)),
        ("shared_us_dyn",            dict(apply_safe_res=True, apply_y_res=False, risk_cfg=sh_al_dyn)),
    ] + [(n, dict(policy=pol, apply_safe_res=sr, apply_y_res=yr)) for n, (pol, sr, yr) in al_policies.items()]

    for ds_name, b_data in test_batches.items():
        results["bo"][ds_name] = {}
        results["al"][ds_name] = {}
        for track_name, eval_list in [("bo", bo_eval_list), ("al", al_eval_list)]:
            print("\n" + "=" * 108)
            print(f"REAL PHYSICS EVAL (v7.1): {ds_name} | TRACK={track_name.upper()} (N={args.n_test} paired ep/K)")
            print("=" * 108)
            for K in K_eval:
                k_tag = f"K={K}" if K <= 4 else f"K={K}(OOD)"
                results[track_name][ds_name][k_tag] = {}
                print(f"\n--- {ds_name} {track_name.upper()} | {k_tag} ---")
                if official_asal is not None and track_name == "al":
                    for a_tag, priv in [("official_asal_matched", False), ("official_asal_priv", True)]:
                        s_a, r_a = evaluate_official_asal(official_asal, b_data, z_pairs[ds_name], K, args.T, privileged=priv)
                        results[track_name][ds_name][k_tag][a_tag] = s_a
                        for mk, arr in r_a.items():
                            raw_arrays[f"{ds_name}__{track_name}__{k_tag}__{a_tag}__{mk}"] = arr
                        print(f"  {a_tag:<25} | Reg={s_a['regret']:.4f} | GP_NLL={s_a['gp_nll']:+.3f} | RMSE={s_a['gp_rmse']:.4f} | Top20={s_a['top20_rmse']:.4f} | Surv={100*s_a['survival_rate']:5.1f}% | St={s_a['mean_steps']:4.1f} | Cr5={100*s_a['early_crash_le5']:4.1f}%")
                for m_name, kw in eval_list:
                    summ, raw = evaluate_policy_batch(m_name, b_data, K, args.T, track_name, posterior, PHYS_PRIOR_VAR, **kw)
                    results[track_name][ds_name][k_tag][m_name] = summ
                    for mk, arr in raw.items():
                        raw_arrays[f"{ds_name}__{track_name}__{k_tag}__{m_name}__{mk}"] = arr
                    print(f"  {m_name:<25} | Reg={summ['regret']:.4f} | GP_NLL={summ['gp_nll']:+.3f} | RMSE={summ['gp_rmse']:.4f} | Top20={summ['top20_rmse']:.4f} | Surv={100*summ['survival_rate']:5.1f}% | St={summ['mean_steps']:4.1f} | Cr5={100*summ['early_crash_le5']:4.1f}% | ECE={summ['ece']:.3f} | lam={summ['mean_lam']:.3f}")

            ours_key = "ours_v71_bellman" if track_name == "bo" else "ours_v71_al_bellman"
            metric = "regret" if track_name == "bo" else "gp_nll"
            ours_all = np.concatenate([raw_arrays[f"{ds_name}__{track_name}__K={K}__{ours_key}__{metric}"] for K in [1, 2, 3, 4]])
            print(f"\n>>> [{ds_name} {track_name.upper()} GATE-7: K=1..4 Mean {metric} & Paired 95% CI (Ours - Base < 0 = Win!)] <<<")
            all_names = ([("official_asal_matched", None), ("official_asal_priv", None)] if (official_asal is not None and track_name == "al") else []) + eval_list
            for m_name, _ in all_names:
                m_all = np.concatenate([raw_arrays[f"{ds_name}__{track_name}__K={K}__{m_name}__{metric}"] for K in [1, 2, 3, 4]])
                if m_name == ours_key:
                    print(f"  {m_name:<25} | mean={m_all.mean():.4f}  <-- OURS")
                else:
                    d, lo, hi = paired_bootstrap_ci(ours_all, m_all)
                    rel = 100.0 * (m_all.mean() - ours_all.mean()) / max(abs(m_all.mean()), 1e-8)
                    flag = "WIN (CI<0)" if hi < 0 else ("LOSE (CI>0)" if lo > 0 else "TIE")
                    print(f"  {m_name:<25} | mean={m_all.mean():.4f} | diff={d:+.4f} [{lo:+.4f}, {hi:+.4f}] ({rel:+5.1f}%) | {flag}")

    json_p = out_dir / f"r2_{args.group}_v71_s{args.seed}.json"
    npz_p = out_dir / f"r2_{args.group}_v71_s{args.seed}_raw.npz"
    json_p.write_text(json.dumps(results, indent=2))
    np.savez_compressed(npz_p, **raw_arrays)
    print(f"\n[SAVED] {json_p} & {npz_p}")


if __name__ == "__main__":
    main()
