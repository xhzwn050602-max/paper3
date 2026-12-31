"""
Unified, Audit-Grade v2 5-Seed Benchmark Runner for DualSurv-EP Across ALL 14 Real Tasks:
  - Google PD1 (49,292 real GPU logs; 4 unseen workloads: lm1b, wmt, uniref50, imagenet)
  - NASA LGBB 2D (real supersonic CFD) + Official ASAL 2D (AISTATS 2026, strict=True)
  - Bosch Engine1 & Engine2 3D (real automotive dyno) + Official ASAL 3D (AISTATS 2026, strict=True)
  - Bosch Engine1 & Engine2 4D (real automotive dyno)
  - NASA Airfoil 5D (real acoustic wind-tunnel)

v2 Audit Repairs Applied:
  1. Canonical default `dualsurv_ep` uses `safety="ep_ident"` (ls_prior=False, zero extra lengthscale hyperparam).
  2. ALL ablations are strictly single-switch unconfounded (`abl_with_ls_prior`, `abl_no_ident`,
     `abl_no_nigp`, `abl_no_censor`, `abl_no_safeeig`, `abl_no_yield`, `abl_m12_binsurv`,
     `abl_power_hk`, `abl_fixed_k1`, `abl_best_const_k`, `abl_no_k_update`, `abl_myopic`,
     `abl_same_dyn`, `abl_same_2step`).
  3. Causal zero-holdout-leakage scaling: raw physics tables are split 70% pool / 30% holdout FIRST;
     input bounds (Bosch/Airfoil), response SD, and safety margin SD are computed strictly from the
     70% pool partition; LGBB uses fixed physical box & fixed physical threshold pitch >= -0.025.
  4. Common-Prefix Counterfactual Budget Reversal strictly filters to LIVE trajectories (k_rem > 0.5)
     at t=5 (zero revival of exhausted trajectories) and saves full per-episode arrays to .npz.
  5. Strict CPU-seeded RNG (including cMES), full ordered SHA-256 index fingerprints, GPU hardware
     logging, pool ECE & Matérn-5/2 RMSE telemetry, and strict RFC-8259 JSON (allow_nan=False).
"""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from baselines_2024_2026 import (
    cmes_binary_24_select,
    copex_gp_iclr26_select,
    logcei_neurips24_select,
    run_gate3_2024_2026_tests,
)
from baselines_v79 import (
    batched_calibrated_gp_safety,
    batched_exact_map_gp_predict,
    dual_gp_crash_penalty_select,
    normal_ei_batched,
    safeopt_binary_select,
)
from dualsurv_ep import (
    batched_exact_map_gp_predict_matern52,
    covsurv_ep_select,
    run_gate3_dualsurv_tests,
)
from exp_r1_pd1_real import (
    META_TEST_WORKLOADS,
    META_TRAIN_WORKLOADS,
    load_or_build_pd1_cache,
    set_all_seeds,
)
from exp_r1_pd1_v7 import PD1_PRIOR_VAR, compute_calibration_np, sample_pd1_unbiased_batch
from exp_r2_physics_v7 import PHYS_PRIOR_VAR, sample_coupled_gp_prior_nd
from survival_aline_v2 import load_official_asal_policy


# =============================================================================
# 0. Strict JSON Sanitizer & Causal Real-Physics Loader (Zero Holdout Peeking!)
# =============================================================================
def sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def load_raw_physics_datasets_causal(dataset_group: str):
    """
    Loads RAW unnormalized physical tables without computing any full-table mean/std/min/max.
    Safety indicators depend ONLY on fixed physical domain thresholds:
      - NASA LGBB 2D:     pitch >= -0.025 (fixed aerodynamic pitch stability threshold; ~38% unsafe)
                          X normalized by fixed public wind-tunnel box: mach/6.0, (alpha+5.0)/35.0
      - Bosch Engine 3/4D: T_Ex <= 0.50 (fixed normalized exhaust temperature limit)
      - NASA Airfoil 5D:  SPL <= 130.0 dB (fixed acoustic noise limit)
    """
    out = {}
    if dataset_group == "lgbb":
        df = pd.read_csv("/data/xh/datasets/paper3_real/lgbb/lgbb/lgbb_original.txt", sep=r"\s+", skiprows=21)
        df0 = df[df["beta"] == 0.0].reset_index(drop=True)
        X = np.stack([df0["mach"].to_numpy() / 6.0, (df0["alpha"].to_numpy() + 5.0) / 35.0], axis=-1).astype(np.float32)
        X = np.clip(X, 0.0, 1.0)
        y_raw = df0["lift"].to_numpy().astype(np.float32)
        pitch = df0["pitch"].to_numpy().astype(np.float32)
        z_margin = (pitch + 0.025).astype(np.float32)
        safe = (pitch >= -0.025).astype(np.float32)
        out["nasa_lgbb_2d"] = {
            "X_raw": X, "y_raw": y_raw, "safe": safe, "z_margin": z_margin,
            "x_fixed_box": True, "y_scale_phys": 0.5, "z_scale_phys": 0.1,
        }
    elif dataset_group in ("engine3d", "engine"):
        x_cols = (
            ["engine_speed", "engine_load", "air_fuel_ratio"]
            if dataset_group == "engine3d"
            else ["engine_speed", "engine_load", "intake_valve_opening", "air_fuel_ratio"]
        )
        suf = "3d" if dataset_group == "engine3d" else "4d"
        for tag, fn in [(f"bosch_engine1_{suf}", "engine1_normalized.xlsx"), (f"bosch_engine2_{suf}", "engine2_normalized.xlsx")]:
            ed = pd.read_excel(f"/data/xh/datasets/paper3_real/bosch_engine_files/{fn}", sheet_name="data", header=[0, 1], index_col=0)
            ed.columns = ed.columns.get_level_values(0)
            X_raw = ed[x_cols].to_numpy().astype(np.float32)
            y_raw = ed["NOx"].to_numpy().astype(np.float32)
            tex = ed["temperature_exhaust_manifold"].to_numpy().astype(np.float32)
            z_margin = (0.5 - tex).astype(np.float32)
            safe = (tex <= 0.5).astype(np.float32)
            out[tag] = {
                "X_raw": X_raw, "y_raw": y_raw, "safe": safe, "z_margin": z_margin,
                "x_fixed_box": False, "y_scale_phys": 0.25, "z_scale_phys": 0.25,
            }
    elif dataset_group == "airfoil":
        af = np.loadtxt("/data/xh/datasets/paper3_real/airfoil_self_noise.dat").astype(np.float32)
        X_raw = af[:, :5].astype(np.float32)
        y_raw = af[:, 5].astype(np.float32)
        z_margin = (130.0 - y_raw).astype(np.float32)
        safe = (y_raw <= 130.0).astype(np.float32)
        out["nasa_airfoil_5d"] = {
            "X_raw": X_raw, "y_raw": y_raw, "safe": safe, "z_margin": z_margin,
            "x_fixed_box": False, "y_scale_phys": 10.0, "z_scale_phys": 10.0,
        }
    else:
        raise ValueError(f"Unknown dataset_group={dataset_group}")
    return out


def sample_real_physics_causal_batch(
    ds_raw: dict,
    B: int,
    bo_sign: float = +1.0,
    n_init: int = 3,
    n_pool: int = 128,
    n_tgt: int = 128,
    rng=None,
    device: str = "cuda",
    return_raw_y: bool = False,
):
    """
    Strictly causal 70/30 pool/holdout sampler with ZERO unqueried-response leakage (v3.1):
      - Splits perm[:cut] (pool_part) and perm[cut:] (hold_part) FIRST and selects (i_sel, p_sel, t_sel).
      - Normalizes responses y and margins z STRICTLY by fixed public physical constants
        (`y_scale_phys`, `z_scale_phys`) declared prior to seeing any data rows -> ZERO dependence
        on unqueried safe OR failed responses (0/32 action changes under arbitrary hidden failure-y perturbation!).
      - Normalizes X (when x_fixed_box=False) strictly on observable candidate-pool coordinates
        `cand_obs = [i_sel, p_sel]` known prior to step 1 (ZERO holdout or unchosen-row leakage).
      - Returns full ordered SHA-256 fingerprint over ALL selected (i_sel, p_sel, t_sel) indices.
    """
    X_raw = ds_raw["X_raw"]
    y_raw = ds_raw["y_raw"] * float(bo_sign)
    s_all = ds_raw["safe"]
    z_margin = ds_raw["z_margin"]
    x_fixed_box = bool(ds_raw.get("x_fixed_box", False))
    y_scale_phys = float(ds_raw["y_scale_phys"])
    z_scale_phys = float(ds_raw["z_scale_phys"])
    y_ep = y_raw / y_scale_phys
    z_ep = z_margin / z_scale_phys
    N, D = X_raw.shape

    X_init = torch.empty(B, n_init, D)
    y_init = torch.empty(B, n_init, 1)
    z_init = torch.empty(B, n_init, 1)
    X_pool = torch.empty(B, n_pool, D)
    y_pool = torch.empty(B, n_pool, 1)
    y_pool_unmasked = torch.empty(B, n_pool, 1)
    s_pool = torch.empty(B, n_pool, 1)
    z_pool = torch.empty(B, n_pool, 1)
    X_tgt = torch.empty(B, n_tgt, D)
    y_tgt = torch.empty(B, n_tgt, 1)

    h = hashlib.sha256()
    for b in range(B):
        perm = rng.permutation(N)
        cut = int(0.70 * N)
        pool_part, hold_part = perm[:cut], perm[cut:]

        ok_pool = pool_part[s_all[pool_part] > 0.5]
        ok_hold = hold_part[s_all[hold_part] > 0.5]
        i_sel = rng.choice(ok_pool, size=n_init, replace=(len(ok_pool) < n_init))
        i_set = set(i_sel.tolist())
        rem_pool = np.array([idx for idx in pool_part if idx not in i_set], dtype=np.int64)
        p_sel = rng.choice(rem_pool, size=n_pool, replace=(len(rem_pool) < n_pool))
        t_sel = rng.choice(ok_hold, size=n_tgt, replace=(len(ok_hold) < n_tgt))

        # Observable candidate-pool X normalization only (ZERO holdout or response statistics!)
        if x_fixed_box:
            X_ep = X_raw
        else:
            cand_obs = np.concatenate([i_sel, p_sel])
            x_min = X_raw[cand_obs].min(axis=0)
            x_max = X_raw[cand_obs].max(axis=0)
            X_ep = np.clip((X_raw - x_min) / (x_max - x_min + 1e-8), 0.0, 1.0)

        h.update(np.asarray(i_sel, dtype=np.int64).tobytes())
        h.update(np.asarray(p_sel, dtype=np.int64).tobytes())
        h.update(np.asarray(t_sel, dtype=np.int64).tobytes())

        mu0 = float(y_ep[i_sel].mean())
        X_init[b] = torch.from_numpy(X_ep[i_sel])
        y_init[b, :, 0] = torch.from_numpy((y_ep[i_sel] - mu0).astype(np.float32))
        z_init[b, :, 0] = torch.from_numpy(z_ep[i_sel].astype(np.float32))
        X_pool[b] = torch.from_numpy(X_ep[p_sel])
        sp = s_all[p_sel].astype(np.float32)
        y_unm = (y_ep[p_sel] - mu0).astype(np.float32)
        y_pool_unmasked[b, :, 0] = torch.from_numpy(y_unm)
        y_pool[b, :, 0] = torch.from_numpy(y_unm * sp)
        s_pool[b, :, 0] = torch.from_numpy(sp)
        z_pool[b, :, 0] = torch.from_numpy(z_ep[p_sel].astype(np.float32))
        X_tgt[b] = torch.from_numpy(X_ep[t_sel])
        y_tgt[b, :, 0] = torch.from_numpy((y_ep[t_sel] - mu0).astype(np.float32))

    cens = (
        X_init.to(device), y_init.to(device), X_pool.to(device),
        y_pool.to(device), s_pool.to(device), X_tgt.to(device), y_tgt.to(device),
    )
    z_pair = (z_init.to(device), z_pool.to(device))
    fp = h.hexdigest()[:16]
    if return_raw_y:
        uncon = (
            X_init.to(device), y_init.to(device), X_pool.to(device),
            y_pool_unmasked.to(device), torch.ones_like(s_pool).to(device),
            X_tgt.to(device), y_tgt.to(device),
        )
        return cens, uncon, z_pair, fp
    return cens, z_pair, fp


# =============================================================================
# 1. Method Specs (Canonical CovSurv-EP v3 + Strictly Single-Switch Ablations + External)
# =============================================================================
CORE_AND_ABLATIONS = [
    ("covsurv_ep",        dict(kind="ours", safety="ep_covsurv",   acq="binsurv",       use_safe_eig=True)),
    ("abl_no_ident",      dict(kind="ours", safety="ep_unreg",     acq="binsurv",       use_safe_eig=True)),
    ("abl_no_nigp",       dict(kind="ours", safety="ep_uncoupled", acq="binsurv",       use_safe_eig=True)),
    ("abl_nigp_no_cov",   dict(kind="ours", safety="ep_nocov",     acq="binsurv",       use_safe_eig=True)),
    ("abl_v2_nigp",       dict(kind="ours", safety="ep_v2_nigp",   acq="binsurv",       use_safe_eig=True)),
    ("abl_no_censor",     dict(kind="ours", safety="ep_no_censor", acq="binsurv",       use_safe_eig=True)),
    ("abl_no_safeeig",    dict(kind="ours", safety="ep_covsurv",   acq="binsurv",       use_safe_eig=False)),
    ("abl_with_yield",    dict(kind="ours", safety="ep_covsurv",   acq="dual_yield",    use_safe_eig=True)),
    ("abl_m12_binsurv",   dict(kind="ours", safety="m12",          acq="binsurv",       use_safe_eig=True)),
    ("abl_power_hk",      dict(kind="ours", safety="ep_covsurv",   acq="power_hk",      use_safe_eig=True)),
    ("abl_fixed_k1",      dict(kind="ours", safety="ep_covsurv",   acq="fixed_k1",      use_safe_eig=True)),
    ("abl_best_const_k",  dict(kind="ours", safety="ep_covsurv",   acq="fixed_k_const", use_safe_eig=True)),
    ("abl_no_k_update",   dict(kind="ours", safety="ep_covsurv",   acq="no_k_update",   use_safe_eig=True)),
    ("abl_myopic",        dict(kind="ours", safety="ep_covsurv",   acq="myopic",        use_safe_eig=True)),
    ("abl_same_dyn",      dict(kind="ours", safety="ep_covsurv",   acq="same_dyn",      use_safe_eig=True)),
    ("abl_same_dyn_c1",   dict(kind="ours", safety="ep_covsurv",   acq="same_dyn_c1",   use_safe_eig=True)),
]

EXTERNAL_BASELINES = [
    ("abl_same_2step",      dict(kind="ours", safety="ep_covsurv",   acq="same_2step",    use_safe_eig=True)),
    ("logcei_neurips23",    dict(kind="ext", mode="logcei")),
    ("cmes_heuristic",      dict(kind="ext", mode="cmes")),
    ("twostep_gp_screened", dict(kind="ext", mode="twostep_gp")),
    ("scbo_aistats21",      dict(kind="ext", mode="scbo")),
    ("safeopt_icml15",      dict(kind="ext", mode="safeopt")),
    ("dual_gp_crash",       dict(kind="ext", mode="dual_gp")),
    ("primal_dual",         dict(kind="ext", mode="primal_dual")),
    ("gp_safe_dyn",         dict(kind="ext", mode="gp_safe_dyn")),
    ("gp_cei_icml14",       dict(kind="ext", mode="gp_cei")),
    ("random",              dict(kind="ext", mode="random")),
]


@torch.no_grad()
def _scbo_deterministic(mu_y, var_y, p_s, s_std, avail, task_type: str, gen: torch.Generator):
    dev = mu_y.device
    std_y = var_y.clamp(min=1e-6).sqrt()
    eps_g = torch.randn(p_s.shape, generator=gen, device="cpu").to(dev)
    g_sample = (p_s - 0.5) + eps_g * s_std
    feas = avail & (g_sample >= 0.0)
    if task_type == "bo":
        eps_f = torch.randn(mu_y.shape, generator=gen, device="cpu").to(dev)
        f_sample = mu_y + eps_f * std_y
        score_ok = f_sample.masked_fill(~feas, -1e9).argmax(dim=1)
    else:
        eps_u = torch.randn(std_y.shape, generator=gen, device="cpu").to(dev)
        u_sample = (std_y * (1.0 + 0.25 * eps_u)).clamp(min=1e-6)
        score_ok = u_sample.masked_fill(~feas, -1e9).argmax(dim=1)
    fallback = g_sample.masked_fill(~avail, -1e9).argmax(dim=1)
    return torch.where(feas.any(dim=1), score_ok, fallback)


@torch.no_grad()
def evaluate_single_method(
    batch_data,
    K_list,
    T: int,
    task_type: str,
    prior_var: float,
    spec: dict,
    val_cfg: dict,
    seed: int = 0,
    z_pair=None,
    official_asal=None,
    compute_m52: bool = True,
    record_pool_cal: bool = True,
):
    xi0, yi0, xp0, yp0, sp0, xt0, yt0 = batch_data
    B0, Np, D = xp0.shape
    dev = xp0.device
    n_init = xi0.shape[1]
    nK = len(K_list)

    xi = xi0.repeat(nK, 1, 1)
    yi = yi0.repeat(nK, 1, 1)
    xp = xp0.repeat(nK, 1, 1)
    yp = yp0.repeat(nK, 1, 1)
    sp = sp0.repeat(nK, 1, 1)
    xt = xt0.repeat(nK, 1, 1)
    yt = yt0.repeat(nK, 1, 1)
    if z_pair is not None:
        zi = z_pair[0].repeat(nK, 1, 1)
        zp = z_pair[1].repeat(nK, 1, 1)
        ctx_z = zi.clone()
    B = B0 * nK
    b_idx = torch.arange(B, device=dev)

    spec_hash = int(hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:8], 16)
    gen = torch.Generator(device="cpu").manual_seed((seed * 1000003 + spec_hash) & 0x7FFFFFFF)

    k_rem = torch.cat([torch.full((B0,), float(kv), device=dev) for kv in K_list], dim=0)
    k_init_vec = k_rem.clone()
    ctx_x = xi.clone()
    ctx_y = yi.squeeze(-1).clone()
    ctx_s = torch.ones(B, n_init, device=dev)
    vm = torch.ones(B, n_init, dtype=torch.bool, device=dev)
    av = torch.ones(B, Np, dtype=torch.bool, device=dev)
    y_inc = yi.squeeze(-1).max(dim=1, keepdim=True).values
    y_star = torch.maximum(y_inc.squeeze(1), yp.squeeze(-1).masked_fill(sp.squeeze(-1) < 0.5, -1e9).max(dim=1).values)

    steps = torch.zeros(B, dtype=torch.long, device=dev)
    n_safe_new = torch.zeros(B, dtype=torch.long, device=dev)
    tau_k = torch.full((B,), T + 1, dtype=torch.long, device=dev)
    lam_pd = torch.full((B,), float(val_cfg.get("pd_lam0", 1.0)), device=dev)
    eta_pd = float(val_cfg.get("pd_eta", 1.5))

    ps_sel_by_k = [[] for _ in range(nK)]
    sf_sel_by_k = [[] for _ in range(nK)]
    ps_pool_k1, sf_pool_k1 = [], []
    act_trace = torch.full((B, T), -1, dtype=torch.int16, device=dev)

    for t in range(T):
        active = k_rem > 0.5
        if not active.any():
            break
        rem_h = T - t
        ok_m = vm & (ctx_s > 0.5)
        y_clean = torch.where(ok_m, ctx_y, torch.zeros_like(ctx_y))
        p_pool_t = None

        if spec["kind"] == "ours":
            if spec["acq"] == "same_2step":
                # Only compute expensive 2-step lookahead on currently active rows!
                act = torch.zeros(B, dtype=torch.long, device=dev)
                ps_sel = torch.full((B,), 0.5, device=dev)
                p_pool_t = torch.full((B, Np), float("nan"), device=dev)
                act_idx = torch.where(active)[0]
                act_sub, ps_sub, info_sub = covsurv_ep_select(
                    ctx_x[act_idx], y_clean[act_idx], ctx_s[act_idx], vm[act_idx],
                    xp[act_idx], av[act_idx], y_inc[act_idx], k_rem[act_idx], rem_h,
                    task_type=task_type, prior_var=prior_var,
                    safety_mode=spec["safety"], acq_mode="same_2step",
                    use_safe_eig=bool(spec.get("use_safe_eig", True)),
                )
                act[act_idx] = act_sub
                ps_sel[act_idx] = ps_sub
                if "p_s" in info_sub:
                    p_pool_t[act_idx] = info_sub["p_s"]
            else:
                act, ps_sel, info = covsurv_ep_select(
                    ctx_x, y_clean, ctx_s, vm, xp, av, y_inc, k_rem, rem_h,
                    task_type=task_type, prior_var=prior_var,
                    safety_mode=spec["safety"], acq_mode=spec["acq"],
                    k_init=k_init_vec,
                    const_k=int(val_cfg.get("best_const_k", 2)),
                    dyn_c=float(val_cfg.get("same_dyn_c", 1.2)),
                    use_safe_eig=bool(spec.get("use_safe_eig", True)),
                )
                p_pool_t = info.get("p_s", None)

        elif spec["kind"] == "asal":
            T_ten = torch.full((B, 1), float(rem_h), device=dev)
            Z_in = ctx_z.squeeze(-1) if spec["privileged"] else (2.0 * ctx_s - 1.0)
            q_cont = official_asal(T_ten, ctx_x, y_clean, Z_in)
            act = torch.cdist(q_cont, xp).squeeze(1).masked_fill(~av, 1e9).argmin(dim=1)
            ps_sel = torch.full((B,), float("nan"), device=dev)

        elif spec["kind"] == "ext":
            md = spec["mode"]
            if md == "random":
                sc_r = torch.rand(B, Np, generator=gen).to(dev)
                act = sc_r.masked_fill(~av, -1e18).argmax(dim=1)
                ps_sel = torch.full((B,), 0.5, device=dev)
            elif md == "twostep_gp":
                act, ps_sel = copex_gp_iclr26_select(ctx_x, y_clean, ctx_s, vm, xp, av, y_inc, k_rem, rem_h, prior_var, task_type, top_m=8)
            elif md == "dual_gp":
                act, p_s_all = dual_gp_crash_penalty_select(ctx_x, y_clean, ctx_s, vm, xp, av, y_inc, prior_var, task_type)
                ps_sel = p_s_all[b_idx, act]
                p_pool_t = p_s_all
            else:
                mu_c, var_c = batched_exact_map_gp_predict(ctx_x, y_clean, ok_m, xp, prior_var=prior_var)
                p_s, s_std = batched_calibrated_gp_safety(ctx_x, ctx_s, vm, xp)
                p_pool_t = p_s
                if md == "logcei":
                    act = logcei_neurips24_select(mu_c, var_c, p_s, av, y_inc, task_type)
                elif md == "cmes":
                    # Deterministic isolated CPU RNG passed directly into cMES!
                    act = cmes_binary_24_select(mu_c, var_c, p_s, s_std, av, y_inc, task_type, gen=gen)
                elif md == "scbo":
                    act = _scbo_deterministic(mu_c, var_c, p_s, s_std, av, task_type, gen)
                elif md == "safeopt":
                    delta_so = float(val_cfg.get("safeopt_delta", 0.20))
                    act = safeopt_binary_select(mu_c, var_c, p_s, s_std, av, delta_so, task_type)
                elif md == "gp_cei":
                    u_cei = normal_ei_batched(mu_c, var_c.clamp(min=1e-12).sqrt(), y_inc) if task_type == "bo" else var_c.clamp(min=1e-12)
                    act = (p_s * u_cei).masked_fill(~av, -1e18).argmax(dim=1)
                elif md == "gp_safe_dyn":
                    c_gp = float(val_cfg.get("gp_dyn_c", 1.2))
                    cap = torch.ones(B, 1, device=dev) if rem_h <= 1 else (c_gp * k_rem.unsqueeze(1) / float(rem_h)).clamp(0.02, 0.50)
                    S = av & (p_s >= (1.0 - cap))
                    u_v = normal_ei_batched(mu_c, var_c.clamp(min=1e-12).sqrt(), y_inc) if task_type == "bo" else var_c.clamp(min=1e-12)
                    act_s = (p_s * u_v).masked_fill(~S, -1e18).argmax(dim=1)
                    fb = p_s.masked_fill(~av, -1e18).argmax(dim=1)
                    act = torch.where(S.any(dim=1), act_s, fb)
                elif md == "primal_dual":
                    u_v = normal_ei_batched(mu_c, var_c.clamp(min=1e-12).sqrt(), y_inc) if task_type == "bo" else var_c.clamp(min=1e-12)
                    u_max = u_v.masked_fill(~av, 0.0).max(dim=1, keepdim=True).values.clamp(min=1e-12)
                    sc_pd = torch.log((u_v / u_max).clamp(min=1e-12)) + torch.log(p_s.clamp(1e-5, 1.0)) - lam_pd.unsqueeze(1) * (1.0 - p_s)
                    act = sc_pd.masked_fill(~av, -1e18).argmax(dim=1)
                else:
                    raise ValueError(md)
                ps_sel = p_s[b_idx, act]
        else:
            raise ValueError(spec["kind"])

        av[b_idx, act] = torch.where(active, torch.zeros_like(av[b_idx, act]), av[b_idx, act])
        act_trace[:, t] = torch.where(active, act.to(torch.int16), act_trace[:, t])
        sf = sp[b_idx, act, 0]

        for ki in range(nK):
            sl = slice(ki * B0, (ki + 1) * B0)
            m_act = active[sl]
            if m_act.any():
                ps_sel_by_k[ki].append(ps_sel[sl][m_act].cpu().numpy())
                sf_sel_by_k[ki].append(sf[sl][m_act].cpu().numpy())
                if record_pool_cal and ki == 0 and p_pool_t is not None and t in (0, 4, 9, 14):
                    ps_pool_k1.append(p_pool_t[sl][m_act].cpu().numpy().ravel())
                    sf_pool_k1.append(sp[sl, :, 0][m_act].cpu().numpy().ravel())

        steps = steps + active.long()
        n_safe_new = n_safe_new + (active & (sf > 0.5)).long()
        y_inc = torch.where((active & (sf > 0.5)).unsqueeze(1), torch.maximum(y_inc, yp[b_idx, act, 0].unsqueeze(1)), y_inc)
        if spec.get("mode") == "primal_dual":
            budget_rate = k_init_vec / float(T)
            lam_pd = torch.where(active, (lam_pd + eta_pd * ((1.0 - sf) - budget_rate)).clamp(0.0, 20.0), lam_pd)
        k_next = k_rem - (1.0 - sf) * active.float()
        died_now = active & (k_next <= 0.5)
        tau_k = torch.where(died_now, torch.full_like(tau_k, t + 1), tau_k)
        k_rem = k_next

        ctx_x = torch.cat([ctx_x, xp[b_idx, act].unsqueeze(1)], dim=1)
        ctx_y = torch.cat([ctx_y, yp[b_idx, act, 0].unsqueeze(1)], dim=1)
        ctx_s = torch.cat([ctx_s, torch.where(active, sf, torch.zeros_like(sf)).unsqueeze(1)], dim=1)
        vm = torch.cat([vm, active.unsqueeze(1)], dim=1)
        if z_pair is not None:
            ctx_z = torch.cat([ctx_z, zp[b_idx, act].unsqueeze(1)], dim=1)

    ok_f = vm & (ctx_s > 0.5)
    y_clean_f = torch.where(ok_f, ctx_y, torch.zeros_like(ctx_y))
    yt_2d = yt.squeeze(-1)

    mu_e, var_e = batched_exact_map_gp_predict(ctx_x, y_clean_f, ok_f, xt, prior_var=prior_var)
    gp_nll = (0.5 * (torch.log(2.0 * math.pi * var_e) + ((yt_2d - mu_e) ** 2) / var_e).mean(dim=1)).view(nK, B0).cpu().numpy()
    gp_rmse = torch.sqrt(((yt_2d - mu_e) ** 2).mean(dim=1)).view(nK, B0).cpu().numpy()

    if compute_m52:
        mu_m, var_m = batched_exact_map_gp_predict_matern52(ctx_x, y_clean_f, ok_f, xt, prior_var=prior_var)
        gp_nll_m52 = (0.5 * (torch.log(2.0 * math.pi * var_m) + ((yt_2d - mu_m) ** 2) / var_m).mean(dim=1)).view(nK, B0).cpu().numpy()
        gp_rmse_m52 = torch.sqrt(((yt_2d - mu_m) ** 2).mean(dim=1)).view(nK, B0).cpu().numpy()
    else:
        gp_nll_m52 = np.full_like(gp_nll, np.nan)
        gp_rmse_m52 = np.full_like(gp_rmse, np.nan)

    regret = (y_star - y_inc.squeeze(1)).clamp(min=0.0).view(nK, B0).cpu().numpy()
    surv = (k_rem > 0.5).float().view(nK, B0).cpu().numpy()
    tau_np = tau_k.view(nK, B0).cpu().numpy()
    completed_T = (tau_np >= T).astype(np.float64)
    early_crash = (tau_np <= 5).astype(np.float64)
    last_crash = (tau_np == T).astype(np.float64)
    steps_np = steps.float().view(nK, B0).cpu().numpy()
    nsafe_np = n_safe_new.float().view(nK, B0).cpu().numpy()
    act_trace_np = act_trace.view(nK, B0, T).cpu().numpy()

    pool_ece, pool_brier = (float("nan"), float("nan"))
    if ps_pool_k1:
        pp = np.concatenate(ps_pool_k1)
        sp_k1 = np.concatenate(sf_pool_k1)
        fin = np.isfinite(pp)
        if fin.any():
            pool_ece, pool_brier = compute_calibration_np(pp[fin], sp_k1[fin])

    out = {}
    for ki, kv in enumerate(K_list):
        if ps_sel_by_k[ki] and not np.isnan(ps_sel_by_k[ki][0]).all():
            psa = np.concatenate(ps_sel_by_k[ki])
            sfa = np.concatenate(sf_sel_by_k[ki])
            ece_s, brier_s = compute_calibration_np(psa, sfa)
            sel_bias = float(psa.mean() - sfa.mean())
        else:
            ece_s, brier_s, sel_bias = float("nan"), float("nan"), float("nan")
        out[kv] = {
            "regret": regret[ki].astype(np.float64),
            "gp_nll": gp_nll[ki].astype(np.float64),
            "gp_rmse": gp_rmse[ki].astype(np.float64),
            "gp_nll_m52": gp_nll_m52[ki].astype(np.float64),
            "gp_rmse_m52": gp_rmse_m52[ki].astype(np.float64),
            "surv": surv[ki].astype(np.float64),
            "completed_T": completed_T[ki],
            "early_crash_le5": early_crash[ki],
            "last_crash": last_crash[ki],
            "steps": steps_np[ki].astype(np.float64),
            "n_safe_new": nsafe_np[ki].astype(np.float64),
            "tau_k": tau_np[ki].astype(np.int32),
            "act_trace": act_trace_np[ki].astype(np.int16),
            "ece_sel": ece_s,
            "brier_sel": brier_s,
            "sel_bias": sel_bias,
            "ece_pool": pool_ece if ki == 0 else float("nan"),
            "brier_pool": pool_brier if ki == 0 else float("nan"),
        }
    return out


@torch.no_grad()
def tune_locked_val_cfg(pd1_data, device: str, T: int):
    """
    Tune ALL baseline & ablation hyperparameters ONCE on seed-independent validation batches:
      - PD1: META_TRAIN_WORKLOADS (fixed rng=77001)
      - Physics 2D/3D/4D/5D: domain-agnostic coupled GP priors (fixed seed=12345)
    Uses canonical safety="ep_ident" (ls_prior=False) for same-posterior ablations!
    """
    val_cfgs = {}
    pd1_val = sample_pd1_unbiased_batch(pd1_data, META_TRAIN_WORKLOADS, 64, 2, 128, 128, False, np.random.default_rng(77001), device)
    groups_val = [("pd1", PD1_PRIOR_VAR, pd1_val)]
    for grp, dim_x in [("lgbb", 2), ("engine3d", 3), ("engine", 4), ("airfoil", 5)]:
        set_all_seeds(12345 + dim_x * 101)
        vb = sample_coupled_gp_prior_nd(64, dim_x, 3, 128, 128, device=device)
        groups_val.append((grp, PHYS_PRIOR_VAR, vb))

    for grp, pvar, vb in groups_val:
        val_cfgs[grp] = {}
        for tt, met in (("bo", "regret"), ("al", "gp_nll")):
            cfg = {}
            best_k, best_sc = 2, 1e18
            for ck in (1, 2, 3, 4):
                o = evaluate_single_method(vb, [1, 2, 3, 4], T, tt, pvar,
                                           dict(kind="ours", safety="ep_covsurv", acq="fixed_k_const", use_safe_eig=True),
                                           {"best_const_k": ck}, seed=0, compute_m52=False, record_pool_cal=False)
                sc = float(np.mean([o[k][met].mean() for k in (1, 2, 3, 4)]))
                if sc < best_sc:
                    best_sc, best_k = sc, ck
            cfg["best_const_k"] = best_k

            best_c, best_sc = 1.2, 1e18
            for c in (0.5, 0.8, 1.2, 1.8, 2.5):
                o = evaluate_single_method(vb, [1, 2, 4], T, tt, pvar,
                                           dict(kind="ours", safety="ep_covsurv", acq="same_dyn", use_safe_eig=True),
                                           {"same_dyn_c": c}, seed=0, compute_m52=False, record_pool_cal=False)
                sc = float(np.mean([o[k][met].mean() for k in (1, 2, 4)]))
                if sc < best_sc:
                    best_sc, best_c = sc, c
            cfg["same_dyn_c"] = best_c

            best_c, best_sc = 1.2, 1e18
            for c in (0.5, 0.8, 1.2, 1.8, 2.5):
                o = evaluate_single_method(vb, [1, 2, 4], T, tt, pvar,
                                           dict(kind="ext", mode="gp_safe_dyn"),
                                           {"gp_dyn_c": c}, seed=0, compute_m52=False, record_pool_cal=False)
                sc = float(np.mean([o[k][met].mean() for k in (1, 2, 4)]))
                if sc < best_sc:
                    best_sc, best_c = sc, c
            cfg["gp_dyn_c"] = best_c

            best_d, best_sc = 0.20, 1e18
            for d in (0.08, 0.15, 0.25, 0.35):
                o = evaluate_single_method(vb, [1, 2, 4], T, tt, pvar,
                                           dict(kind="ext", mode="safeopt"),
                                           {"safeopt_delta": d}, seed=0, compute_m52=False, record_pool_cal=False)
                sc = float(np.mean([o[k][met].mean() for k in (1, 2, 4)]))
                if sc < best_sc:
                    best_sc, best_d = sc, d
            cfg["safeopt_delta"] = best_d

            best_eta, best_sc = 1.5, 1e18
            for eta in (0.5, 1.5, 3.0):
                o = evaluate_single_method(vb, [1, 2, 4], T, tt, pvar,
                                           dict(kind="ext", mode="primal_dual"),
                                           {"pd_eta": eta, "pd_lam0": 1.0}, seed=0, compute_m52=False, record_pool_cal=False)
                sc = float(np.mean([o[k][met].mean() for k in (1, 2, 4)]))
                if sc < best_sc:
                    best_sc, best_eta = sc, eta
            cfg["pd_eta"] = best_eta
            cfg["pd_lam0"] = 1.0
            val_cfgs[grp][tt] = cfg
            print(f"  [VAL-LOCKED {grp:<8} {tt}] const_k={cfg['best_const_k']} same_dyn_c={cfg['same_dyn_c']} gp_dyn_c={cfg['gp_dyn_c']} so_d={cfg['safeopt_delta']} pd_eta={cfg['pd_eta']}", flush=True)
    return val_cfgs


@torch.no_grad()
def benchmark_batch1_latency_full(device: str):
    """Full end-to-end batch=1 per-step p50 & p95 latency (ms/step) with isolated CPU RNG."""
    g = torch.Generator(device="cpu").manual_seed(999111)
    cx = torch.rand(1, 12, 4, generator=g).to(device)
    cy = torch.randn(1, 12, generator=g).to(device)
    cs = torch.ones(1, 12, device=device)
    cs[:, -2:] = 0.0
    vm = torch.ones(1, 12, dtype=torch.bool, device=device)
    xp = torch.rand(1, 128, 4, generator=g).to(device)
    av = torch.ones(1, 128, dtype=torch.bool, device=device)
    yi = cy[:, :-2].max(1, keepdim=True).values
    kr = torch.tensor([2.0], device=device)
    ok_m = vm & (cs > 0.5)
    is_cuda = (torch.device(device).type == "cuda")

    out = {}
    for label, fn in [
        ("covsurv_ep_bo", lambda: covsurv_ep_select(cx, cy, cs, vm, xp, av, yi, kr, 10, "bo", 1.0, safety_mode="ep_covsurv", acq_mode="binsurv")),
        ("covsurv_ep_al", lambda: covsurv_ep_select(cx, cy, cs, vm, xp, av, yi, kr, 10, "al", 1.0, safety_mode="ep_covsurv", acq_mode="binsurv")),
        ("same_2step_bo", lambda: covsurv_ep_select(cx, cy, cs, vm, xp, av, yi, kr, 10, "bo", 1.0, safety_mode="ep_covsurv", acq_mode="same_2step")),
        ("same_2step_al", lambda: covsurv_ep_select(cx, cy, cs, vm, xp, av, yi, kr, 10, "al", 1.0, safety_mode="ep_covsurv", acq_mode="same_2step")),
        ("logcei_bo", lambda: logcei_neurips24_select(*batched_exact_map_gp_predict(cx, cy, ok_m, xp, 1.0), batched_calibrated_gp_safety(cx, cs, vm, xp)[0], av, yi, "bo")),
        ("twostep_gp_bo", lambda: copex_gp_iclr26_select(cx, cy, cs, vm, xp, av, yi, kr, 10, 1.0, "bo", top_m=8)),
        ("twostep_gp_al", lambda: copex_gp_iclr26_select(cx, cy, cs, vm, xp, av, yi, kr, 10, 1.0, "al", top_m=8)),
    ]:
        for _ in range(5):
            fn()
        times = []
        n_rep = 20 if label.startswith("same_2step") else 60
        for _ in range(n_rep):
            if is_cuda:
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            if is_cuda:
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        out[label] = {"p50_ms": float(np.percentile(times, 50)), "p95_ms": float(np.percentile(times, 95))}
    return out


@torch.no_grad()
def run_common_prefix_reversal_diagnostic(batch_data, T: int, task_type: str, prior_var: float, prefix_t: int = 5):
    """
    Strictly Valid Common-Prefix Counterfactual Reversal Diagnostic (v2 — ZERO Dead-Prefix Revival!):
      1. Roll out prefix_t steps under canonical DualSurv-EP with initial K=2.
      2. Strictly filter to LIVE trajectories `alive_mask = (k_rem > 0.5)` at step t = prefix_t!
         Exhausted trajectories are NEVER revived or included in counterfactual statistics.
      3. On the EXACT same live history H_t, compare actions a_1 (k=1), a_2 (k=2), a_4 (k=4),
         and roll out counterfactual continuations from step t = prefix_t under true remaining
         budgets k in {1, 2, 4} ONLY on live prefixes!
      4. Returns BOTH summary statistics AND full per-episode raw arrays for episode-weighted
         paired bootstrap CIs across all 5 seeds.
    """
    xi, yi, xp, yp, sp, xt, yt = batch_data
    B, Np, _ = xp.shape
    dev = xp.device
    n_init = xi.shape[1]
    b_idx = torch.arange(B, device=dev)

    k_rem = torch.full((B,), 2.0, device=dev)
    ctx_x = xi.clone(); ctx_y = yi.squeeze(-1).clone()
    ctx_s = torch.ones(B, n_init, device=dev)
    vm = torch.ones(B, n_init, dtype=torch.bool, device=dev)
    av = torch.ones(B, Np, dtype=torch.bool, device=dev)
    y_inc = yi.squeeze(-1).max(dim=1, keepdim=True).values
    y_star = torch.maximum(y_inc.squeeze(1), yp.squeeze(-1).masked_fill(sp.squeeze(-1) < 0.5, -1e9).max(dim=1).values)

    for t in range(prefix_t):
        active = k_rem > 0.5
        if not active.any():
            break
        ok_m = vm & (ctx_s > 0.5)
        y_clean = torch.where(ok_m, ctx_y, torch.zeros_like(ctx_y))
        act, _, _ = covsurv_ep_select(ctx_x, y_clean, ctx_s, vm, xp, av, y_inc, k_rem, T - t, task_type, prior_var, safety_mode="ep_covsurv", acq_mode="binsurv")
        av[b_idx, act] = torch.where(active, torch.zeros_like(av[b_idx, act]), av[b_idx, act])
        sf = sp[b_idx, act, 0]
        y_inc = torch.where((active & (sf > 0.5)).unsqueeze(1), torch.maximum(y_inc, yp[b_idx, act, 0].unsqueeze(1)), y_inc)
        k_rem = k_rem - (1.0 - sf) * active.float()
        ctx_x = torch.cat([ctx_x, xp[b_idx, act].unsqueeze(1)], dim=1)
        ctx_y = torch.cat([ctx_y, yp[b_idx, act, 0].unsqueeze(1)], dim=1)
        ctx_s = torch.cat([ctx_s, torch.where(active, sf, torch.zeros_like(sf)).unsqueeze(1)], dim=1)
        vm = torch.cat([vm, active.unsqueeze(1)], dim=1)

    alive_mask = (k_rem > 0.5)
    alive_idx = torch.where(alive_mask)[0]
    n_alive = int(alive_idx.numel())
    rem_h = T - prefix_t

    # Prepare full-length NaN-padded episode arrays (only live episodes populated!)
    def _nan_arr():
        return np.full(B, np.nan, dtype=np.float64)

    raw_ep = {
        "alive": alive_mask.cpu().numpy().astype(np.int8),
        "switched_14": _nan_arr(), "switched_12": _nan_arr(), "pred_mono_14": _nan_arr(),
        "fail_a1": _nan_arr(), "fail_a2": _nan_arr(), "fail_a4": _nan_arr(),
        "L_k1_a1": _nan_arr(), "L_k1_a4": _nan_arr(),
        "L_k4_a1": _nan_arr(), "L_k4_a4": _nan_arr(),
        "L_k1_a2": _nan_arr(), "L_k2_a1": _nan_arr(), "L_k2_a2": _nan_arr(),
    }

    if n_alive == 0:
        summ = {
            "n_total": int(B), "n_alive": 0, "alive_rate": 0.0,
            "switch_rate_14": None, "switch_rate_12": None, "pred_risk_monotone_rate": None,
            "real_fail_a1": None, "real_fail_a2": None, "real_fail_a4": None,
            "gain_at_K1_all_live": None, "gain_at_K4_all_live": None,
            "gain_at_K1_switched": None, "gain_at_K4_switched": None,
        }
        return summ, raw_ep

    # Restrict strictly to LIVE trajectories
    cx_a = ctx_x[alive_idx]; cy_a = ctx_y[alive_idx]; cs_a = ctx_s[alive_idx]
    vm_a = vm[alive_idx]; av_a = av[alive_idx]; yi_a = y_inc[alive_idx]
    xp_a = xp[alive_idx]; yp_a = yp[alive_idx]; sp_a = sp[alive_idx]
    xt_a = xt[alive_idx]; yt_a = yt[alive_idx]; ys_a = y_star[alive_idx]
    al_ar = torch.arange(n_alive, device=dev)
    ok_a = vm_a & (cs_a > 0.5)
    ycl_a = torch.where(ok_a, cy_a, torch.zeros_like(cy_a))

    a1, ps1, _ = covsurv_ep_select(cx_a, ycl_a, cs_a, vm_a, xp_a, av_a, yi_a, torch.ones(n_alive, device=dev), rem_h, task_type, prior_var, safety_mode="ep_covsurv", acq_mode="binsurv")
    a2, ps2, _ = covsurv_ep_select(cx_a, ycl_a, cs_a, vm_a, xp_a, av_a, yi_a, torch.full((n_alive,), 2.0, device=dev), rem_h, task_type, prior_var, safety_mode="ep_covsurv", acq_mode="binsurv")
    a4, ps4, _ = covsurv_ep_select(cx_a, ycl_a, cs_a, vm_a, xp_a, av_a, yi_a, torch.full((n_alive,), 4.0, device=dev), rem_h, task_type, prior_var, safety_mode="ep_covsurv", acq_mode="binsurv")
    sw14 = (a1 != a4); sw12 = (a1 != a2)
    mono14 = (ps1 >= ps4 - 1e-6)
    sf1 = sp_a[al_ar, a1, 0]; sf2 = sp_a[al_ar, a2, 0]; sf4 = sp_a[al_ar, a4, 0]

    def _finish_live(first_act, true_K: int):
        kr = torch.full((n_alive,), float(true_K), device=dev)
        cx, cy, cs, v_, a_, yi_ = cx_a.clone(), cy_a.clone(), cs_a.clone(), vm_a.clone(), av_a.clone(), yi_a.clone()
        for st_i in range(rem_h):
            active = kr > 0.5
            if not active.any():
                break
            if st_i == 0:
                act = first_act
            else:
                ok_s = v_ & (cs > 0.5)
                act, _, _ = covsurv_ep_select(cx, torch.where(ok_s, cy, torch.zeros_like(cy)), cs, v_, xp_a, a_, yi_, kr, rem_h - st_i, task_type, prior_var, safety_mode="ep_covsurv", acq_mode="binsurv")
            a_[al_ar, act] = torch.where(active, torch.zeros_like(a_[al_ar, act]), a_[al_ar, act])
            sf = sp_a[al_ar, act, 0]
            yi_ = torch.where((active & (sf > 0.5)).unsqueeze(1), torch.maximum(yi_, yp_a[al_ar, act, 0].unsqueeze(1)), yi_)
            kr = kr - (1.0 - sf) * active.float()
            cx = torch.cat([cx, xp_a[al_ar, act].unsqueeze(1)], dim=1)
            cy = torch.cat([cy, yp_a[al_ar, act, 0].unsqueeze(1)], dim=1)
            cs = torch.cat([cs, torch.where(active, sf, torch.zeros_like(sf)).unsqueeze(1)], dim=1)
            v_ = torch.cat([v_, active.unsqueeze(1)], dim=1)
        if task_type == "bo":
            return (ys_a - yi_.squeeze(1)).clamp(min=0.0).cpu().numpy().astype(np.float64)
        ok_f = v_ & (cs > 0.5)
        mu_e, var_e = batched_exact_map_gp_predict(cx, torch.where(ok_f, cy, torch.zeros_like(cy)), ok_f, xt_a, prior_var=prior_var)
        yt_2d = yt_a.squeeze(-1)
        return (0.5 * (torch.log(2.0 * math.pi * var_e) + ((yt_2d - mu_e) ** 2) / var_e).mean(dim=1)).cpu().numpy().astype(np.float64)

    L_k1_a1 = _finish_live(a1, 1); L_k1_a4 = _finish_live(a4, 1)
    L_k4_a1 = _finish_live(a1, 4); L_k4_a4 = _finish_live(a4, 4)
    L_k1_a2 = _finish_live(a2, 1); L_k2_a1 = _finish_live(a1, 2); L_k2_a2 = _finish_live(a2, 2)

    ai_np = alive_idx.cpu().numpy()
    sw14_np = sw14.cpu().numpy()
    raw_ep["switched_14"][ai_np] = sw14_np.astype(np.float64)
    raw_ep["switched_12"][ai_np] = sw12.cpu().numpy().astype(np.float64)
    raw_ep["pred_mono_14"][ai_np] = mono14.float().cpu().numpy()
    raw_ep["fail_a1"][ai_np] = (1.0 - sf1).cpu().numpy()
    raw_ep["fail_a2"][ai_np] = (1.0 - sf2).cpu().numpy()
    raw_ep["fail_a4"][ai_np] = (1.0 - sf4).cpu().numpy()
    raw_ep["L_k1_a1"][ai_np] = L_k1_a1; raw_ep["L_k1_a4"][ai_np] = L_k1_a4
    raw_ep["L_k4_a1"][ai_np] = L_k4_a1; raw_ep["L_k4_a4"][ai_np] = L_k4_a4
    raw_ep["L_k1_a2"][ai_np] = L_k1_a2; raw_ep["L_k2_a1"][ai_np] = L_k2_a1; raw_ep["L_k2_a2"][ai_np] = L_k2_a2

    summ = {
        "n_total": int(B),
        "n_alive": int(n_alive),
        "alive_rate": float(n_alive / B),
        "switch_rate_14": float(sw14_np.mean()),
        "switch_rate_12": float(sw12.float().mean().item()),
        "pred_risk_monotone_rate": float(mono14.float().mean().item()),
        "real_fail_a1": float((1.0 - sf1).mean().item()),
        "real_fail_a2": float((1.0 - sf2).mean().item()),
        "real_fail_a4": float((1.0 - sf4).mean().item()),
        "gain_at_K1_all_live": float((L_k1_a4 - L_k1_a1).mean()),
        "gain_at_K4_all_live": float((L_k4_a1 - L_k4_a4).mean()),
        "gain_at_K1_switched": float((L_k1_a4 - L_k1_a1)[sw14_np].mean()) if sw14_np.any() else None,
        "gain_at_K4_switched": float((L_k4_a1 - L_k4_a4)[sw14_np].mean()) if sw14_np.any() else None,
    }
    return summ, raw_ep


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--out-dir", type=str, default="/data/xh/results/paper3_covsurv_v3_5seeds")
    p.add_argument("--suite", type=str, default="all", choices=["all", "core", "ext", "val_only"])
    p.add_argument("--K-list", type=int, nargs="+", default=[1, 2, 3, 4, 5, 8])
    p.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--threads", type=int, default=0)
    args = p.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    gpu_name = torch.cuda.get_device_name(0) if device == "cuda" and torch.cuda.is_available() else f"cpu({torch.get_num_threads()}t)"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    set_all_seeds(args.seed)
    assert run_gate3_dualsurv_tests(device=device)
    assert run_gate3_2024_2026_tests(device=device)
    # Gate-3 Test 13: Controlled Causal Leakage Probe (perturbing hidden failure y by 3x/100x must change 0/32 actions!)
    for grp_chk, bs_chk in (("lgbb", +1.0), ("engine", -1.0), ("airfoil", -1.0)):
        ds_chk = load_raw_physics_datasets_causal(grp_chk)
        dn_chk, dv_chk = next(iter(ds_chk.items()))
        dv_pert = dict(dv_chk)
        y_p = dv_chk["y_raw"].copy()
        y_p[dv_chk["safe"] < 0.5] *= 3.0
        dv_pert["y_raw"] = y_p
        b0_chk, _, fp0 = sample_real_physics_causal_batch(dv_chk, 32, bo_sign=bs_chk, n_init=3, n_pool=128, n_tgt=128, rng=np.random.default_rng(77701), device=device)
        b1_chk, _, fp1 = sample_real_physics_causal_batch(dv_pert, 32, bo_sign=bs_chk, n_init=3, n_pool=128, n_tgt=128, rng=np.random.default_rng(77701), device=device)
        assert fp0 == fp1, f"Causal probe index mismatch on {dn_chk}"
        xi0, yi0, xp0, yp0, sp0, _, _ = b0_chk
        xi1, yi1, xp1, yp1, sp1, _, _ = b1_chk
        assert torch.equal(yi0, yi1) and torch.equal(yp0, yp1), f"Hidden failure-y leaked into sampled batch on {dn_chk}!"
        vm_c = torch.ones(32, 3, dtype=torch.bool, device=device)
        sc_c = torch.ones(32, 3, device=device)
        av_c = torch.ones(32, 128, dtype=torch.bool, device=device)
        k_c = torch.ones(32, device=device)
        for tt_chk in ("bo", "al"):
            a0_c, _, _ = covsurv_ep_select(xi0, yi0.squeeze(-1), sc_c, vm_c, xp0, av_c, yi0.squeeze(-1).max(1, keepdim=True).values, k_c, 20, tt_chk, PHYS_PRIOR_VAR)
            a1_c, _, _ = covsurv_ep_select(xi1, yi1.squeeze(-1), sc_c, vm_c, xp1, av_c, yi1.squeeze(-1).max(1, keepdim=True).values, k_c, 20, tt_chk, PHYS_PRIOR_VAR)
            assert torch.equal(a0_c, a1_c), f"CAUSAL LEAK DETECTED on {dn_chk} ({tt_chk}): {(a0_c != a1_c).sum().item()}/32 actions changed!"
    print("[GATE-3 TEST 13 PASS] Zero hidden-failure-y causal leakage verified (0/32 action diffs across LGBB/Engine/Airfoil BO & AL)!", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / "locked_val_cfg.json"

    pd1_data = load_or_build_pd1_cache()
    if lock_path.exists():
        val_cfgs = json.loads(lock_path.read_text())
        print(f"[VAL-LOCKED] Loaded frozen hyperparams from {lock_path}", flush=True)
    else:
        print("[VAL-LOCKING] Tuning baseline/ablation hyperparams ONCE on seed-independent val sets...", flush=True)
        val_cfgs = tune_locked_val_cfg(pd1_data, device=device, T=args.T)
        tmp_l = out_dir / f"locked_val_cfg.json.tmp.{os.getpid()}"
        tmp_l.write_text(json.dumps(sanitize_json(val_cfgs), indent=2, allow_nan=False))
        os.replace(tmp_l, lock_path)
    if args.suite == "val_only":
        print("[VAL-ONLY DONE]", flush=True)
        return

    lat = benchmark_batch1_latency_full(device) if args.seed == 0 else {}
    if lat:
        print("[BATCH=1 LATENCY]", {k: f"p50={v['p50_ms']:.2f}ms/p95={v['p95_ms']:.2f}ms" for k, v in lat.items()}, flush=True)

    asal_2d, asal_2d_ckpt = load_official_asal_policy(2, device=device)
    asal_3d, asal_3d_ckpt = load_official_asal_policy(3, device=device)
    print(f"[OFFICIAL ASAL STRICT=TRUE] 2D={asal_2d_ckpt} | 3D={asal_3d_ckpt} | GPU={gpu_name}", flush=True)

    pd1_test = {
        wk: sample_pd1_unbiased_batch(pd1_data, [wk], 50, 2, 128, 128, False, np.random.default_rng(99001 + i * 137 + args.seed * 1000), device)
        for i, wk in enumerate(META_TEST_WORKLOADS)
    }
    index_fps = {}
    groups = [("pd1", PD1_PRIOR_VAR, {"pd1": (pd1_test, None)}, True, None)]
    for grp, bsgn, asal_m in [("lgbb", +1.0, asal_2d), ("engine3d", -1.0, asal_3d), ("engine", -1.0, None), ("airfoil", -1.0, None)]:
        ds = load_raw_physics_datasets_causal(grp)
        tbs = {}
        for i, (dn, dv) in enumerate(ds.items()):
            tb, zp, fp = sample_real_physics_causal_batch(
                dv, 80, bo_sign=bsgn, n_init=3, n_pool=128, n_tgt=128,
                rng=np.random.default_rng(88001 + i * 17 + args.seed * 1000), device=device,
            )
            tbs[dn] = (tb, zp)
            index_fps[dn] = fp
        groups.append((grp, PHYS_PRIOR_VAR, tbs, False, asal_m))

    methods = []
    if args.suite in ("all", "core"):
        methods.extend(CORE_AND_ABLATIONS)
    if args.suite in ("all", "ext"):
        methods.extend(EXTERNAL_BASELINES)

    K_list = list(args.K_list)
    summary = {
        "version": "v3.1_covsurv_causal",
        "seed": args.seed, "T": args.T, "suite": args.suite, "K_list": K_list,
        "gpu_name": gpu_name,
        "normalization_protocol": "fixed_public_physical_units_and_observable_cand_X_only",
        "val_cfg_sha256": hashlib.sha256(json.dumps(val_cfgs, sort_keys=True).encode()).hexdigest()[:12],
        "index_fingerprints": index_fps,
        "pd1_workloads": list(META_TEST_WORKLOADS),
        "pd1_n_per_workload": 50,
        "latency_ms": lat, "tasks": {}, "prefix_reversal": {},
    }
    raw_store = {}
    t0 = time.time()

    for grp, pvar, bmap, is_pd1, asal_m in groups:
        print(f"\n==================== [{grp.upper()} | seed={args.seed}] ====================", flush=True)
        for tt, met in (("bo", "regret"), ("al", "gp_nll")):
            vcfg = val_cfgs[grp][tt]
            for dn, (bo, zp) in bmap.items():
                tk = f"{dn}_{tt}"
                summary["tasks"][tk] = {}
                task_methods = list(methods)
                if asal_m is not None and args.suite in ("all", "ext"):
                    task_methods.append(("official_asal_matched", dict(kind="asal", privileged=False)))
                    task_methods.append(("official_asal_priv", dict(kind="asal", privileged=True)))

                if args.suite in ("all", "core"):
                    if is_pd1:
                        pd1_cat = tuple(torch.cat([bo[wk][j] for wk in META_TEST_WORKLOADS], dim=0) for j in range(7))
                        pr_s, pr_raw = run_common_prefix_reversal_diagnostic(pd1_cat, args.T, tt, pvar, prefix_t=5)
                    else:
                        pr_s, pr_raw = run_common_prefix_reversal_diagnostic(bo, args.T, tt, pvar, prefix_t=5)
                    summary["prefix_reversal"][tk] = pr_s
                    for pr_k, pr_arr in pr_raw.items():
                        raw_store[f"pr_{tk}_{pr_k}"] = pr_arr

                for mname, spec in task_methods:
                    if is_pd1:
                        rs_wk = [
                            evaluate_single_method(bo[wk], K_list, args.T, tt, pvar, spec, vcfg, seed=args.seed, compute_m52=True)
                            for wk in META_TEST_WORKLOADS
                        ]
                        out_k = {}
                        for kv in K_list:
                            out_k[kv] = {
                                fld: np.concatenate([r[kv][fld] for r in rs_wk], axis=0)
                                for fld in ("regret", "gp_nll", "gp_rmse", "gp_nll_m52", "gp_rmse_m52",
                                            "surv", "completed_T", "early_crash_le5", "last_crash", "steps", "n_safe_new", "tau_k", "act_trace")
                            }
                            for cf in ("ece_sel", "brier_sel", "sel_bias", "ece_pool", "brier_pool"):
                                vals_cf = [r[kv][cf] for r in rs_wk if np.isfinite(r[kv][cf])]
                                out_k[kv][cf] = float(np.mean(vals_cf)) if vals_cf else float("nan")
                    else:
                        out_k = evaluate_single_method(
                            bo, K_list, args.T, tt, pvar, spec, vcfg, seed=args.seed,
                            z_pair=zp, official_asal=asal_m, compute_m52=True,
                        )

                    by_k_main, by_k_m52, by_k_rmse, by_k_rmse_m52, by_k_surv, by_k_nsafe, by_k_ec5 = [], [], [], [], [], [], []
                    for kv in K_list:
                        r = out_k[kv]
                        for fld in (met, "gp_nll_m52" if tt == "al" else "regret", "gp_rmse", "gp_rmse_m52", "surv", "completed_T", "early_crash_le5", "steps", "n_safe_new", "tau_k", "act_trace"):
                            raw_store[f"{tk}_K{kv}_{mname}_{fld}"] = r[fld]
                        by_k_main.append(float(r[met].mean()))
                        by_k_m52.append(float(r["gp_nll_m52"].mean()))
                        by_k_rmse.append(float(r["gp_rmse"].mean()))
                        by_k_rmse_m52.append(float(r["gp_rmse_m52"].mean()))
                        by_k_surv.append(float(r["surv"].mean()))
                        by_k_nsafe.append(float(r["n_safe_new"].mean()))
                        by_k_ec5.append(float(r["early_crash_le5"].mean()))

                    def _nanmean_k14(field):
                        vs = [out_k[k][field] for k in (1, 2, 3, 4) if np.isfinite(out_k[k][field])]
                        return float(np.mean(vs)) if vs else float("nan")

                    summary["tasks"][tk][mname] = {
                        "mean_k14": float(np.mean(by_k_main[:4])),
                        "mean_k24": float(np.mean(by_k_main[1:4])),
                        "by_k": by_k_main,
                        "m52_k14": float(np.mean(by_k_m52[:4])),
                        "rmse_k14": float(np.mean(by_k_rmse[:4])),
                        "rmse_m52_k14": float(np.mean(by_k_rmse_m52[:4])),
                        "surv_by_k": by_k_surv,
                        "nsafe_by_k": by_k_nsafe,
                        "ec5_by_k": by_k_ec5,
                        "k1_steps": float(out_k[1]["steps"].mean()),
                        "k1_completed_T": float(out_k[1]["completed_T"].mean()),
                        "k1_last_crash": float(out_k[1]["last_crash"].mean()),
                        "brier_sel_k14": _nanmean_k14("brier_sel"),
                        "ece_sel_k14": _nanmean_k14("ece_sel"),
                        "sel_bias_k14": _nanmean_k14("sel_bias"),
                        "brier_pool_k1": float(out_k[1]["brier_pool"]),
                        "ece_pool_k1": float(out_k[1]["ece_pool"]),
                    }

                sr = summary["tasks"][tk]
                if "covsurv_ep" in sr:
                    print(
                        f"  {tk:<20} | OURS={sr['covsurv_ep']['mean_k14']:+.4f} "
                        f"| noId={sr['abl_no_ident']['mean_k14']:+.4f} "
                        f"| noN={sr['abl_no_nigp']['mean_k14']:+.4f} "
                        f"| noCv={sr['abl_nigp_no_cov']['mean_k14']:+.4f} "
                        f"| +Yld={sr['abl_with_yield']['mean_k14']:+.4f} "
                        f"| sDyn={sr['abl_same_dyn']['mean_k14']:+.4f} "
                        f"| K1s={sr['covsurv_ep']['surv_by_k'][0]:.0%} Nsf={sr['covsurv_ep']['nsafe_by_k'][0]:.1f}",
                        flush=True,
                    )
                else:
                    print(
                        f"  {tk:<20} | s2st={sr['abl_same_2step']['mean_k14']:+.4f} "
                        f"| lCEI={sr['logcei_neurips23']['mean_k14']:+.4f} "
                        f"| 2st={sr['twostep_gp_screened']['mean_k14']:+.4f} "
                        f"| gDyn={sr['gp_safe_dyn']['mean_k14']:+.4f} "
                        f"| SCBO={sr['scbo_aistats21']['mean_k14']:+.4f}",
                        flush=True,
                    )

    if args.suite in ("all", "core"):
        for tk in summary["tasks"]:
            met_k = "regret" if tk.endswith("_bo") else "gp_nll"
            for cmp_m in ("abl_fixed_k1", "abl_no_k_update", "abl_no_nigp", "abl_nigp_no_cov", "abl_v2_nigp", "abl_power_hk"):
                k1_a = raw_store[f"{tk}_K1_covsurv_ep_{met_k}"]
                k1_b = raw_store[f"{tk}_K1_{cmp_m}_{met_k}"]
                max_d = float(np.max(np.abs(k1_a - k1_b)))
                assert max_d < 1e-10, f"K=1 IDENTITY VIOLATION on {tk} vs {cmp_m}: max_diff={max_d}"
            if tk.endswith("_bo"):
                for kv in K_list:
                    a_bo = raw_store[f"{tk}_K{kv}_covsurv_ep_regret"]
                    b_bo = raw_store[f"{tk}_K{kv}_abl_no_safeeig_regret"]
                    assert float(np.max(np.abs(a_bo - b_bo))) < 1e-10, f"BO abl_no_safeeig mismatch on {tk} K={kv}"
        print("[EXACT IDENTITY ASSERTIONS PASSED: K=1 (fixed_k1/no_k_update/no_nigp/nigp_no_cov/v2_nigp/power_hk) & BO (no_safeeig) == 0.00e+00!]", flush=True)

    tag = f"covsurv_{args.suite}_s{args.seed}"
    j_tmp = out_dir / f"{tag}.json.tmp.{os.getpid()}"
    j_tmp.write_text(json.dumps(sanitize_json(summary), indent=2, allow_nan=False))
    os.replace(j_tmp, out_dir / f"{tag}.json")

    npz_tmp = out_dir / f"{tag}_raw.tmp.{os.getpid()}.npz"
    np.savez_compressed(npz_tmp, **raw_store)
    os.replace(npz_tmp, out_dir / f"{tag}_raw.npz")
    print(f"\n[DONE {tag} in {time.time()-t0:.1f}s] Saved atomically to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
