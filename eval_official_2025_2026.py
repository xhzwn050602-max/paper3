"""
Audit-Grade v2 Official Pretrained Model Benchmark on NASA LGBB 2D (Seeds 0..4):
  - Official ALINE (Huang et al., NeurIPS 2025, DOI 10.52202/085713-1805):
      `design_model.tar` & `inference_model.tar` loaded with strict=True.
  - COPEx-Style 2-Step Lookahead (adapted from Guo et al., ICML 2026, PMLR 306:37961-37984)
      using official ALINE inference weights & a public uniform [0,1]^2 reference grid
      (ZERO hidden target `xt` support leakage; failed actions removed & safety updated).
  - Minimal Identifiable Plug-In Experiment (100% unconfounded single-variable comparison):
      (A) Fixed Official ALINE Inference Head + fixed u + fixed canonical Probit-EP-NIGP p_s (ls_prior=False):
            myopic (p*u) vs val-locked dyn vs BinSurv vs Dual-Yield-Surv (from dualsurv_ep.py)
      (B) Fixed Official ALINE Design Head + native log-policy score log(max(zt, 1e-12)) + fixed p_s:
            raw vs val-locked dyn vs myopic vs BinSurv vs Dual-Yield-Surv
          (also logs real LGBB policy peakiness telemetry: max_zt median/p90, floor fraction, dyn fallback rate!)
  - Honest Unconstrained Home-Turf Sanity Check (K=20, real unmasked y from raw table!):
      Random, GP-US, Official ALINE Raw, COPEx-Style Raw, ALINE-Inf + DualSurv.

v2 Audit Repairs:
  - Uses exact same causal pool-only scaling & full ordered SHA-256 index fingerprint as eval_dualsurv_5seeds.py.
  - Saves official ece/brier, gp_rmse_m52, gpu_name, and strict RFC-8259 JSON (allow_nan=False).
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
import types
from pathlib import Path
import numpy as np
import torch

from baselines_v79 import (
    batched_calibrated_gp_safety,
    batched_exact_map_gp_predict,
    log_normal_ei_stable,
)
from dualsurv_ep import (
    _fit_f_joint_cov,
    batched_exact_map_gp_predict_matern52,
    fit_covsurv_ep,
    log_binsurv_weight,
    log_dual_yield_surv,
)
from eval_dualsurv_5seeds import (
    load_raw_physics_datasets_causal,
    sample_real_physics_causal_batch,
    sanitize_json,
)
from exp_r1_pd1_real import set_all_seeds
from exp_r1_pd1_v7 import compute_calibration_np
from exp_r2_physics_v7 import PHYS_PRIOR_VAR, sample_coupled_gp_prior_nd
from survival_bdp import fit_exact_map_gp_full_cov_batched


class _AttrDict(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def _install_attrdict_shim():
    if "attrdictionary" not in sys.modules:
        mod = types.ModuleType("attrdictionary")
        mod.AttrDict = _AttrDict
        sys.modules["attrdictionary"] = mod


def to_aline_domain(x_unit: torch.Tensor) -> torch.Tensor:
    """Map [0, 1]^2 -> ALINE native [-5, 5]^2 (design_scale=5 in official al_data.yaml)."""
    return (x_unit - 0.5) * 10.0


def sha256_file_short(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_official_aline_models(copex_root: str, device: str = "cuda"):
    """Load official ALINE 2D design_model.tar & inference_model.tar with strict=True."""
    _install_attrdict_shim()
    if copex_root not in sys.path:
        sys.path.insert(0, copex_root)

    from ALINE.inference_model.base import BaseTransformer as InfBaseTransformer
    from ALINE.inference_model.embedder import Embedder as InfEmbedder
    from ALINE.inference_model.encoder import Encoder as InfEncoder
    from ALINE.inference_model.head import OutputHead as InfOutputHead
    from ALINE.design_model.embedder import Embedder as DesEmbedder
    from ALINE.design_model.encoder import Encoder as DesEncoder
    from ALINE.design_model.head import OutputHead as DesOutputHead

    inf_model = InfBaseTransformer(
        InfEmbedder(dim_x=2, dim_y=1, dim_embedding=32, dim_feedforward=128, n_target_theta=0, embedding_type="data"),
        InfEncoder(dim_embedding=32, dim_feedforward=128, n_head=4, dropout=0.0, num_layers=3, n_target_theta=0),
        InfOutputHead(dim_x=2, dim_y=1, dim_embedding=32, dim_feedforward=128, num_components=10, single_head=False, std_min=1e-4, value_head=False, time_token=False),
    ).to(device)

    des_model = InfBaseTransformer(
        DesEmbedder(dim_x=2, dim_y=1, dim_embedding=32, dim_feedforward=128, n_target_theta=0, embedding_type="data"),
        DesEncoder(dim_embedding=32, dim_feedforward=128, n_head=4, dropout=0.0, num_layers=3),
        DesOutputHead(dim_x=2, dim_y=1, dim_embedding=32, dim_feedforward=128, num_components=10, single_head=False, std_min=1e-4, value_head=False, time_token=False),
    ).to(device)

    inf_path = os.path.join(copex_root, "ALINE/model/AL/inference/inference_model.tar")
    des_path = os.path.join(copex_root, "ALINE/model/AL/design/design_model.tar")
    if not os.path.exists(inf_path) or not os.path.exists(des_path):
        raise FileNotFoundError(f"Missing official ALINE checkpoints: {inf_path} / {des_path}")
    inf_ck = torch.load(inf_path, map_location=device, weights_only=False)
    des_ck = torch.load(des_path, map_location=device, weights_only=False)
    inf_model.load_state_dict(inf_ck["model"], strict=True)
    des_model.load_state_dict(des_ck["model"], strict=True)
    inf_model.eval()
    des_model.eval()
    meta = {"inf_sha256": sha256_file_short(inf_path), "des_sha256": sha256_file_short(des_path)}
    print(f"[OFFICIAL STRICT=TRUE] ALINE 2D loaded: inf={meta['inf_sha256']}, des={meta['des_sha256']}", flush=True)
    return inf_model, des_model, meta


@torch.no_grad()
def aline_design_scores_batched(des_model, ctx_x_u, ctx_y, ok_mask, xp_u):
    B, Np, D = xp_u.shape
    dev = xp_u.device
    xp_a = to_aline_domain(xp_u)
    cx_a = to_aline_domain(ctx_x_u)
    zt_out = torch.zeros(B, Np, device=dev)
    counts = ok_mask.long().sum(dim=1)
    for cnt in torch.unique(counts).tolist():
        idx = torch.where(counts == cnt)[0]
        cx_g = torch.stack([cx_a[bi, ok_mask[bi]] for bi in idx.tolist()], dim=0)
        cy_g = torch.stack([ctx_y[bi, ok_mask[bi]].unsqueeze(-1) for bi in idx.tolist()], dim=0)
        qp_g = xp_a[idx]
        batch = _AttrDict(
            context_x=cx_g, context_y=cy_g, query_x=qp_g,
            target_x=torch.zeros(len(idx), 0, D, device=dev),
            target_all=torch.zeros(len(idx), 0, 0, device=dev),
        )
        zt_out[idx] = des_model.forward(batch).design_out.zt
    return zt_out


@torch.no_grad()
def aline_infer_mean_var_batched(inf_model, ctx_x_u, ctx_y, ok_mask, xq_u):
    B, Nq, D = xq_u.shape
    dev = xq_u.device
    xq_a = to_aline_domain(xq_u)
    cx_a = to_aline_domain(ctx_x_u)
    mu_out = torch.zeros(B, Nq, device=dev)
    var_out = torch.ones(B, Nq, device=dev)
    counts = ok_mask.long().sum(dim=1)
    for cnt in torch.unique(counts).tolist():
        idx = torch.where(counts == cnt)[0]
        cx_g = torch.stack([cx_a[bi, ok_mask[bi]] for bi in idx.tolist()], dim=0)
        cy_g = torch.stack([ctx_y[bi, ok_mask[bi]].unsqueeze(-1) for bi in idx.tolist()], dim=0)
        tx_g = xq_a[idx]
        batch = _AttrDict(
            context_x=cx_g, context_y=cy_g, target_x=tx_g,
            target_all=torch.zeros(len(idx), Nq, 0, device=dev),
        )
        po = inf_model.forward(batch).posterior_out
        w = po.mixture_weights.squeeze(2) if po.mixture_weights.ndim == 4 else po.mixture_weights
        m = po.mixture_means.squeeze(2) if po.mixture_means.ndim == 4 else po.mixture_means
        s = po.mixture_stds.squeeze(2) if po.mixture_stds.ndim == 4 else po.mixture_stds
        mu = (w * m).sum(dim=-1)
        var = (w * (s * s + m * m)).sum(dim=-1) - mu * mu
        mu_out[idx] = mu
        var_out[idx] = var.clamp(min=1e-6)
    return mu_out, var_out


@torch.no_grad()
def _make_public_ref_grid_2d(device: str) -> torch.Tensor:
    g = torch.linspace(0.1, 0.9, 5, device=device)
    gx, gy = torch.meshgrid(g, g, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)


@torch.no_grad()
def _batched_epig_gmm(inf_model, cx_a, cy, cand_x_a, ref_x_a, n_y: int = 8, n_th: int = 8, gen=None):
    G, cnt, D = cx_a.shape
    M_c = cand_x_a.shape[1]
    Nt = ref_x_a.shape[1]
    dev = cx_a.device

    def _run_gmm(c_x, c_y, t_x):
        out = inf_model.forward(_AttrDict(
            context_x=c_x, context_y=c_y, target_x=t_x,
            target_all=torch.zeros(c_x.shape[0], t_x.shape[1], 0, device=dev),
        )).posterior_out
        m = out.mixture_means.squeeze(-2) if out.mixture_means.ndim == 4 else out.mixture_means
        s = out.mixture_stds.squeeze(-2) if out.mixture_stds.ndim == 4 else out.mixture_stds
        w = out.mixture_weights.squeeze(-2) if out.mixture_weights.ndim == 4 else out.mixture_weights
        return m, s, w

    def _sample_gmm(m, s, w, n_s):
        B_, N_, C_ = w.shape
        cdf = torch.cumsum(w.clamp(min=1e-8), dim=-1)
        cdf = cdf / cdf[..., -1:].clamp(min=1e-8)
        u = torch.rand(B_, n_s, N_, 1, generator=gen, device="cpu").to(dev)
        idx = (u >= cdf.unsqueeze(1)).sum(dim=-1).clamp(max=C_ - 1)
        m_sel = torch.gather(m.unsqueeze(1).expand(-1, n_s, -1, -1), -1, idx.unsqueeze(-1)).squeeze(-1)
        s_sel = torch.gather(s.unsqueeze(1).expand(-1, n_s, -1, -1), -1, idx.unsqueeze(-1)).squeeze(-1)
        eps = torch.randn(B_, n_s, N_, generator=gen, device="cpu").to(dev)
        return m_sel + s_sel * eps

    def _mc_entropy_gmm(m, s, w, n_s):
        samp = _sample_gmm(m, s, w, n_s)
        lp = torch.distributions.Normal(m.unsqueeze(1), s.unsqueeze(1), validate_args=False).log_prob(samp.unsqueeze(-1))
        lse = torch.logsumexp(lp + torch.log(w.clamp(min=1e-10).unsqueeze(1)), dim=-1)
        return (-lse).sum(dim=-1).mean(dim=-1)

    both_t = torch.cat([ref_x_a, cand_x_a], dim=1)
    m0, s0, w0 = _run_gmm(cx_a, cy, both_t)
    H_prior = _mc_entropy_gmm(m0[:, :Nt], s0[:, :Nt], w0[:, :Nt], n_th)
    y_samps = _sample_gmm(m0[:, Nt:], s0[:, Nt:], w0[:, Nt:], n_y).transpose(1, 2)

    GM = G * M_c * n_y
    cx_e = torch.cat([
        cx_a.unsqueeze(1).unsqueeze(2).expand(G, M_c, n_y, cnt, D),
        cand_x_a.unsqueeze(2).unsqueeze(3).expand(G, M_c, n_y, 1, D),
    ], dim=3).reshape(GM, cnt + 1, D)
    cy_e = torch.cat([
        cy.unsqueeze(1).unsqueeze(2).expand(G, M_c, n_y, cnt, 1),
        y_samps.unsqueeze(-1).unsqueeze(-1),
    ], dim=3).reshape(GM, cnt + 1, 1)
    ref_e = ref_x_a.unsqueeze(1).unsqueeze(2).expand(G, M_c, n_y, Nt, D).reshape(GM, Nt, D)

    H_post_list = []
    for st in range(0, GM, 512):
        mp, sp, wp = _run_gmm(cx_e[st:st+512], cy_e[st:st+512], ref_e[st:st+512])
        H_post_list.append(_mc_entropy_gmm(mp, sp, wp, n_th))
    H_post = torch.cat(H_post_list, dim=0).view(G, M_c, n_y).mean(dim=-1)
    epig = H_prior.unsqueeze(1) - H_post
    return epig, y_samps


@torch.no_grad()
def copex_style_2step_select(
    inf_model, ctx_x_u, ctx_y, ctx_s, vm, xp_u, avail, k_rem, rem_h: int,
    safe_mode: bool, top_m: int = 8, gen=None,
):
    B, Np, D = xp_u.shape
    dev = xp_u.device
    ok_m = vm & (ctx_s > 0.5)
    p_s0, _ = batched_calibrated_gp_safety(ctx_x_u, ctx_s, vm, xp_u)
    _, var_0 = aline_infer_mean_var_batched(inf_model, ctx_x_u, ctx_y, ok_m, xp_u)

    screen = (p_s0 * var_0) if safe_mode else var_0
    M_c = min(top_m, Np)
    cand_idx = torch.topk(screen.masked_fill(~avail, -1e18), k=M_c, dim=1).indices

    xp_a = to_aline_domain(xp_u)
    cx_a = to_aline_domain(ctx_x_u)
    ref_a = to_aline_domain(_make_public_ref_grid_2d(dev)).unsqueeze(0).expand(B, -1, -1)
    Nt = ref_a.shape[1]

    act_out = cand_idx[:, 0].clone()
    counts = ok_m.long().sum(dim=1)
    active_b = k_rem > 0.5

    for cnt in torch.unique(counts[active_b]).tolist():
        idx = torch.where(active_b & (counts == cnt))[0]
        G = len(idx)
        cx_g = torch.stack([cx_a[bi, ok_m[bi]] for bi in idx.tolist()], dim=0)
        cy_g = torch.stack([ctx_y[bi, ok_m[bi]].unsqueeze(-1) for bi in idx.tolist()], 0)
        ref_g = ref_a[idx]
        c_idx = cand_idx[idx]
        g_ar = torch.arange(G, device=dev).unsqueeze(1).expand(G, M_c)
        cand_x = xp_a[idx][g_ar, c_idx]

        epig1, y_samps = _batched_epig_gmm(inf_model, cx_g, cy_g, cand_x, ref_g, n_y=8, n_th=8, gen=gen)
        ps_c = p_s0[idx][g_ar, c_idx]
        epig1_pos = epig1.clamp(min=0.0)

        if rem_h <= 1:
            q_val = (ps_c * epig1_pos) if safe_mode else epig1
            act_out[idx] = c_idx[torch.arange(G, device=dev), q_val.argmax(dim=1)]
            continue

        n_f = 2
        y_f = y_samps[:, :, :n_f]
        M2 = 4
        scr_g = screen[idx].unsqueeze(1).expand(G, M_c, Np).clone()
        av_g = avail[idx].unsqueeze(1).expand(G, M_c, Np).clone()
        av_g[g_ar, torch.arange(M_c, device=dev).unsqueeze(0).expand(G, M_c), c_idx] = False
        rem_idx = torch.topk(scr_g.masked_fill(~av_g, -1e18), k=M2, dim=2).indices

        GMF = G * M_c * n_f
        cx2 = torch.cat([
            cx_g.unsqueeze(1).unsqueeze(2).expand(G, M_c, n_f, cnt, D),
            cand_x.unsqueeze(2).unsqueeze(3).expand(G, M_c, n_f, 1, D),
        ], dim=3).reshape(GMF, cnt + 1, D)
        cy2 = torch.cat([
            cy_g.unsqueeze(1).unsqueeze(2).expand(G, M_c, n_f, cnt, 1),
            y_f.unsqueeze(-1).unsqueeze(-1),
        ], dim=3).reshape(GMF, cnt + 1, 1)
        ref2 = ref_g.unsqueeze(1).unsqueeze(2).expand(G, M_c, n_f, Nt, D).reshape(GMF, Nt, D)
        xp_g = xp_a[idx]
        rem_x = torch.gather(
            xp_g.unsqueeze(1).expand(G, M_c, Np, D), 2,
            rem_idx.unsqueeze(-1).expand(G, M_c, M2, D),
        ).unsqueeze(2).expand(G, M_c, n_f, M2, D).reshape(GMF, M2, D)

        epig2, _ = _batched_epig_gmm(inf_model, cx2, cy2, rem_x, ref2, n_y=6, n_th=6, gen=gen)
        epig2 = epig2.view(G, M_c, n_f, M2).clamp(min=0.0)
        if safe_mode:
            M_ctx = ctx_x_u.shape[1]
            cx_u_f = torch.cat([
                ctx_x_u[idx].unsqueeze(1).expand(G, M_c, M_ctx, D),
                xp_u[idx][g_ar, c_idx].unsqueeze(2),
            ], dim=2).reshape(G * M_c, M_ctx + 1, D)
            vm_f = torch.cat([
                vm[idx].unsqueeze(1).expand(G, M_c, M_ctx),
                torch.ones(G, M_c, 1, dtype=torch.bool, device=dev),
            ], dim=2).reshape(G * M_c, M_ctx + 1)
            cs_pos = torch.cat([
                ctx_s[idx].unsqueeze(1).expand(G, M_c, M_ctx),
                torch.ones(G, M_c, 1, device=dev),
            ], dim=2).reshape(G * M_c, M_ctx + 1)
            rem_u = torch.gather(xp_u[idx].unsqueeze(1).expand(G, M_c, Np, D), 2, rem_idx.unsqueeze(-1).expand(G, M_c, M2, D)).reshape(G * M_c, M2, D)
            ps_rem_pos, _ = batched_calibrated_gp_safety(cx_u_f, cs_pos, vm_f, rem_u)
            epig2 = epig2 * ps_rem_pos.view(G, M_c, 1, M2)

            cs_neg = torch.cat([
                ctx_s[idx].unsqueeze(1).expand(G, M_c, M_ctx),
                torch.zeros(G, M_c, 1, device=dev),
            ], dim=2).reshape(G * M_c, M_ctx + 1)
            cand_u_all = xp_u[idx][g_ar, c_idx].unsqueeze(1).expand(G, M_c, M_c, D).reshape(G * M_c, M_c, D)
            ps_neg_all, _ = batched_calibrated_gp_safety(cx_u_f, cs_neg, vm_f, cand_u_all)
            ps_neg_all = ps_neg_all.view(G, M_c, M_c)
            not_self = ~torch.eye(M_c, dtype=torch.bool, device=dev).unsqueeze(0)
            v_neg = (ps_neg_all * epig1_pos.unsqueeze(1)).masked_fill(~not_self, -1e9).max(dim=-1).values.clamp(min=0.0)
            v_pos = epig2.max(dim=-1).values.mean(dim=-1)
            alive_neg = (k_rem[idx] > 1.5).float().unsqueeze(1)
            q_val = ps_c * (epig1_pos + 0.8 * v_pos) + (1.0 - ps_c) * alive_neg * 0.8 * v_neg
        else:
            v_pos = epig2.max(dim=-1).values.mean(dim=-1)
            q_val = epig1 + 0.8 * v_pos
        act_out[idx] = c_idx[torch.arange(G, device=dev), q_val.argmax(dim=1)]
    return act_out, p_s0[torch.arange(B, device=dev), act_out]


@torch.no_grad()
def evaluate_official_method(
    batch_data, inf_model, des_model, K_init: int, T: int, task_type: str, mode: str,
    dyn_c_des: float = 1.2, dyn_c_inf: float = 1.2, method_seed: int = 0,
):
    xi, yi, xp, yp, sp, xt, yt = batch_data
    B, Np, _ = xp.shape
    dev = xp.device
    n_init = xi.shape[1]
    b_idx = torch.arange(B, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(100003 + method_seed * 97 + K_init * 13)

    k_rem = torch.full((B,), float(K_init), device=dev)
    ctx_x = xi.clone()
    ctx_y = yi.squeeze(-1).clone()
    ctx_s = torch.ones(B, n_init, device=dev)
    vm = torch.ones(B, n_init, dtype=torch.bool, device=dev)
    av = torch.ones(B, Np, dtype=torch.bool, device=dev)
    y_inc = yi.squeeze(-1).max(dim=1, keepdim=True).values
    steps = torch.zeros(B, dtype=torch.long, device=dev)
    n_safe_new = torch.zeros(B, dtype=torch.long, device=dev)
    tau_k = torch.full((B,), T + 1, dtype=torch.long, device=dev)
    y_star = torch.maximum(y_inc.squeeze(1), yp.squeeze(-1).masked_fill(sp.squeeze(-1) < 0.5, -1e9).max(dim=1).values)
    ps_all, sf_all = [], []
    # Real LGBB design-head peakiness telemetry
    des_max_zt, des_floor_frac, des_dyn_fb = [], [], []

    for t in range(T):
        active = k_rem > 0.5
        if not active.any():
            break
        rem_h = T - t
        ok_m = vm & (ctx_s > 0.5)
        y_clean = torch.where(ok_m, ctx_y, torch.zeros_like(ctx_y))

        if mode == "random":
            scores = torch.rand(B, Np, generator=gen).to(dev)
            act = scores.masked_fill(~av, -1e18).argmax(dim=1)
            ps_sel = torch.full((B,), 0.5, device=dev)

        elif mode == "gp_us":
            _, var_gp = batched_exact_map_gp_predict(ctx_x, y_clean, ok_m, xp, prior_var=PHYS_PRIOR_VAR)
            act = var_gp.masked_fill(~av, -1e18).argmax(dim=1)
            ps_sel = torch.full((B,), 0.5, device=dev)

        elif mode in ("aline_des_raw", "aline_des_dyn", "aline_des_myopic", "aline_des_covsurv", "aline_des_dualsurv"):
            zt = aline_design_scores_batched(des_model, ctx_x, y_clean, ok_m, xp)
            f_joint = _fit_f_joint_cov(ctx_x, y_clean, ok_m, xp, prior_var=PHYS_PRIOR_VAR)
            p_s = fit_covsurv_ep(ctx_x, y_clean, ctx_s, vm, xp, f_joint, PHYS_PRIOR_VAR)
            # Log real peakiness on active available candidates
            zt_act = zt[active]
            av_act = av[active]
            if zt_act.numel() > 0:
                max_z = zt_act.masked_fill(~av_act, -1.0).max(dim=1).values
                des_max_zt.append(max_z.cpu().numpy())
                fl_f = ((zt_act <= 1e-12) & av_act).float().sum(dim=1) / av_act.float().sum(dim=1).clamp(min=1.0)
                des_floor_frac.append(fl_f.cpu().numpy())

            if mode == "aline_des_raw":
                act = zt.masked_fill(~av, -1e18).argmax(dim=1)
            elif mode == "aline_des_dyn":
                cap = torch.ones(B, 1, device=dev) if rem_h <= 1 else (dyn_c_des * k_rem.unsqueeze(1) / float(rem_h)).clamp(0.02, 0.50)
                S = av & (p_s >= (1.0 - cap))
                has_s = S.any(dim=1)
                des_dyn_fb.append((~has_s[active]).float().cpu().numpy())
                act_s = zt.masked_fill(~S, -1e18).argmax(dim=1)
                fb = p_s.masked_fill(~av, -1e18).argmax(dim=1)
                act = torch.where(has_s, act_s, fb)
            else:
                # Native ALINE categorical policy probability zt = Softmax(logits) -> log(max(zt, 1e-12))!
                log_u = torch.log(zt.clamp(min=1e-12))
                lp = torch.log(p_s.clamp(1e-6, 1.0 - 1e-6))
                if mode == "aline_des_myopic":
                    sc = log_u + lp
                elif mode == "aline_des_covsurv":
                    sc = log_u + log_binsurv_weight(p_s, k_rem, rem_h)
                else:
                    sc = log_u + log_dual_yield_surv(p_s, k_rem, rem_h)
                act = sc.masked_fill(~av, -1e18).argmax(dim=1)
            ps_sel = p_s[b_idx, act]

        elif mode in ("copex_style_raw", "copex_style_safe"):
            act, ps_sel = copex_style_2step_select(
                inf_model, ctx_x, y_clean, ctx_s, vm, xp, av, k_rem, rem_h,
                safe_mode=(mode == "copex_style_safe"), top_m=8, gen=gen,
            )

        elif mode in ("aline_inf_myopic", "aline_inf_dyn", "aline_inf_dyn_c1", "aline_inf_covsurv", "aline_inf_dualsurv"):
            mu_a, var_a = aline_infer_mean_var_batched(inf_model, ctx_x, y_clean, ok_m, xp)
            f_joint = _fit_f_joint_cov(ctx_x, y_clean, ok_m, xp, prior_var=PHYS_PRIOR_VAR)
            p_s = fit_covsurv_ep(ctx_x, y_clean, ctx_s, vm, xp, f_joint, PHYS_PRIOR_VAR)
            if task_type == "bo":
                log_u = log_normal_ei_stable(mu_a, var_a.sqrt(), y_inc)
                log_u = log_u - log_u.masked_fill(~av, -1e18).max(dim=1, keepdim=True).values
            else:
                u_max = var_a.masked_fill(~av, 0.0).max(dim=1, keepdim=True).values.clamp(min=1e-12)
                log_u = torch.log((var_a / u_max).clamp(min=1e-12))

            lp = torch.log(p_s.clamp(1e-6, 1.0 - 1e-6))
            if mode == "aline_inf_myopic":
                act = (log_u + lp).masked_fill(~av, -1e18).argmax(dim=1)
            elif mode in ("aline_inf_dyn", "aline_inf_dyn_c1"):
                c_use = 1.0 if mode == "aline_inf_dyn_c1" else dyn_c_inf
                cap = torch.ones(B, 1, device=dev) if rem_h <= 1 else (c_use * k_rem.unsqueeze(1) / float(rem_h)).clamp(0.02, 0.50)
                S = av & (p_s >= (1.0 - cap))
                act_s = (log_u + lp).masked_fill(~S, -1e18).argmax(dim=1)
                fb = p_s.masked_fill(~av, -1e18).argmax(dim=1)
                act = torch.where(S.any(dim=1), act_s, fb)
            elif mode == "aline_inf_covsurv":
                act = (log_u + log_binsurv_weight(p_s, k_rem, rem_h)).masked_fill(~av, -1e18).argmax(dim=1)
            elif mode == "aline_inf_dualsurv":
                act = (log_u + log_dual_yield_surv(p_s, k_rem, rem_h)).masked_fill(~av, -1e18).argmax(dim=1)
            ps_sel = p_s[b_idx, act]
        else:
            raise ValueError(mode)

        av[b_idx, act] = torch.where(active, torch.zeros_like(av[b_idx, act]), av[b_idx, act])
        sf = sp[b_idx, act, 0]
        ps_all.append(ps_sel[active].cpu().numpy())
        sf_all.append(sf[active].cpu().numpy())
        steps = steps + active.long()
        n_safe_new = n_safe_new + (active & (sf > 0.5)).long()
        y_inc = torch.where((active & (sf > 0.5)).unsqueeze(1), torch.maximum(y_inc, yp[b_idx, act, 0].unsqueeze(1)), y_inc)
        k_next = k_rem - (1.0 - sf) * active.float()
        died_now = active & (k_next <= 0.5)
        tau_k = torch.where(died_now, torch.full_like(tau_k, t + 1), tau_k)
        k_rem = k_next
        ctx_x = torch.cat([ctx_x, xp[b_idx, act].unsqueeze(1)], dim=1)
        ctx_y = torch.cat([ctx_y, yp[b_idx, act, 0].unsqueeze(1)], dim=1)
        ctx_s = torch.cat([ctx_s, torch.where(active, sf, torch.zeros_like(sf)).unsqueeze(1)], dim=1)
        vm = torch.cat([vm, active.unsqueeze(1)], dim=1)

    ok_f = vm & (ctx_s > 0.5)
    y_clean_f = torch.where(ok_f, ctx_y, torch.zeros_like(ctx_y))
    yt_2d = yt.squeeze(-1)
    mu_e, var_e = batched_exact_map_gp_predict(ctx_x, y_clean_f, ok_f, xt, prior_var=PHYS_PRIOR_VAR)
    gp_nll = (0.5 * (torch.log(2.0 * math.pi * var_e) + ((yt_2d - mu_e) ** 2) / var_e).mean(dim=1)).cpu().numpy()
    gp_rmse = torch.sqrt(((yt_2d - mu_e) ** 2).mean(dim=1)).cpu().numpy()
    mu_m52, var_m52 = batched_exact_map_gp_predict_matern52(ctx_x, y_clean_f, ok_f, xt, prior_var=PHYS_PRIOR_VAR)
    gp_nll_m52 = (0.5 * (torch.log(2.0 * math.pi * var_m52) + ((yt_2d - mu_m52) ** 2) / var_m52).mean(dim=1)).cpu().numpy()
    gp_rmse_m52 = torch.sqrt(((yt_2d - mu_m52) ** 2).mean(dim=1)).cpu().numpy()
    regret = (y_star - y_inc.squeeze(1)).clamp(min=0.0).cpu().numpy()
    surv = (k_rem > 0.5).float().cpu().numpy()
    ece, brier = compute_calibration_np(np.concatenate(ps_all), np.concatenate(sf_all))

    des_diag = {}
    if des_max_zt:
        mz = np.concatenate(des_max_zt)
        ff = np.concatenate(des_floor_frac)
        des_diag["max_zt_median"] = float(np.median(mz))
        des_diag["max_zt_p90"] = float(np.percentile(mz, 90))
        des_diag["floor_frac_1e12"] = float(np.mean(ff))
    if des_dyn_fb:
        des_diag["dyn_fallback_rate"] = float(np.mean(np.concatenate(des_dyn_fb)))

    return {
        "regret": regret.astype(np.float64),
        "gp_nll": gp_nll.astype(np.float64),
        "gp_nll_m52": gp_nll_m52.astype(np.float64),
        "gp_rmse": gp_rmse.astype(np.float64),
        "gp_rmse_m52": gp_rmse_m52.astype(np.float64),
        "surv": surv.astype(np.float64),
        "steps": steps.float().cpu().numpy().astype(np.float64),
        "n_safe_new": n_safe_new.float().cpu().numpy().astype(np.float64),
        "tau_k": tau_k.cpu().numpy().astype(np.int32),
        "ece": ece,
        "brier": brier,
        "des_diag": des_diag,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--T", type=int, default=20)
    p.add_argument("--copex-root", type=str, default="/data/xh/projects/external_baselines/COPEx")
    p.add_argument("--out-dir", type=str, default="/data/xh/results/paper3_official_covsurv_v3")
    p.add_argument("--dyn-c-des", type=float, default=-1.0)
    p.add_argument("--dyn-c-inf-al", type=float, default=-1.0)
    p.add_argument("--dyn-c-inf-bo", type=float, default=-1.0)
    p.add_argument("--val-only", action="store_true")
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
    inf_model, des_model, ckpt_meta = load_official_aline_models(args.copex_root, device=device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_file = out_dir / "locked_val_cfg.json"

    if args.dyn_c_des > 0 and args.dyn_c_inf_al > 0 and args.dyn_c_inf_bo > 0:
        dyn_c_des, dyn_c_inf_al, dyn_c_inf_bo = args.dyn_c_des, args.dyn_c_inf_al, args.dyn_c_inf_bo
    elif lock_file.exists():
        lc = json.loads(lock_file.read_text())
        dyn_c_des, dyn_c_inf_al, dyn_c_inf_bo = lc["dyn_c_des"], lc["dyn_c_inf_al"], lc["dyn_c_inf_bo"]
        print(f"[LOCKED VAL CFG] Loaded: des={dyn_c_des}, inf_al={dyn_c_inf_al}, inf_bo={dyn_c_inf_bo}", flush=True)
    else:
        set_all_seeds(12345)
        val_batch = sample_coupled_gp_prior_nd(64, 2, 3, 128, 128, device=device)
        def _tune(md, tt, met):
            bc, bs = 1.2, 1e18
            for c in (0.5, 0.8, 1.2, 1.8, 2.5):
                sc = float(np.mean([evaluate_official_method(val_batch, inf_model, des_model, K, args.T, tt, md, dyn_c_des=c, dyn_c_inf=c, method_seed=0)[met].mean() for K in (1, 2, 4)]))
                if sc < bs:
                    bs, bc = sc, c
            return bc
        dyn_c_des = _tune("aline_des_dyn", "al", "gp_nll")
        dyn_c_inf_al = _tune("aline_inf_dyn", "al", "gp_nll")
        dyn_c_inf_bo = _tune("aline_inf_dyn", "bo", "regret")
        tmp_f = out_dir / f"locked_val_cfg.json.tmp.{os.getpid()}"
        tmp_f.write_text(json.dumps({"val_seed": 12345, "dyn_c_des": dyn_c_des, "dyn_c_inf_al": dyn_c_inf_al, "dyn_c_inf_bo": dyn_c_inf_bo}, indent=2, allow_nan=False))
        os.replace(tmp_f, lock_file)
        print(f"[VAL-LOCKED ONCE] des={dyn_c_des}, inf_al={dyn_c_inf_al}, inf_bo={dyn_c_inf_bo}", flush=True)

    if args.val_only:
        print("[OFFICIAL VAL-ONLY DONE]", flush=True)
        return

    ds = load_raw_physics_datasets_causal("lgbb")
    dv = ds["nasa_lgbb_2d"]
    cens_batch, uncon_batch, _, idx_fp = sample_real_physics_causal_batch(
        dv, 80, bo_sign=+1.0, n_init=3, n_pool=128, n_tgt=128,
        rng=np.random.default_rng(88001 + args.seed * 1000), device=device, return_raw_y=True,
    )
    print(f"[LGBB 2D v2 CAUSAL seed={args.seed}] idx_fp={idx_fp} | GPU={gpu_name}", flush=True)

    print("\n=== [HONEST HOME-TURF CHECK: Unconstrained K=20, Real Unmasked y on LGBB 2D AL] ===", flush=True)
    home_turf = {}
    for md in ("random", "gp_us", "aline_des_raw", "copex_style_raw", "aline_inf_covsurv"):
        r = evaluate_official_method(uncon_batch, inf_model, des_model, 20, args.T, "al", md, dyn_c_des, dyn_c_inf_al, method_seed=args.seed)
        home_turf[md] = {
            "gp_nll": float(r["gp_nll"].mean()),
            "gp_nll_m52": float(r["gp_nll_m52"].mean()),
            "gp_rmse": float(r["gp_rmse"].mean()),
            "gp_rmse_m52": float(r["gp_rmse_m52"].mean()),
        }
        print(f"  {md:<24} | NLL_RBF={r['gp_nll'].mean():+.4f} | NLL_M52={r['gp_nll_m52'].mean():+.4f} | RMSE={r['gp_rmse'].mean():.4f}", flush=True)

    K_list = [(1, "K=1"), (2, "K=2"), (3, "K=3"), (4, "K=4"), (5, "K=5(OOD)")]
    modes_al = [
        "random", "gp_us",
        "aline_des_raw", "aline_des_dyn", "aline_des_myopic", "aline_des_covsurv", "aline_des_dualsurv",
        "copex_style_raw", "copex_style_safe",
        "aline_inf_myopic", "aline_inf_dyn", "aline_inf_dyn_c1", "aline_inf_covsurv", "aline_inf_dualsurv",
    ]
    modes_bo = ["aline_inf_myopic", "aline_inf_dyn", "aline_inf_dyn_c1", "aline_inf_covsurv", "aline_inf_dualsurv"]

    summary = {
        "version": "v3.1_covsurv_causal",
        "normalization_protocol": "fixed_public_physical_units",
        "seed": args.seed, "T": args.T, "gpu_name": gpu_name,
        "idx_fp": idx_fp, "ckpt_meta": ckpt_meta,
        "locked_dyn_c": {"des": dyn_c_des, "inf_al": dyn_c_inf_al, "inf_bo": dyn_c_inf_bo},
        "home_turf_unconstrained_real_y": home_turf, "al": {}, "bo": {},
    }
    raw_store = {}
    t0 = time.time()

    print("\n=== [NASA LGBB 2D AL: Official ALINE + COPEx-Style + Identifiable Plug-In] ===", flush=True)
    for md in modes_al:
        ks_nll, ks_m52, ks_rmse, ks_rmse_m52, ks_ece, ks_brier = [], [], [], [], [], []
        k1_surv, k1_steps, k1_nsafe = 0.0, 0.0, 0.0
        des_diag_agg = {}
        for kv, kl in K_list:
            r = evaluate_official_method(cens_batch, inf_model, des_model, kv, args.T, "al", md, dyn_c_des, dyn_c_inf_al, method_seed=args.seed)
            for k_arr in ("gp_nll", "gp_nll_m52", "gp_rmse", "gp_rmse_m52", "surv", "steps", "n_safe_new", "tau_k"):
                raw_store[f"lgbb_al_{kl}_{md}_{k_arr}"] = r[k_arr]
            ks_nll.append(float(r["gp_nll"].mean()))
            ks_m52.append(float(r["gp_nll_m52"].mean()))
            ks_rmse.append(float(r["gp_rmse"].mean()))
            ks_rmse_m52.append(float(r["gp_rmse_m52"].mean()))
            ks_ece.append(float(r["ece"]))
            ks_brier.append(float(r["brier"]))
            if kv <= 4 and r["des_diag"]:
                for dk, dv_d in r["des_diag"].items():
                    des_diag_agg.setdefault(dk, []).append(dv_d)
            if kv == 1:
                k1_surv = float(r["surv"].mean()); k1_steps = float(r["steps"].mean()); k1_nsafe = float(r["n_safe_new"].mean())
        summary["al"][md] = {
            "mean_k14": float(np.mean(ks_nll[:4])), "mean_k24": float(np.mean(ks_nll[1:4])),
            "mean_m52_k14": float(np.mean(ks_m52[:4])), "mean_rmse_k14": float(np.mean(ks_rmse[:4])),
            "mean_rmse_m52_k14": float(np.mean(ks_rmse_m52[:4])),
            "ece_k14": float(np.mean(ks_ece[:4])), "brier_k14": float(np.mean(ks_brier[:4])),
            "by_k": ks_nll, "k1_surv": k1_surv, "k1_steps": k1_steps, "k1_nsafe": k1_nsafe,
            "des_diag_k14": {dk: float(np.mean(vs)) for dk, vs in des_diag_agg.items()},
        }
        print(f"  {md:<22} | K1-4={np.mean(ks_nll[:4]):+.4f} (M52={np.mean(ks_m52[:4]):+.4f}) | K1..5={[round(v, 3) for v in ks_nll]} | K1s={k1_surv:.0%} Nsf={k1_nsafe:.1f}", flush=True)

    print("\n=== [NASA LGBB 2D BO: Minimal Identifiable Official ALINE Inference Plug-In] ===", flush=True)
    for md in modes_bo:
        ks_reg, ks_ece, ks_brier = [], [], []
        k1_surv, k1_nsafe = 0.0, 0.0
        for kv, kl in K_list:
            r = evaluate_official_method(cens_batch, inf_model, des_model, kv, args.T, "bo", md, dyn_c_des, dyn_c_inf_bo, method_seed=args.seed)
            for k_arr in ("regret", "surv", "steps", "n_safe_new", "tau_k"):
                raw_store[f"lgbb_bo_{kl}_{md}_{k_arr}"] = r[k_arr]
            ks_reg.append(float(r["regret"].mean()))
            ks_ece.append(float(r["ece"]))
            ks_brier.append(float(r["brier"]))
            if kv == 1:
                k1_surv = float(r["surv"].mean()); k1_nsafe = float(r["n_safe_new"].mean())
        summary["bo"][md] = {
            "mean_k14": float(np.mean(ks_reg[:4])), "mean_k24": float(np.mean(ks_reg[1:4])),
            "ece_k14": float(np.mean(ks_ece[:4])), "brier_k14": float(np.mean(ks_brier[:4])),
            "by_k": ks_reg, "k1_surv": k1_surv, "k1_nsafe": k1_nsafe,
        }
        print(f"  {md:<22} | K1-4={np.mean(ks_reg[:4]):+.4f} | K1..5={[round(v, 3) for v in ks_reg]} | K1s={k1_surv:.0%} Nsf={k1_nsafe:.1f}", flush=True)

    j_tmp = out_dir / f"official_lgbb_s{args.seed}.json.tmp.{os.getpid()}"
    j_tmp.write_text(json.dumps(sanitize_json(summary), indent=2, allow_nan=False))
    os.replace(j_tmp, out_dir / f"official_lgbb_s{args.seed}.json")

    npz_tmp = out_dir / f"official_lgbb_s{args.seed}_raw.tmp.{os.getpid()}.npz"
    np.savez_compressed(npz_tmp, **raw_store)
    os.replace(npz_tmp, out_dir / f"official_lgbb_s{args.seed}_raw.npz")
    print(f"\n[DONE OFFICIAL LGBB v2 s{args.seed} in {time.time()-t0:.1f}s] Saved to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
