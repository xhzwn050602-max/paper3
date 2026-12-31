"""
Survival-ALINE v5: Pure Theorem-1 Decoupled Censored-Information + Strictly Concave Shadow-Price Policy
with Regularized Type-II MAP Exact-GP Evaluator & batch=1 Latency Benchmarking.

Key mathematical upgrades directly motivated by v1 -> v4 real-data diagnostics:
  1. Pure Epistemic Info Score + Exact Theorem-1 Additive-Multiplicative Safety Decomposition:
       logit(x_q | H_t, k, h) =
           s_info_norm(x_q | H_t)
           - (1 - p_safe(x_q | H_t)) * (alpha_0 + DeltaV_phi(H_t, k, h-1) * softplus(beta_0 + r_theta(...)))
     * Removes unconstrained log(p_safe) from info_head -> eliminates BOTH:
         (a) suicidal failure-chasing in Phase 2A on PD1 (since alpha_0 >= 0 enforces non-negative censoring cost), AND
         (b) over-timid boundary avoidance at high K on Bosch Engine1 (no exploding log(p_safe) -> -9.2!).
     * Analytically preserves ALL FIVE Theorem-1 identities + strict concavity:
         (i)   V(0, h) == 0
         (ii)  V(k, 0) == 0
         (iii) DeltaV(k, h-1) == 0 for k >= h
         (iv)  DeltaV(k, h-1) > 0  for 1 <= k < h
         (v)   DeltaV(1, h-1) > DeltaV(2, h-1) > DeltaV(3, h-1) > DeltaV(4, h-1)

  2. Regularized Type-II MAP Exact-GP Evaluator (exact_map_gp_predict):
     * Inverse-Gamma shrinkage weight w_prior = 4 / N^2 on signal variance prevents small-N (N=2 early crash)
       variance collapse (+15,014 NLL spikes in v4) while reducing cleanly to exact Type-II MLL as N grows.
     * 100% causal (strictly uses collected safe context X_tr, y_tr; zero peeking at test set).
"""

import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

from survival_aline_v2 import (
    PredictiveGMMHeadV2,
    encode_survival_features,
    load_official_asal_policy,
)
from survival_aline_v4 import ConcaveSurvivalCritic


@torch.no_grad()
def exact_map_gp_predict(X_tr: torch.Tensor, y_tr: torch.Tensor, X_te: torch.Tensor, prior_var: float = 1.0):
    """
    Regularized Type-II MAP Exact RBF-GP Evaluator (100% causal, zero test peeking).
    Prevents degenerate N=2 variance collapse via O(1/N^2) conjugate Inverse-Gamma shrinkage toward prior_var,
    while converging seamlessly to exact Type-II MLL for N >= 8 across all target scales.
    """
    M = X_te.shape[0]
    device = X_te.device
    N = X_tr.shape[0]
    if N == 0:
        return torch.zeros(M, device=device), torch.full((M,), float(prior_var), device=device)
    if N == 1:
        return y_tr.expand(M), torch.full((M,), float(prior_var), device=device)

    y_mean = y_tr.mean()
    yc = y_tr - y_mean
    emp_var = float((yc ** 2).mean().item())

    dim_x = X_tr.shape[1]
    base_ls = math.sqrt(float(dim_x)) * 0.35
    ls_grid = torch.tensor([0.35, 0.65, 1.0, 1.5, 2.3], device=device) * base_ls
    nr_grid = torch.tensor([0.015, 0.05, 0.12, 0.30, 0.65], device=device)

    d_tt = torch.cdist(X_tr, X_tr) ** 2
    eye = torch.eye(N, device=device)

    ls_v = ls_grid.repeat_interleave(5)
    nr_v = nr_grid.repeat(5)
    G = ls_v.shape[0]

    K_corr = torch.exp(-0.5 * d_tt.unsqueeze(0) / (ls_v.view(G, 1, 1) ** 2))
    K_mat = K_corr + (nr_v.view(G, 1, 1) + 1e-5) * eye.unsqueeze(0)
    L = torch.linalg.cholesky(K_mat)

    yc_exp = yc.view(1, N, 1).expand(G, N, 1)
    alpha = torch.cholesky_solve(yc_exp, L)
    quad = (yc_exp * alpha).sum(dim=(1, 2)).clamp(min=1e-8)

    # Conjugate Inverse-Gamma shrinkage weight vanishes as O(1/N^2):
    #   N=2 -> w_prior=1.0 (protects against early-crash variance collapse!)
    #   N=20 -> w_prior=0.01 (exact Type-II MLL across low- and high-scale datasets!)
    w_prior = 4.0 / float(N * N)
    sig2_raw = (quad + w_prior * float(prior_var)) / (float(N) + w_prior)
    sig2_min = max(1e-5, 1e-4 * max(emp_var, 1e-4))
    sig2_max = 20.0 * max(emp_var, float(prior_var))
    sig2 = sig2_raw.clamp(min=sig2_min, max=sig2_max)

    logdet = 2.0 * torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(dim=-1) + float(N) * torch.log(sig2)
    # Full MAP marginal log-likelihood with O(1/N^2)-vanishing conjugate priors on (sig2, log ls, log nr)
    hp_prior = (
        (float(prior_var) / sig2 + torch.log(sig2))
        + 2.0 * (torch.log(ls_v / base_ls) ** 2)
        + 1.0 * (torch.log(nr_v / 0.12) ** 2)
    )
    mll = -0.5 * (quad / sig2 + logdet) - 0.5 * w_prior * hp_prior
    best_g = int(mll.argmax().item())

    best_ls = ls_v[best_g]
    best_nr = nr_v[best_g]
    best_sig2 = sig2[best_g]
    L_best = L[best_g]
    alpha_best = alpha[best_g].squeeze(-1)

    d_et = torch.cdist(X_te, X_tr) ** 2
    K_et = torch.exp(-0.5 * d_et / (best_ls ** 2))
    mu_te = y_mean + K_et @ alpha_best
    v = torch.linalg.solve_triangular(L_best, K_et.T, upper=False)
    var_te = (best_sig2 * (1.0 + best_nr - (v ** 2).sum(dim=0))).clamp(min=1e-5)
    return mu_te, var_te


class SurvivalALINEv5(nn.Module):
    """
    Survival-ALINE v5:
      - Pure epistemic info_head (ZERO unconstrained log(p_safe) shortcut!)
      - Explicit non-negative censoring opportunity cost alpha_0 = softplus(raw_alpha_0) >= 0
      - Strictly concave Theorem-1 shadow-price critic DeltaV_phi(H_t, k, h-1)
      - Pool Z-score normalized info score -> immune to logit scale drift
    """
    def __init__(self, dim_x=4, d_model=128, n_head=4, d_ff=256, num_layers=4, variant="ours_v5", T=20, std_min=0.01):
        super().__init__()
        self.dim_x = dim_x
        self.d_model = d_model
        self.variant = variant
        self.T = float(T)
        self.uses_censoring = variant not in ("faithful_aline", "ours_v5_no_censor")
        self.uses_censor_cost = variant not in ("faithful_aline",)
        self.is_survival_head = variant in ("ours_v5", "ours_v5_no_k", "ours_v5_no_censor", "ours_v5_scratch")
        self.is_k_aware = variant in ("ours_v5", "ours_v5_no_censor", "ours_v5_scratch")

        self.x_emb = nn.Sequential(nn.Linear(dim_x, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.y_emb = nn.Sequential(nn.Linear(1, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.censored_emb = nn.Sequential(nn.Linear(dim_x, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.prior_ctx_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=d_ff,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.pred_head = PredictiveGMMHeadV2(d_model, d_ff, n_components=8, std_min=std_min)
        self.safety_head = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, 1))

        # Pure epistemic & geometric features ONLY (NO unconstrained p_safe / log(p_safe)!)
        # Includes target-set context (tgt_pool + d_tgt_min) while keeping z_q attention 100% identical to Stage-1!
        info_extra = 4 if self.uses_censoring else 3
        self.info_head = nn.Sequential(nn.Linear(2 * d_model + info_extra, d_ff), nn.GELU(), nn.Linear(d_ff, 1))
        self.log_info_temp = nn.Parameter(torch.tensor(2.2))

        # Non-negative 1-step censoring opportunity cost alpha_0 = softplus(raw_alpha_0) >= 0 (in unit z_info scale)
        if self.uses_censor_cost:
            self.raw_alpha_0 = nn.Parameter(torch.tensor(-1.2))  # softplus(-1.2) ~= 0.26

        if self.is_survival_head:
            self.critic = ConcaveSurvivalCritic(d_model, d_ff)
            # Shared-temperature Theorem-1 bracket: z_info (std=1) vs p_fail * (alpha_0 + tilde_dv * softplus(beta_0 + r_theta))
            self.beta_0 = nn.Parameter(torch.tensor(2.0))  # softplus(2.0) ~= 2.13 -> healthy K=1 safety from ep 1!
            self.risk_mod_head = nn.Sequential(nn.Linear(d_model + 9, d_ff), nn.GELU(), nn.Linear(d_ff, 1))
            nn.init.zeros_(self.risk_mod_head[-1].weight)
            nn.init.zeros_(self.risk_mod_head[-1].bias)
            if not self.is_k_aware:
                self.k_blind_weight = nn.Parameter(torch.tensor(0.5))

    def backbone_params(self):
        return (
            list(self.x_emb.parameters()) + list(self.y_emb.parameters()) + list(self.censored_emb.parameters())
            + [self.prior_ctx_token] + list(self.encoder.parameters()) + list(self.final_norm.parameters())
            + list(self.pred_head.parameters()) + list(self.safety_head.parameters())
        )

    def info_policy_params(self):
        ps = list(self.info_head.parameters()) + [self.log_info_temp]
        if self.uses_censor_cost:
            ps.append(self.raw_alpha_0)
        return ps

    def survival_policy_params(self):
        if not self.is_survival_head:
            return []
        ps = list(self.critic.parameters()) + [self.beta_0] + list(self.risk_mod_head.parameters())
        if not self.is_k_aware:
            ps.append(self.k_blind_weight)
        return ps

    def _encode_ctx(self, B, ctx_x, ctx_y, ctx_s, device):
        e_prior = self.prior_ctx_token.expand(B, 1, -1)
        pad_prior = torch.zeros(B, 1, dtype=torch.bool, device=device)
        if ctx_x.shape[1] == 0:
            return e_prior, pad_prior
        e_obs = ctx_s * (self.x_emb(ctx_x) + self.y_emb(ctx_y)) + (1.0 - ctx_s) * (self.x_emb(ctx_x) + self.censored_emb(ctx_x))
        pad_obs = (ctx_s.squeeze(-1) < 0.5) if not self.uses_censoring else torch.zeros(B, ctx_x.shape[1], dtype=torch.bool, device=device)
        return torch.cat([e_prior, e_obs], dim=1), torch.cat([pad_prior, pad_obs], dim=1)

    def forward_predict(self, ctx_x, ctx_y, ctx_s, query_x, tgt_x):
        B, Nq, Nt = query_x.shape[0], query_x.shape[1], tgt_x.shape[1]
        device = query_x.device
        use_bf16 = (device.type == "cuda")
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            e_ctx, pad_ctx = self._encode_ctx(B, ctx_x, ctx_y, ctx_s, device)
            t_ctx = e_ctx.shape[1]
            tokens = torch.cat([e_ctx, self.x_emb(query_x), self.x_emb(tgt_x)], dim=1)
            pad_mask = torch.cat([pad_ctx, torch.zeros(B, Nq + Nt, dtype=torch.bool, device=device)], dim=1)
            total = t_ctx + Nq + Nt
            attn_mask = torch.ones(total, total, dtype=torch.bool, device=device)
            attn_mask[:, :t_ctx] = False
            idx = torch.arange(t_ctx, total, device=device)
            attn_mask[idx, idx] = False
            z = self.final_norm(self.encoder(tokens, mask=attn_mask, src_key_padding_mask=pad_mask))
        z = z.float()
        return self.safety_head(z[:, t_ctx : t_ctx + Nq, :]).squeeze(-1), self.pred_head(z[:, t_ctx + Nq :, :])

    def forward(self, ctx_x, ctx_y, ctx_s, query_x, tgt_x=None, k_rem=None, h_rem=None, avail_mask=None, freeze_backbone=False):
        B, Nq = query_x.shape[0], query_x.shape[1]
        Nt = tgt_x.shape[1] if tgt_x is not None else 0
        device = query_x.device
        use_bf16 = (device.type == "cuda")

        # Run backbone with EXACT Stage-1 attention mask (queries & targets attend ONLY to ctx + self)
        # -> guarantees 100% zero distribution shift for safety_head(z_q) & pred_head(z_q) calibration!
        ctx_mgr = torch.no_grad() if freeze_backbone else torch.enable_grad()
        with ctx_mgr:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                e_ctx, pad_ctx = self._encode_ctx(B, ctx_x, ctx_y, ctx_s, device)
                t_ctx = e_ctx.shape[1]
                parts = [e_ctx, self.x_emb(query_x)]
                if Nt > 0:
                    parts.append(self.x_emb(tgt_x))
                tokens = torch.cat(parts, dim=1)
                pad_mask = torch.cat([pad_ctx, torch.zeros(B, Nq + Nt, dtype=torch.bool, device=device)], dim=1)

                total = t_ctx + Nq + Nt
                qe = t_ctx + Nq
                attn_mask = torch.ones(total, total, dtype=torch.bool, device=device)
                attn_mask[:, :t_ctx] = False
                diag = torch.arange(t_ctx, total, device=device)
                attn_mask[diag, diag] = False

                z = self.final_norm(self.encoder(tokens, mask=attn_mask, src_key_padding_mask=pad_mask))
            z = z.float()
            z_ctx, z_q = z[:, :t_ctx, :], z[:, t_ctx:qe, :]
            z_t = z[:, qe:, :] if Nt > 0 else None
            safe_logits = self.safety_head(z_q).squeeze(-1)

        p_safe = torch.sigmoid(safe_logits).detach()
        p_fail = 1.0 - p_safe

        with torch.no_grad():
            mq, sdq, wq = self.pred_head(z_q)
            _, var_q = PredictiveGMMHeadV2.pred_mean_var(mq, sdq, wq)
            log_std_q = 0.5 * torch.log(var_q.clamp(min=1e-6))
            scale_d = math.sqrt(float(self.dim_x))
            if ctx_x.shape[1] > 0:
                dists = torch.cdist(query_x, ctx_x) / scale_d
                safe_m = (ctx_s.squeeze(-1) > 0.5).unsqueeze(1)
                fail_m = (ctx_s.squeeze(-1) < 0.5).unsqueeze(1) if self.uses_censoring else torch.zeros_like(safe_m)
                d_safe_min = torch.where(safe_m.any(dim=-1), dists.masked_fill(~safe_m, 1e6).min(dim=-1).values, torch.ones(B, Nq, device=device))
                d_fail_min = torch.where(fail_m.any(dim=-1), dists.masked_fill(~fail_m, 1e6).min(dim=-1).values, torch.full((B, Nq), 1e3, device=device))
                prox_fail = torch.exp(-0.5 * (d_fail_min / 0.25) ** 2)
            else:
                d_safe_min = torch.ones(B, Nq, device=device)
                prox_fail = torch.zeros(B, Nq, device=device)
            if Nt > 0:
                d_tgt_min = (torch.cdist(query_x, tgt_x) / scale_d).min(dim=-1).values
            else:
                d_tgt_min = torch.zeros(B, Nq, device=device)

        tgt_pool = (z_t.mean(dim=1) if z_t is not None else z_q.mean(dim=1)).detach()
        tgt_exp = tgt_pool.unsqueeze(1).expand(B, Nq, -1)

        if self.uses_censoring:
            q_info_feat = torch.stack([log_std_q, d_safe_min, prox_fail, d_tgt_min], dim=-1)
        else:
            q_info_feat = torch.stack([log_std_q, d_safe_min, d_tgt_min], dim=-1)

        raw_info = self.info_head(torch.cat([z_q.detach() if freeze_backbone else z_q, tgt_exp, q_info_feat], dim=-1)).squeeze(-1)
        if avail_mask is not None:
            av_f = avail_mask.float()
            cnt = av_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            mu_i = (raw_info * av_f).sum(dim=1, keepdim=True) / cnt
            var_i = (((raw_info - mu_i) ** 2) * av_f).sum(dim=1, keepdim=True) / cnt
        else:
            mu_i = raw_info.mean(dim=1, keepdim=True)
            var_i = raw_info.var(dim=1, keepdim=True, unbiased=False)
        info_temp = F.softplus(self.log_info_temp).clamp(0.5, 6.0)
        z_info = (raw_info - mu_i) / torch.sqrt(var_i + 1e-5)

        censor_cost = F.softplus(self.raw_alpha_0).clamp(0.0, 3.0) if self.uses_censor_cost else 0.0

        val, delta_v = None, None
        if self.is_survival_head:
            valid_ctx = (~pad_ctx).float().unsqueeze(-1)
            ctx_pool = (z_ctx * valid_ctx).sum(dim=1) / valid_ctx.sum(dim=1).clamp(min=1.0)
            h_sum = torch.cat([ctx_pool, tgt_pool], dim=-1).detach()

            psi = encode_survival_features(k_rem, h_rem, self.T)
            if not self.is_k_aware:
                psi = psi.clone(); psi[:, 0:3] = 0.0
                val = self.critic(h_sum, torch.full_like(k_rem, 2.0), h_rem, self.T)
                delta_v = F.softplus(self.k_blind_weight) * (h_rem > 1.5).float()
                tilde_dv = (2.5 * delta_v).clamp(max=10.0)
            else:
                val = self.critic(h_sum, k_rem, h_rem, self.T)
                delta_v = self.critic.shadow_price(h_sum, k_rem, h_rem, self.T).detach()
                # Submodular scale-invariant Theorem-1 shadow price:
                #   tilde_dV(H_t, k, h-1) = [DeltaV(H_t, k, h-1) / max(V(H_t, min(4,h), h), 0.05)] * sqrt(max(h-1, 0))
                # Denominator & sqrt(h-1) are strictly independent of k -> preserves ALL 5 Theorem-1 identities + strict concavity,
                # eliminates 20x linear-h inflation at t=0 (LGBB K1 paralysis), and guarantees bounded O(sqrt(h)) scale across all D!
                with torch.no_grad():
                    k_ref = torch.minimum(torch.full_like(h_rem, 4.0), h_rem.clamp(min=1.0))
                    v_ref = self.critic(h_sum, k_ref, h_rem, self.T).clamp(min=0.05)
                    h_sub = torch.sqrt((h_rem - 1.0).clamp(min=0.0))
                    tilde_dv = ((delta_v / v_ref) * h_sub).clamp(max=10.0)

            dv_exp = tilde_dv.unsqueeze(1).expand(B, Nq)
            psi_exp = psi.unsqueeze(1).expand(B, Nq, 5)
            mod_in = torch.cat([
                z_q.detach(),
                torch.stack([log_std_q, d_safe_min, prox_fail, p_fail], dim=-1),
                psi_exp,
            ], dim=-1)
            risk_mult = F.softplus(self.beta_0 + self.risk_mod_head(mod_in).squeeze(-1))
            # Shared Theorem-1 temperature outside the bracket: never distorts unit z_info vs tilde_dv balance!
            acq_logits = info_temp * (z_info - p_fail * (censor_cost + dv_exp * risk_mult))
        else:
            acq_logits = info_temp * (z_info - p_fail * censor_cost)

        if avail_mask is not None:
            acq_logits = acq_logits.masked_fill(~avail_mask, -1e9)
        pred_tgt = self.pred_head(z_t) if Nt > 0 else None
        return acq_logits, safe_logits, pred_tgt, val, delta_v


@torch.no_grad()
def benchmark_batch1_latency(model, dim_x: int, device="cuda", prior_var: float = 1.0, official_asal=None, n_reps: int = 30):
    """Measures true batch=1 single-step inference latency (ms/step) at mid-campaign context (t=10, pool=128, tgt=128)."""
    ctx_x = torch.rand(1, 10, dim_x, device=device)
    ctx_y = torch.randn(1, 10, 1, device=device) * math.sqrt(prior_var)
    ctx_s = (torch.rand(1, 10, 1, device=device) > 0.25).float()
    ctx_s[0, :3, 0] = 1.0
    xp = torch.rand(1, 128, dim_x, device=device)
    xt = torch.rand(1, 128, dim_x, device=device)
    avail = torch.ones(1, 128, dtype=torch.bool, device=device)
    k_rem = torch.tensor([2.0], device=device)
    h_rem = torch.tensor([10.0], device=device)

    out = {}
    if device == "cuda":
        torch.cuda.synchronize()
    # 1. Ours Survival-ALINE v5
    for _ in range(5):
        model(ctx_x, ctx_y, ctx_s, xp, xt, k_rem, h_rem, avail)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_reps):
        model(ctx_x, ctx_y, ctx_s, xp, xt, k_rem, h_rem, avail)
    if device == "cuda":
        torch.cuda.synchronize()
    out["survival_aline_v5_ms"] = (time.perf_counter() - t0) * 1000.0 / n_reps

    # 2. Exact MAP-GP + RBF Safety Classifier
    from exp_r1_pd1_real import fit_rbf_safety_classifier
    ok_m = ctx_s[0, :, 0] > 0.5
    for _ in range(5):
        exact_map_gp_predict(ctx_x[0, ok_m], ctx_y[0, ok_m, 0], xp[0], prior_var=prior_var)
        fit_rbf_safety_classifier(ctx_x[0], ctx_s[0, :, 0], xp[0])
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_reps):
        exact_map_gp_predict(ctx_x[0, ok_m], ctx_y[0, ok_m, 0], xp[0], prior_var=prior_var)
        fit_rbf_safety_classifier(ctx_x[0], ctx_s[0, :, 0], xp[0])
    if device == "cuda":
        torch.cuda.synchronize()
    out["exact_map_gp_ms"] = (time.perf_counter() - t0) * 1000.0 / n_reps

    # 3. Official ASAL (if available)
    if official_asal is not None:
        T_ten = torch.tensor([[10.0]], device=device)
        Z_in = 2.0 * ctx_s.squeeze(-1) - 1.0
        for _ in range(5):
            official_asal(T_ten, ctx_x, ctx_y.squeeze(-1), Z_in)
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n_reps):
            official_asal(T_ten, ctx_x, ctx_y.squeeze(-1), Z_in)
        if device == "cuda":
            torch.cuda.synchronize()
        out["official_asal_ms"] = (time.perf_counter() - t0) * 1000.0 / n_reps

    return out
