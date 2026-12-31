"""
Survival-ALINE v2: Principled Algorithmic & Training Upgrades for Informative-Failure Survival BED.

Core Algorithmic Contributions (derived directly from Theorem 1 Survival-Bellman Decomposition):
  1. Exact Analytical Shadow-Price Decomposition (Zero hand-tuned penalty lambda!):
       Q*(H_t, k, h; x) = EIG_cens(x | H_t) + V*(H_t, k, h-1)
                          - (1 - p_safe(x | H_t)) * DeltaV*(H_t, k, h-1),
     where DeltaV*(H_t, k, h-1) = max(0, V*(H_t, k, h-1) - V*(H_t, k-1, h-1)) is the
     state-dependent marginal shadow price of one remaining failure life, with exact
     analytical boundary conditions V(H_t, k=0, h) == 0 and V(H_t, k, h=0) == 0!
     Bounded reciprocal survival encoding [1/k, I(k=1), min(k/h, 1), h/T, (T-h)/T]
     guarantees smooth OOD generalization to arbitrary unseen K (e.g., K=4, 5, ...).

  2. Explicit Query-Level Epistemic Uncertainty + Pre-LN Cross-Target Transformer:
     Runs the GMM predictive head on candidate queries z_q as well as target points z_tgt
     to inject closed-form predictive epistemic std log(sigma_pred(x_q | H_t)) alongside
     calibrated p_safe(x_q | H_t) and shadow price DeltaV_phi(H_t, k, h-1).

  3. Paired-Task Group-Relative Policy Optimization (Paired-GRPO) + Bellman Critic:
     Runs G=4 counterfactual parallel rollouts on each identical (task, K_init) instance,
     canceling 100% of cross-task difficulty variance while jointly training the
     boundary-exact Survival-Value Critic V_phi(H_t, k, h) on realized survival-terminated
     EPIG returns G_t = sum_{u=t}^{tau-1} Delta log q_u.

  4. Official ASAL (AISTATS 2026, Bosch) Pretrained Checkpoint Wrapper:
     Loads official SafetyAwareContinuousGPBudgetParsedPolicyV2 with strict=True for
     zero-shot real-data comparison on NASA LGBB (2D) & Bosch Engine (3D).
"""

import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


class PredictiveGMMHeadV2(nn.Module):
    """Multi-component Gaussian Mixture predictive head with exact closed-form mean & variance."""
    def __init__(self, d_model=128, d_ff=256, n_components=8, std_min=5e-3):
        super().__init__()
        self.n_components = n_components
        self.std_min = std_min
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, n_components * 3),
        )

    def forward(self, z):
        # z: (B, M, D) -> means, stds, weights each (B, M, K)
        raw = self.net(z).view(z.shape[0], z.shape[1], self.n_components, 3)
        means = raw[..., 0]
        stds = F.softplus(raw[..., 1]) + self.std_min
        weights = F.softmax(raw[..., 2], dim=-1)
        return means, stds, weights

    @staticmethod
    def log_prob(y_tgt, means, stds, weights):
        # y_tgt: (B, M, 1) -> returns (B, M)
        comp = Normal(means, stds, validate_args=False)
        return torch.logsumexp(comp.log_prob(y_tgt) + torch.log(weights.clamp(min=1e-12)), dim=-1)

    @staticmethod
    def pred_mean_var(means, stds, weights):
        # Exact law of total variance for Gaussian Mixture:
        # Var(Y) = E[sigma_k^2] + E[(mu_k - mu)^2]
        mu = (weights * means).sum(dim=-1)  # (B, M)
        var = (weights * (stds ** 2 + (means - mu.unsqueeze(-1)) ** 2)).sum(dim=-1).clamp(min=1e-6)
        return mu, var

    @staticmethod
    def pred_mean(means, weights):
        return (weights * means).sum(dim=-1)


def encode_survival_features(k_rem: torch.Tensor, h_rem: torch.Tensor, T: float) -> torch.Tensor:
    """
    Bounded, OOD-safe survival state encoding for arbitrary k_rem >= 0 and h_rem >= 0:
      psi(k, h) = [1/max(k, 1), I(k==1), min(k/max(h,1), 1.0), h/T, (T-h)/T]
    Strictly bounded in [0, 1]^5 for ALL k in [1, infinity) -> zero linear blow-up at OOD K=4,5,...!
    """
    k_safe = k_rem.clamp(min=1.0)
    h_safe = h_rem.clamp(min=1.0)
    inv_k = 1.0 / k_safe
    is_last_life = ((k_rem > 0.5) & (k_rem <= 1.5)).float()
    k_over_h = (k_rem / h_safe).clamp(0.0, 1.0)
    h_frac = (h_rem / float(T)).clamp(0.0, 1.0)
    t_frac = (1.0 - h_frac).clamp(0.0, 1.0)
    return torch.stack([inv_k, is_last_life, k_over_h, h_frac, t_frac], dim=-1)


class SurvivalValueCritic(nn.Module):
    """
    Monotonic Cumulative Shadow-Price Critic V_phi(H_t, k, h) >= 0 (Theorem 1 Exact Construction):
      Predicts strictly positive per-life marginal value delta_phi(H_t, j, h) > 0 for j >= 1,
      and sums up to min(k, h):
            V_phi(H_t, k, h) = sum_{j=1}^{min(k, h)} delta_phi(H_t, j, h).
      Guarantees ALL four Theorem-1 identities analytically by construction:
        1. Termination boundary: V(H_t, 0, h) == 0
        2. Endgame boundary:     V(H_t, k, 0) == 0
        3. Horizon saturation:   DeltaV(H_t, k, h-1) == 0 whenever k >= h (cannot die!)
        4. Exact monotonicity:   DeltaV(H_t, k, h-1) = delta_phi(H_t, k, h-1) > 0 for 1 <= k < h (no dead gradients!)
    """
    def __init__(self, d_model=128, d_ff=256, max_k_sum=20):
        super().__init__()
        self.max_k_sum = max_k_sum
        self.delta_net = nn.Sequential(
            nn.Linear(2 * d_model + 5, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_ff // 2),
            nn.GELU(),
            nn.Linear(d_ff // 2, 1),
        )

    def marginal_delta(self, h_summary: torch.Tensor, j: torch.Tensor, h_rem: torch.Tensor, T: float) -> torch.Tensor:
        """Strictly positive marginal value of the j-th life when h_rem steps remain (0 if j<1 or h_rem<1 or j>h_rem)."""
        valid = ((j > 0.5) & (h_rem > 0.5) & (j <= h_rem + 0.5)).float()
        psi = encode_survival_features(j, h_rem, T)
        raw = F.softplus(self.delta_net(torch.cat([h_summary, psi], dim=-1)).squeeze(-1))
        return raw * valid

    def forward(self, h_summary: torch.Tensor, k_rem: torch.Tensor, h_rem: torch.Tensor, T: float) -> torch.Tensor:
        """
        h_summary: (B, 2*d_model) context+target summary
        k_rem, h_rem: (B,) non-negative remaining failure lives and remaining steps
        """
        B = h_summary.shape[0]
        device = h_summary.device
        eff_k = torch.minimum(k_rem, h_rem).clamp(min=0.0, max=float(self.max_k_sum))
        max_j = int(eff_k.max().item())
        if max_j <= 0:
            return torch.zeros(B, device=device)
        # Vectorized evaluation over j = 1 .. max_j
        js = torch.arange(1, max_j + 1, device=device, dtype=h_summary.dtype)  # (J,)
        h_exp = h_summary.unsqueeze(1).expand(B, max_j, -1).reshape(B * max_j, -1)
        j_exp = js.unsqueeze(0).expand(B, max_j).reshape(B * max_j)
        hr_exp = h_rem.unsqueeze(1).expand(B, max_j).reshape(B * max_j)
        deltas = self.marginal_delta(h_exp, j_exp, hr_exp, T).view(B, max_j)
        include = (js.unsqueeze(0) <= eff_k.unsqueeze(1) + 0.5).float()
        return (deltas * include).sum(dim=1)

    def shadow_price(self, h_summary: torch.Tensor, k_rem: torch.Tensor, h_rem: torch.Tensor, T: float) -> torch.Tensor:
        """
        Exact marginal shadow price of 1 failure life for transitioning h_rem -> h_rem - 1:
            DeltaV(H_t, k, h-1) = V(H_t, k, h-1) - V(H_t, k-1, h-1) = delta_phi(H_t, k, h-1)
            (automatically 0 whenever k > h-1 or h <= 1 or k < 1!).
        """
        h_next = (h_rem - 1.0).clamp(min=0.0)
        return self.marginal_delta(h_summary, k_rem, h_next, T)


class SurvivalALINEv2(nn.Module):
    """
    Survival-ALINE v2:
      - Pre-LN Transformer (d_model=128, n_head=4, d_ff=256, num_layers=4)
      - Separate informative censoring embedding (safe: x+y_emb, censored: x+cens_emb(x))
      - Query-to-target cross-attention (exact ALINE architecture)
      - Query-level GMM epistemic std log(sigma_pred(x_q)) + calibrated safety probability p_safe(x_q)
      - Explicit Theorem-1 Survival-Bellman Shadow-Price Acquisition Head (ZERO hand-tuned lambda!)

    Variants for clean ablations:
      - 'ours'            : Full Survival-ALINE v2 (informative censoring + shadow-price Bellman head + bounded k-state)
      - 'ours_no_shadow'  : Ablation removing explicit shadow-price term (plain conditioned MLP acquisition)
      - 'ours_no_k'       : Ablation zeroing k_rem (survival-budget blind)
      - 'ours_no_censor'  : Ablation discarding censored failure points from Transformer context
      - 'aline'           : Unconstrained ALINE (no survival state, no shadow price)
      - 'asal_pen'        : ASAL-style soft penalty baseline (no k-conditioning, no shadow price)
    """
    def __init__(self, dim_x=4, d_model=128, n_head=4, d_ff=256, num_layers=4, variant="ours", T=20):
        super().__init__()
        self.dim_x = dim_x
        self.d_model = d_model
        self.variant = variant
        self.T = float(T)
        self.is_conditioned = variant not in ("aline",)
        self.use_shadow = variant in ("ours", "ours_no_censor")

        self.x_emb = nn.Sequential(nn.Linear(dim_x, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.y_emb = nn.Sequential(nn.Linear(1, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        # Input-dependent censoring token lets the network represent WHERE failure occurred cleanly
        self.censored_emb = nn.Sequential(nn.Linear(dim_x, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
        self.prior_ctx_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.05)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=d_ff,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)

        self.pred_head = PredictiveGMMHeadV2(d_model, d_ff, n_components=8)
        self.safety_head = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Linear(d_ff, 1))

        # Information acquisition head (takes z_q + query epistemic std + p_safe + geometric spacing features)
        # q_info_feat: [log_std, p_safe, log_p_safe, p_safe * log_std, d_safe_min, d_fail_min] -> 6 dims
        self.info_head = nn.Sequential(
            nn.Linear(d_model + 6, d_ff), nn.GELU(), nn.Linear(d_ff, 1)
        )

        if self.is_conditioned:
            self.state_emb = nn.Sequential(nn.Linear(5, d_ff), nn.GELU(), nn.Linear(d_ff, d_model))
            self.critic = SurvivalValueCritic(d_model, d_ff)
            # Learned positive logit temperature for analytical shadow-price term (init ~2.1 to match logit scale)
            self.log_shadow_scale = nn.Parameter(torch.tensor(1.5))
            # Residual interaction head capturing higher-order (z_q, p_safe, DeltaV, psi) couplings
            # e.g., when a failure itself carries high censoring information!
            self.res_head = nn.Sequential(
                nn.Linear(d_model + 11, d_ff), nn.GELU(), nn.Linear(d_ff, 1)
            )

    def backbone_params(self):
        return (
            list(self.x_emb.parameters())
            + list(self.y_emb.parameters())
            + list(self.censored_emb.parameters())
            + [self.prior_ctx_token]
            + list(self.encoder.parameters())
            + list(self.final_norm.parameters())
            + list(self.pred_head.parameters())
            + list(self.safety_head.parameters())
        )

    def policy_params(self):
        ps = list(self.info_head.parameters())
        if self.is_conditioned:
            ps += (
                list(self.state_emb.parameters())
                + list(self.critic.parameters())
                + [self.log_shadow_scale]
                + list(self.res_head.parameters())
            )
        return ps

    def _encode_ctx(self, B, ctx_x, ctx_y, ctx_s, device):
        e_prior = self.prior_ctx_token.expand(B, 1, -1)
        pad_prior = torch.zeros(B, 1, dtype=torch.bool, device=device)
        if ctx_x.shape[1] == 0:
            return e_prior, pad_prior
        e_safe = self.x_emb(ctx_x) + self.y_emb(ctx_y)
        e_fail = self.x_emb(ctx_x) + self.censored_emb(ctx_x)
        e_obs = ctx_s * e_safe + (1.0 - ctx_s) * e_fail
        if self.variant == "ours_no_censor":
            pad_obs = (ctx_s.squeeze(-1) < 0.5)
        else:
            pad_obs = torch.zeros(B, ctx_x.shape[1], dtype=torch.bool, device=device)
        return torch.cat([e_prior, e_obs], dim=1), torch.cat([pad_prior, pad_obs], dim=1)

    def forward_predict(self, ctx_x, ctx_y, ctx_s, query_x, tgt_x):
        B, Nq, Nt = query_x.shape[0], query_x.shape[1], tgt_x.shape[1]
        device = query_x.device
        e_ctx, pad_ctx = self._encode_ctx(B, ctx_x, ctx_y, ctx_s, device)
        t_ctx = e_ctx.shape[1]
        e_q = self.x_emb(query_x)
        e_t = self.x_emb(tgt_x)
        tokens = torch.cat([e_ctx, e_q, e_t], dim=1)
        pad_mask = torch.cat([pad_ctx, torch.zeros(B, Nq + Nt, dtype=torch.bool, device=device)], dim=1)

        total = t_ctx + Nq + Nt
        # Use boolean attention mask (matching pad_mask dtype -> zero deprecation warnings!)
        attn_mask = torch.ones(total, total, dtype=torch.bool, device=device)
        attn_mask[:, :t_ctx] = False
        idx = torch.arange(t_ctx, total, device=device)
        attn_mask[idx, idx] = False

        z = self.final_norm(self.encoder(tokens, mask=attn_mask, src_key_padding_mask=pad_mask))
        safe_logits = self.safety_head(z[:, t_ctx : t_ctx + Nq, :]).squeeze(-1)
        pred_out = self.pred_head(z[:, t_ctx + Nq :, :])
        return safe_logits, pred_out

    def forward(self, ctx_x, ctx_y, ctx_s, query_x, tgt_x=None, k_rem=None, h_rem=None, avail_mask=None):
        """
        Full forward pass:
          - Context attends to Context
          - Targets attend to Context (+ self)
          - State token attends to Context (+ self)
          - Queries attend to Context + State + Targets (+ self) [exact ALINE cross-attention]
        Returns:
          acq_logits (B, Nq), safe_logits (B, Nq), pred_tgt (m, sd, w), val (B,) or None, delta_v (B,) or None
        """
        B, Nq = query_x.shape[0], query_x.shape[1]
        Nt = tgt_x.shape[1] if tgt_x is not None else 0
        device = query_x.device
        e_ctx, pad_ctx = self._encode_ctx(B, ctx_x, ctx_y, ctx_s, device)
        t_ctx = e_ctx.shape[1]
        e_q = self.x_emb(query_x)

        parts = [e_ctx]
        n_s = 0
        psi = None
        if self.is_conditioned:
            assert k_rem is not None and h_rem is not None
            psi = encode_survival_features(k_rem, h_rem, self.T)
            if self.variant in ("ours_no_k", "asal_pen"):
                psi = psi.clone()
                psi[:, 0:3] = 0.0  # Blind to survival budget k_rem!
            parts.append(self.state_emb(psi).unsqueeze(1))
            n_s = 1

        parts.append(e_q)
        if Nt > 0:
            parts.append(self.x_emb(tgt_x))
        tokens = torch.cat(parts, dim=1)
        pad_mask = torch.cat([pad_ctx, torch.zeros(B, n_s + Nq + Nt, dtype=torch.bool, device=device)], dim=1)

        total = t_ctx + n_s + Nq + Nt
        qs = t_ctx + n_s
        qe = qs + Nq
        attn_mask = torch.ones(total, total, dtype=torch.bool, device=device)
        attn_mask[:, :t_ctx] = False
        diag = torch.arange(t_ctx, total, device=device)
        attn_mask[diag, diag] = False
        if n_s == 1:
            attn_mask[qs:qe, t_ctx] = False
        if Nt > 0:
            attn_mask[qs:qe, qe:] = False  # Queries cross-attend to Targets!

        z = self.final_norm(self.encoder(tokens, mask=attn_mask, src_key_padding_mask=pad_mask))
        z_ctx = z[:, :t_ctx, :]
        z_q = z[:, qs:qe, :]
        z_t = z[:, qe:, :] if Nt > 0 else None

        safe_logits = self.safety_head(z_q).squeeze(-1)
        p_safe = torch.sigmoid(safe_logits).detach()

        # Query-level epistemic uncertainty + domain-agnostic Euclidean spacing to safe & censored points!
        with torch.no_grad():
            mq, sdq, wq = self.pred_head(z_q)
            _, var_q = PredictiveGMMHeadV2.pred_mean_var(mq, sdq, wq)
            log_std_q = 0.5 * torch.log(var_q.clamp(min=1e-6))

            scale_d = math.sqrt(float(self.dim_x))
            if ctx_x.shape[1] > 0:
                dists = torch.cdist(query_x, ctx_x) / scale_d  # (B, Nq, Tc)
                safe_m = (ctx_s.squeeze(-1) > 0.5).unsqueeze(1)  # (B, 1, Tc)
                fail_m = (ctx_s.squeeze(-1) < 0.5).unsqueeze(1)
                if self.variant == "ours_no_censor":
                    fail_m = torch.zeros_like(fail_m)
                has_safe = safe_m.any(dim=-1)  # (B, 1)
                has_fail = fail_m.any(dim=-1)
                d_safe_min = torch.where(has_safe, dists.masked_fill(~safe_m, 1e6).min(dim=-1).values, torch.ones(B, Nq, device=device))
                d_fail_min = torch.where(has_fail, dists.masked_fill(~fail_m, 1e6).min(dim=-1).values, torch.ones(B, Nq, device=device))
            else:
                d_safe_min = torch.ones(B, Nq, device=device)
                d_fail_min = torch.ones(B, Nq, device=device)

        q_info_feat = torch.stack([
            log_std_q,
            p_safe,
            torch.log(p_safe.clamp(min=1e-4)),
            p_safe * log_std_q,
            d_safe_min,
            d_fail_min,
        ], dim=-1)
        info_score = self.info_head(torch.cat([z_q, q_info_feat], dim=-1)).squeeze(-1)

        val = None
        delta_v = None
        if self.is_conditioned:
            # Build detached context+target summary for critic (prevents critic loss distorting representation)
            valid_ctx = (~pad_ctx).float().unsqueeze(-1)
            ctx_pool = (z_ctx * valid_ctx).sum(dim=1) / valid_ctx.sum(dim=1).clamp(min=1.0)
            tgt_pool = z_t.mean(dim=1) if z_t is not None else z_q.mean(dim=1)
            h_sum = torch.cat([ctx_pool, tgt_pool], dim=-1).detach()

            if self.variant in ("ours_no_k", "asal_pen"):
                # Critic cannot distinguish k when k-blind: pass fixed constant k=2
                k_eff = torch.full_like(k_rem, 2.0)
                val = self.critic(h_sum, k_eff, h_rem, self.T)
                delta_v = torch.zeros_like(val)
            else:
                val = self.critic(h_sum, k_rem, h_rem, self.T)
                delta_v = self.critic.shadow_price(h_sum, k_rem, h_rem, self.T).detach()

            dv_exp = delta_v.unsqueeze(1).expand(B, Nq)
            psi_exp = psi.unsqueeze(1).expand(B, Nq, 5)
            p_fail = 1.0 - p_safe
            res_in = torch.cat([
                z_q,
                q_info_feat,
                (p_fail * dv_exp).unsqueeze(-1),
                dv_exp.unsqueeze(-1),
                psi_exp[:, :, :3],
            ], dim=-1)
            res_score = self.res_head(res_in).squeeze(-1)

            if self.use_shadow:
                alpha = F.softplus(self.log_shadow_scale)
                # Theorem 1 Survival-Bellman Decomposition: info - alpha * (1 - p_safe) * DeltaV + residual
                acq_logits = info_score - alpha * p_fail * dv_exp + res_score
            else:
                acq_logits = info_score + res_score
        else:
            acq_logits = info_score

        if avail_mask is not None:
            acq_logits = acq_logits.masked_fill(~avail_mask, -1e9)
        pred_tgt = self.pred_head(z_t) if Nt > 0 else None
        return acq_logits, safe_logits, pred_tgt, val, delta_v


# =============================================================================
# Official ASAL (AISTATS 2026, Robert Bosch GmbH) Pretrained Checkpoint Wrapper
# =============================================================================
def load_official_asal_policy(dim_x: int, device="cuda"):
    """
    Loads the official published AISTATS 2026 ASAL pretrained checkpoint (strict=True)
    for dim_x in {2, 3}. Raises FileNotFoundError / ValueError if missing or unsupported.
    """
    import sys
    alef_root = "/data/xh/projects/paper3_track1/alef"
    asal_root = Path("/data/xh/projects/paper3_track1/asal/amortized_AL")
    rel_map = {
        2: "ContinuousGP2DPolicy_loss_MinUnsafeGPEntropy2LossConfig/T1x40_alpha5_seed2",
        3: "ContinuousGP3DPolicy_loss_MinUnsafeGPEntropy2LossConfig/T1x60_alpha5_seed0",
    }
    if dim_x not in rel_map:
        raise ValueError(f"Unsupported ASAL dim_x={dim_x}; supported: {sorted(rel_map.keys())}")
    ckpt_dir = asal_root / rel_map[dim_x]
    if not ckpt_dir.exists():
        raise FileNotFoundError(f"Official ASAL checkpoint directory missing: {ckpt_dir}")
    if alef_root not in sys.path:
        sys.path.insert(0, alef_root)
    import pydantic
    from pydantic_settings import BaseSettings
    pydantic.BaseSettings = BaseSettings
    from alef.active_learners.amortized_policies.nn.policies import (
        DomainWarpperType,
        SafetyAwareContinuousGPBudgetParsedPolicyV2,
    )

    p = asal_root / rel_map[dim_x]
    cfg = json.loads((p / "params/policy_config_SafetyAwareContinuousGPPolicyConfig.json").read_text())
    sd = torch.load(p / "result/model_checkpoint_final.pth", map_location="cpu", weights_only=False)
    pol = SafetyAwareContinuousGPBudgetParsedPolicyV2(
        input_dim=cfg["input_dim"],
        observation_dim=cfg["observation_dim"],
        safety_dim=cfg["safety_dim"],
        hidden_dim_encoder=cfg["hidden_dim_encoder"],
        encoding_dim=cfg["encoding_dim"],
        hidden_dim_emitter=cfg["hidden_dim_emitter"],
        input_domain=tuple(cfg["input_domain"]),
        num_self_attention_layer=cfg["num_self_attention_layer"],
        domain_warpper=DomainWarpperType(cfg["domain_warpper"]),
    )
    missing, unexpected = pol.load_state_dict(sd, strict=True)
    assert len(missing) == 0 and len(unexpected) == 0, f"ASAL strict load failed: {missing}, {unexpected}"
    pol.to(device).eval()
    return pol, rel_map[dim_x]
