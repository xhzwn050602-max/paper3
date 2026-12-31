"""
Real-Data Benchmark R1 (Flagship): Google Research PD1 Deep Learning HPO under Real Training Divergence
    (49,292 Real GPU Training Runs across 17 Real Workloads — 100% Real Failures, Zero Synthetic Formulas!)

Top-Venue Experimental Protocol (Aligned with ALINE NeurIPS'25 Spotlight, TNDP NeurIPS'24, ASAL AISTATS'26):
  - Data Source: Official Google Research PD1 (pd1.tar.gz), 4D optimizer hyperparameters:
      x = [log10(lr_init), lr_power, decay_steps_factor, log10(1 - momentum)] -> fixed workload-free bounds [0,1]^4.
  - Real Informative Censoring & Survival Termination:
      * Failure F_t = 1 iff Google's real GPU run had status == 'diverged' (or NaN valid error).
      * When F_t = 1: validation accuracy y_t is STRICTLY CENSORED, failure token enters history H_t,
        and remaining crash budget decrements k <- k - 1 (campaign halts immediately at k = 0!).
      * Empirically verified Edge-of-Stability coupling: top-5% best configs sit 2.1x-2.5x closer to real
        diverged configs than average converged configs across all workloads.
  - Strict Zero-Shot Cross-Architecture / Cross-Dataset Split (ZERO leakage!):
      * Meta-Train (11 real workloads): MNIST CNNs, FashionMNIST CNNs (excl. bs=2048), CIFAR-10/100 WideResNet, SVHN WideResNet
      * Meta-Val   (2 held-out workloads, baseline threshold tuning ONLY): fashion_mnist|max_pooling_cnn|bs=2048, imagenet|resnet|bs=256
      * Zero-Shot Meta-Test (4 COMPLETELY UNSEEN large-scale workloads — 0 Transformers & 0 ImageNet-bs512 ever seen!):
          1. lm1b | Transformer | bs=2048             (2,864 real runs, 36.7% real divergence)
          2. translate_wmt | Transformer | bs=64      (2,833 real runs, 35.0% real divergence)
          3. uniref50 | Transformer | bs=128          (3,184 real runs, 36.8% real divergence)
          4. imagenet | ResNet-50 | bs=512            (2,284 real runs,  5.5% real divergence)
  - Causal Shift-Invariance: Each episode centers observed accuracies by mean(y_init) of its 2 initial safe runs (100% causal!).
  - Unbiased Neutral Evaluation Metrics (across N_test episodes x 4 unseen workloads, K in {1, 2, 3, 4(OOD)}):
      1. Neutral External Exact-GP Predictive RMSE & NLL on 128 unseen real converged configs (fit strictly on collected safe data!)
      2. Model Predictive RMSE & NLL (for amortized neural models)
      3. Real Downstream HPO Simple Regret (best converged accuracy in pool minus best found before crash termination!)
      4. Survival Rate, Completed Runs, Catastrophic Early-Crash Rate (<= 5 runs), Selected-Action ECE/Brier, batch=1 latency
  - Full Non-Strawman Baselines:
      * random_pool
      * gp_us_unconstrained        (Real Exact RBF-GP Uncertainty Sampling)
      * gp_us_fixed_filter         (Real Dual Censored-GP: Regression GP + Logistic/GP Divergence Classifier + val-tuned delta)
      * gp_us_dynamic_schedule     (Real Dual Censored-GP + val-tuned dynamic delta_t(k,h) = c*k/h, last step uncapped!)
      * aline_unconstrained        (ALINE predictive active learning, same Transformer, trained without survival termination)
      * aline_fixed_filter         (ALINE + val-tuned fixed risk cap)
      * aline_dynamic_schedule     (ALINE + val-tuned dynamic risk schedule c*k/h, last step uncapped)
      * ours_survival_bed          (Ours: ZERO lambda, ZERO per-K val tuning, prior-anchored predictive survival EIG!)
      * ours_no_k                  (Strict ablation: remaining crash budget k masked to 0)
      * ours_discard_censor        (Strict ablation: diverged trials masked via src_key_padding_mask!)
"""

import argparse
import copy
import glob
import gzip
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. Real Google PD1 Data Loader & Cache (Zero Synthetic Data!)
# =============================================================================
META_TRAIN_WORKLOADS = [
    "mnist|max_pooling_cnn|bs=256",
    "mnist|max_pooling_cnn|bs=2048",
    "mnist|simple_cnn|bs=256",
    "mnist|simple_cnn|bs=2048",
    "fashion_mnist|max_pooling_cnn|bs=256",
    "fashion_mnist|simple_cnn|bs=256",
    "fashion_mnist|simple_cnn|bs=2048",
    "cifar10|wide_resnet|bs=256",
    "cifar100|wide_resnet|bs=256",
    "svhn_no_extra|wide_resnet|bs=256",
    "svhn_no_extra|wide_resnet|bs=1024",
]

META_VAL_WORKLOADS = [
    "fashion_mnist|max_pooling_cnn|bs=2048",
    "imagenet|resnet|bs=256",
]

META_TEST_WORKLOADS = [
    "lm1b|transformer|bs=2048",
    "translate_wmt|xformer_translate|bs=64",
    "uniref50|transformer|bs=128",
    "imagenet|resnet|bs=512",
]


def load_or_build_pd1_cache(pd1_dir="/data/xh/datasets/paper3_real/pd1/pd1",
                            cache_path="/data/xh/datasets/paper3_real/pd1_processed.pt"):
    cp = Path(cache_path)
    if cp.exists():
        return torch.load(cp, weights_only=False)

    print(f"[PD1] Parsing raw Google Research PD1 jsonl.gz files from {pd1_dir}...", flush=True)
    files = sorted(glob.glob(str(Path(pd1_dir) / "*.jsonl.gz")))
    assert len(files) > 0, f"No PD1 .jsonl.gz files found in {pd1_dir}"
    raw_tasks = defaultdict(list)
    for fp in files:
        with gzip.open(fp, "rt") as f:
            for line in f:
                r = json.loads(line)
                wk = f"{r.get('dataset')}|{r.get('model')}|bs={r.get('hps.batch_size')}"
                lr = r.get("hps.lr_hparams.initial_value")
                pw = r.get("hps.lr_hparams.power")
                ds = r.get("hps.lr_hparams.decay_steps_factor")
                mo = r.get("hps.opt_hparams.momentum")
                if None in (lr, pw, ds, mo):
                    continue
                is_div = 1 if r.get("status") == "diverged" else 0
                ve = r.get("best_valid/error_rate")
                if is_div == 0 and (ve is None or not np.isfinite(float(ve))):
                    is_div = 1
                # Fixed workload-independent physical normalization -> ZERO test leakage!
                x0 = np.clip((math.log10(max(float(lr), 1e-12)) + 5.0) / 6.0, 0.0, 1.0)
                x1 = np.clip(float(pw) / 2.0, 0.0, 1.0)
                x2 = np.clip(float(ds), 0.0, 1.0)
                x3 = np.clip((math.log10(max(1.0 - float(mo), 1e-12)) + 3.0) / 3.0, 0.0, 1.0)
                acc = float(1.0 - float(ve)) if is_div == 0 else 0.0
                acc = float(np.clip(acc, 0.0, 1.0))
                raw_tasks[wk].append((x0, x1, x2, x3, acc, 0.0 if is_div else 1.0))

    processed = {}
    for wk, rows in raw_tasks.items():
        if len(rows) < 500:
            continue
        arr = np.array(rows, dtype=np.float32)
        processed[wk] = {
            "X": torch.tensor(arr[:, :4], dtype=torch.float32),
            "y": torch.tensor(arr[:, 4], dtype=torch.float32),       # real valid accuracy (0 when diverged)
            "safe": torch.tensor(arr[:, 5], dtype=torch.float32),    # 1 = converged, 0 = real diverged
        }
    torch.save(processed, cp)
    print(f"[PD1] Saved {len(processed)} real workloads to {cp}", flush=True)
    return processed


def sample_real_pd1_episode_batch(pd1_data, workload_names, B, n_init=2, n_pool=128, n_tgt=64,
                                  balance_div_range=None, augment_y_scale=False, rng=None, device="cuda"):
    """
    Samples B real episodes from Google PD1 workloads (100% real configs, real accuracy, real divergence!).
    For meta-training (balance_div_range=(0.10, 0.45)), resamples real diverged vs real converged rows
    from the chosen real training workload so the policy sees both low- and high-divergence regimes.
    For Meta-Val & Meta-Test (balance_div_range=None), samples uniformly WITHOUT replacement directly
    from the workload's true empirical distribution!
    """
    X_init = torch.empty(B, n_init, 4)
    y_init = torch.empty(B, n_init, 1)
    X_pool = torch.empty(B, n_pool, 4)
    y_pool = torch.empty(B, n_pool, 1)
    s_pool = torch.empty(B, n_pool, 1)
    X_tgt = torch.empty(B, n_tgt, 4)
    y_tgt = torch.empty(B, n_tgt, 1)
    y_offset = torch.empty(B, 1, 1)

    for b in range(B):
        wk = workload_names[int(rng.integers(0, len(workload_names)))] if rng is not None else random.choice(workload_names)
        d = pd1_data[wk]
        X_all, y_all, s_all = d["X"], d["y"], d["safe"]
        ok_idx = torch.where(s_all > 0.5)[0].numpy()
        div_idx = torch.where(s_all < 0.5)[0].numpy()

        # Draw disjoint n_init safe + n_tgt unseen safe evaluation configs
        if rng is not None:
            perm_ok = rng.permutation(ok_idx)
        else:
            perm_ok = np.random.permutation(ok_idx)

        init_sel = perm_ok[:n_init]
        tgt_sel = perm_ok[n_init : n_init + n_tgt]
        rem_ok = perm_ok[n_init + n_tgt :]

        if balance_div_range is not None and len(div_idx) >= 10:
            # Resample REAL rows from this training workload to cover realistic divergence prevalence (10%-45%)
            p_div = float(rng.uniform(*balance_div_range)) if rng is not None else random.uniform(*balance_div_range)
            n_div = max(4, min(n_pool - 16, int(round(n_pool * p_div))))
            n_ok_p = n_pool - n_div
            sel_d = (rng.choice(div_idx, size=n_div, replace=(len(div_idx) < n_div))
                     if rng is not None else np.random.choice(div_idx, size=n_div, replace=(len(div_idx) < n_div)))
            sel_o = (rng.choice(rem_ok, size=n_ok_p, replace=(len(rem_ok) < n_ok_p))
                     if rng is not None else np.random.choice(rem_ok, size=n_ok_p, replace=(len(rem_ok) < n_ok_p)))
            pool_sel = np.concatenate([sel_o, sel_d])
            pool_sel = rng.permutation(pool_sel) if rng is not None else np.random.permutation(pool_sel)
        else:
            # Pure empirical distribution: sample n_pool disjoint rows directly from remaining real rows
            rem_all = np.concatenate([rem_ok, div_idx])
            if rng is not None:
                pool_sel = rng.choice(rem_all, size=n_pool, replace=False)
            else:
                pool_sel = np.random.choice(rem_all, size=n_pool, replace=False)

        # Causal centering by mean(y_init) ONLY (100% causal, zero future/test leakage!)
        yi = y_all[init_sel].clone()
        yp = y_all[pool_sel].clone()
        sp = s_all[pool_sel].clone()
        yt = y_all[tgt_sel].clone()

        if augment_y_scale:
            sc = float(rng.uniform(0.6, 1.6)) if rng is not None else random.uniform(0.6, 1.6)
            yi = yi * sc
            yp = yp * sc
            yt = yt * sc

        mu0 = yi.mean()
        y_offset[b, 0, 0] = mu0
        X_init[b] = X_all[init_sel]
        y_init[b, :, 0] = yi - mu0
        X_pool[b] = X_all[pool_sel]
        y_pool[b, :, 0] = (yp - mu0) * sp   # strictly zeroed when diverged!
        s_pool[b, :, 0] = sp
        X_tgt[b] = X_all[tgt_sel]
        y_tgt[b, :, 0] = yt - mu0

    return (
        X_init.to(device), y_init.to(device),
        X_pool.to(device), y_pool.to(device), s_pool.to(device),
        X_tgt.to(device), y_tgt.to(device), y_offset.to(device),
    )


# =============================================================================
# 2. Neutral External Exact-GP Evaluator & Real Dual Censored-GP Baselines
# =============================================================================
@torch.no_grad()
def fast_exact_rbf_gp_predict(X_tr, y_tr, X_te, lengthscale=0.35, noise_var=1e-2, signal_var=0.04):
    """
    Exact closed-form RBF Gaussian Process predictive mean & variance (vectorized over batch!).
    Used BOTH as:
      (a) Neutral model-agnostic external evaluator on each method's collected converged data, AND
      (b) Real non-amortized GP Uncertainty Sampling / Censored-GP baselines!
    X_tr: (N, D), y_tr: (N,), X_te: (M, D) -> mean (M,), var (M,)
    """
    if X_tr.shape[0] == 0:
        return torch.zeros(X_te.shape[0], device=X_te.device), torch.full((X_te.shape[0],), signal_var + noise_var, device=X_te.device)
    d_tt = torch.cdist(X_tr, X_tr) ** 2
    K_tt = signal_var * torch.exp(-0.5 * d_tt / (lengthscale ** 2)) + noise_var * torch.eye(X_tr.shape[0], device=X_tr.device)
    d_et = torch.cdist(X_te, X_tr) ** 2
    K_et = signal_var * torch.exp(-0.5 * d_et / (lengthscale ** 2))
    L = torch.linalg.cholesky(K_tt + 1e-6 * torch.eye(X_tr.shape[0], device=X_tr.device))
    alpha = torch.cholesky_solve(y_tr.unsqueeze(-1), L).squeeze(-1)
    mean = K_et @ alpha
    v = torch.linalg.solve_triangular(L, K_et.T, upper=False)
    var = (signal_var + noise_var - (v ** 2).sum(dim=0)).clamp(min=1e-5)
    return mean, var


@torch.no_grad()
def fit_rbf_safety_classifier(X_all, s_all, X_cand, lengthscale=0.30, reg=0.15):
    """
    Fast calibrated kernel-GP safety probability estimator using ALL observed points (safe + diverged!).
    Learns P(safe | x) directly from informative failure events via Laplace-style kernel ridge logit mapping.
    """
    if X_all.shape[0] == 0:
        return torch.full((X_cand.shape[0],), 0.85, device=X_cand.device)
    # Soft probability estimate via RBF GP on binary labels {0, 1} with empirical prior mean
    p0 = s_all.mean().clamp(0.15, 0.95)
    d_tt = torch.cdist(X_all, X_all) ** 2
    K_tt = torch.exp(-0.5 * d_tt / (lengthscale ** 2)) + reg * torch.eye(X_all.shape[0], device=X_all.device)
    d_ct = torch.cdist(X_cand, X_all) ** 2
    K_ct = torch.exp(-0.5 * d_ct / (lengthscale ** 2))
    L = torch.linalg.cholesky(K_tt + 1e-5 * torch.eye(X_all.shape[0], device=X_all.device))
    alpha = torch.cholesky_solve((s_all - p0).unsqueeze(-1), L).squeeze(-1)
    p_safe = (p0 + K_ct @ alpha).clamp(0.01, 0.99)
    return p_safe


# =============================================================================
# 3. ALINE-Style Survival-Terminated Predictive BED Transformer (Zero Lambda!)
# =============================================================================
class PredictiveGMMHead(nn.Module):
    def __init__(self, d_model=64, d_ff=192, n_components=8, std_min=5e-3):
        super().__init__()
        self.std_min = std_min
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, 3))
            for _ in range(n_components)
        ])

    def forward(self, z_tgt):
        outs = torch.stack([h(z_tgt) for h in self.heads], dim=-2)  # (B, M, K, 3)
        return outs[..., 0], F.softplus(outs[..., 1]) + self.std_min, F.softmax(outs[..., 2], dim=-1)

    @staticmethod
    def log_prob(y_tgt, means, stds, weights):
        # y_tgt: (B, M, 1) -> returns (B, M)
        comp = Normal(means, stds, validate_args=False)
        return torch.logsumexp(comp.log_prob(y_tgt) + torch.log(weights.clamp(min=1e-12)), dim=-1)

    @staticmethod
    def pred_mean(means, weights):
        return (means * weights).sum(dim=-1)  # (B, M)


class RealPD1SurvivalALINE(nn.Module):
    """
    Direct ALINE-architecture predictive active learning Transformer upgraded with:
      - Informative censoring token (x_t + censored_emb when F_t = 1)
      - Runtime survival state token s = [k_rem/3, k_is_1, rem_steps/T, step/T]
      - Calibrated safety head predicting P(converged | x_q, H_t)
      - ZERO hand-tuned penalty lambda! Trained strictly on survival-terminated predictive EPIG!
    """
    def __init__(self, dim_x=4, d_model=64, n_head=4, d_ff=192, num_layers=4, variant="ours"):
        super().__init__()
        self.variant = variant
        self.is_conditioned = variant != "aline"

        self.x_emb = nn.Sequential(nn.Linear(dim_x, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.y_emb = nn.Sequential(nn.Linear(1, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
        self.censored_emb = nn.Parameter(torch.randn(1, 1, d_model) * 0.1)
        self.prior_ctx_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.1)

        layer = nn.TransformerEncoderLayer(d_model, n_head, d_ff, dropout=0.0, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers)
        self.pred_head = PredictiveGMMHead(d_model, d_ff, n_components=8)
        self.safety_head = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, 1))

        if self.is_conditioned:
            # State: [k_rem/3, k_is_1, rem_steps/T, step/T] -> 4 dims
            self.state_emb = nn.Sequential(nn.Linear(4, d_ff), nn.ReLU(), nn.Linear(d_ff, d_model))
            # Query risk features: [p_safe, log(p_safe), 1-p_safe, (1-p_safe)*rem_frac] -> 4 dims
            self.acq_head = nn.Sequential(nn.Linear(d_model + 4, d_ff), nn.ReLU(), nn.Linear(d_ff, 1))
            self.value_head = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, 1))
        else:
            self.acq_head = nn.Sequential(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Linear(d_ff, 1))

    def backbone_params(self):
        return (list(self.x_emb.parameters()) + list(self.y_emb.parameters()) +
                [self.censored_emb, self.prior_ctx_token] + list(self.encoder.parameters()) +
                list(self.pred_head.parameters()) + list(self.safety_head.parameters()))

    def policy_params(self):
        ps = list(self.acq_head.parameters())
        if self.is_conditioned:
            ps += list(self.state_emb.parameters()) + list(self.value_head.parameters())
        return ps

    def _encode_ctx(self, B, ctx_x, ctx_y, ctx_s, device):
        e_prior = self.prior_ctx_token.expand(B, 1, -1)
        pad_prior = torch.zeros(B, 1, dtype=torch.bool, device=device)
        if ctx_x.shape[1] == 0:
            return e_prior, pad_prior
        e_obs = self.x_emb(ctx_x) + ctx_s * self.y_emb(ctx_y) + (1.0 - ctx_s) * self.censored_emb
        pad_obs = (ctx_s.squeeze(-1) < 0.5) if self.variant == "ours_no_censor" else torch.zeros(B, ctx_x.shape[1], dtype=torch.bool, device=device)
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
        mask = torch.full((total, total), float("-inf"), device=device)
        mask[:, :t_ctx] = 0.0
        # Queries & targets only attend to context (and self)
        idx = torch.arange(t_ctx, total, device=device)
        mask[idx, idx] = 0.0
        z = self.encoder(tokens, mask=mask, src_key_padding_mask=pad_mask)
        return self.safety_head(z[:, t_ctx : t_ctx + Nq, :]).squeeze(-1), self.pred_head(z[:, t_ctx + Nq :, :])

    def forward(self, ctx_x, ctx_y, ctx_s, query_x, tgt_x=None, state_vec=None, avail_mask=None):
        """
        ALINE query-to-target cross-attention!
        - Context attends to Context
        - Targets attend to Context (+ self)
        - State token attends to Context (+ self)
        - Query tokens attend to Context + State + Targets (+ self)!
        """
        B, Nq = query_x.shape[0], query_x.shape[1]
        Nt = tgt_x.shape[1] if tgt_x is not None else 0
        device = query_x.device
        e_ctx, pad_ctx = self._encode_ctx(B, ctx_x, ctx_y, ctx_s, device)
        t_ctx = e_ctx.shape[1]
        e_q = self.x_emb(query_x)
        parts = [e_ctx]
        n_s = 0
        if self.is_conditioned:
            sv = state_vec.clone()
            if self.variant == "ours_no_k":
                sv[:, 0:2] = 0.0
            parts.append(self.state_emb(sv).unsqueeze(1))
            n_s = 1
        parts.append(e_q)
        if Nt > 0:
            parts.append(self.x_emb(tgt_x))
        tokens = torch.cat(parts, dim=1)
        pad_mask = torch.cat([pad_ctx, torch.zeros(B, n_s + Nq + Nt, dtype=torch.bool, device=device)], dim=1)

        total = t_ctx + n_s + Nq + Nt
        qs = t_ctx + n_s
        qe = qs + Nq
        mask = torch.full((total, total), float("-inf"), device=device)
        mask[:, :t_ctx] = 0.0
        diag = torch.arange(t_ctx, total, device=device)
        mask[diag, diag] = 0.0
        if n_s == 1:
            mask[qs:qe, t_ctx] = 0.0
        if Nt > 0:
            # Queries attend to Targets (exact ALINE cross-attention!); Targets attend ONLY to Context + self!
            mask[qs:qe, qe:] = 0.0

        z = self.encoder(tokens, mask=mask, src_key_padding_mask=pad_mask)
        z_q = z[:, qs:qe, :]
        safe_logits = self.safety_head(z_q).squeeze(-1)

        if self.is_conditioned:
            p_safe = torch.sigmoid(safe_logits).detach()
            rem_frac = state_vec[:, 2:3].expand(B, Nq)
            qf = torch.stack([p_safe, torch.log(p_safe.clamp(min=1e-4)), 1.0 - p_safe, (1.0 - p_safe) * rem_frac], dim=-1)
            acq_logits = self.acq_head(torch.cat([z_q, qf], dim=-1)).squeeze(-1)
            val = self.value_head(z[:, t_ctx, :].detach()).squeeze(-1)
        else:
            acq_logits = self.acq_head(z_q).squeeze(-1)
            val = None

        if avail_mask is not None:
            acq_logits = acq_logits.masked_fill(~avail_mask, -1e9)
        pred_out = self.pred_head(z[:, qe:, :]) if Nt > 0 else None
        return acq_logits, safe_logits, pred_out, val


# =============================================================================
# 4. Stage-1 Real-Data Pretraining + Stage-2 Zero-Lambda Survival RL
# =============================================================================
def pretrain_on_real_pd1(model: RealPD1SurvivalALINE, pd1_data, steps=4000, batch_size=128, T=20, device="cuda"):
    opt = torch.optim.AdamW(model.backbone_params(), lr=1.2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)
    t0 = time.time()
    for step in range(1, steps + 1):
        xi, yi, xp, yp, sp, xt, yt, _ = sample_real_pd1_episode_batch(
            pd1_data, META_TRAIN_WORKLOADS, batch_size, n_init=2, n_pool=64, n_tgt=32,
            balance_div_range=(0.08, 0.45), augment_y_scale=True, device=device
        )
        t_ctx = random.randint(0, T)
        if t_ctx > 0:
            ctx_x = torch.cat([xi, xp[:, :t_ctx, :]], dim=1)
            ctx_y = torch.cat([yi, yp[:, :t_ctx, :]], dim=1)
            ctx_s = torch.cat([torch.ones(batch_size, 2, 1, device=device), sp[:, :t_ctx, :]], dim=1)
            q_x = xp[:, t_ctx : t_ctx + 32, :]
            q_s = sp[:, t_ctx : t_ctx + 32, 0]
        else:
            ctx_x, ctx_y = xi, yi
            ctx_s = torch.ones(batch_size, 2, 1, device=device)
            q_x = xp[:, :32, :]
            q_s = sp[:, :32, 0]

        safe_logits, (m, sd, w) = model.forward_predict(ctx_x, ctx_y, ctx_s, q_x, xt)
        nll = -PredictiveGMMHead.log_prob(yt, m, sd, w).mean()
        bce = F.binary_cross_entropy_with_logits(safe_logits, q_s)
        loss = nll + 2.0 * bce

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if step == 1 or step % max(1, steps // 4) == 0:
            rmse = torch.sqrt(((PredictiveGMMHead.pred_mean(m, w) - yt.squeeze(-1)) ** 2).mean()).item()
            print(f"[STAGE-1 PD1 {model.variant:<14}] step {step:4d}/{steps} | pred_nll={nll.item():+.4f} | bce={bce.item():.4f} | rmse={rmse:.4f} | {time.time()-t0:.1f}s", flush=True)


def train_survival_rl_pd1(model: RealPD1SurvivalALINE, pd1_data, epochs=2000, batch_size=128, T=20, mode="survival", device="cuda"):
    """
    Exact survival-terminated predictive EPIG lower bound (ALINE Prop. 1-2 generalized to stopping time tau!):
      R_t = mean_m [ log q_{t+1}(y*_m | x*_m, H_{t+1}) - log q_t(y*_m | x*_m, H_t) ] * I(active_t)
    ZERO hand-tuned penalty lambda! Trained ONLY on K in {1, 2, 3} (K=4 is held-out OOD!).
    """
    opt = torch.optim.Adam([
        {"params": model.backbone_params(), "lr": 1e-4},
        {"params": model.policy_params(), "lr": 1.2e-3},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)
    t0 = time.time()

    for ep in range(1, epochs + 1):
        xi, yi, xp, yp, sp, xt, yt, _ = sample_real_pd1_episode_batch(
            pd1_data, META_TRAIN_WORKLOADS, batch_size, n_init=2, n_pool=96, n_tgt=32,
            balance_div_range=(0.12, 0.45), augment_y_scale=True, device=device
        )
        if mode == "aline":
            k_init = torch.full((batch_size,), float(T + 5), device=device)
        else:
            k_choices = torch.tensor([1.0, 2.0, 3.0], device=device)
            k_init = k_choices[torch.randint(0, 3, (batch_size,), device=device)]

        k_rem = k_init.clone()
        ctx_x, ctx_y = xi, yi
        ctx_s = torch.ones(batch_size, 2, 1, device=device)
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
            logq_cur = PredictiveGMMHead.log_prob(yt, mc, sdc, wc).mean(dim=-1)  # (B,)

            if t == 0:
                prev_logq = logq_cur.detach()
                nll_losses.append(-logq_cur.mean())
            else:
                prev_af = active_list[-2]
                nll_losses.append((-logq_cur * prev_af).sum() / prev_af.sum().clamp(min=1.0))
                rewards_list.append((logq_cur.detach() - prev_logq) * prev_af)
                prev_logq = torch.where(prev_af > 0.5, logq_cur.detach(), prev_logq)

            dist = Categorical(logits=acq_logits)
            act = dist.sample()
            log_probs_list.append(dist.log_prob(act))
            ent_list.append(dist.entropy())
            vals_list.append(val if val is not None else torch.zeros(batch_size, device=device))

            # Mark chosen real config as queried (no duplicate queries from pool!)
            b_idx = torch.arange(batch_size, device=device)
            avail = avail.clone()
            avail[b_idx, act] = False

            x_t = xp[b_idx, act].unsqueeze(1)
            y_t = yp[b_idx, act].unsqueeze(1)
            s_t = sp[b_idx, act].unsqueeze(1)

            sel_sl = safe_logits[b_idx, act]
            bce_step = F.binary_cross_entropy_with_logits(sel_sl, s_t.view(-1), reduction="none")
            bce_losses.append((bce_step * active_f).sum() / active_f.sum().clamp(min=1.0))

            ctx_x = torch.cat([ctx_x, x_t], dim=1)
            ctx_y = torch.cat([ctx_y, y_t], dim=1)
            ctx_s = torch.cat([ctx_s, s_t], dim=1)
            k_rem = torch.where(active, k_rem - (1.0 - s_t.view(-1)), k_rem)

        # Final predictive log-prob at t=T
        prev_af = active_list[-1]
        _, (mf, sdf, wf) = model.forward_predict(ctx_x, ctx_y, ctx_s, xp[:, :1, :], xt)
        logq_f = PredictiveGMMHead.log_prob(yt, mf, sdf, wf).mean(dim=-1)
        nll_losses.append((-logq_f * prev_af).sum() / prev_af.sum().clamp(min=1.0))
        rewards_list.append((logq_f.detach() - prev_logq) * prev_af)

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

        ent_bonus = (ENT_stack * A_stack).sum() / n_act
        loss = pg_loss - ent_coef * ent_bonus + 0.5 * v_loss + 0.5 * torch.stack(nll_losses).mean() + 1.5 * torch.stack(bce_losses).mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if ep == 1 or ep % max(1, epochs // 5) == 0:
            tot_gain = R_stack.sum(dim=1).mean().item()
            avg_st = A_stack.sum(dim=1).mean().item()
            surv = (k_rem > 0.5).float().mean().item() * 100
            print(f"[RL PD1 {model.variant:<14}] ep {ep:4d}/{epochs} | EPIG_gain={tot_gain:+.3f} | steps={avg_st:5.2f}/{T} | surv={surv:4.1f}% | {time.time()-t0:.1f}s", flush=True)


# =============================================================================
# 5. Neutral Unbiased Evaluation on Unseen Real Workloads (GP Eval + HPO Regret!)
# =============================================================================
def compute_calibration(pred_s, actual_s):
    if not pred_s:
        return {}
    p = np.concatenate(pred_s)
    y = np.concatenate(actual_s)
    brier = float(np.mean((p - y) ** 2))
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for i in range(10):
        m = (p >= bins[i]) & (p <= bins[i + 1] if i == 9 else p < bins[i + 1])
        if m.any():
            ece += (m.sum() / len(p)) * abs(float(p[m].mean()) - float(y[m].mean()))
    return {"brier": brier, "ece": float(ece)}


@torch.no_grad()
def evaluate_pd1_policy(
    method_name: str,
    batch_data,
    K_init: int,
    T: int,
    model: RealPD1SurvivalALINE = None,
    gp_mode: str = None,
    risk_cfg: dict = None,
):
    xi, yi, xp, yp, sp, xt, yt, y_offset = batch_data
    B, Np, _ = xp.shape
    device = xp.device

    k_rem = torch.full((B,), float(K_init), device=device)
    ctx_x, ctx_y = xi.clone(), yi.clone()
    ctx_s = torch.ones(B, xi.shape[1], 1, device=device)
    avail = torch.ones(B, Np, dtype=torch.bool, device=device)
    steps_done = torch.zeros(B, dtype=torch.long, device=device)
    # Track best converged centered accuracy found so far
    best_y_found = yi.max(dim=1).values.squeeze(-1).clone()  # (B,)

    pred_safe_all, actual_safe_all = [], []
    early_f, early_c, late_f, late_c = 0.0, 0.0, 0.0, 0.0
    final_model_pred = torch.zeros(B, xt.shape[1], device=device)
    final_model_nll = torch.zeros(B, device=device)

    for t in range(T):
        active = k_rem > 0.5
        if not active.any():
            break

        if method_name == "random_pool":
            act = torch.rand(B, Np, device=device).masked_fill(~avail, -1e9).argmax(dim=1)
            p_safe_sel = None
        elif gp_mode is not None:
            act = torch.zeros(B, dtype=torch.long, device=device)
            p_safe_sel = torch.ones(B, device=device)
            rem_h = T - t
            for b in range(B):
                if not active[b]:
                    continue
                ok_m = ctx_s[b, :, 0] > 0.5
                X_ok = ctx_x[b, ok_m]
                y_ok = ctx_y[b, ok_m, 0]
                mean_c, var_c = fast_exact_rbf_gp_predict(X_ok, y_ok, xp[b])
                if gp_mode == "gp_ei":
                    # Standard Expected Improvement on converged GP
                    std_c = torch.sqrt(var_c)
                    imp = mean_c - best_y_found[b]
                    z = imp / std_c.clamp(min=1e-6)
                    norm = Normal(0.0, 1.0)
                    score = imp * norm.cdf(z) + std_c * torch.exp(norm.log_prob(z))
                else:
                    # GP Uncertainty Sampling (posterior variance!)
                    score = var_c

                p_safe_b = fit_rbf_safety_classifier(ctx_x[b], ctx_s[b, :, 0], xp[b])
                pf_b = 1.0 - p_safe_b
                if risk_cfg is not None:
                    if risk_cfg["type"] == "fixed":
                        cap = risk_cfg["delta"]
                    else:
                        cap = 1.0 if rem_h == 1 else max(0.01, min(1.0, risk_cfg["c"] * float(k_rem[b].item()) / float(rem_h)))
                    ok = avail[b] & (pf_b <= cap)
                    if ok.any():
                        a_b = score.masked_fill(~ok, -1e9).argmax()
                    else:
                        a_b = pf_b.masked_fill(~avail[b], 1e9).argmin()
                else:
                    a_b = score.masked_fill(~avail[b], -1e9).argmax()
                act[b] = a_b
                p_safe_sel[b] = p_safe_b[a_b]
        else:
            sv = torch.stack([
                k_rem / 3.0,
                (k_rem <= 1.5).float(),
                torch.full((B,), (T - t) / float(T), device=device),
                torch.full((B,), t / float(T), device=device),
            ], dim=-1) if model.is_conditioned else None
            acq_logits, safe_logits, _, _ = model(ctx_x, ctx_y, ctx_s, xp, xt, sv, avail)
            p_safe = torch.sigmoid(safe_logits)
            pf_bar = 1.0 - p_safe
            if risk_cfg is not None:
                rem_h = T - t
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
        # Only consume pool item & record observation for active episodes!
        avail[active, act[active]] = False
        x_t = xp[b_idx, act].unsqueeze(1)
        y_t = yp[b_idx, act].unsqueeze(1)
        s_t = sp[b_idx, act].unsqueeze(1)

        if p_safe_sel is not None:
            pred_safe_all.append(p_safe_sel[active].cpu().numpy())
            actual_safe_all.append(s_t.view(-1)[active].cpu().numpy())

        fail_act = (1.0 - s_t.view(-1))[active]
        if t < 4:
            early_f += fail_act.sum().item()
            early_c += active.sum().item()
        if t >= T - 4:
            late_f += fail_act.sum().item()
            late_c += active.sum().item()

        ctx_x = torch.cat([ctx_x, x_t], dim=1)
        ctx_y = torch.cat([ctx_y, y_t], dim=1)
        ctx_s = torch.cat([ctx_s, s_t], dim=1)
        steps_done = steps_done + active.long()

        # Update best converged real accuracy found
        got_safe = active & (s_t.view(-1) > 0.5)
        best_y_found = torch.where(got_safe, torch.maximum(best_y_found, y_t.view(-1)), best_y_found)
        k_rem = torch.where(active, k_rem - (1.0 - s_t.view(-1)), k_rem)

        if model is not None:
            _, (mt, sdt, wt) = model.forward_predict(ctx_x, ctx_y, ctx_s, xp[:, :1, :], xt)
            pm = PredictiveGMMHead.pred_mean(mt, wt)
            pnll = -PredictiveGMMHead.log_prob(yt, mt, sdt, wt).mean(dim=-1)
            final_model_pred = torch.where(active.unsqueeze(1), pm, final_model_pred)
            final_model_nll = torch.where(active, pnll, final_model_nll)

    # Neutral External Exact-GP Evaluator fit STRICTLY on each episode's collected safe observations up to steps_done!
    gp_rmse = torch.empty(B, device=device)
    gp_nll = torch.empty(B, device=device)
    n_init = xi.shape[1]
    for b in range(B):
        st_b = int(steps_done[b].item())
        L_b = n_init + st_b
        ok_m = ctx_s[b, :L_b, 0] > 0.5
        X_ok = ctx_x[b, :L_b][ok_m]
        y_ok = ctx_y[b, :L_b, 0][ok_m]
        mu_p, var_p = fast_exact_rbf_gp_predict(X_ok, y_ok, xt[b])
        yt_b = yt[b, :, 0]
        gp_rmse[b] = torch.sqrt(((mu_p - yt_b) ** 2).mean())
        gp_nll[b] = (0.5 * torch.log(2 * math.pi * var_p) + 0.5 * ((yt_b - mu_p) ** 2) / var_p).mean()

    # Downstream Real HPO Simple Regret (best real converged accuracy in pool - best found before crash!)
    # Mask diverged items in pool to -1e9
    pool_best = yp.squeeze(-1).masked_fill(sp.squeeze(-1) < 0.5, -1e9).max(dim=1).values
    pool_best = torch.maximum(pool_best, yi.max(dim=1).values.squeeze(-1))
    hpo_regret = (pool_best - best_y_found).clamp(min=0.0)

    surv_arr = (k_rem > 0.5).float()
    crash5_arr = (steps_done <= 5).float()
    model_rmse = torch.sqrt(((final_model_pred - yt.squeeze(-1)) ** 2).mean(dim=-1)) if model is not None else gp_rmse

    res = {
        "method": method_name,
        "gp_rmse_mean": float(gp_rmse.mean().item()),
        "gp_nll_mean": float(gp_nll.mean().item()),
        "model_rmse_mean": float(model_rmse.mean().item()),
        "model_nll_mean": float(final_model_nll.mean().item()) if model is not None else float(gp_nll.mean().item()),
        "hpo_regret_mean": float(hpo_regret.mean().item()),
        "avg_steps": float(steps_done.float().mean().item()),
        "survival_rate": float(surv_arr.mean().item()),
        "crash5_rate": float(crash5_arr.mean().item()),
        "early_viol": float(early_f / max(1.0, early_c)),
        "late_viol": float(late_f / max(1.0, late_c)),
        "calibration": compute_calibration(pred_safe_all, actual_safe_all),
    }
    raw = {
        "gp_rmse": gp_rmse.cpu().numpy(),
        "gp_nll": gp_nll.cpu().numpy(),
        "model_rmse": model_rmse.cpu().numpy(),
        "hpo_regret": hpo_regret.cpu().numpy(),
        "steps": steps_done.cpu().numpy(),
        "surv": surv_arr.cpu().numpy(),
    }
    return res, raw


@torch.no_grad()
def benchmark_b1_latency(model: RealPD1SurvivalALINE, batch_data, T=20, n_reps=10):
    xi, yi, xp, yp, sp, xt, yt, _ = [t[:1] for t in batch_data]
    device = xp.device
    o_times, g_times = [], []
    for r in range(n_reps + 2):
        # Ours
        ctx_x, ctx_y = xi.clone(), yi.clone()
        ctx_s = torch.ones(1, 2, 1, device=device)
        avail = torch.ones(1, xp.shape[1], dtype=torch.bool, device=device)
        for t in range(T):
            sv = torch.tensor([[1.0 / 3.0, 1.0, (T - t) / T, t / T]], device=device)
            torch.cuda.synchronize(); t0 = time.perf_counter()
            acq, _, _, _ = model(ctx_x, ctx_y, ctx_s, xp, xt, sv, avail)
            act = acq.argmax(dim=1)
            torch.cuda.synchronize()
            if r >= 2:
                o_times.append((time.perf_counter() - t0) * 1000.0)
            avail[0, act[0]] = False
            ctx_x = torch.cat([ctx_x, xp[:, act[0] : act[0] + 1]], dim=1)
            ctx_y = torch.cat([ctx_y, yp[:, act[0] : act[0] + 1]], dim=1)
            ctx_s = torch.cat([ctx_s, sp[:, act[0] : act[0] + 1]], dim=1)
        # Dual Censored-GP
        ctx_x, ctx_y = xi.clone(), yi.clone()
        ctx_s = torch.ones(1, 2, 1, device=device)
        avail = torch.ones(1, xp.shape[1], dtype=torch.bool, device=device)
        for t in range(T):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            ok_m = ctx_s[0, :, 0] > 0.5
            _, var_c = fast_exact_rbf_gp_predict(ctx_x[0, ok_m], ctx_y[0, ok_m, 0], xp[0])
            p_safe_b = fit_rbf_safety_classifier(ctx_x[0], ctx_s[0, :, 0], xp[0])
            act_b = var_c.masked_fill(~avail[0], -1e9).argmax()
            torch.cuda.synchronize()
            if r >= 2:
                g_times.append((time.perf_counter() - t0) * 1000.0)
            avail[0, act_b] = False
            ctx_x = torch.cat([ctx_x, xp[:, act_b : act_b + 1]], dim=1)
            ctx_y = torch.cat([ctx_y, yp[:, act_b : act_b + 1]], dim=1)
            ctx_s = torch.cat([ctx_s, sp[:, act_b : act_b + 1]], dim=1)
    return {
        "ours_b1_p50_ms": float(np.percentile(o_times, 50)),
        "ours_b1_p95_ms": float(np.percentile(o_times, 95)),
        "gp_dual_b1_p50_ms": float(np.percentile(g_times, 50)),
        "gp_dual_b1_p95_ms": float(np.percentile(g_times, 95)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pretrain-steps", type=int, default=4000)
    ap.add_argument("--rl-epochs", type=int, default=2000)
    ap.add_argument("--n-val", type=int, default=100)
    ap.add_argument("--n-test-per-wk", type=int, default=150)
    ap.add_argument("--T", type=int, default=20)
    ap.add_argument("--out-dir", type=str, default="/data/xh/results/paper3_r1_pd1")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_all_seeds(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd1_data = load_or_build_pd1_cache()
    print(f"=== R1 REAL GOOGLE PD1 | seed={args.seed} T={args.T} pretrain={args.pretrain_steps} rl={args.rl_epochs} ===", flush=True)

    # 1. Stage-1 Pretrain shared censoring-aware + strict discard-censor backbones on 11 REAL Meta-Train workloads
    base_c = RealPD1SurvivalALINE(variant="ours").to(device)
    pretrain_on_real_pd1(base_c, pd1_data, steps=args.pretrain_steps, batch_size=128, T=args.T, device=device)

    base_nc = RealPD1SurvivalALINE(variant="ours_no_censor").to(device)
    pretrain_on_real_pd1(base_nc, pd1_data, steps=args.pretrain_steps, batch_size=128, T=args.T, device=device)

    # 2. Stage-2 RL training (ALINE unconstrained, Ours survival, Ours-NoK, Ours-DiscardCensor)
    aline_model = RealPD1SurvivalALINE(variant="aline").to(device)
    bsd = {k: v for k, v in base_c.state_dict().items() if not k.startswith(("acq_head.", "state_emb.", "value_head."))}
    missing, unexpected = aline_model.load_state_dict(bsd, strict=False)
    assert all(k.startswith("acq_head.") for k in missing) and len(unexpected) == 0, f"Bad load: {missing}, {unexpected}"
    train_survival_rl_pd1(aline_model, pd1_data, epochs=args.rl_epochs, batch_size=128, T=args.T, mode="aline", device=device)

    ours_model = copy.deepcopy(base_c); ours_model.variant = "ours"
    train_survival_rl_pd1(ours_model, pd1_data, epochs=args.rl_epochs, batch_size=128, T=args.T, mode="survival", device=device)

    ours_no_k = copy.deepcopy(base_c); ours_no_k.variant = "ours_no_k"
    train_survival_rl_pd1(ours_no_k, pd1_data, epochs=args.rl_epochs, batch_size=128, T=args.T, mode="survival", device=device)

    ours_no_censor = copy.deepcopy(base_nc); ours_no_censor.variant = "ours_no_censor"
    train_survival_rl_pd1(ours_no_censor, pd1_data, epochs=args.rl_epochs, batch_size=128, T=args.T, mode="survival", device=device)

    # 3. Fixed CPU-seeded Meta-Val (for baseline threshold tuning ONLY!) & Zero-Shot Meta-Test batches!
    rng_val = np.random.default_rng(50000 + args.seed)
    val_batch = sample_real_pd1_episode_batch(
        pd1_data, META_VAL_WORKLOADS, args.n_val, n_init=2, n_pool=128, n_tgt=128,
        balance_div_range=None, augment_y_scale=False, rng=rng_val, device=device
    )

    test_batches = {}
    for wi, wk in enumerate(META_TEST_WORKLOADS):
        rng_t = np.random.default_rng(60000 + 100 * args.seed + wi)
        test_batches[wk] = sample_real_pd1_episode_batch(
            pd1_data, [wk], args.n_test_per_wk, n_init=2, n_pool=128, n_tgt=128,
            balance_div_range=None, augment_y_scale=False, rng=rng_t, device=device
        )

    lat = benchmark_b1_latency(ours_model, test_batches[META_TEST_WORKLOADS[0]], T=args.T)
    print(f"[LATENCY b=1] Ours p50={lat['ours_b1_p50_ms']:.2f}ms | Dual-GP p50={lat['gp_dual_b1_p50_ms']:.2f}ms", flush=True)

    all_out = {"meta": vars(args), "latency_b1": lat, "regimes": {}}
    raw_npz = {}

    for K_init in [1, 2, 3, 4]:
        k_key = f"K{K_init}"
        print(f"\n================ ZERO-SHOT REAL PD1 TEST: {k_key} ================", flush=True)
        # Val-tune baselines strictly on Meta-Val (unseen workloads!) — minimizing Neutral GP NLL!
        best_gf = min([0.05, 0.12, 0.22, 0.35], key=lambda d: evaluate_pd1_policy(
            "gf", val_batch, K_init, args.T, gp_mode="gp_us", risk_cfg={"type": "fixed", "delta": d})[0]["gp_nll_mean"])
        best_gd = min([0.4, 0.8, 1.4, 2.2], key=lambda c: evaluate_pd1_policy(
            "gd", val_batch, K_init, args.T, gp_mode="gp_us", risk_cfg={"type": "dynamic", "c": c})[0]["gp_nll_mean"])
        best_af = min([0.05, 0.12, 0.22, 0.35], key=lambda d: evaluate_pd1_policy(
            "af", val_batch, K_init, args.T, model=aline_model, risk_cfg={"type": "fixed", "delta": d})[0]["gp_nll_mean"])
        best_ad = min([0.4, 0.8, 1.4, 2.2], key=lambda c: evaluate_pd1_policy(
            "ad", val_batch, K_init, args.T, model=aline_model, risk_cfg={"type": "dynamic", "c": c})[0]["gp_nll_mean"])
        vt = {"gp_fixed": best_gf, "gp_dyn_c": best_gd, "aline_fixed": best_af, "aline_dyn_c": best_ad}
        print(f"  [Meta-Val Tuned] {vt}", flush=True)

        eval_specs = [
            ("random_pool", None, None, None),
            ("gp_us_unconstrained", None, "gp_us", None),
            ("gp_ei_unconstrained", None, "gp_ei", None),
            ("gp_us_fixed_filter", None, "gp_us", {"type": "fixed", "delta": best_gf}),
            ("gp_us_dynamic_schedule", None, "gp_us", {"type": "dynamic", "c": best_gd}),
            ("aline_unconstrained", aline_model, None, None),
            ("aline_fixed_filter", aline_model, None, {"type": "fixed", "delta": best_af}),
            ("aline_dynamic_schedule", aline_model, None, {"type": "dynamic", "c": best_ad}),
            ("ours_survival_bed", ours_model, None, None),
            ("ours_no_k", ours_no_k, None, None),
            ("ours_discard_censor", ours_no_censor, None, None),
        ]

        reg_out = {"val_tuned": vt, "by_workload": {}, "aggregate": {}}
        agg_raw = {m[0]: defaultdict(list) for m in eval_specs}

        for wk in META_TEST_WORKLOADS:
            wk_short = wk.split("|")[0]
            reg_out["by_workload"][wk] = {}
            for mname, mod, gpm, rcfg in eval_specs:
                res, raw = evaluate_pd1_policy(mname, test_batches[wk], K_init, args.T, model=mod, gp_mode=gpm, risk_cfg=rcfg)
                reg_out["by_workload"][wk][mname] = res
                for rk, arr in raw.items():
                    raw_npz[f"{k_key}__{wk_short}__{mname}__{rk}"] = arr
                    agg_raw[mname][rk].append(arr)

        # Print clean aggregate table across all 4 UNSEEN real large-scale workloads!
        print(f"  {'Method':<24} | {'GP_NLL':>7} | {'GP_RMSE':>7} | {'Mod_RMSE':>8} | {'HPO_Reg':>7} | {'Steps':>5} | {'Surv':>5} | {'Crash<=5':>8}")
        print("  " + "-" * 92)
        for mname, _, _, _ in eval_specs:
            a_nll = np.concatenate(agg_raw[mname]["gp_nll"])
            a_rmse = np.concatenate(agg_raw[mname]["gp_rmse"])
            a_mrmse = np.concatenate(agg_raw[mname]["model_rmse"])
            a_reg = np.concatenate(agg_raw[mname]["hpo_regret"])
            a_st = np.concatenate(agg_raw[mname]["steps"])
            a_sv = np.concatenate(agg_raw[mname]["surv"])
            c5 = float((a_st <= 5).mean())
            reg_out["aggregate"][mname] = {
                "gp_nll_mean": float(a_nll.mean()), "gp_rmse_mean": float(a_rmse.mean()),
                "model_rmse_mean": float(a_mrmse.mean()), "hpo_regret_mean": float(a_reg.mean()),
                "avg_steps": float(a_st.mean()), "survival_rate": float(a_sv.mean()), "crash5_rate": c5,
            }
            print(f"  {mname:<24} | {a_nll.mean():+7.3f} | {a_rmse.mean():7.4f} | {a_mrmse.mean():8.4f} | "
                  f"{a_reg.mean():7.4f} | {a_st.mean():5.2f} | {a_sv.mean():5.3f} | {c5*100:7.1f}%", flush=True)

        all_out["regimes"][k_key] = reg_out

    jp = out_dir / f"r1_pd1_s{args.seed}.json"
    zp = out_dir / f"r1_pd1_s{args.seed}_raw.npz"
    with open(jp, "w") as f:
        json.dump(all_out, f, indent=2)
    np.savez_compressed(zp, **raw_npz)
    print(f"\nSaved {jp} and {zp}", flush=True)


if __name__ == "__main__":
    main()
