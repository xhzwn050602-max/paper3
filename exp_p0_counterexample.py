"""
P0: Exact Proposition 2 Counterexample & Randomized Small-Graph Reversal Verification

Verifies two critical claims from the GPT-6.3 AC Review (Proposition 2):
  1. Exact numerical reproduction of the canonical 2-step counterexample
     Z = (U, V, W), p = 1/4, M = 32:
       - K=1: EIG(A) = 3.161637, EIG(B) = 2.933563 -> optimal = A
       - K=2: EIG(A) = 3.161637, EIG(B) = 3.723972 -> optimal = B
       - Exact minimax worst-case regret lower bound for ANY K-agnostic policy = 0.162263 nats
  2. Amortized Survival-Terminated Policy vs Baselines on 2,000 randomized unseen instances
     with randomized (p in [0.15, 0.40], M in {8,16,32,64}, swapped gating action g in {0,1},
     and strict non-tie myopic trap bonus eps_tie > 0 on the non-gating action so strict 1-step
     myopic EIG ALWAYS chooses the WRONG action at K=1!).
     All methods receive the EXACT SAME observable task descriptor (p, log M, g, eps_tie, K).
     Tests:
       - Exact_DP (oracle upper bound)
       - Myopic_1Step_EIG (strict 1-step EIG)
       - Dynamic_Risk_Schedule (fails identically because both actions share exact same risk p!)
       - Amortized_1Step_RL (trained with 1-step immediate reward only -> fails K=1!)
       - Ours_Survival_Amortized (trained with K_0=0 prior-anchored survival-terminated EIG!)
"""

import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))


def exact_dp_values(p: float, M: int, g: int, eps_tie: float, K: int):
    """
    Exact 2-step expected total mutual information I(Z; H_tau) for action a0 in {0, 1}.
    g in {0, 1} is the action that tests U (which gates Step-2 action C).
    The other action (1 - g) tests V (independent of C), and on success (V=0) additionally
    reveals an independent binary hint giving small extra information eps_tie (so strict
    1-step EIG is h + (1-p)*eps_tie > h, strictly trapping 1-step myopic policies at K=1!).
    """
    h = binary_entropy(p)
    L = math.log(M)
    # Action testing U (a0 == g):
    #   If U=1 (prob p): fail -> obs (F=1), K_rem = K-1. Even if K_rem>=1, C fails deterministically -> 0 extra info.
    #   If U=0 (prob 1-p): safe -> obs (F=0), K_rem = K >= 1 -> run C -> reveals W (info L).
    #   Total = h + (1-p)*L (for BOTH K=1 and K=2!)
    val_gating = h + (1.0 - p) * L

    # Action testing V (a0 == 1 - g):
    #   Immediate info = h + (1-p)*eps_tie (when V=0, reveals independent hint of entropy eps_tie).
    #   If V=1 (prob p): fail -> K_rem = K - 1.
    #       - If K=1: K_rem=0 -> TERMINATES! 0 future info.
    #       - If K=2: K_rem=1 -> runs C -> reveals U (h) + if U=0 reveals W ((1-p)*L).
    #   If V=0 (prob 1-p): safe -> K_rem = K >= 1 -> runs C -> reveals U (h) + if U=0 reveals W ((1-p)*L).
    step2_c = h + (1.0 - p) * L
    if K == 1:
        val_nongating = h + (1.0 - p) * eps_tie + (1.0 - p) * step2_c
    else:
        val_nongating = h + (1.0 - p) * eps_tie + step2_c

    vals = [0.0, 0.0]
    vals[g] = val_gating
    vals[1 - g] = val_nongating
    return vals


def exact_enumeration_canonical():
    """Exact state enumeration over all 2*2*32 = 128 states for p=1/4, M=32, eps_tie=0."""
    p = 0.25
    M = 32
    results = {}
    for K in [1, 2]:
        res_K = {}
        for a0 in [0, 1]:  # 0=A (tests U), 1=B (tests V)
            # Map observable trajectory -> total probability mass
            traj_probs = {}
            for u in [0, 1]:
                pu = p if u == 1 else (1.0 - p)
                for v in [0, 1]:
                    pv = p if v == 1 else (1.0 - p)
                    for w in range(M):
                        prob = pu * pv / M
                        # Step 1
                        f1 = u if a0 == 0 else v
                        k_rem = K - f1
                        if k_rem == 0:
                            traj = (a0, f1, "STOP")
                        else:
                            # Step 2: action C gated by U
                            if u == 1:
                                traj = (a0, f1, "C_FAIL")
                            else:
                                traj = (a0, f1, "C_OK", w)
                        traj_probs[traj] = traj_probs.get(traj, 0.0) + prob
            # Deterministic feedback => I(Z; H_tau) = H(H_tau)
            mi = -sum(q * math.log(q) for q in traj_probs.values() if q > 0)
            res_K["A" if a0 == 0 else "B"] = mi
        results[f"K={K}"] = res_K

    g1 = results["K=1"]["A"] - results["K=1"]["B"]
    g2 = results["K=2"]["B"] - results["K=2"]["A"]
    minimax_lb = (g1 * g2) / (g1 + g2)
    return results, g1, g2, minimax_lb


class SurvivalPolicyNet(nn.Module):
    """Lightweight MLP/attention policy mapping observable task descriptor + K to action logits."""

    def __init__(self, in_dim=7, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )
        self.val = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(x), self.val(x).squeeze(-1)


def sample_random_tasks(n: int, rng: np.random.Generator, seed_offset=0):
    """Sample randomized 2-step informative-failure instances with strict non-tie myopic trap."""
    ps = rng.uniform(0.15, 0.40, size=n)
    Ms = rng.choice([8, 16, 32, 64], size=n)
    gs = rng.integers(0, 2, size=n)  # randomly assign which action is gating!
    # Ensure strict 1-step myopic trap: 0 < eps_tie < 0.5 * (p*log(M) - h(p))
    eps_ties = np.zeros(n)
    for i in range(n):
        h = binary_entropy(ps[i])
        gap = max(0.0, ps[i] * math.log(Ms[i]) - h)
        # Keep only strict-reversal instances (p*log(M) > h)
        while gap < 0.08:
            ps[i] = rng.uniform(0.15, 0.40)
            Ms[i] = int(rng.choice([16, 32, 64]))
            h = binary_entropy(ps[i])
            gap = ps[i] * math.log(Ms[i]) - h
        eps_ties[i] = rng.uniform(0.01, min(0.08, 0.35 * gap))
    return ps, Ms, gs, eps_ties


def build_features(ps, Ms, gs, eps_ties, Ks):
    # Observable task descriptor shared equally by ALL methods:
    # [p, log(M)/4, is_g0, is_g1, eps_tie, K_is_1, K_is_2]
    n = len(ps)
    feats = np.zeros((n, 7), dtype=np.float32)
    feats[:, 0] = ps
    feats[:, 1] = np.log(Ms) / 4.0
    feats[:, 2] = (gs == 0).astype(np.float32)
    feats[:, 3] = (gs == 1).astype(np.float32)
    feats[:, 4] = eps_ties * 10.0
    feats[:, 5] = (Ks == 1).astype(np.float32)
    feats[:, 6] = (Ks == 2).astype(np.float32)
    return torch.from_numpy(feats)


def simulate_reward_exact_prior_anchored(p, M, g, eps_tie, K, a0, rng, myopic_only=False):
    """
    Single Monte Carlo trajectory realization of EXACT prior-anchored log-density gain
    log p(Z | H_tau) - log p_0(Z) (with K_0 = 0 identically!).
    Because Z=(U,V,W,H_tie) is discrete, we sample true Z and compute exact log p(Z|H_tau) - log p_0(Z)!
    """
    u = 1 if rng.random() < p else 0
    v = 1 if rng.random() < p else 0
    # Prior log p_0(u, v) + log p_0(w) + log p_0(tie_bit)
    # Exact information revealed by step 1:
    if a0 == g:
        f1 = u
        r1 = -math.log(p if u == 1 else (1.0 - p))  # exact log p(u|f1) - log p_0(u)
    else:
        f1 = v
        r1 = -math.log(p if v == 1 else (1.0 - p))
        if v == 0:
            r1 += eps_tie  # exact info from revealed independent hint
    if myopic_only:
        return r1
    k_rem = K - f1
    if k_rem == 0:
        return r1
    # Step 2: action C gated by U
    if a0 == g:
        # U already known! If u=0, C reveals W (+log M); if u=1, C fails deterministically (+0)
        r2 = math.log(M) if u == 0 else 0.0
    else:
        # U not yet known! C reveals U (-log p(u)) and if u=0 reveals W (+log M)
        r2 = -math.log(p if u == 1 else (1.0 - p)) + (math.log(M) if u == 0 else 0.0)
    return r1 + r2


def train_p0_policy(myopic_only: bool, seed: int, steps: int = 4000, batch_size: int = 256):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = SurvivalPolicyNet()
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-4)
    for st in range(steps):
        ps, Ms, gs, eps = sample_random_tasks(batch_size, rng)
        Ks = rng.choice([1, 2], size=batch_size)
        x = build_features(ps, Ms, gs, eps, Ks)
        logits, val = net(x)
        dist = Categorical(logits=logits)
        a0 = dist.sample()
        # Sample single-trajectory exact prior-anchored return (K_0 = 0!)
        rewards = torch.tensor([
            simulate_reward_exact_prior_anchored(ps[i], int(Ms[i]), int(gs[i]), eps[i], int(Ks[i]), int(a0[i].item()), rng, myopic_only=myopic_only)
            for i in range(batch_size)
        ], dtype=torch.float32)
        adv = rewards - val.detach()
        adv_n = (adv - adv.mean()) / (adv.std() + 1e-6)
        loss = -(dist.log_prob(a0) * adv_n).mean() + 0.5 * F.smooth_l1_loss(val, rewards) - 0.01 * dist.entropy().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def main():
    import argparse
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, default="/data/xh/results/paper3_p0")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== PART 1: Exact 128-State Enumeration of Proposition 2 Counterexample (p=1/4, M=32) ===")
    canon_res, g1, g2, minimax_lb = exact_enumeration_canonical()
    print(f"  K=1: A={canon_res['K=1']['A']:.6f}, B={canon_res['K=1']['B']:.6f} (opt=A, gap={g1:.6f})")
    print(f"  K=2: A={canon_res['K=2']['A']:.6f}, B={canon_res['K=2']['B']:.6f} (opt=B, gap={g2:.6f})")
    print(f"  Exact minimax worst-case regret lower bound (any K-agnostic policy) = {minimax_lb:.6f} nats")
    assert abs(canon_res["K=1"]["A"] - 3.161637) < 1e-5
    assert abs(canon_res["K=1"]["B"] - 2.933563) < 1e-5
    assert abs(canon_res["K=2"]["B"] - 3.723972) < 1e-5
    assert abs(minimax_lb - 0.162263) < 1e-5
    print("  [VERIFIED] Exact 6-decimal match to Proposition 2!")

    print("\n=== PART 2: 5-Seed Amortized Reversal Test on 2,000 Unseen Randomized Instances ===")
    test_rng = np.random.default_rng(202699)
    n_test = 2000
    ps, Ms, gs, eps = sample_random_tasks(n_test, test_rng)

    # Exact DP optimal values and actions for BOTH K=1 and K=2 on exact same 2,000 instances
    dp_v1 = np.array([exact_dp_values(ps[i], int(Ms[i]), int(gs[i]), eps[i], 1) for i in range(n_test)])
    dp_v2 = np.array([exact_dp_values(ps[i], int(Ms[i]), int(gs[i]), eps[i], 2) for i in range(n_test)])
    opt_a1 = dp_v1.argmax(axis=1)  # always == g
    opt_a2 = dp_v2.argmax(axis=1)  # always == 1 - g
    assert np.all(opt_a1 == gs) and np.all(opt_a2 == (1 - gs)), "All test tasks must exhibit strict K=1 <-> K=2 reversal!"

    # Baselines:
    # 1. Myopic 1-step EIG & Dynamic Risk Filter (both actions have IDENTICAL risk p, so filter passes both and picks higher immediate EIG = 1 - g!)
    myopic_a = 1 - gs
    myopic_reg_k1 = (dp_v1.max(axis=1) - dp_v1[np.arange(n_test), myopic_a]).mean()
    myopic_reg_k2 = (dp_v2.max(axis=1) - dp_v2[np.arange(n_test), myopic_a]).mean()

    x_k1 = build_features(ps, Ms, gs, eps, np.ones(n_test, dtype=int))
    x_k2 = build_features(ps, Ms, gs, eps, np.full(n_test, 2, dtype=int))

    seed_metrics = {"amortized_1step": [], "ours_survival": []}
    for seed in range(5):
        net_myo = train_p0_policy(myopic_only=True, seed=seed)
        net_ours = train_p0_policy(myopic_only=False, seed=seed)
        with torch.no_grad():
            for name, net in [("amortized_1step", net_myo), ("ours_survival", net_ours)]:
                a1 = net(x_k1)[0].argmax(dim=-1).numpy()
                a2 = net(x_k2)[0].argmax(dim=-1).numpy()
                acc1 = float((a1 == opt_a1).mean())
                acc2 = float((a2 == opt_a2).mean())
                rev_rate = float(((a1 == opt_a1) & (a2 == opt_a2)).mean())
                reg1 = float((dp_v1.max(axis=1) - dp_v1[np.arange(n_test), a1]).mean())
                reg2 = float((dp_v2.max(axis=1) - dp_v2[np.arange(n_test), a2]).mean())
                # Also check canonical (p=0.25, M=32, g=0, eps=0)
                xc1 = build_features(np.array([0.25]), np.array([32]), np.array([0]), np.array([0.0]), np.array([1]))
                xc2 = build_features(np.array([0.25]), np.array([32]), np.array([0]), np.array([0.0]), np.array([2]))
                canon_rev = bool(net(xc1)[0].argmax().item() == 0 and net(xc2)[0].argmax().item() == 1)
                seed_metrics[name].append({
                    "seed": seed, "acc_k1": acc1, "acc_k2": acc2, "joint_reversal_rate": rev_rate,
                    "regret_k1": reg1, "regret_k2": reg2, "regret_worst": max(reg1, reg2),
                    "canonical_reversal": canon_rev,
                })

    summary = {
        "canonical_enumeration": {"values": canon_res, "gap_k1": g1, "gap_k2": g2, "minimax_regret_lb": minimax_lb},
        "baselines_exact": {
            "exact_dp": {"acc_k1": 1.0, "acc_k2": 1.0, "joint_reversal_rate": 1.0, "regret_k1": 0.0, "regret_k2": 0.0},
            "myopic_1step_and_risk_filter": {
                "acc_k1": 0.0, "acc_k2": 1.0, "joint_reversal_rate": 0.0,
                "regret_k1": float(myopic_reg_k1), "regret_k2": float(myopic_reg_k2),
                "regret_worst": float(max(myopic_reg_k1, myopic_reg_k2)),
            },
        },
        "learned_5seeds": {},
    }
    print(f"\n  Exact_DP                      | Reversal=100.0% | Regret(K=1)=0.0000 | Regret(K=2)=0.0000")
    print(f"  Myopic / DynamicRiskFilter    | Reversal=  0.0% | Regret(K=1)={myopic_reg_k1:.4f} | Regret(K=2)={myopic_reg_k2:.4f}")
    for name, rows in seed_metrics.items():
        agg = {
            k: {"mean": float(np.mean([r[k] for r in rows])), "std": float(np.std([r[k] for r in rows], ddof=1))}
            for k in ["acc_k1", "acc_k2", "joint_reversal_rate", "regret_k1", "regret_k2", "regret_worst"]
        }
        agg["canonical_reversals_of_5"] = sum(int(r["canonical_reversal"]) for r in rows)
        summary["learned_5seeds"][name] = {"summary": agg, "per_seed": rows}
        print(
            f"  {name:29s} | Reversal={agg['joint_reversal_rate']['mean']*100:5.1f}%+-{agg['joint_reversal_rate']['std']*100:4.1f}% "
            f"| Regret(K=1)={agg['regret_k1']['mean']:.4f} | Regret(K=2)={agg['regret_k2']['mean']:.4f} "
            f"| CanonRev={agg['canonical_reversals_of_5']}/5"
        )

    out_path = out_dir / "p0_counterexample_5seeds.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[SAVED] {out_path}")


if __name__ == "__main__":
    main()
