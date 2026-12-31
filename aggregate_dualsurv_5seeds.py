"""
Audit-Grade v2 5-Seed Statistical Aggregator for DualSurv-EP (ICML 2027):
  - Strict 5-seed completeness check (both main & official LGBB) + cross-seed val_cfg SHA-256 audit
  - Exact dependence-aware 10,000-draw cluster bootstrap:
      * Bosch Engine1/2 3D & 4D views resampled JOINTLY (shared episode draw indices per seed)
      * PD1 resampled STRATIFIED BY WORKLOAD (4 workloads x 50 episodes per seed)
      * BO Random denominator RECOMPUTED INSIDE EACH BOOTSTRAP DRAW
  - Full 5-Seed (Seeds 0-4) AND Seed-0-Excluded Sensitivity Split (Seeds 1-4)
  - 4-Family Equal-Weight Summaries + Pure Single-Switch Ablation Pairs + K=1 Safety Paired CIs
  - Episode-Weighted Live-Only Common-Prefix Reversal Paired Bootstrap CIs (zero dead-prefix revival)
  - Official ALINE (NeurIPS'25) / COPEx-Style (ICML'26) / ASAL (AISTATS'26) paired CIs (0-4 & 1-4)
  - Strict RFC-8259 JSON (allow_nan=False, NaN/Inf sanitized to null) + hardware & n_boot metadata
"""

import argparse
import json
import math
from pathlib import Path
import numpy as np


ALL_14_TASKS = [
    "pd1_bo", "pd1_al",
    "nasa_lgbb_2d_bo", "nasa_lgbb_2d_al",
    "bosch_engine1_3d_bo", "bosch_engine1_3d_al",
    "bosch_engine2_3d_bo", "bosch_engine2_3d_al",
    "bosch_engine1_4d_bo", "bosch_engine1_4d_al",
    "bosch_engine2_4d_bo", "bosch_engine2_4d_al",
    "nasa_airfoil_5d_bo", "nasa_airfoil_5d_al",
]

FAM_WEIGHT = {
    "pd1": 0.25,
    "nasa_lgbb_2d": 0.25,
    "bosch_engine1_3d": 0.0625,
    "bosch_engine2_3d": 0.0625,
    "bosch_engine1_4d": 0.0625,
    "bosch_engine2_4d": 0.0625,
    "nasa_airfoil_5d": 0.25,
}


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


def task_base(tk: str) -> str:
    return tk[:-3]


def cluster_key_for_task(tk: str) -> str:
    """Maps Bosch 3D and 4D of the same engine to the SAME physical cluster so they resample jointly!"""
    base = task_base(tk)
    if base.startswith("bosch_engine1_"):
        return "bosch_engine1"
    if base.startswith("bosch_engine2_"):
        return "bosch_engine2"
    return base


def build_shared_boot_indices(npzs, seeds, n_boot: int = 10000, boot_seed: int = 20270):
    """
    Pre-generates dependence-respecting bootstrap index matrices per (cluster, seed):
      - PD1: 4 workload strata of 50 episodes each (resampled independently per workload)
      - Bosch Engine1: shared (n_boot, 80) indices for BOTH 3D & 4D (and BO & AL)
      - Bosch Engine2: shared (n_boot, 80) indices for BOTH 3D & 4D (and BO & AL)
      - LGBB 2D & Airfoil 5D: (n_boot, 80) indices per seed
    """
    rng = np.random.default_rng(boot_seed)
    idx_map = {}
    for s in seeds:
        # PD1: 4 workloads x 50 episodes = 200
        n_pd1 = len(npzs[s]["pd1_bo_K1_covsurv_ep_regret"])
        assert n_pd1 % 4 == 0, f"Unexpected PD1 episode count {n_pd1}"
        n_wk = n_pd1 // 4
        for w in range(4):
            idx_map[(f"pd1_wk{w}", s)] = rng.integers(0, n_wk, size=(n_boot, n_wk))
        # Physics clusters (Bosch 3D & 4D share identical cluster indices!)
        for cl, sample_tk in [
            ("nasa_lgbb_2d", "nasa_lgbb_2d_bo"),
            ("bosch_engine1", "bosch_engine1_3d_bo"),
            ("bosch_engine2", "bosch_engine2_3d_bo"),
            ("nasa_airfoil_5d", "nasa_airfoil_5d_bo"),
        ]:
            n_ep = len(npzs[s][f"{sample_tk}_K1_covsurv_ep_regret"])
            idx_map[(cl, s)] = rng.integers(0, n_ep, size=(n_boot, n_ep))
    return idx_map


def _task_boot_mean(arr_by_seed: dict, tk: str, seeds, idx_map: dict, n_boot: int):
    """Computes (point_mean, boot_means[n_boot]) using workload-stratified PD1 / joint-Bosch draws."""
    cl = cluster_key_for_task(tk)
    if cl == "pd1":
        pt_list = []
        boot_sum = np.zeros(n_boot, dtype=np.float64)
        n_strata = 4 * len(seeds)
        for s in seeds:
            a = np.asarray(arr_by_seed[s], dtype=np.float64)
            n_wk = len(a) // 4
            for w in range(4):
                sl = a[w * n_wk : (w + 1) * n_wk]
                pt_list.append(float(sl.mean()))
                boot_sum += sl[idx_map[(f"pd1_wk{w}", s)]].mean(axis=1)
        return float(np.mean(pt_list)), boot_sum / float(n_strata)
    else:
        pt_list = []
        boot_sum = np.zeros(n_boot, dtype=np.float64)
        for s in seeds:
            a = np.asarray(arr_by_seed[s], dtype=np.float64)
            pt_list.append(float(a.mean()))
            boot_sum += a[idx_map[(cl, s)]].mean(axis=1)
        return float(np.mean(pt_list)), boot_sum / float(len(seeds))


def _summarize_boot(point: float, boot_vec: np.ndarray):
    lo = float(np.percentile(boot_vec, 2.5))
    hi = float(np.percentile(boot_vec, 97.5))
    p_pos = float(np.mean(boot_vec <= 0.0))
    p_neg = float(np.mean(boot_vec >= 0.0))
    pval = min(1.0, 2.0 * min(p_pos, p_neg))
    return {"diff": float(point), "ci_lo": lo, "ci_hi": hi, "p_val": pval}


def cluster_boot_weighted_diff(diffs_by_task_seed: dict, tasks, seeds, idx_map: dict, n_boot: int, norm_denom_by_task_seed=None):
    """
    4-family equal-weighted cluster bootstrap across tasks & seeds.
    If `norm_denom_by_task_seed` is provided (e.g. BO Random K1-4 regret), recomputes the
    denominator INSIDE EVERY BOOTSTRAP DRAW using the EXACT SAME draw indices!
    """
    w_tot = sum(FAM_WEIGHT[task_base(tk)] for tk in tasks)
    pt_acc = 0.0
    boot_acc = np.zeros(n_boot, dtype=np.float64)
    for tk in tasks:
        wt = FAM_WEIGHT[task_base(tk)] / w_tot
        pt_num, b_num = _task_boot_mean(diffs_by_task_seed[tk], tk, seeds, idx_map, n_boot)
        if norm_denom_by_task_seed is not None:
            pt_den, b_den = _task_boot_mean(norm_denom_by_task_seed[tk], tk, seeds, idx_map, n_boot)
            pt_acc += wt * (pt_num / max(pt_den, 1e-6))
            boot_acc += wt * (b_num / np.maximum(b_den, 1e-6))
        else:
            pt_acc += wt * pt_num
            boot_acc += wt * b_num
    return _summarize_boot(pt_acc, boot_acc)


def paired_simple_bootstrap(diffs_by_seed: list, n_boot: int = 10000, seed: int = 20280):
    rng = np.random.default_rng(seed)
    n_s = len(diffs_by_seed)
    pt = float(np.mean([float(np.mean(a)) for a in diffs_by_seed]))
    boot = np.zeros(n_boot, dtype=np.float64)
    for a in diffs_by_seed:
        arr = np.asarray(a, dtype=np.float64)
        idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
        boot += arr[idx].mean(axis=1) / float(n_s)
    return _summarize_boot(pt, boot)


def holm_bonferroni(pvals: dict) -> dict:
    keys = sorted(pvals.keys(), key=lambda k: pvals[k])
    m = len(keys)
    adj = {}
    running = 0.0
    for i, k in enumerate(keys):
        val = min(1.0, (m - i) * pvals[k])
        running = max(running, val)
        adj[k] = running
    return adj


def load_main_seeds(res_dir: Path, seeds):
    jsons, npzs = {}, {}
    val_hashes = set()
    for s in seeds:
        j_all = res_dir / f"covsurv_all_s{s}.json"
        if j_all.exists():
            j = json.loads(j_all.read_text())
            npz = dict(np.load(res_dir / f"covsurv_all_s{s}_raw.npz"))
        else:
            jc = json.loads((res_dir / f"covsurv_core_s{s}.json").read_text())
            je = json.loads((res_dir / f"covsurv_ext_s{s}.json").read_text())
            assert jc["val_cfg_sha256"] == je["val_cfg_sha256"], f"Seed {s} core/ext val_cfg mismatch!"
            if "index_fingerprints" in jc and "index_fingerprints" in je:
                assert jc["index_fingerprints"] == je["index_fingerprints"], f"Seed {s} core/ext index fingerprint mismatch!"
            j = jc
            for tk in je["tasks"]:
                j["tasks"][tk].update(je["tasks"][tk])
            npz = dict(np.load(res_dir / f"covsurv_core_s{s}_raw.npz"))
            npz.update(dict(np.load(res_dir / f"covsurv_ext_s{s}_raw.npz")))
        val_hashes.add(j["val_cfg_sha256"])
        jsons[s] = j
        npzs[s] = npz
    assert len(val_hashes) == 1, f"Cross-seed hyperparameter drift detected! Hashes={val_hashes}"
    return jsons, npzs, next(iter(val_hashes))


def aggregate_prefix_reversal(npzs, seeds, idx_map: dict, n_boot: int = 10000):
    """Episode-weighted live-only common-prefix reversal with cluster-bootstrap 95% CIs!"""
    if f"pr_pd1_bo_alive" not in npzs[seeds[0]]:
        return {}
    per_task = {}
    for tk in ALL_14_TASKS:
        alive_all = np.concatenate([npzs[s][f"pr_{tk}_alive"] > 0 for s in seeds])
        n_tot = int(alive_all.size)
        n_live = int(alive_all.sum())
        if n_live == 0:
            per_task[tk] = {"n_total": n_tot, "n_alive": 0, "alive_rate": 0.0}
            continue
        def _cat_live(field):
            return np.concatenate([npzs[s][f"pr_{tk}_{field}"][npzs[s][f"pr_{tk}_alive"] > 0] for s in seeds])
        sw14 = _cat_live("switched_14") > 0.5
        sw12 = _cat_live("switched_12") > 0.5
        mono14 = _cat_live("pred_mono_14")
        f1 = _cat_live("fail_a1"); f2 = _cat_live("fail_a2"); f4 = _cat_live("fail_a4")
        g1 = _cat_live("L_k1_a4") - _cat_live("L_k1_a1")
        g4 = _cat_live("L_k4_a1") - _cat_live("L_k4_a4")
        g1_12 = _cat_live("L_k1_a2") - _cat_live("L_k1_a1")
        g2_12 = _cat_live("L_k2_a1") - _cat_live("L_k2_a2")
        per_task[tk] = {
            "n_total": n_tot, "n_alive": n_live, "alive_rate": float(n_live / n_tot),
            "switch_rate_14": float(sw14.mean()), "switch_rate_12": float(sw12.mean()),
            "pred_mono_14": float(mono14.mean()),
            "fail_a1": float(f1.mean()), "fail_a2": float(f2.mean()), "fail_a4": float(f4.mean()),
            "fail_gap_a4_minus_a1": float((f4 - f1).mean()),
            "gain_K1_all_live": float(g1.mean()), "gain_K4_all_live": float(g4.mean()),
            "gain_K1_switched": float(g1[sw14].mean()) if sw14.any() else None,
            "gain_K4_switched": float(g4[sw14].mean()) if sw14.any() else None,
            "gain_K1_vs_a2_live": float(g1_12.mean()), "gain_K2_vs_a1_live": float(g2_12.mean()),
        }

    # Episode-weighted cluster bootstrap for BO, AL, and Overall (strictly on live prefixes!)
    def _live_ratio_boot(task_list, num_fn, mask_fn=None):
        """
        Ratio estimator sum(num_i * m_i) / sum(m_i) over live episodes, bootstrapped via shared
        (cluster, seed) indices!
        """
        num_pt = 0.0; den_pt = 0.0
        num_b = np.zeros(n_boot, dtype=np.float64)
        den_b = np.zeros(n_boot, dtype=np.float64)
        for tk in task_list:
            cl = cluster_key_for_task(tk)
            for s in seeds:
                alive = (npzs[s][f"pr_{tk}_alive"] > 0)
                m_vec = alive if mask_fn is None else (alive & mask_fn(npzs[s], tk))
                vals = np.where(m_vec, np.nan_to_num(num_fn(npzs[s], tk), nan=0.0), 0.0)
                m_f = m_vec.astype(np.float64)
                num_pt += float(vals.sum()); den_pt += float(m_f.sum())
                if cl == "pd1":
                    n_wk = len(vals) // 4
                    for w in range(4):
                        idx = idx_map[(f"pd1_wk{w}", s)]
                        num_b += vals[w * n_wk : (w + 1) * n_wk][idx].sum(axis=1)
                        den_b += m_f[w * n_wk : (w + 1) * n_wk][idx].sum(axis=1)
                else:
                    idx = idx_map[(cl, s)]
                    num_b += vals[idx].sum(axis=1)
                    den_b += m_f[idx].sum(axis=1)
        if den_pt <= 0:
            return None
        pt = num_pt / den_pt
        b_vec = num_b / np.maximum(den_b, 1.0)
        return _summarize_boot(pt, b_vec)

    bo_tasks = [t for t in ALL_14_TASKS if t.endswith("_bo")]
    al_tasks = [t for t in ALL_14_TASKS if t.endswith("_al")]
    sw_mask = lambda npz, tk: np.nan_to_num(npz[f"pr_{tk}_switched_14"], nan=0.0) > 0.5
    agg = {}
    for grp_name, tlist in [("all_14", ALL_14_TASKS), ("bo_7", bo_tasks), ("al_7", al_tasks)]:
        n_tot = sum(per_task[t]["n_total"] for t in tlist)
        n_live = sum(per_task[t]["n_alive"] for t in tlist)
        agg[grp_name] = {
            "n_total": n_tot, "n_alive": n_live, "alive_rate": float(n_live / max(n_tot, 1)),
            "switch_rate_14": _live_ratio_boot(tlist, lambda npz, tk: npz[f"pr_{tk}_switched_14"]),
            "pred_mono_14": _live_ratio_boot(tlist, lambda npz, tk: npz[f"pr_{tk}_pred_mono_14"]),
            "fail_gap_a4_minus_a1": _live_ratio_boot(tlist, lambda npz, tk: npz[f"pr_{tk}_fail_a4"] - npz[f"pr_{tk}_fail_a1"]),
            "gain_K1_all_live": _live_ratio_boot(tlist, lambda npz, tk: npz[f"pr_{tk}_L_k1_a4"] - npz[f"pr_{tk}_L_k1_a1"]),
            "gain_K4_all_live": _live_ratio_boot(tlist, lambda npz, tk: npz[f"pr_{tk}_L_k4_a1"] - npz[f"pr_{tk}_L_k4_a4"]),
            "gain_K1_switched": _live_ratio_boot(tlist, lambda npz, tk: npz[f"pr_{tk}_L_k1_a4"] - npz[f"pr_{tk}_L_k1_a1"], mask_fn=sw_mask),
            "gain_K4_switched": _live_ratio_boot(tlist, lambda npz, tk: npz[f"pr_{tk}_L_k4_a1"] - npz[f"pr_{tk}_L_k4_a4"], mask_fn=sw_mask),
        }
    return {"episode_weighted_live": agg, "per_task": per_task}


def aggregate_split(jsons, npzs, seeds, label: str, n_boot: int = 10000):
    all_methods = sorted(list(jsons[seeds[0]]["tasks"]["pd1_bo"].keys()))
    common_methods = [m for m in all_methods if not m.startswith("official_asal")]
    idx_map = build_shared_boot_indices(npzs, seeds, n_boot=n_boot, boot_seed=20270 + len(seeds))

    # 1. Per-task summary table
    table = {tk: {} for tk in ALL_14_TASKS}
    for tk in ALL_14_TASKS:
        met = "regret" if tk.endswith("_bo") else "gp_nll"
        for m in common_methods:
            by_k = {}
            for kv in (1, 2, 3, 4, 5, 8):
                key = f"{tk}_K{kv}_{m}_{met}"
                if key in npzs[seeds[0]]:
                    arr = np.concatenate([npzs[s][key] for s in seeds])
                    by_k[str(kv)] = float(arr.mean())
            k14 = float(np.mean([by_k[str(k)] for k in (1, 2, 3, 4)]))
            k24 = float(np.mean([by_k[str(k)] for k in (2, 3, 4)]))
            k1_surv = float(np.mean([npzs[s][f"{tk}_K1_{m}_surv"].mean() for s in seeds]))
            k1_comp = float(np.mean([npzs[s][f"{tk}_K1_{m}_completed_T"].mean() for s in seeds]))
            k1_ec5 = float(np.mean([npzs[s][f"{tk}_K1_{m}_early_crash_le5"].mean() for s in seeds]))
            k1_nsafe = float(np.mean([npzs[s][f"{tk}_K1_{m}_n_safe_new"].mean() for s in seeds]))
            k1_steps = float(np.mean([npzs[s][f"{tk}_K1_{m}_steps"].mean() for s in seeds]))

            def _mean_json(field):
                vs = [jsons[s]["tasks"][tk][m].get(field) for s in seeds]
                vs = [v for v in vs if v is not None and np.isfinite(v)]
                return float(np.mean(vs)) if vs else None

            table[tk][m] = {
                "k14": k14, "k24": k24, "by_k": by_k,
                "m52_k14": _mean_json("m52_k14"),
                "rmse_k14": _mean_json("rmse_k14"),
                "rmse_m52_k14": _mean_json("rmse_m52_k14"),
                "k1_surv": k1_surv, "k1_comp": k1_comp, "k1_ec5": k1_ec5,
                "k1_nsafe": k1_nsafe, "k1_steps": k1_steps,
                "brier_sel": _mean_json("brier_sel_k14"),
                "ece_sel": _mean_json("ece_sel_k14"),
                "brier_pool": _mean_json("brier_pool_k1"),
                "ece_pool": _mean_json("ece_pool_k1"),
            }

    # 2. Tie-aware average ranks
    def _rank_dict(task_list, field="k14"):
        rks = {m: [] for m in common_methods}
        rk4f = {m: 0.0 for m in common_methods}
        w_sum = 0.0
        for tk in task_list:
            vals = np.array([table[tk][m][field] for m in common_methods])
            order = np.argsort(vals)
            ranks_t = np.zeros(len(common_methods))
            i = 0
            while i < len(order):
                j = i
                while j + 1 < len(order) and abs(vals[order[j + 1]] - vals[order[i]]) < 1e-12:
                    j += 1
                avg_r = 0.5 * (i + j) + 1.0
                for idx in range(i, j + 1):
                    ranks_t[order[idx]] = avg_r
                i = j + 1
            wt = FAM_WEIGHT[task_base(tk)]
            w_sum += wt
            for mi, m in enumerate(common_methods):
                rks[m].append(float(ranks_t[mi]))
                rk4f[m] += wt * float(ranks_t[mi])
        return {m: float(np.mean(rks[m])) for m in common_methods}, {m: rk4f[m] / w_sum for m in common_methods}

    bo_tasks = [t for t in ALL_14_TASKS if t.endswith("_bo")]
    al_tasks = [t for t in ALL_14_TASKS if t.endswith("_al")]
    rk14, rk4f = _rank_dict(ALL_14_TASKS, "k14")
    rk_bo, rk4f_bo = _rank_dict(bo_tasks, "k14")
    rk_al, rk4f_al = _rank_dict(al_tasks, "k14")
    rk_noaf, _ = _rank_dict([t for t in ALL_14_TASKS if "airfoil" not in t], "k14")
    rk_m52_al, rk4f_m52_al = _rank_dict(al_tasks, "m52_k14")

    # Pre-extract Random BO K1-4 per-episode arrays for IN-DRAW denominator recomputation!
    rand_bo_k14 = {
        tk: {s: np.mean([npzs[s][f"{tk}_K{k}_random_regret"] for k in (1, 2, 3, 4)], axis=0) for s in seeds}
        for tk in bo_tasks
    }
    rand_bo_k24 = {
        tk: {s: np.mean([npzs[s][f"{tk}_K{k}_random_regret"] for k in (2, 3, 4)], axis=0) for s in seeds}
        for tk in bo_tasks
    }

    def _compare_pair(m_target: str, m_ref: str):
        """Positive diff = m_target better than m_ref!"""
        d_bo = {tk: {s: np.mean([npzs[s][f"{tk}_K{k}_{m_ref}_regret"] - npzs[s][f"{tk}_K{k}_{m_target}_regret"] for k in (1, 2, 3, 4)], axis=0) for s in seeds} for tk in bo_tasks}
        d_bo24 = {tk: {s: np.mean([npzs[s][f"{tk}_K{k}_{m_ref}_regret"] - npzs[s][f"{tk}_K{k}_{m_target}_regret"] for k in (2, 3, 4)], axis=0) for s in seeds} for tk in bo_tasks}
        d_al = {tk: {s: np.mean([npzs[s][f"{tk}_K{k}_{m_ref}_gp_nll"] - npzs[s][f"{tk}_K{k}_{m_target}_gp_nll"] for k in (1, 2, 3, 4)], axis=0) for s in seeds} for tk in al_tasks}
        d_al24 = {tk: {s: np.mean([npzs[s][f"{tk}_K{k}_{m_ref}_gp_nll"] - npzs[s][f"{tk}_K{k}_{m_target}_gp_nll"] for k in (2, 3, 4)], axis=0) for s in seeds} for tk in al_tasks}
        d_m52 = {tk: {s: np.mean([npzs[s][f"{tk}_K{k}_{m_ref}_gp_nll_m52"] - npzs[s][f"{tk}_K{k}_{m_target}_gp_nll_m52"] for k in (1, 2, 3, 4)], axis=0) for s in seeds} for tk in al_tasks}

        # K=1 safety paired CIs (positive = m_target safer / higher effective yield!)
        d_ec5 = {tk: {s: npzs[s][f"{tk}_K1_{m_ref}_early_crash_le5"] - npzs[s][f"{tk}_K1_{m_target}_early_crash_le5"] for s in seeds} for tk in ALL_14_TASKS}
        d_nsf = {tk: {s: npzs[s][f"{tk}_K1_{m_target}_n_safe_new"] - npzs[s][f"{tk}_K1_{m_ref}_n_safe_new"] for s in seeds} for tk in ALL_14_TASKS}
        d_cmp = {tk: {s: npzs[s][f"{tk}_K1_{m_target}_completed_T"] - npzs[s][f"{tk}_K1_{m_ref}_completed_T"] for s in seeds} for tk in ALL_14_TASKS}
        d_srv = {tk: {s: npzs[s][f"{tk}_K1_{m_target}_surv"] - npzs[s][f"{tk}_K1_{m_ref}_surv"] for s in seeds} for tk in ALL_14_TASKS}

        w14 = sum(table[tk][m_target]["k14"] < table[tk][m_ref]["k14"] for tk in ALL_14_TASKS)
        w24 = sum(table[tk][m_target]["k24"] < table[tk][m_ref]["k24"] for tk in ALL_14_TASKS)
        w_bo = sum(table[tk][m_target]["k14"] < table[tk][m_ref]["k14"] for tk in bo_tasks)
        w_al = sum(table[tk][m_target]["k14"] < table[tk][m_ref]["k14"] for tk in al_tasks)
        return {
            "wins_14": w14, "wins_k24_14": w24, "wins_bo_7": w_bo, "wins_al_7": w_al,
            "bo_4f_norm": cluster_boot_weighted_diff(d_bo, bo_tasks, seeds, idx_map, n_boot, norm_denom_by_task_seed=rand_bo_k14),
            "al_4f_nll": cluster_boot_weighted_diff(d_al, al_tasks, seeds, idx_map, n_boot),
            "al_4f_m52": cluster_boot_weighted_diff(d_m52, al_tasks, seeds, idx_map, n_boot),
            "bo_k24_4f_norm": cluster_boot_weighted_diff(d_bo24, bo_tasks, seeds, idx_map, n_boot, norm_denom_by_task_seed=rand_bo_k24),
            "al_k24_4f_nll": cluster_boot_weighted_diff(d_al24, al_tasks, seeds, idx_map, n_boot),
            "k1_ec5_4f_reduction": cluster_boot_weighted_diff(d_ec5, ALL_14_TASKS, seeds, idx_map, n_boot),
            "k1_nsafe_4f_gain": cluster_boot_weighted_diff(d_nsf, ALL_14_TASKS, seeds, idx_map, n_boot),
            "k1_comp_4f_gain": cluster_boot_weighted_diff(d_cmp, ALL_14_TASKS, seeds, idx_map, n_boot),
            "k1_surv_4f_gain": cluster_boot_weighted_diff(d_srv, ALL_14_TASKS, seeds, idx_map, n_boot),
        }

    ours = "covsurv_ep"
    comp_list = [m for m in common_methods if m != ours]
    boot_res = {}
    pvals_bo, pvals_al = {}, {}
    for cmp in comp_list:
        boot_res[cmp] = _compare_pair(ours, cmp)
        pvals_bo[cmp] = boot_res[cmp]["bo_4f_norm"]["p_val"]
        pvals_al[cmp] = boot_res[cmp]["al_4f_nll"]["p_val"]

    holm_bo = holm_bonferroni(pvals_bo)
    holm_al = holm_bonferroni(pvals_al)
    for cmp in comp_list:
        boot_res[cmp]["bo_p_holm"] = holm_bo[cmp]
        boot_res[cmp]["al_p_holm"] = holm_al[cmp]

    # Pure single-switch pairs covering EVERY architectural pillar & control!
    single_switch_pairs = {}
    for pair_name, mt, mr in [
        ("covsurv_vs_no_ident",       "covsurv_ep", "abl_no_ident"),
        ("covsurv_vs_no_nigp",        "covsurv_ep", "abl_no_nigp"),
        ("covsurv_vs_nigp_no_cov",    "covsurv_ep", "abl_nigp_no_cov"),
        ("covsurv_vs_v2_nigp",        "covsurv_ep", "abl_v2_nigp"),
        ("ep_uncoupled_vs_no_censor", "abl_no_nigp", "abl_no_censor"),
        ("covsurv_vs_no_safeeig",     "covsurv_ep", "abl_no_safeeig"),
        ("covsurv_vs_with_yield",     "covsurv_ep", "abl_with_yield"),
        ("covsurv_vs_m12_binsurv",    "covsurv_ep", "abl_m12_binsurv"),
        ("covsurv_vs_power_hk",       "covsurv_ep", "abl_power_hk"),
        ("covsurv_vs_fixed_k1",       "covsurv_ep", "abl_fixed_k1"),
        ("covsurv_vs_best_const_k",   "covsurv_ep", "abl_best_const_k"),
        ("covsurv_vs_no_k_update",    "covsurv_ep", "abl_no_k_update"),
        ("covsurv_vs_myopic",         "covsurv_ep", "abl_myopic"),
        ("covsurv_vs_same_dyn",       "covsurv_ep", "abl_same_dyn"),
        ("covsurv_vs_same_dyn_c1",    "covsurv_ep", "abl_same_dyn_c1"),
        ("covsurv_vs_same_2step",     "covsurv_ep", "abl_same_2step"),
    ]:
        if mt in common_methods and mr in common_methods:
            single_switch_pairs[pair_name] = _compare_pair(mt, mr)

    # Official ASAL on 2D & 3D domains
    asal_tasks = ["nasa_lgbb_2d_bo", "nasa_lgbb_2d_al", "bosch_engine1_3d_bo", "bosch_engine1_3d_al", "bosch_engine2_3d_bo", "bosch_engine2_3d_al"]
    asal_summary = {}
    for tk in asal_tasks:
        if "official_asal_matched" in jsons[seeds[0]]["tasks"][tk]:
            met = "regret" if tk.endswith("_bo") else "gp_nll"
            asal_summary[tk] = {}
            for m in ("covsurv_ep", "official_asal_matched", "official_asal_priv"):
                arrs = [np.mean([npzs[s][f"{tk}_K{k}_{m}_{met}"] for k in (1, 2, 3, 4)], axis=0) for s in seeds]
                asal_summary[tk][m] = float(np.mean(np.concatenate(arrs)))
                if m != "covsurv_ep":
                    d_s = {s: np.mean([npzs[s][f"{tk}_K{k}_{m}_{met}"] - npzs[s][f"{tk}_K{k}_covsurv_ep_{met}"] for k in (1, 2, 3, 4)], axis=0) for s in seeds}
                    pt, bv = _task_boot_mean(d_s, tk, seeds, idx_map, n_boot)
                    asal_summary[tk][f"diff_vs_{m}"] = _summarize_boot(pt, bv)

    pr_agg = aggregate_prefix_reversal(npzs, seeds, idx_map, n_boot=n_boot)

    print(f"\n==================== [{label} | Seeds={seeds} | n_boot={n_boot}] ====================")
    print("Method               | Rk14  Rk4F  BO4F  AL4F  M52AL noAF | BrSel ECESel BrPl  ECEPl | K1Srv K1Cmp K1EC5 K1Nsf")
    for m in sorted(common_methods, key=lambda x: rk4f[x]):
        def _avg_col(col):
            vs = [table[tk][m][col] for tk in ALL_14_TASKS if table[tk][m][col] is not None]
            return float(np.mean(vs)) if vs else float("nan")
        br = _avg_col("brier_sel"); ec = _avg_col("ece_sel")
        bp = _avg_col("brier_pool"); ep = _avg_col("ece_pool")
        k1s = float(np.mean([table[tk][m]["k1_surv"] for tk in ALL_14_TASKS]))
        k1c = float(np.mean([table[tk][m]["k1_comp"] for tk in ALL_14_TASKS]))
        k1e = float(np.mean([table[tk][m]["k1_ec5"] for tk in ALL_14_TASKS]))
        k1n = float(np.mean([table[tk][m]["k1_nsafe"] for tk in ALL_14_TASKS]))
        print(f"  {m:<19}| {rk14[m]:5.2f} {rk4f[m]:5.2f} {rk4f_bo[m]:5.2f} {rk4f_al[m]:5.2f} {rk4f_m52_al[m]:5.2f} {rk_noaf[m]:5.2f} | {br:5.4f} {ec:5.4f} {bp:5.4f} {ep:5.4f} | {k1s:5.1%} {k1c:5.1%} {k1e:5.1%} {k1n:5.2f}")

    print(f"\n--- Dependence-Aware 4-Family Bootstrap (10k draws, positive = CovSurv-EP better) [{label}] ---")
    for cmp in sorted(comp_list, key=lambda x: rk4f[x]):
        b = boot_res[cmp]
        bo = b["bo_4f_norm"]; al = b["al_4f_nll"]; m52 = b["al_4f_m52"]; ec5 = b["k1_ec5_4f_reduction"]; nsf = b["k1_nsafe_4f_gain"]
        ph_str = "<1e-4" if b["bo_p_holm"] == 0.0 else f"={b['bo_p_holm']:.4f}"
        print(
            f"  vs {cmp:<19} | W={b['wins_14']:2d}/14 (BO:{b['wins_bo_7']}/7 AL:{b['wins_al_7']}/7) "
            f"| BO={bo['diff']:+.4f} [{bo['ci_lo']:+.4f},{bo['ci_hi']:+.4f}] (pH{ph_str}) "
            f"| AL={al['diff']:+.4f} [{al['ci_lo']:+.4f},{al['ci_hi']:+.4f}] (M52={m52['diff']:+.4f}) "
            f"| K1_EC5={ec5['diff']:+.4f} [{ec5['ci_lo']:+.4f},{ec5['ci_hi']:+.4f}] K1_Nsf={nsf['diff']:+.3f}"
        )

    return {
        "seeds": list(seeds),
        "n_boot": n_boot,
        "ranks": {"rk14": rk14, "rk4f": rk4f, "rk_bo": rk_bo, "rk4f_bo": rk4f_bo, "rk_al": rk_al, "rk4f_al": rk4f_al, "rk4f_m52_al": rk4f_m52_al, "rk_noaf": rk_noaf},
        "table": table,
        "bootstrap_vs_covsurv": boot_res,
        "single_switch_pairs": single_switch_pairs,
        "official_asal": asal_summary,
        "prefix_reversal": pr_agg,
    }


def aggregate_official_lgbb_split(off_dir: Path, seeds, n_boot: int = 10000):
    js = {s: json.loads((off_dir / f"official_lgbb_s{s}.json").read_text()) for s in seeds}
    npzs = {s: dict(np.load(off_dir / f"official_lgbb_s{s}_raw.npz")) for s in seeds}

    out = {"seeds": list(seeds), "n_boot": n_boot, "home_turf_real_y": {}, "al": {}, "bo": {}, "plugin_paired_ci": {}}
    for md in js[seeds[0]]["home_turf_unconstrained_real_y"]:
        out["home_turf_real_y"][md] = {
            k: float(np.mean([js[s]["home_turf_unconstrained_real_y"][md][k] for s in seeds]))
            for k in js[seeds[0]]["home_turf_unconstrained_real_y"][md]
        }
    for tt in ("al", "bo"):
        for md in js[seeds[0]][tt]:
            entry = {
                "mean_k14": float(np.mean([js[s][tt][md]["mean_k14"] for s in seeds])),
                "mean_k24": float(np.mean([js[s][tt][md]["mean_k24"] for s in seeds])),
                "by_k": [float(np.mean([js[s][tt][md]["by_k"][i] for s in seeds])) for i in range(5)],
                "k1_surv": float(np.mean([js[s][tt][md]["k1_surv"] for s in seeds])),
                "k1_nsafe": float(np.mean([js[s][tt][md]["k1_nsafe"] for s in seeds])),
                "ece_k14": float(np.mean([js[s][tt][md]["ece_k14"] for s in seeds])) if "ece_k14" in js[seeds[0]][tt][md] else None,
                "brier_k14": float(np.mean([js[s][tt][md]["brier_k14"] for s in seeds])) if "brier_k14" in js[seeds[0]][tt][md] else None,
            }
            if tt == "al":
                entry["mean_m52_k14"] = float(np.mean([js[s][tt][md]["mean_m52_k14"] for s in seeds]))
                entry["mean_rmse_k14"] = float(np.mean([js[s][tt][md]["mean_rmse_k14"] for s in seeds]))
                if "mean_rmse_m52_k14" in js[seeds[0]][tt][md]:
                    entry["mean_rmse_m52_k14"] = float(np.mean([js[s][tt][md]["mean_rmse_m52_k14"] for s in seeds]))
                dd = js[seeds[0]][tt][md].get("des_diag_k14", {})
                if dd:
                    entry["des_diag_k14"] = {dk: float(np.mean([js[s][tt][md]["des_diag_k14"][dk] for s in seeds])) for dk in dd}
            out[tt][md] = entry

    des_cmps = ["aline_des_raw", "aline_des_dyn", "aline_des_myopic", "aline_des_dualsurv"]
    for tag, tt, met, ours_m, cmps in [
        ("inf_al", "al", "gp_nll", "aline_inf_covsurv", ["aline_inf_myopic", "aline_inf_dyn", "aline_inf_dyn_c1", "aline_inf_dualsurv", "copex_style_safe", "aline_des_raw", "aline_des_dyn"]),
        ("inf_al_m52", "al", "gp_nll_m52", "aline_inf_covsurv", ["aline_inf_myopic", "aline_inf_dyn", "aline_inf_dyn_c1", "aline_inf_dualsurv", "copex_style_safe", "aline_des_raw", "aline_des_dyn"]),
        ("des_al", "al", "gp_nll", "aline_des_covsurv", des_cmps),
        ("inf_bo", "bo", "regret", "aline_inf_covsurv", ["aline_inf_myopic", "aline_inf_dyn", "aline_inf_dyn_c1", "aline_inf_dualsurv"]),
    ]:
        out["plugin_paired_ci"][tag] = {}
        for cmp in cmps:
            if cmp not in js[seeds[0]][tt]:
                continue
            diffs = [
                np.mean([npzs[s][f"lgbb_{tt}_{kl}_{cmp}_{met}"] - npzs[s][f"lgbb_{tt}_{kl}_{ours_m}_{met}"] for kl in ("K=1", "K=2", "K=3", "K=4")], axis=0)
                for s in seeds
            ]
            out["plugin_paired_ci"][tag][f"{ours_m}_vs_{cmp}"] = paired_simple_bootstrap(diffs, n_boot=n_boot, seed=20280 + len(seeds))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--main-dir", type=str, default="/data/xh/results/paper3_covsurv_v3_5seeds")
    p.add_argument("--off-dir", type=str, default="/data/xh/results/paper3_official_covsurv_v3")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--n-boot", type=int, default=10000)
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--out", type=str, default="/data/xh/results/paper3_covsurv_v3_5seeds/aggregated_5seeds.json")
    args = p.parse_args()

    res_dir = Path(args.main_dir)
    avail = [
        s for s in args.seeds
        if (res_dir / f"covsurv_all_s{s}.json").exists()
        or ((res_dir / f"covsurv_core_s{s}.json").exists() and (res_dir / f"covsurv_ext_s{s}.json").exists())
    ]
    if not args.allow_partial:
        assert avail == list(args.seeds), f"Incomplete main seeds! Expected {args.seeds}, found {avail}"
    assert len(avail) > 0, f"No completed seed files found in {res_dir}"

    jsons, npzs, val_hash = load_main_seeds(res_dir, avail)
    print(f"[AUDIT PASS] Loaded {len(avail)} seeds ({avail}) with identical val_cfg_sha256={val_hash}!", flush=True)

    off_dir = Path(args.off_dir)
    avail_off = [s for s in args.seeds if (off_dir / f"official_lgbb_s{s}.json").exists()]
    if not args.allow_partial:
        assert avail_off == list(args.seeds), f"Incomplete official LGBB seeds! Expected {args.seeds}, found {avail_off}"
    # Verify main & official LGBB share identical index fingerprints per seed!
    for s in avail_off:
        if s in jsons and "index_fingerprints" in jsons[s]:
            jo = json.loads((off_dir / f"official_lgbb_s{s}.json").read_text())
            assert jo["idx_fp"] == jsons[s]["index_fingerprints"]["nasa_lgbb_2d"], (
                f"Seed {s} LGBB index fingerprint mismatch between main and official!"
            )

    report = {
        "version": "v3.1_covsurv_causal",
        "normalization_protocol": "fixed_public_physical_units_and_observable_cand_X_only",
        "val_cfg_sha256": val_hash,
        "available_seeds": avail,
        "n_boot": args.n_boot,
        "gpu_name": jsons[avail[0]].get("gpu_name", "unknown"),
        "bootstrap_protocol": "joint_bosch_3d_4d + workload_stratified_pd1 + in_draw_random_bo_denom",
        "latency_ms": jsons[avail[0]].get("latency_ms", {}),
    }
    report["all_seeds"] = aggregate_split(jsons, npzs, avail, f"ALL SEEDS ({avail})", n_boot=args.n_boot)
    sens_seeds = [s for s in avail if s >= 1]
    if len(sens_seeds) >= 1:
        report["seed0_excluded_sensitivity"] = aggregate_split(jsons, npzs, sens_seeds, f"SEED-0-EXCLUDED SENSITIVITY ({sens_seeds})", n_boot=args.n_boot)

    if avail_off:
        report["official_lgbb"] = aggregate_official_lgbb_split(off_dir, avail_off, n_boot=args.n_boot)
        off_sens = [s for s in avail_off if s >= 1]
        if len(off_sens) >= 1:
            report["official_lgbb_seed0_excluded"] = aggregate_official_lgbb_split(off_dir, off_sens, n_boot=args.n_boot)

    out_path = Path(args.out)
    out_path.write_text(json.dumps(sanitize_json(report), indent=2, allow_nan=False))
    print(f"\n[SAVED AGGREGATED v2 REPORT (RFC-8259 strict JSON)] {out_path}", flush=True)


if __name__ == "__main__":
    main()
