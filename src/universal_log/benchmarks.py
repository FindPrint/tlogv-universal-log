from __future__ import annotations

from typing import Any
from typing import Dict
from typing import List
from typing import Sequence
from typing import Tuple
import math
import numpy as np

# --- internal package imports ---
from .agents import MultiAgentOrchestrator, SharedSignalContext, _acf_tau, _ami_tau, _fn_perm_entropy, _rk4_rossler, generate_surrogate
# --- end internal package imports ---


def _roc_auc_binary(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute exact Mann-Whitney ROC-AUC for binary labels {0, 1}."""
    pairs = [(float(s), int(y)) for s, y in zip(scores, labels) if math.isfinite(float(s))]
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        return float("nan")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    auc = wins / (len(pos) * len(neg))
    return float(max(auc, 1.0 - auc))


def _generate_benchmark_systems(n: int, seed: int) -> Dict[str, Tuple[np.ndarray, str]]:
    """Generate hard deterministic (0) vs stochastic (1) systems, including noisy chaos and AR(1) phi=0.97."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 10.0 * np.pi, n)
    out: Dict[str, Tuple[np.ndarray, str]] = {}

    # --- Deterministic (0), including noisy regimes ---
    out["sine"] = (np.sin(t), "det")

    xs = np.zeros(n, dtype=float)
    x, y, z = 1.0 + rng.normal(0, 0.05), 1.0, 1.0
    for i in range(n):
        dx = 10.0 * (y - x)
        dy = x * (28.0 - z) - y
        dz = x * y - (8.0 / 3.0) * z
        x += dx * 0.02; y += dy * 0.02; z += dz * 0.02
        xs[i] = x
    xs_std = (xs - np.mean(xs)) / max(float(np.std(xs)), 1e-9)
    out["lorenz63"] = (xs_std, "det")
    out["lorenz_noisy_snr8db"] = (xs_std + rng.normal(0.0, 0.40, n), "det")

    lx = np.zeros(n, dtype=float)
    xl = 0.37 + rng.uniform(-0.05, 0.05)
    for i in range(n):
        xl = 3.99 * xl * (1.0 - xl)
        lx[i] = xl
    lx_std = (lx - np.mean(lx)) / max(float(np.std(lx)), 1e-9)
    out["logistic_chaos"] = (lx_std, "det")
    out["logistic_noisy"] = (lx_std + rng.normal(0.0, 0.45, n), "det")

    # --- Stochastic (1), including near-unit-root AR(1) ---
    out["white_noise"] = (rng.normal(0.0, 1.0, n), "stoch")

    ar85 = np.zeros(n, dtype=float)
    for i in range(1, n):
        ar85[i] = 0.85 * ar85[i - 1] + rng.normal(0.0, 0.4)
    out["ar1_085"] = (ar85, "stoch")

    ar97 = np.zeros(n, dtype=float)
    for i in range(1, n):
        ar97[i] = 0.97 * ar97[i - 1] + rng.normal(0.0, 0.25)
    out["ar1_097"] = (ar97, "stoch")

    garch = np.zeros(n, dtype=float)
    sig2 = 1.0
    for i in range(n):
        sig2 = 0.10 + 0.12 * (garch[i - 1] ** 2 if i > 0 else 0.5) + 0.80 * sig2
        garch[i] = math.sqrt(sig2) * rng.normal()
    out["garch11"] = (garch, "stoch")

    out["random_walk"] = (np.cumsum(rng.normal(0.0, 1.0, n)), "stoch")
    return out


def run_ablation_benchmark(
    seed: int = 42,
    n_trials: int = 20,
    sizes: Sequence[int] = (200, 500),
    iaaft_trials: int = 50,
    n_surrogates: int = 99,
) -> Dict[str, Any]:
    """
    Hardened benchmark:
    - 20 seeds on hard noisy-chaos vs near-unit-root stochastic systems
    - 99 IAAFT surrogates over multiple seeds to measure true TPR & FPR of NONLINEAR_STRUCTURE (p <= 0.03)
    """
    orch = MultiAgentOrchestrator(max_workers=2)
    by_size: Dict[int, Dict[str, Any]] = {}

    for n in sizes:
        records: List[Dict[str, Any]] = []
        for tr in range(n_trials):
            sys_map = _generate_benchmark_systems(int(n), seed=seed + tr * 131 + int(n))
            for sname, (arr, grp) in sys_map.items():
                hv = orch.analyze(arr, n_surrogates=0)
                records.append({
                    "system": sname,
                    "group": grp,
                    "PermEn": hv.results["PermutationEntropy"].value,
                    "Hurst": hv.results["Hurst"].value,
                    "d_sat": hv.d_sat,
                    "d_crit": hv.d_crit,
                    "d_div": hv.d_div,
                    "tension_gap": hv.tension_gap,
                })

        y_bin = [1 if r["group"] == "stoch" else 0 for r in records]
        aucs = {
            feat: _roc_auc_binary([r[feat] for r in records], y_bin)
            for feat in ("PermEn", "Hurst", "d_sat", "d_crit", "d_div", "tension_gap")
        }

        d0_grid = (2.0, 2.5, 3.0, 4.0, 5.0)
        d0_acc: Dict[float, float] = {}
        for d0 in d0_grid:
            preds = [1 if (math.isfinite(r["d_div"]) and r["d_div"] > d0) else 0 for r in records]
            d0_acc[d0] = float(np.mean([p == y for p, y in zip(preds, y_bin)]))

        by_size[int(n)] = {
            "aucs_det_vs_stoch": aucs,
            "d0_accuracy_det_vs_stoch": d0_acc,
        }

    # Empirical IAAFT rate audit (n=300, n_surrogates=99, p <= 0.03 over 50 seeds; GARCH separated as stoch_nonlinear)
    iaaft_rates: Dict[str, Dict[str, Any]] = {}
    target_systems = [
        ("lorenz63", "det_nonlinear"),
        ("lorenz_noisy_snr8db", "det_noisy_8db"),
        ("logistic_chaos", "det_nonlinear"),
        ("ar1_085", "stoch_linear"),
        ("ar1_097", "stoch_linear"),
        ("garch11", "stoch_nonlinear"),
    ]
    ag_perm = orch.agents["PermutationEntropy"]
    ag_lev = orch.agents["LevinaBickel"]
    for sname, scat in target_systems:
        nl_hits = 0
        perm_hits = 0
        lev_hits = 0
        for tr in range(iaaft_trials):
            arr, _ = _generate_benchmark_systems(300, seed=seed + 5000 + tr * 37)[sname]
            ctx = SharedSignalContext(arr)
            rng_s = np.random.default_rng(seed + tr)
            s_ctxs = [SharedSignalContext(generate_surrogate(ctx.raw, mode="iaaft", rng=rng_s)) for _ in range(n_surrogates)]
            r_perm = ag_perm.audit_against_null(ctx, s_ctxs)
            r_lev = ag_lev.audit_against_null(ctx, s_ctxs)
            p_p = r_perm.p_vs_null if r_perm.p_vs_null is not None else 1.0
            p_l = r_lev.p_vs_null if r_lev.p_vs_null is not None else 1.0
            if p_p <= 0.03:
                nl_hits += 1
                perm_hits += 1
            if p_l <= 0.03:
                lev_hits += 1
        iaaft_rates[sname] = {
            "category": scat,
            "nonlinear_rate": nl_hits / max(iaaft_trials, 1),
            "perm_p03_rate": perm_hits / max(iaaft_trials, 1),
            "levina_p03_rate": lev_hits / max(iaaft_trials, 1),
        }

    # Paired SNR power sweep on identical Lorenz 63 realizations (tau=1 vs tau=acf vs tau=ami) + McNemar
    snr_sweep: Dict[str, Dict[int, float]] = {m: {} for m in ("tau=1", "tau=acf", "tau=ami")}
    mcnemar_10db: Dict[str, Tuple[int, int]] = {"acf_vs_1": (0, 0), "ami_vs_1": (0, 0)}  # (b01, b10)
    snr_trials = iaaft_trials
    n_snr = 500
    for snr_db in (30, 20, 15, 10, 8, 5, 3):
        hits = {"tau=1": 0, "tau=acf": 0, "tau=ami": 0}
        b_acf_01 = b_acf_10 = b_ami_01 = b_ami_10 = 0
        sigma_noise = 10.0 ** (-snr_db / 20.0)
        for tr in range(snr_trials):
            arr_l = _generate_benchmark_systems(n_snr, seed=seed + 7000 + tr * 41)["lorenz63"][0]
            rng_n = np.random.default_rng(seed + 8000 + tr * 17 + snr_db)
            arr_noisy = arr_l + rng_n.normal(0.0, sigma_noise, n_snr)
            ctx_s = SharedSignalContext(arr_noisy)
            rng_s = np.random.default_rng(seed + tr)
            surr_ctxs_s = [SharedSignalContext(generate_surrogate(ctx_s.raw, mode="iaaft", rng=rng_s)) for _ in range(n_surrogates)]
            taus = {"tau=1": 1, "tau=acf": _acf_tau(arr_noisy), "tau=ami": _ami_tau(arr_noisy)}
            dec: Dict[str, bool] = {}
            for m_key, t_val in taus.items():
                obs_pe = _fn_perm_entropy(ctx_s, order=3, tau=t_val)
                arr_pe = np.asarray([_fn_perm_entropy(sc, order=3, tau=t_val) for sc in surr_ctxs_s], dtype=float)
                mu_pe = float(np.mean(arr_pe))
                exceed = int(np.sum(np.abs(arr_pe - mu_pe) >= abs(obs_pe - mu_pe)))
                p_pe = (exceed + 1.0) / (len(arr_pe) + 1.0)
                ok_hit = p_pe <= 0.03
                dec[m_key] = ok_hit
                if ok_hit:
                    hits[m_key] += 1
            if snr_db == 10:
                if (not dec["tau=1"]) and dec["tau=acf"]:
                    b_acf_01 += 1
                elif dec["tau=1"] and (not dec["tau=acf"]):
                    b_acf_10 += 1
                if (not dec["tau=1"]) and dec["tau=ami"]:
                    b_ami_01 += 1
                elif dec["tau=1"] and (not dec["tau=ami"]):
                    b_ami_10 += 1
        for m_key in snr_sweep:
            snr_sweep[m_key][snr_db] = hits[m_key] / max(snr_trials, 1)
        if snr_db == 10:
            mcnemar_10db["acf_vs_1"] = (b_acf_01, b_acf_10)
            mcnemar_10db["ami_vs_1"] = (b_ami_01, b_ami_10)

    # Non-stationary false-rejection audit under IAAFT (step jump & linear ramp + white noise)
    nonstat_trials = min(20, max(iaaft_trials, 1))
    nonstat_audit: Dict[str, float] = {}
    for ns_name in ("step_jump_wn", "linear_trend_wn"):
        hits_ns = 0
        for tr in range(nonstat_trials):
            rng_ns = np.random.default_rng(seed + 9000 + tr * 29)
            if ns_name == "step_jump_wn":
                arr_ns = np.where(np.arange(300) < 150, 0.0, 3.0) + rng_ns.normal(0.0, 0.5, 300)
            else:
                arr_ns = np.linspace(0.0, 5.0, 300) + rng_ns.normal(0.0, 0.5, 300)
            ctx_ns = SharedSignalContext(arr_ns)
            rng_s = np.random.default_rng(seed + tr)
            s_ctxs = [SharedSignalContext(generate_surrogate(ctx_ns.raw, mode="iaaft", rng=rng_s)) for _ in range(n_surrogates)]
            r_p = ag_perm.audit_against_null(ctx_ns, s_ctxs)
            if (r_p.p_vs_null if r_p.p_vs_null is not None else 1.0) <= 0.03:
                hits_ns += 1
        nonstat_audit[ns_name] = hits_ns / max(nonstat_trials, 1)

    # Extended FPR & Power matrix across tau=1, tau=acf, tau=ami (cond), tau=ami_sym (recomputed per surrogate)
    def _gen_ext(name: str, n_e: int, s_e: int) -> np.ndarray:
        rg = np.random.default_rng(s_e)
        if name == "white_noise":
            return rg.normal(0.0, 1.0, n_e)
        if name == "pink_1f":
            fr = np.fft.rfftfreq(n_e, d=1.0); fr[0] = 1.0
            am = 1.0 / np.sqrt(fr); am[0] = 0.0
            return np.fft.irfft(am * np.exp(1j * rg.uniform(0, 2 * np.pi, len(fr))), n=n_e)
        if name == "ar1_085":
            a = np.zeros(n_e)
            for i in range(1, n_e):
                a[i] = 0.85 * a[i - 1] + rg.normal(0.0, 0.4)
            return a
        if name == "ar1_097":
            a = np.zeros(n_e)
            for i in range(1, n_e):
                a[i] = 0.97 * a[i - 1] + rg.normal(0.0, 0.25)
            return a
        if name == "ar2_osc":
            a = np.zeros(n_e)
            for i in range(2, n_e):
                a[i] = 1.2 * a[i - 1] - 0.5 * a[i - 2] + rg.normal(0.0, 0.3)
            return a
        if name == "rossler":
            xr, yr, zr = 0.1 + rg.normal(0, 0.02), 0.1, 0.1
            out = np.zeros(n_e)
            for i in range(n_e):
                dx = -yr - zr
                dy = xr + 0.2 * yr
                dz = 0.2 + zr * (xr - 5.7)
                xr += dx * 0.05; yr += dy * 0.05; zr += dz * 0.05
                out[i] = xr
            return out
        if name == "henon":
            xh, yh = 0.1 + rg.normal(0, 0.01), 0.1
            out = np.zeros(n_e)
            for i in range(n_e):
                xn = 1.0 - 1.4 * xh * xh + yh
                yh = 0.3 * xh
                xh = xn
                out[i] = xh
            return out
        return _generate_benchmark_systems(n_e, s_e)["lorenz63"][0]

    tau_fpr_power: Dict[str, Dict[str, float]] = {}
    ext_systems = ("white_noise", "pink_1f", "ar1_085", "ar1_097", "ar2_osc", "lorenz63", "rossler", "henon")
    ext_trials = iaaft_trials
    for sname in ext_systems:
        cnt = {"tau=1": 0, "tau=acf": 0, "tau=ami": 0, "tau=ami_sym": 0}
        for tr in range(ext_trials):
            arr = _gen_ext(sname, 400, seed + 12000 + tr * 53)
            ctx_e = SharedSignalContext(arr)
            rng_s = np.random.default_rng(seed + tr)
            surr_arrs = [generate_surrogate(ctx_e.raw, mode="iaaft", rng=rng_s) for _ in range(n_surrogates)]
            surr_ctxs_e = [SharedSignalContext(sa) for sa in surr_arrs]
            t_acf = _acf_tau(arr)
            t_ami = _ami_tau(arr)
            for m_k, t_o in (("tau=1", 1), ("tau=acf", t_acf), ("tau=ami", t_ami)):
                obs_pe = _fn_perm_entropy(ctx_e, order=3, tau=t_o)
                arr_pe = np.asarray([_fn_perm_entropy(sc, order=3, tau=t_o) for sc in surr_ctxs_e], dtype=float)
                mu_pe = float(np.mean(arr_pe))
                exc = int(np.sum(np.abs(arr_pe - mu_pe) >= abs(obs_pe - mu_pe)))
                if (exc + 1.0) / (len(arr_pe) + 1.0) <= 0.03:
                    cnt[m_k] += 1
            # Symmetric AMI protocol: recompute _ami_tau on each surrogate individually
            obs_ami_s = _fn_perm_entropy(ctx_e, order=3, tau=t_ami)
            arr_ami_s = np.asarray([_fn_perm_entropy(sc, order=3, tau=_ami_tau(sc.raw)) for sc in surr_ctxs_e], dtype=float)
            mu_as = float(np.mean(arr_ami_s))
            exc_as = int(np.sum(np.abs(arr_ami_s - mu_as) >= abs(obs_ami_s - mu_as)))
            if (exc_as + 1.0) / (len(arr_ami_s) + 1.0) <= 0.03:
                cnt["tau=ami_sym"] += 1
        tau_fpr_power[sname] = {k: v / max(ext_trials, 1) for k, v in cnt.items()}

    return {
        "seed": seed,
        "n_trials": n_trials,
        "iaaft_trials": iaaft_trials,
        "n_surrogates": n_surrogates,
        "by_size": by_size,
        "iaaft_nonlinearity_audit": iaaft_rates,
        "snr_sweep": snr_sweep,
        "mcnemar_10db": mcnemar_10db,
        "nonstationary_audit": nonstat_audit,
        "tau_fpr_power": tau_fpr_power,
    }



def audit_29_agents_fpr_and_power(
    n: int = 400,
    n_seeds: int = 100,
    n_surr: int = 99,
    seed: int = 42,
    alpha: float = 0.03,
) -> Dict[str, Any]:
    """Audit all 29 estimator agents on white_noise, ar2_warm300, rossler@15dB, and henon@15dB with BH-FDR."""
    orch = MultiAgentOrchestrator(max_workers=1)
    agent_names = list(orch.agents.keys())

    def _gen_series(kind: str, s: int) -> np.ndarray:
        rg = np.random.default_rng(s)
        if kind == "white_noise":
            return rg.normal(0.0, 1.0, n)
        if kind == "ar2_warm300":
            tot = n + 300
            a = np.zeros(tot)
            for i in range(2, tot):
                a[i] = 1.2 * a[i - 1] - 0.5 * a[i - 2] + rg.normal(0.0, 0.3)
            return a[300:]
        if kind == "rossler_15db":
            return _rk4_rossler(n=n, seed=s) + rg.normal(0.0, 10.0 ** (-15.0 / 20.0), n)
        # henon_15db
        xh, yh = 0.1 + rg.normal(0, 0.01), 0.1
        for _ in range(100):
            xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
        out = np.zeros(n)
        for i in range(n):
            xh, yh = 1.0 - 1.4 * xh * xh + yh, 0.3 * xh
            out[i] = xh
        std_o = (out - out.mean()) / max(float(out.std()), 1e-9)
        return std_o + rg.normal(0.0, 10.0 ** (-15.0 / 20.0), n)

    systems = ("white_noise", "ar2_warm300", "rossler_15db", "henon_15db")
    raw_hits: Dict[str, Dict[str, int]] = {sn: {an: 0 for an in agent_names} for sn in systems}
    bh_hits: Dict[str, Dict[str, int]] = {sn: {an: 0 for an in agent_names} for sn in systems}

    for sn in systems:
        for tr in range(n_seeds):
            arr = _gen_series(sn, seed + 25000 + tr * 43)
            hv = orch.analyze(arr, n_surrogates=n_surr, surrogate_mode="iaaft", seed=seed + tr)
            p_list: List[Tuple[str, float]] = []
            for an in agent_names:
                pv = hv.results[an].p_vs_null
                if pv is not None and math.isfinite(pv):
                    if pv <= alpha:
                        raw_hits[sn][an] += 1
                    if orch.agents[an].contract.iaaft_calibratable:
                        p_list.append((an, float(pv)))
            # Benjamini-Hochberg across the 29 agents per trial
            p_list.sort(key=lambda x: x[1])
            m_tot = len(p_list)
            max_k = -1
            for rank_1, (_, pv) in enumerate(p_list, 1):
                if pv <= (rank_1 / float(max(m_tot, 1))) * alpha:
                    max_k = rank_1
            if max_k > 0:
                for an, _ in p_list[:max_k]:
                    bh_hits[sn][an] += 1

    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    for sn in systems:
        summary[sn] = {
            an: {
                "raw_rate": raw_hits[sn][an] / float(n_seeds),
                "bh_rate": bh_hits[sn][an] / float(n_seeds),
                "iaaft_calibratable": orch.agents[an].contract.iaaft_calibratable,
            }
            for an in agent_names
        }
    return {"n": n, "n_seeds": n_seeds, "n_surr": n_surr, "alpha": alpha, "summary": summary}



