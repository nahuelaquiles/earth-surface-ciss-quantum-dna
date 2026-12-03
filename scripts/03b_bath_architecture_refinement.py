#!/usr/bin/env python3
"""
Stage 2A Refinement: High-Precision (N=256 antithetic) Multi-Nucleus Overhauser
Bath Architecture Comparison (Two-Site Isotropic vs. Reference-Probe vs.
Asymmetric G-Quadruplex) & Dipolar Distance Rescue (r = 1.9, 2.5, 3.0 nm).

Writes to:
  ./data/m4b_bath_architecture_and_distance_rescue.csv
  ./data/stage2a_quantum_summary.json (updated)
"""

import os
import sys
import json
import time
import numpy as np
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, SCRIPT_DIR)
import importlib.util

spec = importlib.util.spec_from_file_location(
    "stage2a_mod",
    os.path.join(SCRIPT_DIR, "03_multinucleus_g4_lsd1_ciss_gksl.py"),
)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

DATA_DIR = os.path.join(REPO_ROOT, "data")


def run_refinement():
    t0 = time.time()
    solver1 = mod.GeneralizedCISSGKSL(n_nuclei=1)

    # N = 256 antithetic 3D Gaussian bath realizations (128 pairs -> SE ~ 2.7x smaller than N=96)
    rng = np.random.default_rng(20261203)
    n_half = 128
    Z1_h = rng.standard_normal((n_half, 3))
    Z2_h = rng.standard_normal((n_half, 3))
    Z1 = np.vstack([Z1_h, -Z1_h])
    Z2 = np.vstack([Z2_h, -Z2_h])
    Z1 = Z1 / np.std(Z1, axis=0, keepdims=True)
    Z2 = Z2 / np.std(Z2, axis=0, keepdims=True)

    # Architectures:
    # 1. Two-site isotropic bath: sigma_1 = sigma_2 = sig (e.g. FAD*- - TrpH*+ unresolved 1H)
    # 2. Reference-probe one-site bath: sigma_1 = sig, sigma_2 = 0 (e.g. FAD*- - immobilized O2*- / Z*)
    # 3. Asymmetric G-quadruplex bath: sigma_1 = sig, sigma_2 = 0.33 * sig (G(N2-H)* has fewer protons than TrpH*+)
    rows = []
    configs = [
        ("TwoSite_Iso_r1.9nm", 1.90, 2.0, 1.0),
        ("TwoSite_Iso_r2.5nm", 2.50, 5.0, 1.0),
        ("Asym_G4_r2.5nm", 2.50, 5.0, 0.33),
        ("RefProbe_OneSite_r1.9nm", 1.90, 2.0, 0.0),
        ("RefProbe_OneSite_r2.5nm", 2.50, 5.0, 0.0),
    ]
    sigmas = [0.0, 0.05, 0.10, 0.20, 0.35, 0.45, 0.70, 1.00]

    for arch_name, r_nm, tau_us, ratio2 in configs:
        H_int = solver1.build_H_int(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), r_nm=r_nm)
        prep = solver1.prepare_base(
            H_int, k_b_per_us=50.0, k_f_per_us=0.5, tau_rel_1_us=tau_us, tau_rel_2_us=tau_us, chi_deg=60.0
        )
        for sig in sigmas:
            if sig == 0.0:
                b1 = np.zeros((1, 3))
                b2 = np.zeros((1, 3))
            else:
                b1 = sig * Z1
                b2 = (sig * ratio2) * Z2 if ratio2 > 0 else np.zeros_like(b1)

            n_s = len(b1)
            pp = np.zeros(n_s)
            pm = np.zeros(n_s)
            ppole = np.zeros(n_s)
            psaa = np.zeros(n_s)
            peq = np.zeros(n_s)
            phmf = np.zeros(n_s)
            max_err = 0.0
            for i in range(n_s):
                pp[i], _, e1 = solver1.solve_yield(prep, 50.0, 0.0, 0.0, b1[i], b2[i])
                pm[i], _, e2 = solver1.solve_yield(prep, 50.0, 180.0, 0.0, b1[i], b2[i])
                ppole[i], _, e3 = solver1.solve_yield(prep, 65.0, 5.0, 0.0, b1[i], b2[i])
                psaa[i], _, e4 = solver1.solve_yield(prep, 23.0, 130.0, 0.0, b1[i], b2[i])
                peq[i], _, e5 = solver1.solve_yield(prep, 35.0, 90.0, 0.0, b1[i], b2[i])
                phmf[i], _, e6 = solver1.solve_yield(prep, 0.0, 0.0, 0.0, b1[i], b2[i])
                max_err = max(max_err, e1, e2, e3, e4, e5, e6)

            mean50 = 0.5 * (float(np.mean(pp)) + float(np.mean(pm)))
            diff_pol = pp - pm
            diff_geo = ppole - psaa
            diff_eq = ppole - peq
            rel_pol = 100.0 * float(np.mean(diff_pol)) / mean50
            mean_geo = 0.5 * (float(np.mean(ppole)) + float(np.mean(psaa)))
            rel_geo = 100.0 * float(np.mean(diff_geo)) / mean_geo
            if n_s > 1:
                m_pairs = n_s // 2
                # Antithetic-pair averages (M = 128 independent pairs) with ratio delta-method SE
                p_num = 0.5 * (diff_pol[:m_pairs] + diff_pol[m_pairs:])
                p_den = 0.25 * ((pp[:m_pairs] + pm[:m_pairs]) + (pp[m_pairs:] + pm[m_pairs:]))
                r_pol_hat = float(np.mean(p_num) / np.mean(p_den))
                lin_pol = (p_num - r_pol_hat * p_den) / float(np.mean(p_den))
                rel_pol_se = 100.0 * float(np.std(lin_pol, ddof=1) / np.sqrt(m_pairs))

                g_num = 0.5 * (diff_geo[:m_pairs] + diff_geo[m_pairs:])
                g_den = 0.25 * ((ppole[:m_pairs] + psaa[:m_pairs]) + (ppole[m_pairs:] + psaa[m_pairs:]))
                r_geo_hat = float(np.mean(g_num) / np.mean(g_den))
                lin_geo = (g_num - r_geo_hat * g_den) / float(np.mean(g_den))
                rel_geo_se = 100.0 * float(np.std(lin_geo, ddof=1) / np.sqrt(m_pairs))
            else:
                rel_pol_se = 0.0
                rel_geo_se = 0.0
            rel_eq = 100.0 * float(np.mean(diff_eq)) / (0.5 * (float(np.mean(ppole)) + float(np.mean(peq))))
            rel_hmf = 100.0 * (mean50 - float(np.mean(phmf))) / float(np.mean(phmf))

            rows.append({
                "architecture": arch_name,
                "r_nm": r_nm,
                "D_MHz": mod.dipolar_D_MHz(r_nm),
                "tau_rel_us": tau_us,
                "sigma_1_mT": sig,
                "sigma_2_mT": sig * ratio2,
                "sigma_1_MHz": sig * mod.MT_TO_MHZ,
                "n_samples": n_s,
                "signed_polarity_flip_pct": rel_pol,
                "abs_polarity_flip_pct": abs(rel_pol),
                "polarity_flip_se_pct": rel_pol_se,
                "geo_pole_vs_saa_pct": rel_geo,
                "geo_pole_vs_saa_se_pct": rel_geo_se,
                "geo_pole_vs_eq_pct": rel_eq,
                "hmf_vs_50uT_pct": rel_hmf,
                "max_trace_err": max_err,
            })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(DATA_DIR, "m4b_bath_architecture_and_distance_rescue.csv")
    df.to_csv(out_csv, index=False)

    print(f"Completed N=256 bath architecture sweep in {time.time()-t0:.2f} s")
    for arch in df["architecture"].unique():
        sub = df[df["architecture"] == arch]
        print(f"\n--- {arch} ---")
        print(
            sub[["sigma_1_mT", "sigma_2_mT", "abs_polarity_flip_pct", "polarity_flip_se_pct", "geo_pole_vs_saa_pct", "geo_pole_vs_saa_se_pct"]]
            .to_string(index=False)
        )

    # Update stage2a_quantum_summary.json with N=256 highlights
    s_path = os.path.join(DATA_DIR, "stage2a_quantum_summary.json")
    with open(s_path) as f:
        summ = json.load(f)
    for arch in df["architecture"].unique():
        r045 = df[(df["architecture"] == arch) & (df["sigma_1_mT"] == 0.45)].iloc[0]
        summ[f"{arch}_sig0.45_pol_flip_pct"] = float(r045["abs_polarity_flip_pct"])
        summ[f"{arch}_sig0.45_pol_flip_se_pct"] = float(r045["polarity_flip_se_pct"])
        summ[f"{arch}_sig0.45_geo_pole_vs_saa_pct"] = float(r045["geo_pole_vs_saa_pct"])
        summ[f"{arch}_sig0.45_geo_pole_vs_saa_se_pct"] = float(r045["geo_pole_vs_saa_se_pct"])
    with open(s_path, "w") as f:
        json.dump(summ, f, indent=2)


if __name__ == "__main__":
    run_refinement()
