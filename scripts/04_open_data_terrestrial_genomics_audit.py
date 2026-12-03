#!/usr/bin/env python3
"""
Stage 2B: Open-Data Empirical Terrestrial Genomics Audit for Astrodynamic /
Geomagnetic CISS-GKSL Non-Coding Mutagenesis Predictions (R6 & R7).

Four strictly open-access empirical datasets (zero controlled-access cohorts):
  1. Arabidopsis thaliana wild accessions (Stuart et al. 2016 TEPID, Zenodo 4983044
     + 1001 Genomes metadata & WorldClim 2.0 solar radiation/climate, Zenodo 6076948)
  2. Thlaspi arvense wild accessions across 3 continents incl. Southern Hemisphere
     (Contreras-Garrido et al. 2023, Zenodo 10161730)
  3. Arabidopsis thaliana single-molecule somatic NanoSeq UV-B vs UV-C mutagenesis
     (Meyer & Schmitz 2025, Zenodo 17155160)
  4. Arabidopsis thaliana epigenomic chromatin-state de novo SNV & InDel rates
     (Monroe et al. 2022 Nature, GitHub greymonroe/mutation_bias_analysis)

Exact geomagnetic field (B_tot, B_z, B_h, inclination I, declination D) computed
via exact Schmidt quasi-normalized spherical harmonic synthesis of official
IAGA IGRF-14 coefficients (Zenodo 14218973, epoch 2015.0 & 2020.0, n = 1..13).

Writes outputs exclusively to:
  ./data/

Author: Nahuel Aquiles Garcia
Date: 2026-12-02
"""

import os
import json
import gzip
import math
import time
import socket
import requests
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

socket.setdefaulttimeout(30)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DS_DIR = os.path.join(REPO_ROOT, "data", "external")
DATA_DIR = os.path.join(REPO_ROOT, "data")
os.makedirs(DS_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)


# =============================================================================
# 1. OFFICIAL IAGA IGRF-14 SPHERICAL HARMONIC SYNTHESIZER (n = 1..13)
# =============================================================================
def ensure_igrf14():
    path = os.path.join(DS_DIR, "igrf14coeffs.txt")
    if not os.path.exists(path) or os.path.getsize(path) < 1000:
        url = "https://zenodo.org/api/records/14218973/files/igrf14coeffs.txt/content"
        r = requests.get(url, headers={"User-Agent": "CoScientistWorkbench/1.0"}, timeout=30)
        r.raise_for_status()
        with open(path, "w") as f:
            f.write(r.text)
    return path


def load_igrf14_epoch(path, epoch=2015.0):
    """Parse official IAGA igrf14coeffs.txt and interpolate g_nm, h_nm to requested epoch."""
    header = None
    rows = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if parts[0] == "g/h":
                header = parts
                continue
            if header is not None and parts[0] in ("g", "h"):
                rows.append(parts)
    # Epochs start at index 3; last column may be SV (e.g., '2025-30')
    epochs = []
    ep_cols = []
    for idx, col in enumerate(header[3:], start=3):
        try:
            epochs.append(float(col))
            ep_cols.append(idx)
        except ValueError:
            pass
    epochs = np.array(epochs)
    # Find bracketing epochs
    if epoch <= epochs[0]:
        i0, i1, w = 0, 0, 0.0
    elif epoch >= epochs[-1]:
        i0, i1, w = len(epochs) - 1, len(epochs) - 1, 0.0
    else:
        i1 = int(np.searchsorted(epochs, epoch))
        i0 = i1 - 1
        w = (epoch - epochs[i0]) / (epochs[i1] - epochs[i0])

    n_max = 13
    g = np.zeros((n_max + 1, n_max + 1), dtype=np.float64)
    h = np.zeros((n_max + 1, n_max + 1), dtype=np.float64)
    c0, c1 = ep_cols[i0], ep_cols[i1]
    for parts in rows:
        kind = parts[0]
        n = int(parts[1])
        m = int(parts[2])
        if n > n_max:
            continue
        v0 = float(parts[c0])
        v1 = float(parts[c1])
        val = (1.0 - w) * v0 + w * v1
        if kind == "g":
            g[n, m] = val
        else:
            h[n, m] = val
    return g, h, n_max


def igrf_field(lat_deg, lon_deg, alt_km, g, h, n_max=13):
    """
    Exact geocentric/WGS84-corrected IGRF spherical harmonic synthesis.
    Returns: (B_tot_uT, B_north_uT, B_east_uT, B_down_uT, B_horiz_uT, incl_deg, decl_deg)
    """
    # Convert geodetic (WGS84) to geocentric spherical coordinates
    a_wgs = 6378.137
    f_wgs = 1.0 / 298.257223563
    b_wgs = a_wgs * (1.0 - f_wgs)
    phi_gd = np.deg2rad(lat_deg)
    lam = np.deg2rad(lon_deg)
    sin_p, cos_p = np.sin(phi_gd), np.cos(phi_gd)
    rho = np.hypot(a_wgs * cos_p, b_wgs * sin_p)
    r = np.sqrt(alt_km**2 + 2.0 * alt_km * rho + (a_wgs**4 * cos_p**2 + b_wgs**4 * sin_p**2) / (rho**2))
    cd = (alt_km + rho) / r
    sd = (a_wgs**2 - b_wgs**2) / rho * cos_p * sin_p / r
    sin_gc = sin_p * cd - cos_p * sd
    cos_gc = cos_p * cd + sin_p * sd
    # Co-latitude theta = pi/2 - phi_gc -> cos(theta) = sin_gc, sin(theta) = cos_gc
    ct = sin_gc
    st = max(cos_gc, 1e-12)  # avoid pole singularity

    # Schmidt quasi-normalized associated Legendre functions P_n^m(cos theta) and dP_n^m/dtheta
    P = np.zeros((n_max + 1, n_max + 1), dtype=np.float64)
    dP = np.zeros((n_max + 1, n_max + 1), dtype=np.float64)
    P[0, 0] = 1.0
    P[1, 0] = ct
    dP[1, 0] = -st
    P[1, 1] = st
    dP[1, 1] = ct
    for n in range(2, n_max + 1):
        # Diagonal m = n
        fac_nn = np.sqrt((2.0 * n - 1.0) / (2.0 * n))
        P[n, n] = fac_nn * st * P[n - 1, n - 1]
        dP[n, n] = fac_nn * (st * dP[n - 1, n - 1] + ct * P[n - 1, n - 1])
        # Subdiagonal m = n - 1
        fac_nm1 = np.sqrt(2.0 * n - 1.0)
        P[n, n - 1] = fac_nm1 * ct * P[n - 1, n - 1]
        dP[n, n - 1] = fac_nm1 * (ct * dP[n - 1, n - 1] - st * P[n - 1, n - 1])
        # General m < n - 1
        for m in range(0, n - 1):
            k1 = (2.0 * n - 1.0) / np.sqrt(n * n - m * m)
            k2 = np.sqrt(((n - 1) ** 2 - m * m) / (n * n - m * m))
            P[n, m] = k1 * ct * P[n - 1, m] - k2 * P[n - 2, m]
            dP[n, m] = k1 * (ct * dP[n - 1, m] - st * P[n - 1, m]) - k2 * dP[n - 2, m]

    a_ref = 6371.2
    ratio = a_ref / r
    Br, Bt, Bp = 0.0, 0.0, 0.0
    cos_m = np.array([np.cos(m * lam) for m in range(n_max + 1)])
    sin_m = np.array([np.sin(m * lam) for m in range(n_max + 1)])

    rpow = ratio * ratio  # (a/r)^2
    for n in range(1, n_max + 1):
        rpow *= ratio  # (a/r)^(n+2)
        for m in range(0, n + 1):
            c_term = g[n, m] * cos_m[m] + h[n, m] * sin_m[m]
            s_term = -g[n, m] * sin_m[m] + h[n, m] * cos_m[m]
            Br += (n + 1) * rpow * c_term * P[n, m]
            Bt += -rpow * c_term * dP[n, m]
            Bp += -rpow * (m / st) * s_term * P[n, m]

    # Geocentric north X' = -Bt, east Y' = Bp, down Z' = -Br (in nT)
    X_gc, Y_gc, Z_gc = -Bt, Bp, -Br
    # Rotate back to geodetic north/down
    X_gd = X_gc * cd + Z_gc * sd
    Z_gd = Z_gc * cd - X_gc * sd
    Y_gd = Y_gc

    # Convert nT -> uT
    X_uT, Y_uT, Z_uT = X_gd * 1e-3, Y_gd * 1e-3, Z_gd * 1e-3
    H_uT = float(np.hypot(X_uT, Y_uT))
    F_uT = float(np.sqrt(X_uT**2 + Y_uT**2 + Z_uT**2))
    I_deg = float(np.rad2deg(np.arctan2(Z_uT, H_uT)))
    D_deg = float(np.rad2deg(np.arctan2(Y_uT, X_uT)))
    return F_uT, X_uT, Y_uT, Z_uT, H_uT, I_deg, D_deg


# =============================================================================
# HELPER: OLS + PARTIAL R2 + WITHIN-GROUP PERMUTATION P-VALUE
# =============================================================================
def run_regression_battery(df, y_col, x_mag, base_covs, group_col=None, n_perm=2000, seed=42):
    """
    Fit:
      M0: y ~ x_mag (bivariate)
      M1: y ~ x_mag + base_covs (climate/solar/altitude/latitude controls)
      M2: y ~ x_mag + base_covs + C(group_col) (full ancestry/region + climate control)
    Returns exact OLS coefficients, HC3 robust SEs, p-values, partial R2, VIF,
    and within-group permutation p-value on M2.
    """
    cols_needed = [y_col, x_mag] + base_covs + ([group_col] if group_col else [])
    d = df[cols_needed].dropna().copy()
    n = len(d)

    # Standardize continuous predictors for comparable beta_std (per 1 SD)
    d["_y"] = d[y_col].astype(float)
    d["_y_log"] = np.log1p(np.maximum(d["_y"], 0.0))
    d["_x_raw"] = d[x_mag].astype(float)
    d["_x_z"] = (d["_x_raw"] - d["_x_raw"].mean()) / d["_x_raw"].std(ddof=0)

    rho_raw, p_rho = stats.spearmanr(d["_x_raw"], d["_y"])

    # Build formulas on log1p(count) (stabilizes right-skewed count variance!) AND raw count
    cov_terms = []
    for idx, c in enumerate(base_covs):
        cname = f"_c{idx}"
        vals = d[c].astype(float)
        d[cname] = (vals - vals.mean()) / (vals.std(ddof=0) + 1e-12)
        cov_terms.append(cname)

    # M0
    m0 = smf.ols("_y_log ~ _x_z", data=d).fit(cov_type="HC3")
    # M1
    f1 = "_y_log ~ _x_z + " + " + ".join(cov_terms) if cov_terms else "_y_log ~ _x_z"
    m1 = smf.ols(f1, data=d).fit(cov_type="HC3")
    # M1 reduced (without _x_z) for partial R2
    f1_red = "_y_log ~ " + (" + ".join(cov_terms) if cov_terms else "1")
    m1_red = smf.ols(f1_red, data=d).fit()
    pr2_m1 = max(0.0, (m1.rsquared - m1_red.rsquared) / max(1e-12, 1.0 - m1_red.rsquared))

    # M2 (adding genetic group / region fixed effects)
    if group_col:
        # Collapse tiny groups (<3) into 'Other' so HC3 leverage stays well-behaved
        vc = d[group_col].value_counts()
        keep_g = set(vc[vc >= 3].index)
        d["_grp"] = d[group_col].where(d[group_col].isin(keep_g), "Other_small")
        f2 = f1 + " + C(_grp)"
        f2_red = f1_red + " + C(_grp)"
    else:
        f2, f2_red = f1, f1_red

    m2 = smf.ols(f2, data=d).fit(cov_type="HC3")
    m2_red = smf.ols(f2_red, data=d).fit()
    pr2_m2 = max(0.0, (m2.rsquared - m2_red.rsquared) / max(1e-12, 1.0 - m2_red.rsquared))

    # VIF of _x_z given all covariates in M2 (R^2 of _x_z ~ covariates)
    fx_aux = "_x_z ~ " + (" + ".join(cov_terms) if cov_terms else "1") + (" + C(_grp)" if group_col else "")
    m_aux = smf.ols(fx_aux, data=d).fit()
    vif_m2 = 1.0 / max(1e-6, 1.0 - m_aux.rsquared)

    # Exact Frisch-Waugh-Lovell residual correlation & within-group permutation p-value (fast vectorized!)
    X_nuis = m2_red.model.exog
    Q, _ = np.linalg.qr(X_nuis)
    x_vec = d["_x_z"].values
    y_vec = d["_y_log"].values
    x_res = x_vec - Q @ (Q.T @ x_vec)
    y_res = y_vec - Q @ (Q.T @ y_vec)
    r_part = float(np.dot(x_res, y_res) / (np.linalg.norm(x_res) * np.linalg.norm(y_res) + 1e-15))

    rng = np.random.default_rng(seed)
    if group_col:
        grp_indices = [np.where(d["_grp"].values == g)[0] for g in d["_grp"].unique()]
    else:
        grp_indices = [np.arange(n)]

    obs_stat = abs(r_part)
    exceed = 0
    x_norm = np.linalg.norm(x_res) + 1e-15
    for _ in range(n_perm):
        y_perm = y_vec.copy()
        for idxs in grp_indices:
            if len(idxs) > 1:
                y_perm[idxs] = y_perm[rng.permutation(idxs)]
        yp_res = y_perm - Q @ (Q.T @ y_perm)
        rp = abs(float(np.dot(x_res, yp_res) / (x_norm * (np.linalg.norm(yp_res) + 1e-15))))
        if rp >= obs_stat - 1e-12:
            exceed += 1
    p_perm = (exceed + 1.0) / (n_perm + 1.0)

    return {
        "outcome": y_col,
        "predictor": x_mag,
        "n": int(n),
        "spearman_rho_raw": float(rho_raw),
        "spearman_p_raw": float(p_rho),
        "M0_beta_log_per_SD": float(m0.params["_x_z"]),
        "M0_p_HC3": float(m0.pvalues["_x_z"]),
        "M1_climate_beta": float(m1.params["_x_z"]),
        "M1_climate_SE": float(m1.bse["_x_z"]),
        "M1_climate_p_HC3": float(m1.pvalues["_x_z"]),
        "M1_partial_R2": float(pr2_m1),
        "M2_full_beta": float(m2.params["_x_z"]),
        "M2_full_SE": float(m2.bse["_x_z"]),
        "M2_full_p_HC3": float(m2.pvalues["_x_z"]),
        "M2_partial_r": float(r_part),
        "M2_partial_R2": float(pr2_m2),
        "M2_VIF": float(vif_m2),
        "M2_p_perm_within_group": float(p_perm),
        "M2_R2_total": float(m2.rsquared),
    }


def main():
    t0 = time.time()
    print("=" * 80)
    print("STAGE 2B: OPEN-DATA EMPIRICAL TERRESTRIAL GENOMICS AUDIT")
    print("=" * 80)

    # 1. Load & verify official IAGA IGRF-14
    igrf_path = ensure_igrf14()
    g15, h15, nmax = load_igrf14_epoch(igrf_path, epoch=2015.0)
    print("\n[IGRF-14 Benchmark Verification, epoch 2015.0, n=1..13]")
    for label, lat, lon in [
        ("London (51.5N, 0.0E)", 51.5, 0.0),
        ("South Atlantic Anomaly (-25S, -45W)", -25.0, -45.0),
        ("Siberian High (62N, 105E)", 62.0, 105.0),
        ("North American Lobe (58N, -95W)", 58.0, -95.0),
        ("Patagonia (-51.7S, -72.5W)", -51.73, -72.49),
    ]:
        F, X, Y, Z, H, I, D = igrf_field(lat, lon, 0.0, g15, h15, nmax)
        print(f"  {label:36s} -> |B|={F:6.2f} uT | Bz={Z:+6.2f} uT | I={I:+6.2f} deg | D={D:+6.2f} deg")

    # =========================================================================
    # TEST 1: ARABIDOPSIS THALIANA (TEPID + 1001G + WORLDCLIM 2.0 + IGRF-14)
    # =========================================================================
    print("\n[TEST 1] Wild Arabidopsis thaliana TEPID TE Insertions & Deletions (N=191)...")
    acc1001 = pd.read_csv(os.path.join(DS_DIR, "1001genomes-accessions.csv"))
    wc2 = pd.read_csv(os.path.join(DS_DIR, "1001genomes-worldclim2.csv"))
    te_ins = pd.read_csv(os.path.join(DS_DIR, "tepid_insertions.tsv.gz"), sep="\t")
    te_pav = pd.read_csv(os.path.join(DS_DIR, "tepid_tepav.tsv.gz"), sep="\t")

    def norm_name(s):
        return str(s).strip().lower().replace("_", "-")

    # Build accession-level TE counts from tepid_tepav and tepid_insertions
    counts = {}

    def bump(acc, key):
        if acc not in counts:
            counts[acc] = {
                "tepid_name": acc,
                "singleton_ins": 0,
                "rare_ins": 0,
                "common_ins": 0,
                "young_ins": 0,
                "old_ins": 0,
                "singleton_del": 0,
                "rare_del": 0,
                "common_del": 0,
                "total_nonref_ins": 0,
                "total_true_del": 0,
            }
        counts[acc][key] += 1

    # From tepid_tepav.tsv.gz:
    # Absence_classification == 'No insertion' -> Accessions_TE_present have a non-reference TE INSERTION
    # Absence_classification == 'True deletion' -> Accessions_TE_absent have a True TE DELETION
    for _, r in te_pav.iterrows():
        ac = str(r["Absence_classification"])
        fc = str(r["Frequency_classification"])
        if ac == "No insertion":
            accs = [a.strip() for a in str(r["Accessions_TE_present"]).split(",") if a.strip() and a.strip() != "nan"]
            is_single = (len(accs) == 1)
            for a in accs:
                bump(a, "total_nonref_ins")
                if is_single:
                    bump(a, "singleton_ins")
                if fc == "Rare":
                    bump(a, "rare_ins")
                elif fc == "Common":
                    bump(a, "common_ins")
        elif ac == "True deletion":
            accs = [a.strip() for a in str(r["Accessions_TE_absent"]).split(",") if a.strip() and a.strip() != "nan"]
            is_single = (len(accs) == 1)
            for a in accs:
                bump(a, "total_true_del")
                if is_single:
                    bump(a, "singleton_del")
                if fc == "Rare":
                    bump(a, "rare_del")
                elif fc == "Common":
                    bump(a, "common_del")

    # From tepid_insertions.tsv.gz Age column ('young' vs 'old')
    for _, r in te_ins.iterrows():
        age = str(r["Age"])
        if age in ("young", "old"):
            accs = [a.strip() for a in str(r["Accessions_with_insertion"]).split(",") if a.strip() and a.strip() != "nan"]
            key = "young_ins" if age == "young" else "old_ins"
            for a in accs:
                bump(a, key)

    df_te = pd.DataFrame(list(counts.values()))
    df_te["name_norm"] = df_te["tepid_name"].map(norm_name)

    acc_geo = acc1001.dropna(subset=["latitude", "longitude"]).copy()
    acc_geo["name_norm"] = acc_geo["name"].map(norm_name)
    acc_geo = acc_geo.drop_duplicates(subset=["name_norm"])

    df_at = df_te.merge(acc_geo, on="name_norm", how="inner")
    wc2["accession_str"] = wc2["accession"].astype(str)
    df_at["ecotype_str"] = df_at["ecotype_id"].astype(str)
    df_at = df_at.merge(wc2, left_on="ecotype_str", right_on="accession_str", how="inner", suffixes=("", "_wc"))

    # Compute solar radiation summaries (srad_01..12 annual mean & Northern summer Apr-Sep growing season)
    srad_cols = [f"srad_{m:02d}" for m in range(1, 13)]
    srad_grow = [f"srad_{m:02d}" for m in range(4, 10)]
    df_at["srad_annual"] = df_at[srad_cols].mean(axis=1)
    df_at["srad_growing"] = df_at[srad_grow].mean(axis=1)
    df_at["abs_lat"] = df_at["latitude"].abs()

    # Exact IGRF-14 geomagnetic field per accession
    igrf_vals = [igrf_field(lat, lon, 0.0, g15, h15, nmax) for lat, lon in zip(df_at["latitude"], df_at["longitude"])]
    df_at["B_tot_uT"] = [v[0] for v in igrf_vals]
    df_at["B_z_uT"] = [v[3] for v in igrf_vals]
    df_at["B_h_uT"] = [v[4] for v in igrf_vals]
    df_at["I_deg"] = [v[5] for v in igrf_vals]
    df_at["abs_I_deg"] = df_at["I_deg"].abs()
    df_at["cos_I"] = np.cos(np.deg2rad(df_at["I_deg"]))

    print(
        f"  Arabidopsis matched N={len(df_at)} | Lat [{df_at['latitude'].min():.2f}, {df_at['latitude'].max():.2f}] | "
        f"Lon [{df_at['longitude'].min():.2f}, {df_at['longitude'].max():.2f}] | "
        f"|B| [{df_at['B_tot_uT'].min():.2f}, {df_at['B_tot_uT'].max():.2f}] uT | "
        f"I [{df_at['I_deg'].min():.1f}, {df_at['I_deg'].max():.1f}] deg"
    )
    print(
        f"  Collinearity check: corr(|B|, |lat|)={df_at['B_tot_uT'].corr(df_at['abs_lat']):.3f}, "
        f"corr(|B|, srad_annual)={df_at['B_tot_uT'].corr(df_at['srad_annual']):.3f}, "
        f"corr(I, |lat|)={df_at['I_deg'].corr(df_at['abs_lat']):.3f}"
    )

    at_outcomes = [
        "singleton_ins", "rare_ins", "young_ins", "common_ins",
        "singleton_del", "rare_del", "common_del",
    ]
    at_covs = ["srad_annual", "bio_01", "bio_12", "abs_lat"]
    at_reg_rows = []
    for pred in ["B_tot_uT", "I_deg"]:
        for y in at_outcomes:
            res = run_regression_battery(df_at, y, pred, at_covs, group_col="group", n_perm=2000, seed=101)
            res["cohort"] = "Arabidopsis_TEPID_1001G"
            at_reg_rows.append(res)

    # Also test longitudinal quasi-experiment restricted to Mid-Latitude band (45N - 55N)
    df_at_band = df_at[(df_at["latitude"] >= 45.0) & (df_at["latitude"] <= 55.0)].copy()
    print(
        f"  Mid-latitude band (45-55N) N={len(df_at_band)}: "
        f"|B| range [{df_at_band['B_tot_uT'].min():.2f}, {df_at_band['B_tot_uT'].max():.2f}] uT, "
        f"corr(|B|, |lat|)={df_at_band['B_tot_uT'].corr(df_at_band['abs_lat']):.3f}"
    )
    for y in ["singleton_ins", "rare_ins", "rare_del", "common_ins"]:
        res = run_regression_battery(df_at_band, y, "B_tot_uT", ["srad_annual", "bio_01", "abs_lat"], group_col="group", n_perm=2000, seed=102)
        res["cohort"] = "Arabidopsis_MidLat_45_55N"
        at_reg_rows.append(res)

    # CRITICAL CONFOUNDER DIAGNOSTICS:
    # Check whether the B_tot slope is driven by (a) North American post-Columbian bottleneck
    # (high |B| ~ 54-58 uT, genetically close to Col-0 reference -> artificially low singleton calls)
    # and/or (b) Cape Verde / Iberian relicts (low |B| ~ 32-44 uT, deeply divergent from Col-0 -> high singleton calls)
    df_at["is_relict_num"] = (df_at["relict"].astype(str).str.upper() == "Y").astype(float)
    df_at["is_americas"] = (df_at["longitude"] < -30.0).astype(float)
    print("\n  [Confounder Audit] Mean singleton_ins & |B| by region/relict:")
    df_at["geo_stratum"] = np.where(
        df_at["is_relict_num"] == 1, "Relict",
        np.where(df_at["longitude"] < -30, "Americas_nonRelict",
        np.where(df_at["longitude"] > 45, "Asia_nonRelict", "Native_Europe_nonRelict"))
    )
    print(
        df_at.groupby("geo_stratum")[["B_tot_uT", "latitude", "longitude", "singleton_ins", "rare_ins", "singleton_del", "common_ins"]]
        .agg(["count", "mean", "median"]).to_string()
    )

    # Sensitivity S1: Full cohort + longitude + is_relict + is_americas
    for y in ["singleton_ins", "rare_ins", "singleton_del", "rare_del", "common_ins"]:
        res = run_regression_battery(
            df_at, y, "B_tot_uT",
            ["srad_annual", "bio_01", "bio_12", "abs_lat", "longitude", "is_relict_num", "is_americas"],
            group_col="group", n_perm=2000, seed=103
        )
        res["cohort"] = "Arabidopsis_Full_plus_LonRelictAmericas"
        at_reg_rows.append(res)

    # Sensitivity S2: Strictly Native Non-Relict Europe (lon in [-10, 45], lat in [35, 65], relict != Y)
    df_at_eur = df_at[
        (df_at["longitude"] >= -10.0) & (df_at["longitude"] <= 45.0)
        & (df_at["latitude"] >= 35.0) & (df_at["latitude"] <= 65.0)
        & (df_at["is_relict_num"] == 0)
    ].copy()
    print(
        f"\n  [Sensitivity S2] Native Non-Relict Europe N={len(df_at_eur)}: "
        f"|B| [{df_at_eur['B_tot_uT'].min():.2f}, {df_at_eur['B_tot_uT'].max():.2f}] uT, "
        f"corr(|B|, |lat|)={df_at_eur['B_tot_uT'].corr(df_at_eur['abs_lat']):.3f}"
    )
    for y in ["singleton_ins", "rare_ins", "young_ins", "singleton_del", "rare_del", "common_ins", "common_del"]:
        res = run_regression_battery(
            df_at_eur, y, "B_tot_uT",
            ["srad_annual", "bio_01", "bio_12", "abs_lat", "longitude"],
            group_col="group", n_perm=2000, seed=104
        )
        res["cohort"] = "Arabidopsis_NativeEurope_nonRelict"
        at_reg_rows.append(res)

    # Sensitivity S3: Exclude Americas only (keep all Eurasian + African/island native accessions, control relict+lon)
    df_at_noam = df_at[df_at["longitude"] >= -30.0].copy()
    for y in ["singleton_ins", "rare_ins", "singleton_del", "rare_del"]:
        res = run_regression_battery(
            df_at_noam, y, "B_tot_uT",
            ["srad_annual", "bio_01", "bio_12", "abs_lat", "longitude", "is_relict_num"],
            group_col="group", n_perm=2000, seed=105
        )
        res["cohort"] = "Arabidopsis_OldWorld_NoAmericas"
        at_reg_rows.append(res)

    df_at_reg = pd.DataFrame(at_reg_rows)
    df_at_reg.to_csv(os.path.join(DATA_DIR, "m6_arabidopsis_1001g_tepid_geomagnetic_audit.csv"), index=False)
    df_at[[
        "tepid_name", "ecotype_id", "country", "group", "relict", "geo_stratum", "latitude", "longitude",
        "B_tot_uT", "B_z_uT", "I_deg", "srad_annual", "srad_growing", "bio_01", "bio_12",
        "singleton_ins", "rare_ins", "young_ins", "common_ins", "singleton_del", "rare_del", "common_del",
    ]].to_csv(os.path.join(DATA_DIR, "m6_arabidopsis_accession_geomagnetic_table.csv"), index=False)

    print("\n  Arabidopsis Sensitivity Comparison (B_tot_uT -> singleton_ins & singleton_del):")
    print(
        df_at_reg[(df_at_reg["predictor"] == "B_tot_uT") & (df_at_reg["outcome"].isin(["singleton_ins", "rare_ins", "singleton_del", "common_ins"]))][
            ["cohort", "outcome", "n", "M2_full_beta", "M2_full_SE", "M2_full_p_HC3", "M2_p_perm_within_group", "M2_VIF"]
        ].to_string(index=False)
    )

    # =========================================================================
    # TEST 2: THLASPI ARVENSE WILD ACCESSIONS (3 CONTINENTS INCL. SOUTHERN HEMISPHERE)
    # =========================================================================
    print("\n[TEST 2] Independent Cross-Species Replication: Thlaspi arvense (N=278 geocoded)...")
    th_acc = pd.read_csv(os.path.join(DS_DIR, "thlaspi_accessions.tsv"), sep="\t")
    th_acc = th_acc.rename(columns={th_acc.columns[0]: "Accession"})
    th_acc["Accession"] = th_acc["Accession"].astype(str).str.strip()
    th_acc["Region"] = th_acc["Region"].astype(str).str.strip()
    th_tips = pd.read_csv(os.path.join(DS_DIR, "thlaspi_tips.tsv"), sep="\t")
    th_tips["Accession"] = th_tips["Accession"].astype(str).str.strip()

    # Define locus key (chrom + binned start to 100 bp to identify shared vs private singleton insertions)
    th_tips["locus_bin"] = th_tips["chrom"].astype(str) + ":" + (th_tips["start"] // 100).astype(str) + ":" + th_tips["TIP_TE_fam"].astype(str)
    locus_counts = th_tips.groupby("locus_bin")["Accession"].nunique()
    th_tips["locus_n_acc"] = th_tips["locus_bin"].map(locus_counts)
    th_tips["is_singleton"] = th_tips["locus_n_acc"] == 1
    th_tips["is_rare"] = th_tips["locus_n_acc"] <= 3
    th_tips["is_common"] = th_tips["locus_n_acc"] >= 10
    th_tips["is_retro"] = th_tips["superfam"].astype(str).str.startswith("R")
    th_tips["is_dna_te"] = th_tips["superfam"].astype(str).str.startswith("D")

    th_agg = th_tips.groupby("Accession").agg(
        total_tips=("locus_bin", "count"),
        singleton_tips=("is_singleton", "sum"),
        rare_tips=("is_rare", "sum"),
        common_tips=("is_common", "sum"),
        retro_singleton=("is_singleton", lambda s: int((s & th_tips.loc[s.index, "is_retro"]).sum())),
        dna_singleton=("is_singleton", lambda s: int((s & th_tips.loc[s.index, "is_dna_te"]).sum())),
        retro_total=("is_retro", "sum"),
        dna_total=("is_dna_te", "sum"),
        median_cov=("sample_median_cov", "median"),
    ).reset_index()

    df_th = th_acc.merge(th_agg, on="Accession", how="inner").dropna(subset=["Latitude", "Longitude"]).copy()
    df_th["Altitude"] = pd.to_numeric(df_th["Altitude"], errors="coerce").fillna(0.0)
    df_th["abs_lat"] = df_th["Latitude"].abs()

    igrf_th = [igrf_field(lat, lon, alt / 1000.0, g15, h15, nmax) for lat, lon, alt in zip(df_th["Latitude"], df_th["Longitude"], df_th["Altitude"])]
    df_th["B_tot_uT"] = [v[0] for v in igrf_th]
    df_th["B_z_uT"] = [v[3] for v in igrf_th]
    df_th["I_deg"] = [v[5] for v in igrf_th]
    df_th["abs_I_deg"] = df_th["I_deg"].abs()
    df_th["hemisphere"] = np.where(df_th["Latitude"] < 0, "South_Bz_neg", "North_Bz_pos")

    th_outcomes = ["singleton_tips", "rare_tips", "retro_singleton", "dna_singleton", "common_tips", "total_tips"]
    th_covs = ["median_cov", "Altitude", "abs_lat"]
    th_reg_rows = []
    for pred in ["B_tot_uT", "B_z_uT"]:
        for y in th_outcomes:
            res = run_regression_battery(df_th, y, pred, th_covs, group_col="Region", n_perm=2000, seed=202)
            res["cohort"] = "Thlaspi_Global_All"
            th_reg_rows.append(res)

    df_th_eur = df_th[df_th["Region"] != "America"].copy()
    for y in ["singleton_tips", "rare_tips", "retro_singleton", "common_tips"]:
        res = run_regression_battery(df_th_eur, y, "B_tot_uT", th_covs, group_col="Region", n_perm=2000, seed=203)
        res["cohort"] = "Thlaspi_Eurasia_Only"
        th_reg_rows.append(res)

    # Record descriptive hemisphere contrast (n_south = 1 Patagonia vs n_north = 22 North America -> underpowered)
    df_am = df_th[df_th["Region"] == "America"].copy()
    am_s = df_am[df_am["B_z_uT"] < 0]
    am_n = df_am[df_am["B_z_uT"] > 0]
    hemi_rows = []
    for col in ["B_tot_uT", "B_z_uT", "singleton_tips", "rare_tips", "retro_singleton", "dna_singleton", "common_tips", "median_cov", "Altitude", "abs_lat"]:
        hemi_rows.append({
            "metric": col,
            "n_south": int(len(am_s)),
            "n_north": int(len(am_n)),
            "south_value": float(am_s[col].mean()) if len(am_s) else np.nan,
            "north_median": float(am_n[col].median()) if len(am_n) else np.nan,
            "north_mean": float(am_n[col].mean()) if len(am_n) else np.nan,
            "note": "Underpowered (n_south=1); descriptive only",
        })
    df_hemi = pd.DataFrame(hemi_rows)
    df_hemi.to_csv(os.path.join(DATA_DIR, "m7b_thlaspi_hemisphere_polarity_contrast.csv"), index=False)

    df_th_reg = pd.DataFrame(th_reg_rows)
    df_th_reg.to_csv(os.path.join(DATA_DIR, "m7_thlaspi_arvense_geomagnetic_audit.csv"), index=False)
    df_th[[
        "Accession", "Region", "Country", "Latitude", "Longitude", "Altitude",
        "B_tot_uT", "B_z_uT", "I_deg", "hemisphere", "median_cov",
        "singleton_tips", "rare_tips", "retro_singleton", "dna_singleton", "common_tips", "total_tips",
    ]].to_csv(os.path.join(DATA_DIR, "m7_thlaspi_accession_geomagnetic_table.csv"), index=False)

    print("  Thlaspi Global Summary (B_tot_uT, M2 Full Control = depth + altitude + |lat| + Region):")
    print(
        df_th_reg[(df_th_reg["cohort"] == "Thlaspi_Global_All") & (df_th_reg["predictor"] == "B_tot_uT")][
            ["outcome", "M2_full_beta", "M2_full_SE", "M2_full_p_HC3", "M2_p_perm_within_group", "M2_VIF"]
        ].to_string(index=False)
    )

    # =========================================================================
    # TEST 3: DIRECT DE NOVO SOMATIC NANOSEQ UV-B VS UV-C SPECTRUM (MEYER & SCHMITZ 2025)
    # =========================================================================
    print("\n[TEST 3] Streaming full Arabidopsis NanoSeq UVB_1 & UVC_01 duplex somatic mutations (quoting=QUOTE_NONE)...")
    comp = {"A": "T", "T": "A", "C": "G", "G": "C"}

    def canon_snv(ref, alt):
        if ref in ("C", "T"):
            return f"{ref}>{alt}"
        return f"{comp.get(ref, ref)}>{comp.get(alt, alt)}"

    ns_rows = []
    for sample, fn in [("UVB_1", "nanoseq_UVB_1.tsv.gz"), ("UVC_01", "nanoseq_UVC_01.tsv.gz")]:
        p = os.path.join(DS_DIR, fn)
        n_total_raw = 0
        snv_counts = {k: 0 for k in ["C>T", "C>A", "C>G", "T>A", "T>C", "T>G"]}
        snv_counts_vstrict = {k: 0 for k in ["C>T", "C>A", "C>G", "T>A", "T>C", "T>G"]}
        n_ins = 0
        n_del = 0
        n_ins_vs = 0
        n_del_vs = 0
        chrom_counts = {}
        # quoting=3 (csv.QUOTE_NONE) avoids Phred quality ASCII '"' breaking parser
        for chunk in pd.read_csv(p, sep="\t", chunksize=250000, quoting=3, low_memory=False):
            n_total_raw += len(chunk)
            m = (
                (chunk["f_sup"] >= 2)
                & (chunk["r_sup"] >= 2)
                & (chunk["f_read1_conc"] >= 1)
                & (chunk["r_read1_conc"] >= 1)
                & (chunk["control_sup"] == 0)
                & (chunk["avg_mq"] >= 40)
                & (chunk["end_mismatch_rate"] <= 0.05)
                & (chunk["poly_rep"] == 0)
            )
            sub = chunk[m]
            if len(sub) == 0:
                continue
            for ch, cnt in sub["chrom"].value_counts().items():
                chrom_counts[ch] = chrom_counts.get(ch, 0) + int(cnt)
            sub_nuc = sub[sub["chrom"].isin(["Chr1", "Chr2", "Chr3", "Chr4", "Chr5"])]
            for _, r in sub_nuc.iterrows():
                ref, alt = str(r["ref"]), str(r["alt"])
                vstrict = (r["f_sup"] >= 3) and (r["r_sup"] >= 3) and (r["avg_mq"] >= 50)
                if ref == "*":
                    n_ins += 1
                    if vstrict:
                        n_ins_vs += 1
                elif alt == "*":
                    n_del += 1
                    if vstrict:
                        n_del_vs += 1
                elif len(ref) == 1 and len(alt) == 1 and ref in "ACGT" and alt in "ACGT":
                    c6 = canon_snv(ref, alt)
                    if c6 in snv_counts:
                        snv_counts[c6] += 1
                        if vstrict:
                            snv_counts_vstrict[c6] += 1

        tot_snv = sum(snv_counts.values())
        tot_indel = n_ins + n_del
        tot_snv_vs = sum(snv_counts_vstrict.values())
        row = {
            "sample": sample,
            "raw_prefilter_rows": n_total_raw,
            "nuclear_duplex_SNVs": tot_snv,
            "nuclear_duplex_INS": n_ins,
            "nuclear_duplex_DEL": n_del,
            "indel_to_snv_ratio": float(tot_indel / max(1, tot_snv)),
            "CT_dipyrimidine_frac_pct": 100.0 * snv_counts["C>T"] / max(1, tot_snv),
            "CA_oxidative_frac_pct": 100.0 * snv_counts["C>A"] / max(1, tot_snv),
            "TA_frac_pct": 100.0 * snv_counts["T>A"] / max(1, tot_snv),
            "TC_frac_pct": 100.0 * snv_counts["T>C"] / max(1, tot_snv),
            "TG_frac_pct": 100.0 * snv_counts["T>G"] / max(1, tot_snv),
            "CG_frac_pct": 100.0 * snv_counts["C>G"] / max(1, tot_snv),
            "vstrict_duplex3_SNVs": tot_snv_vs,
            "vstrict_duplex3_CT_frac_pct": 100.0 * snv_counts_vstrict["C>T"] / max(1, tot_snv_vs),
            "vstrict_duplex3_CA_frac_pct": 100.0 * snv_counts_vstrict["C>A"] / max(1, tot_snv_vs),
            "vstrict_duplex3_INDELs": n_ins_vs + n_del_vs,
            "organellar_duplex_calls": int(sum(v for k, v in chrom_counts.items() if k not in ["Chr1", "Chr2", "Chr3", "Chr4", "Chr5"])),
        }
        ns_rows.append(row)

    df_ns = pd.DataFrame(ns_rows)
    df_ns.to_csv(os.path.join(DATA_DIR, "m8_arabidopsis_nanoseq_uvb_uvc_spectrum.csv"), index=False)
    print(df_ns[[
        "sample", "nuclear_duplex_SNVs", "nuclear_duplex_INS", "nuclear_duplex_DEL",
        "indel_to_snv_ratio", "CT_dipyrimidine_frac_pct", "CA_oxidative_frac_pct",
        "vstrict_duplex3_SNVs", "vstrict_duplex3_CT_frac_pct", "vstrict_duplex3_INDELs"
    ]].to_string(index=False))

    # =========================================================================
    # TEST 4: CHROMATIN-STATE & LSD1/G4 SUBSTRATE STRATIFICATION (MONROE 2022)
    # =========================================================================
    print("\n[TEST 4] Epigenomic chromatin-state & LSD1/G4 substrate stratification (Monroe et al. 2022, N=27,206)...")
    df_mon = pd.read_csv(os.path.join(DS_DIR, "monroe_gene_level.csv"))
    df_mon = df_mon[df_mon["CDS length"] > 0].copy()
    df_mon["snv_per_kb"] = 1000.0 * df_mon["SNV"] / df_mon["CDS length"]
    df_mon["indel_per_kb"] = 1000.0 * df_mon["InDel"] / df_mon["CDS length"]
    df_mon["mut_per_kb"] = 1000.0 * df_mon["Mutations"] / df_mon["CDS length"]

    features = [
        ("H3K4me1", "LSD1/KDM1A direct demethylase substrate (active gene body)"),
        ("H3K4me2", "LSD1/KDM1A direct demethylase substrate"),
        ("H3K4me3", "Promoter active mark"),
        ("H3K9me1", "Heterochromatic / LSD1 co-regulated mark"),
        ("H3K9me2", "Constitutive heterochromatin / TE silencing mark"),
        ("H3K27me1", "Heterochromatin / replication-coupled mark"),
        ("GC_content_pct", "G-quadruplex / guanine oxidation propensity"),
        ("atac_pct", "Chromatin accessibility (ATAC-seq)"),
        ("CG_pct", "CpG methylation / deamination substrate"),
    ]
    mon_rows = []
    for feat, role in features:
        sub = df_mon[[feat, "snv_per_kb", "indel_per_kb", "mut_per_kb", "CDS length"]].dropna()
        r_snv, p_snv = stats.spearmanr(sub[feat], sub["snv_per_kb"])
        r_ind, p_ind = stats.spearmanr(sub[feat], sub["indel_per_kb"])
        r_mut, p_mut = stats.spearmanr(sub[feat], sub["mut_per_kb"])
        q25, q75 = sub[feat].quantile(0.25), sub[feat].quantile(0.75)
        lo = sub[sub[feat] <= q25]
        hi = sub[sub[feat] >= q75]
        mon_rows.append({
            "chromatin_feature": feat,
            "biological_role": role,
            "n_loci": int(len(sub)),
            "spearman_rho_SNV_per_kb": float(r_snv),
            "p_SNV": float(p_snv),
            "spearman_rho_InDel_per_kb": float(r_ind),
            "p_InDel": float(p_ind),
            "spearman_rho_TotalMut_per_kb": float(r_mut),
            "p_TotalMut": float(p_mut),
            "Q4_over_Q1_SNV_ratio": float(hi["snv_per_kb"].mean() / max(1e-9, lo["snv_per_kb"].mean())),
            "Q4_over_Q1_InDel_ratio": float(hi["indel_per_kb"].mean() / max(1e-9, lo["indel_per_kb"].mean())),
        })
    df_mon_res = pd.DataFrame(mon_rows)
    df_mon_res.to_csv(os.path.join(DATA_DIR, "m9_monroe_chromatin_lsd1_g4_mutation_audit.csv"), index=False)
    print(df_mon_res[[
        "chromatin_feature", "spearman_rho_SNV_per_kb", "spearman_rho_InDel_per_kb",
        "Q4_over_Q1_SNV_ratio", "Q4_over_Q1_InDel_ratio"
    ]].to_string(index=False))

    # Empirical 80%-power Minimum Detectable Effect (MDE = 2.8 * HC3 SE per 1 SD of |B|, converted to % shift)
    se_at_mid = float(df_at_reg[(df_at_reg["cohort"] == "Arabidopsis_MidLat_45_55N") & (df_at_reg["outcome"] == "singleton_ins")]["M2_full_SE"].iloc[0])
    se_at_full = float(df_at_reg[(df_at_reg["cohort"] == "Arabidopsis_Full_plus_LonRelictAmericas") & (df_at_reg["outcome"] == "singleton_ins")]["M2_full_SE"].iloc[0])
    se_th_glob = float(df_th_reg[(df_th_reg["cohort"] == "Thlaspi_Global_All") & (df_th_reg["predictor"] == "B_tot_uT") & (df_th_reg["outcome"] == "singleton_tips")]["M2_full_SE"].iloc[0])
    mde_at_mid_pct = float((np.exp(2.8 * se_at_mid) - 1.0) * 100.0)
    mde_at_full_pct = float((np.exp(2.8 * se_at_full) - 1.0) * 100.0)
    mde_th_glob_pct = float((np.exp(2.8 * se_th_glob) - 1.0) * 100.0)
    print(
        f"\n[Power / MDE Audit (80% power, alpha=0.05, per 1 SD |B|)]:\n"
        f"  Arabidopsis Mid-Lat 45-55N (singleton_ins): MDE = {mde_at_mid_pct:.1f}% (SE={se_at_mid:.3f})\n"
        f"  Arabidopsis Full + Lon/Relict/Am:           MDE = {mde_at_full_pct:.1f}% (SE={se_at_full:.3f})\n"
        f"  Thlaspi Global (singleton_tips):            MDE = {mde_th_glob_pct:.1f}% (SE={se_th_glob:.3f})"
    )

    summ_2b = {
        "wall_seconds": round(time.time() - t0, 2),
        "arabidopsis_n": int(len(df_at)),
        "arabidopsis_midlat_n": int(len(df_at_band)),
        "arabidopsis_native_europe_n": int(len(df_at_eur)),
        "thlaspi_n": int(len(df_th)),
        "thlaspi_south_n": int((df_th["Latitude"] < 0).sum()),
        "mde_80pct_arabidopsis_midlat_pct": mde_at_mid_pct,
        "mde_80pct_arabidopsis_full_ctrl_pct": mde_at_full_pct,
        "mde_80pct_thlaspi_global_pct": mde_th_glob_pct,
        "nanoseq_uvb_snvs": int(df_ns.loc[df_ns["sample"] == "UVB_1", "nuclear_duplex_SNVs"].iloc[0]),
        "nanoseq_uvb_ct_pct": float(df_ns.loc[df_ns["sample"] == "UVB_1", "CT_dipyrimidine_frac_pct"].iloc[0]),
        "nanoseq_uvb_vstrict_snvs": int(df_ns.loc[df_ns["sample"] == "UVB_1", "vstrict_duplex3_SNVs"].iloc[0]),
        "nanoseq_uvb_vstrict_ct_pct": float(df_ns.loc[df_ns["sample"] == "UVB_1", "vstrict_duplex3_CT_frac_pct"].iloc[0]),
        "nanoseq_uvc_snvs": int(df_ns.loc[df_ns["sample"] == "UVC_01", "nuclear_duplex_SNVs"].iloc[0]),
        "nanoseq_uvc_ct_pct": float(df_ns.loc[df_ns["sample"] == "UVC_01", "CT_dipyrimidine_frac_pct"].iloc[0]),
        "monroe_n_loci": int(len(df_mon)),
    }
    with open(os.path.join(DATA_DIR, "stage2b_genomics_summary.json"), "w") as f:
        json.dump(summ_2b, f, indent=2)
    print("\nCompleted Stage 2B in", round(time.time() - t0, 2), "s")


if __name__ == "__main__":
    main()
