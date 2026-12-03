#!/usr/bin/env python3
"""
Stage 2 Publication Figures (fig3 & fig4, PNG + SVG pairs) for:
  - Figure 3: Multi-Nucleus Overhauser Bath Architecture Selection Principle,
    Exact 2-Nucleus Benchmarks, G-Quadruplex Distance-Lifetime Map, and
    Mammalian Chromatin LSD1 Superoxide Kill-Switch.
  - Figure 4: Open-Data Empirical Terrestrial Genomics Audit across Wild
    Arabidopsis thaliana (TEPID + 1001G + WorldClim2 + IGRF-14), Wild
    Thlaspi arvense (3 continents), NanoSeq UV-B/UV-C Somatic Spectra, and
    Monroe et al. (2022) Chromatin-State Mutation Stratification.

Saves strictly under:
  ./assets/
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
ASSETS_DIR = os.path.join(REPO_ROOT, "assets")
os.makedirs(ASSETS_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
})


def make_fig3():
    df_m3 = pd.read_csv(os.path.join(DATA_DIR, "m3_exact_2nucleus_ciss_benchmark.csv"))
    df_m4b = pd.read_csv(os.path.join(DATA_DIR, "m4b_bath_architecture_and_distance_rescue.csv"))
    df_m5a = pd.read_csv(os.path.join(DATA_DIR, "m5a_gquadruplex_ciss_bath_map.csv"))
    df_m5b = pd.read_csv(os.path.join(DATA_DIR, "m5b_lsd1_superoxide_vs_organic_chromatin.csv"))

    fig = plt.figure(figsize=(14.0, 10.2), dpi=300)
    gs = gridspec.GridSpec(2, 2, hspace=0.40, wspace=0.30, left=0.07, right=0.96, top=0.92, bottom=0.08)
    fig.suptitle(
        "Multi-Nucleus Overhauser Bath Architecture, G-Quadruplex & Chromatin LSD1 Open-Quantum Selection Principle (T = 310.15 K)",
        fontsize=11.8, fontweight="bold", y=0.97
    )

    # --- Panel A: Exact 2-Nucleus Sparse Liouvillian Benchmark (dim H = 36) ---
    axA = fig.add_subplot(gs[0, 0])
    ciss_models = [
        ("1N_FAD_N5_CISS60", "1N: FAD N5\n(2 us)"),
        ("2N_FAD_N5_N10_CISS60", "2N: FAD\nN5+N10 (2 us)"),
        ("2N_FAD_N5_Trp_N1_CISS60", "2N: FAD+Trp\nN5+N1 (2 us)"),
        ("2N_FAD_N5_G4_N2_CISS60", "2N: FAD+G4\nN5+N2 (5 us)"),
        ("2N_FAD_N5_G4_N2_CISS60_tau20us", "2N: FAD+G4\nN5+N2 (20 us)"),
    ]
    subA = df_m3.set_index("model").loc[[m[0] for m in ciss_models]]
    x = np.arange(len(ciss_models))
    w = 0.36
    b1 = axA.bar(x - w / 2, subA["rel_anisotropy_50uT_pct"], width=w, color="#4F44E1", edgecolor="#222222", linewidth=0.6, label="CISS Anisotropy (50 uT)")
    b2 = axA.bar(x + w / 2, subA["rel_polarity_flip_50uT_pct"], width=w, color="#009E73", edgecolor="#222222", linewidth=0.6, label="Full Polarity Flip (B -> -B)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axA.text(bar.get_x() + bar.get_width() / 2, h + 0.16, f"{h:.2f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axA.set_xticks(x)
    axA.set_xticklabels([m[1] for m in ciss_models], fontsize=8.0)
    axA.set_ylabel("Relative Reaction Yield Shift (%)")
    axA.set_ylim(0, 10.6)
    axA.set_title("A. Exact 2-Nucleus Liouvillian (dim H = 36, chi = 60 deg)", loc="left", pad=8)
    axA.legend(frameon=False, loc="upper right")
    axA.text(0.02, 0.90, "Non-CISS (chi=0) baseline:\n<=0.019% aniso, 0.000% flip", transform=axA.transAxes,
             fontsize=7.6, color="#555555", bbox=dict(boxstyle="round,pad=0.3", fc="#F5F5F7", ec="#CCCCCC"))

    # --- Panel B: Multi-Nucleus Overhauser Bath Architecture Selection Principle (N = 256, 128 pairs) ---
    axB = fig.add_subplot(gs[0, 1])
    arch_styles = [
        ("RefProbe_OneSite_r2.5nm", "Reference-Probe (sigma2=0, r=2.5 nm, 5 us)", "#4F44E1", "o", "-"),
        ("RefProbe_OneSite_r1.9nm", "Reference-Probe (sigma2=0, r=1.9 nm, 2 us)", "#0072B2", "s", "--"),
        ("Asym_G4_r2.5nm", "Asymmetric G4 (sigma2=0.33*sigma1, r=2.5 nm)", "#E69F00", "^", "-."),
        ("TwoSite_Iso_r2.5nm", "Two-Site Isotropic (sigma2=sigma1, r=2.5 nm)", "#D55E00", "D", ":"),
        ("TwoSite_Iso_r1.9nm", "Two-Site Isotropic (sigma2=sigma1, r=1.9 nm)", "#888888", "v", ":"),
    ]
    for arch, lbl, col, mk, ls in arch_styles:
        sub = df_m4b[df_m4b["architecture"] == arch].sort_values("sigma_1_mT")
        xv = sub["sigma_1_mT"].values
        yv = sub["abs_polarity_flip_pct"].values
        se = sub["polarity_flip_se_pct"].values
        axB.plot(xv, yv, label=lbl, color=col, marker=mk, linestyle=ls, linewidth=1.8, markersize=5.0)
        axB.fill_between(xv, np.maximum(0, yv - se), yv + se, color=col, alpha=0.14)
    axB.axvline(0.45, color="#B22222", linestyle="--", linewidth=1.1, alpha=0.8)
    axB.text(0.435, 3.05, "Flavin 1H bath\n(0.45 mT = 12.6 MHz)", fontsize=7.6, color="#B22222", ha="right", va="center",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#E8C0C0", alpha=0.92))
    axB.axhline(1.0, color="#333333", linestyle=":", linewidth=0.9, alpha=0.7)
    axB.text(0.76, 1.18, "1% viable floor", fontsize=7.4, color="#333333")
    axB.set_xlabel("Flavin Overhauser Bath Broadening sigma_1 (mT)")
    axB.set_ylabel("|Polarity Flip Yield Shift| (%, +/- 1 MC SE)")
    axB.set_xlim(-0.03, 1.05)
    axB.set_ylim(-0.2, 9.2)
    axB.set_title("B. Multi-Nucleus Bath Selection Principle (128 Antithetic Pairs)", loc="left", pad=8)
    axB.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95, loc="upper right", fontsize=7.3)

    # --- Panel C: Mammalian Chromatin LSD1/KDM1A Superoxide Kill-Switch ---
    axC = fig.add_subplot(gs[1, 0])
    s_o2 = df_m5b[(df_m5b["subchannel"] == "LSD1_FADH_O2_superoxide") & (df_m5b["chi_deg"] == 60.0)].sort_values("tau_rel_2_us")
    s_org = df_m5b[(df_m5b["subchannel"] == "LSD1_FAD_organic_chromatin") & (df_m5b["chi_deg"] == 60.0)].sort_values("tau_rel_2_us")
    axC.semilogx(s_o2["tau_rel_2_us"], s_o2["rel_polarity_flip_pct"], "o-", color="#D55E00", linewidth=2.0, markersize=6,
                 label="LSD1 [FADH* - O2*-] (sigma2=0, tau1=2 us)")
    axC.semilogx(s_org["tau_rel_2_us"], s_org["rel_polarity_flip_pct"], "s--", color="#009E73", linewidth=2.0, markersize=6,
                 label="LSD1 [FAD*- - organic] (sigma1=sigma2=0.45 mT)")
    axC.axvspan(0.0008, 0.015, color="#D55E00", alpha=0.12)
    axC.text(0.0011, 0.78, "Free aqueous O2*-\nspin-orbit kill zone\n(1-10 ns: <0.09%)", fontsize=7.8, color="#A83800", fontweight="bold")
    axC.axvline(0.71365, color="#4F44E1", linestyle="--", linewidth=1.2)
    axC.text(0.86, 0.78, "Larmor period\nT_L = 0.714 us", fontsize=7.8, color="#4F44E1", fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#C8C4F5", alpha=0.92))
    axC.axhline(0.1, color="#666666", linestyle=":", linewidth=0.9)
    axC.set_xlabel("Counter-Radical Spin Relaxation Time tau_rel,2 (us, log scale)")
    axC.set_ylabel("CISS Polarity Flip Yield Shift (%)")
    axC.set_xlim(0.0008, 15.0)
    axC.set_ylim(-0.03, 0.96)
    axC.set_title("C. Mammalian Chromatin LSD1: Superoxide Kill-Switch vs Organic Pair", loc="left", pad=8)
    axC.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", framealpha=0.95, loc="upper left", bbox_to_anchor=(0.01, 0.68), fontsize=7.5)

    # --- Panel D: G-Quadruplex [FAD*- - G(N2-H)*] Distance x Lifetime Map ---
    axD = fig.add_subplot(gs[1, 1])
    subD = df_m5a[df_m5a["chi_deg"] == 60.0].copy()
    piv = subD.pivot(index="r_nm", columns="tau_rel_us", values="SV_geo_pole_vs_saa_pct")
    im = axD.imshow(piv.values, aspect="auto", cmap="YlGnBu", vmin=0.0, vmax=max(0.50, piv.values.max() * 1.05))
    axD.set_yticks(np.arange(len(piv.index)))
    d_map = subD.groupby("r_nm")["D_MHz"].first().to_dict()
    axD.set_yticklabels([f"{r:.1f} nm\n({d_map[r]:.1f} MHz)" for r in piv.index], fontsize=8.0)
    axD.set_xticks(np.arange(len(piv.columns)))
    axD.set_xticklabels([f"{t:g} us" for t in piv.columns], fontsize=8.3)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            val = piv.values[i, j]
            txt_col = "white" if val > 0.28 else "#111111"
            axD.text(j, i, f"{val:.2f}%", ha="center", va="center", color=txt_col, fontsize=8.4, fontweight="bold")
    cbar = fig.colorbar(im, ax=axD, fraction=0.046, pad=0.04)
    cbar.set_label("SV / Indel / TE Pole-vs-SAA Shift (%)", fontsize=8.5)
    axD.set_xlabel("G-Quadruplex G(N2-H)* Spin Coherence Lifetime tau_rel")
    axD.set_ylabel("Inter-Radical Separation r (|D|)")
    axD.set_title("D. G-Quadruplex [FAD*- - G(N2-H)*] Two-Site Bath Map (r < 4.39 nm)", loc="left", pad=8)

    for ext in ("png", "svg"):
        fig.savefig(os.path.join(ASSETS_DIR, f"fig3_multinucleus_bath_g4_lsd1_selection_principle.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved fig3_multinucleus_bath_g4_lsd1_selection_principle.{png,svg}")


def make_fig4():
    df_at = pd.read_csv(os.path.join(DATA_DIR, "m6_arabidopsis_accession_geomagnetic_table.csv"))
    df_at_reg = pd.read_csv(os.path.join(DATA_DIR, "m6_arabidopsis_1001g_tepid_geomagnetic_audit.csv"))
    df_th_reg = pd.read_csv(os.path.join(DATA_DIR, "m7_thlaspi_arvense_geomagnetic_audit.csv"))
    df_ns = pd.read_csv(os.path.join(DATA_DIR, "m8_arabidopsis_nanoseq_uvb_uvc_spectrum.csv"))
    df_mon = pd.read_csv(os.path.join(DATA_DIR, "m9_monroe_chromatin_lsd1_g4_mutation_audit.csv"))

    fig = plt.figure(figsize=(14.6, 10.6), dpi=300)
    gs = gridspec.GridSpec(2, 2, hspace=0.44, wspace=0.36, left=0.07, right=0.96, top=0.92, bottom=0.08)
    fig.suptitle(
        "Open-Data Terrestrial Genomics Audit — Biogeographic Confounding, Somatic UV-B/UV-C Spectra & Gene-Level Chromatin Bias",
        fontsize=11.8, fontweight="bold", y=0.97
    )

    # --- Panel A: Wild Arabidopsis Biogeographic Confounder Mirage (N = 191) ---
    axA = fig.add_subplot(gs[0, 0])
    strata = [
        ("Native_Europe_nonRelict", "Native Europe (n=157)", "#009E73", "o", 30, 0.72),
        ("Asia_nonRelict", "Asia non-relict (n=15)", "#E69F00", "D", 44, 0.88),
        ("Americas_nonRelict", "Americas bottleneck (n=16)", "#0072B2", "s", 46, 0.88),
        ("Relict", "Divergent Relicts (n=3)", "#D55E00", "^", 85, 0.95),
    ]
    for st_key, lbl, col, mk, sz, alp in strata:
        sub = df_at[df_at["geo_stratum"] == st_key]
        axA.scatter(sub["B_tot_uT"], np.log1p(sub["singleton_ins"]), c=col, marker=mk, s=sz, alpha=alp,
                    edgecolors="#222222", linewidths=0.45, label=lbl)
    xg = np.linspace(df_at["B_tot_uT"].min(), df_at["B_tot_uT"].max(), 80)
    p_glob = np.polyfit(df_at["B_tot_uT"], np.log1p(df_at["singleton_ins"]), 1)
    axA.plot(xg, np.polyval(p_glob, xg), "--", color="#B22222", linewidth=1.6, label="Naive global trend (confounded)")
    eur = df_at[df_at["geo_stratum"] == "Native_Europe_nonRelict"]
    xe = np.linspace(eur["B_tot_uT"].min(), eur["B_tot_uT"].max(), 50)
    p_eur = np.polyfit(eur["B_tot_uT"], np.log1p(eur["singleton_ins"]), 1)
    axA.plot(xe, np.polyval(p_eur, xe), "-", color="#111111", linewidth=1.8, label="Native Europe only (null)")
    axA.annotate("Relicts: low |B| (~41 uT),\nhigh Col-0 divergence (mean 171)", xy=(41.0, np.log1p(170)), xytext=(32.8, 5.48),
                 fontsize=7.6, color="#A83800", arrowprops=dict(arrowstyle="->", color="#A83800", lw=0.9))
    axA.annotate("Americas: high |B| (~53 uT),\nCol-0 bottleneck (mean 17)", xy=(53.8, np.log1p(17)), xytext=(47.5, 1.35),
                 fontsize=7.6, color="#005588", arrowprops=dict(arrowstyle="->", color="#005588", lw=0.9))
    axA.set_xlabel("Exact IGRF-14 Geomagnetic Intensity |B| (uT)")
    axA.set_ylabel("log(1 + Private Singleton TE Insertions)")
    axA.set_xlim(31.5, 60.0)
    axA.set_ylim(0.9, 6.2)
    axA.set_title("A. Arabidopsis 1001G/TEPID: Demographic Mirage vs Native Null", loc="left", pad=8)
    axA.legend(frameon=False, loc="lower left", fontsize=7.2, ncol=1)

    # --- Panel B: Cross-Species Forest Plot (Arabidopsis + Thlaspi Sensitivity Battery) ---
    axB = fig.add_subplot(gs[0, 1])
    rows_f = []
    def grab(df, coh, out, pred, lbl, col):
        r = df[(df["cohort"] == coh) & (df["outcome"] == out) & (df["predictor"] == pred)].iloc[0]
        rows_f.append((lbl, r["M2_full_beta"], r["M2_full_SE"], r["M2_full_p_HC3"], col))

    grab(df_at_reg, "Arabidopsis_TEPID_1001G", "singleton_ins", "B_tot_uT", "At: Naive Full M2 (Singleton Ins)", "#D55E00")
    grab(df_at_reg, "Arabidopsis_MidLat_45_55N", "singleton_ins", "B_tot_uT", "At: Mid-Lat 45-55N (N=134)", "#0072B2")
    grab(df_at_reg, "Arabidopsis_Full_plus_LonRelictAmericas", "singleton_ins", "B_tot_uT", "At: Full + Lon/Relict/Am", "#0072B2")
    grab(df_at_reg, "Arabidopsis_NativeEurope_nonRelict", "rare_ins", "B_tot_uT", "At: Native Europe Rare Ins", "#0072B2")
    grab(df_at_reg, "Arabidopsis_TEPID_1001G", "common_ins", "B_tot_uT", "At: Common TE Control", "#777777")
    grab(df_th_reg, "Thlaspi_Global_All", "singleton_tips", "B_tot_uT", "Ta: Global Singleton TIPs (N=278)", "#009E73")
    grab(df_th_reg, "Thlaspi_Global_All", "retro_singleton", "B_tot_uT", "Ta: Retrotransposon Singletons", "#009E73")
    grab(df_th_reg, "Thlaspi_Global_All", "dna_singleton", "B_tot_uT", "Ta: DNA-TE Singletons", "#009E73")

    yp = np.arange(len(rows_f))[::-1]
    # Common-scale CISS-Opt model bound per 1 SD |B| (1.49-2.61 uT -> +/-0.006 log-units, i.e. <=0.6%)
    axB.axvspan(-0.006, 0.006, color="#4F44E1", alpha=0.35, label="Matched-scale CISS bound (<=0.6% / 1 SD |B|)")
    axB.axvline(0.0, color="#222222", linestyle="--", linewidth=0.9)
    for y_i, (lbl, beta, se, pv, col) in zip(yp, rows_f):
        axB.errorbar(beta, y_i, xerr=1.96 * se, fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3.5, markersize=6)
        p_txt = f"p={pv:.1e}" if pv < 0.001 else f"p={pv:.2f}"
        axB.text(0.74, y_i, p_txt, va="center", ha="left", fontsize=7.8, color="#222222")
    axB.set_yticks(yp)
    axB.set_yticklabels([r[0] for r in rows_f], fontsize=8.0)
    axB.set_xlabel("Partial Slope beta (log-count per 1 SD |B|, +/- 95% HC3 CI)")
    axB.set_xlim(-0.88, 1.06)
    axB.set_ylim(-1.25, 7.65)
    axB.set_title("B. Cross-Species Partial Regression Audit (Matched 1 SD |B| Scale)", loc="left", pad=8)
    axB.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", loc="lower left", fontsize=7.3)

    # --- Panel C: Direct De Novo Somatic NanoSeq UV-B vs UV-C Spectrum ---
    axC = fig.add_subplot(gs[1, 0])
    classes = ["C>T\n(Canonical)", "C>A\n(Canonical)", "T>A", "T>C", "T>G", "C>G", "Indel / SNV\n(x100%)"]
    cols_ns = ["CT_dipyrimidine_frac_pct", "CA_oxidative_frac_pct", "TA_frac_pct", "TC_frac_pct", "TG_frac_pct", "CG_frac_pct"]
    uvb = df_ns[df_ns["sample"] == "UVB_1"].iloc[0]
    uvc = df_ns[df_ns["sample"] == "UVC_01"].iloc[0]
    v_uvb = [uvb[c] for c in cols_ns] + [uvb["indel_to_snv_ratio"] * 100.0]
    v_uvc = [uvc[c] for c in cols_ns] + [uvc["indel_to_snv_ratio"] * 100.0]
    xC = np.arange(len(classes))
    wC = 0.36
    b_uvb = axC.bar(xC - wC / 2, v_uvb, width=wC, color="#4F44E1", edgecolor="#222222", linewidth=0.6,
                    label=f"Solar-band UV-B (n={int(uvb['nuclear_duplex_SNVs'])} SNVs, {int(uvb['nuclear_duplex_DEL'])} DEL)")
    b_uvc = axC.bar(xC + wC / 2, v_uvc, width=wC, color="#E69F00", edgecolor="#222222", linewidth=0.6,
                    label=f"UV-C control (n={int(uvc['nuclear_duplex_SNVs'])} SNVs, {int(uvc['nuclear_duplex_INS']+uvc['nuclear_duplex_DEL'])} Indels)")
    for i, bar in enumerate(b_uvb):
        if i in (0, 1, 6):
            axC.text(bar.get_x() + bar.get_width() / 2 - 0.04, bar.get_height() + 1.4, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#4F44E1")
    for i, bar in enumerate(b_uvc):
        if i in (0, 1, 6):
            axC.text(bar.get_x() + bar.get_width() / 2 + 0.06, bar.get_height() + 1.4, f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#B37400")
    axC.set_xticks(xC)
    axC.set_xticklabels(classes, fontsize=8.0)
    axC.set_ylabel("Share of Somatic Nuclear Duplex Mutations (%)")
    axC.set_ylim(0, 74)
    axC.set_title("C. Arabidopsis NanoSeq Somatic UV-B vs UV-C Spectrum (Meyer 2025)", loc="left", pad=8)
    axC.legend(frameon=False, loc="upper right", fontsize=7.6)

    # --- Panel D: Baseline Gene-Level Chromatin Associations (Monroe 2022, N=27,206) ---
    axD = fig.add_subplot(gs[1, 1])
    keep_feats = ["H3K4me1", "H3K4me2", "H3K4me3", "GC_content_pct", "H3K27me1", "H3K9me2", "H3K9me1"]
    lbl_map = {
        "H3K4me1": "H3K4me1\n(Gene body)",
        "H3K4me2": "H3K4me2\n(Gene body)",
        "H3K4me3": "H3K4me3\n(Promoter)",
        "GC_content_pct": "GC%\n(Coding)",
        "H3K27me1": "H3K27me1\n(Heteroch.)",
        "H3K9me2": "H3K9me2\n(TE silenc.)",
        "H3K9me1": "H3K9me1\n(Heteroch.)",
    }
    subD = df_mon.set_index("chromatin_feature").loc[keep_feats]
    xD = np.arange(len(keep_feats))
    wD = 0.36
    bD1 = axD.bar(xD - wD / 2, subD["Q4_over_Q1_SNV_ratio"], width=wD, color="#0072B2", edgecolor="#222222", linewidth=0.6, label="Mean Per-Gene SNV/kb (Q4 / Q1)")
    bD2 = axD.bar(xD + wD / 2, subD["Q4_over_Q1_InDel_ratio"], width=wD, color="#D55E00", edgecolor="#222222", linewidth=0.6, label="Mean Per-Gene InDel/kb (Q4 / Q1)")
    axD.axhline(1.0, color="#222222", linestyle="--", linewidth=1.0)
    for bar in bD1:
        h = bar.get_height()
        axD.text(bar.get_x() + bar.get_width() / 2 - 0.05, h + 0.04, f"{h:.2f}x", ha="center", va="bottom", fontsize=6.7, color="#005588", fontweight="bold")
    for bar in bD2:
        h = bar.get_height()
        axD.text(bar.get_x() + bar.get_width() / 2 + 0.05, h + 0.04, f"{h:.2f}x", ha="center", va="bottom", fontsize=6.7, color="#A83800", fontweight="bold")
    axD.set_xticks(xD)
    axD.set_xticklabels([lbl_map[k] for k in keep_feats], fontsize=7.7)
    axD.set_ylabel("Mean Per-Gene CDS-Norm. Count Ratio (Q4 / Q1)")
    axD.set_ylim(0, 2.38)
    axD.set_title("D. Baseline Gene-Level Chromatin Associations (Monroe 2022, N=27,206)", loc="left", pad=8)
    axD.legend(frameon=False, loc="upper left", fontsize=7.6)

    for ext in ("png", "svg"):
        fig.savefig(os.path.join(ASSETS_DIR, f"fig4_open_data_terrestrial_genomics_audit.{ext}"), dpi=300)
    plt.close(fig)
    print("Saved fig4_open_data_terrestrial_genomics_audit.{png,svg}")


if __name__ == "__main__":
    make_fig3()
    make_fig4()
