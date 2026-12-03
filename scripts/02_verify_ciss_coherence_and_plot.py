#!/usr/bin/env python3
"""
Verification of CISS coherence vs. spin polarization, isotropic-tumbling
cancellation of odd-parity polarity inversion, and generation of publication-grade
figures (.png + .svg) for earth_surface_quantum_dna/.
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

# Import solver to run exact isotropic tumbling check
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
eng = import_module("01_ciss_gksl_astrodynamic_engine")

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(OUT_DIR, "data")
ASSETS_DIR = os.path.join(OUT_DIR, "assets")

# -----------------------------------------------------------------------------
# 1. Verify CISS Coherence vs. Incoherent Spin Polarization (Smith et al. 2025)
#    and Isotropic Tumbling Odd-Parity Cancellation Theorem
# -----------------------------------------------------------------------------
df_zeno = pd.read_csv(os.path.join(DATA_DIR, "m1_ciss_zeno_parameter_sweep.csv"))
print("=== Verification 1: CISS Coherent vs. Incoherent Spin-Polarization Separation (chi=60 deg) ===")
sub60 = df_zeno[df_zeno["chi_deg"] == 60.0][
    ["k_b_per_us", "ciss_coherent", "mean_phi_b", "rel_anisotropy_pct", "rel_polarity_flip_pct", "rel_dPhi_dB_per_uT_pct"]
]
print(sub60.to_string(index=False))

# Isotropic spherical average check at +50 uT vs -50 uT for CISS-Opt
H_ref = eng.build_internal_hamiltonian(r_nm=1.90, beta_hf_deg=35.0, include_dipolar=True)
sol_opt = eng.CISSGKSLSolver(H_ref, k_b_per_us=50.0, k_f_per_us=0.5, tau_rel_us=5.0, chi_rad=np.pi / 3.0)
cos_t, w_t = np.polynomial.legendre.leggauss(17)
thetas = np.arccos(cos_t)
phis = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
avg_plus = 0.0
avg_minus = 0.0
for i, th in enumerate(thetas):
    for ph in phis:
        p_p, _, _ = sol_opt.solve_yield(50.0, th, ph)
        p_m, _, _ = sol_opt.solve_yield(50.0, np.pi - th, ph + np.pi)
        avg_plus += 0.5 * w_t[i] * (1.0 / len(phis)) * p_p
        avg_minus += 0.5 * w_t[i] * (1.0 / len(phis)) * p_m
iso_diff = avg_plus - avg_minus
print(
    f"\n=== Verification 2: Isotropic Tumbling Cancellation at +50 vs -50 uT (CISS-Opt) ===\n"
    f"  <Phi(+50 uT)>_iso = {avg_plus:.12f}, <Phi(-50 uT)>_iso = {avg_minus:.12f}, diff = {iso_diff:.3e}"
)

# Check partial alignment (orientational order parameter S_align = <cos(alpha)>):
# In a partially aligned membrane/chromatin/phototropic layer with order parameter f_align in [0, 1],
# the net polarity-inversion signal scales linearly with f_align: Delta_Phi^-(f_align) = f_align * Delta_Phi^-(1).
# Compute critical minimum alignment fraction f_align_crit needed to keep SV shift >= 1% (testable):
df_phase = pd.read_csv(os.path.join(DATA_DIR, "m2_earth_surface_phase_boundary_audit.csv"))
r7_sv_pct = float(df_phase.loc[df_phase["regime_id"] == "R7_CISS_Polarity_Inversion_Plus50_vs_Minus50", "rel_dmu_SV_Indel_TE_ciss_opt_pct"].iloc[0])
f_align_crit_1pct = 1.0 / r7_sv_pct
print(f"  Partial alignment threshold for >=1% SV polarity-flip signal: f_align >= {f_align_crit_1pct:.4f} ({100*f_align_crit_1pct:.2f}% net alignment)")

# Save verification checks into summary JSON
sum_path = os.path.join(DATA_DIR, "earth_surface_audit_summary.json")
with open(sum_path, "r") as f:
    summary = json.load(f)
summary["iso_tumbling_polarity_flip_diff"] = float(iso_diff)
summary["min_alignment_fraction_for_1pct_SV_polarity_signal"] = float(f_align_crit_1pct)
sub60_coh = sub60[(sub60["k_b_per_us"] == 50.0) & (sub60["ciss_coherent"] == True)].iloc[0]
sub60_inc = sub60[(sub60["k_b_per_us"] == 50.0) & (sub60["ciss_coherent"] == False)].iloc[0]
summary["ciss_coh_vs_incoh_kb50_anisotropy_pct"] = {
    "coherent": float(sub60_coh["rel_anisotropy_pct"]),
    "incoherent_pol_only": float(sub60_inc["rel_anisotropy_pct"]),
}
summary["ciss_coh_vs_incoh_kb50_polarity_pct"] = {
    "coherent": float(sub60_coh["rel_polarity_flip_pct"]),
    "incoherent_pol_only": float(sub60_inc["rel_polarity_flip_pct"]),
}
with open(sum_path, "w") as f:
    json.dump(summary, f, indent=2)

# -----------------------------------------------------------------------------
# 2. Load Saved Data Tables for Plotting
# -----------------------------------------------------------------------------
df_dist = pd.read_csv(os.path.join(DATA_DIR, "m1_dipolar_corridor_and_ciss_parity.csv"))
df_rel = pd.read_csv(os.path.join(DATA_DIR, "m1_relaxation_killswitch_audit.csv"))
df_col = pd.read_csv(os.path.join(DATA_DIR, "m1_noncollinear_ciss_verification.csv"))
df_sweep = pd.read_csv(os.path.join(DATA_DIR, "m1_signed_field_sweep.csv"))
df_ts = pd.read_csv(os.path.join(DATA_DIR, "m2_omni2_2021_2024_quantum_yield_timeseries.csv"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

# =============================================================================
# FIGURE 1: Open-Quantum CISS-GKSL Spin Dynamics, Kill-Switches & Parity Breaking
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.6), dpi=220)
fig.subplots_adjust(hspace=0.34, wspace=0.28, top=0.92, bottom=0.08, left=0.07, right=0.97)
fig.suptitle("Open-Quantum CISS–GKSL Radical-Pair Boundaries & Chiral Polarity Symmetry Breaking (T = 310.15 K)", fontsize=12.5, fontweight="bold")

# Panel A: Dipolar corridor (0.394 - 4.39 nm)
ax = axes[0, 0]
ax.axvspan(0.35, 1.0, color="#FADBD8", alpha=0.55, label="Dipolar lock (<1.0 nm)")
ax.axvspan(1.0, 4.39, color="#D4EFDF", alpha=0.45, label="Viable corridor (1.0–4.39 nm)")
ax.plot(df_dist["r_nm"], 100 * df_dist["ciss_zeno_anisotropy_50uT"], "o-", color="#4F44E1", lw=2.2, ms=6, label="CISS–Zeno ΔΦ_tot (50 µT)")
ax.plot(df_dist["r_nm"], 100 * df_dist["ciss_zeno_odd_parity_50uT"], "s--", color="#D35400", lw=1.8, ms=5.5, label="CISS odd-parity max|ΔΦ⁻|")
ax.plot(df_dist["r_nm"], 100 * df_dist["baseline_anisotropy_50uT"], "^:", color="#566573", lw=1.8, ms=5.5, label="Baseline RPM ΔΦ_tot (χ=0)")
ax.set_yscale("log")
ax.set_xlim(0.35, 4.55)
ax.set_ylim(1e-7, 40)
ax.set_xlabel("Inter-radical separation r₁₂ (nm)")
ax.set_ylabel("Directional / parity yield shift (%)")
ax.set_title("A. Spatial Corridor: Dipolar Lock vs. CISS–Zeno Amplification")
ax.legend(loc="lower right", fontsize=8, framealpha=0.92)
ax.annotate("r = 1.90 nm\n|D| = 11.4 MHz", xy=(1.90, 6.89), xytext=(2.18, 0.018),
            arrowprops=dict(arrowstyle="->", color="#4F44E1", lw=1.2), fontsize=8.2, color="#2C3E50")

# Panel B: Spin-relaxation kill-switch (10 ps -> 10 us)
ax = axes[0, 1]
ax.axvline(0.71365, color="#C0392B", ls="--", lw=1.6, label="Larmor period T_L = 713.7 ns (50 µT)")
ax.plot(df_rel["tau_rel_us"], df_rel["ciss_zeno_anisotropy_pct"], "o-", color="#4F44E1", lw=2.2, ms=6, label="CISS–Zeno anisotropy (%)")
ax.plot(df_rel["tau_rel_us"], df_rel["ciss_zeno_polarity_flip_pct"], "s--", color="#D35400", lw=1.8, ms=5, label="CISS polarity-flip (%)")
ax.plot(df_rel["tau_rel_us"], df_rel["base_anisotropy_pct"], "^:", color="#566573", lw=1.8, ms=5.5, label="Baseline RPM anisotropy (%)")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(5e-6, 20)
ax.set_ylim(1e-10, 45)
ax.set_xlabel("Spin-coherence / relaxation time τ_rel (µs)")
ax.set_ylabel("Relative yield modulation (%)")
ax.set_title("B. Spin-Relaxation Kill-Switch: [4Fe–4S] vs. Organic Flavin/G4")
ax.legend(loc="lower right", fontsize=8, framealpha=0.94)
ax.annotate("[4Fe–4S]\n(10 ps: DEAD)", xy=(1e-5, 4.3e-10), xytext=(1.5e-5, 3e-5),
            arrowprops=dict(arrowstyle="->", color="#7F8C8D", lw=1.1), fontsize=8, color="#566573")
ax.annotate("Flavin / G4\n(1–10 µs: 6.9–12.2%)", xy=(1.8, 9.14), xytext=(2.2e-3, 5.5),
            arrowprops=dict(arrowstyle="->", color="#4F44E1", lw=1.1), fontsize=8, color="#4F44E1")

# Panel C: Signed field sweep (-80 uT to +80 uT) showing chiral parity breaking
ax = axes[1, 0]
ax.axvline(0.0, color="#7F8C8D", ls=":", lw=1.2)
ax.axvline(50.0, color="#27AE60", ls="--", lw=1.1, alpha=0.75)
ax.axvline(-50.0, color="#C0392B", ls="--", lw=1.1, alpha=0.75)
# Plot normalized to Phi(0) for clean visual comparison
p0_b = float(df_sweep.loc[np.isclose(df_sweep["B_signed_uT"], 0.0), "Phi_base_oriented"].iloc[0])
p0_cz = float(df_sweep.loc[np.isclose(df_sweep["B_signed_uT"], 0.0), "Phi_ciss_zeno_oriented"].iloc[0])
p0_op = float(df_sweep.loc[np.isclose(df_sweep["B_signed_uT"], 0.0), "Phi_ciss_opt_oriented"].iloc[0])
ax.plot(df_sweep["B_signed_uT"], 100 * (df_sweep["Phi_base_oriented"] - p0_b) / p0_b, "^:", color="#566573", lw=1.8, ms=4.5, label="Baseline RPM (χ=0°): strictly even")
ax.plot(df_sweep["B_signed_uT"], 100 * (df_sweep["Phi_ciss_zeno_oriented"] - p0_cz) / p0_cz, "o-", color="#4F44E1", lw=2.0, ms=4.5, label="CISS–Zeno (χ=60°, 2 µs): −9.28% flip")
ax.plot(df_sweep["B_signed_uT"], 100 * (df_sweep["Phi_ciss_opt_oriented"] - p0_op) / p0_op, "s-", color="#D35400", lw=2.2, ms=4.5, label="CISS–Opt (χ=60°, 5 µs): −9.73% flip")
ax.set_xlim(-84, 84)
ax.set_ylim(-9.0, 11.5)
ax.set_xlabel("Signed local geomagnetic field B (µT, oriented θ = 55°)")
ax.set_ylabel("Repair yield shift vs. 0 µT (%)")
ax.set_title("C. Chiral Inversion Symmetry Breaking: B → −B Polarity Discriminator")
ax.legend(loc="upper right", fontsize=8, framealpha=0.94)
ax.text(-52, 8.6, "−50 µT\n(Flipped)", ha="right", fontsize=7.8, color="#C0392B")
ax.text(52, 2.2, "+50 µT\n(Normal)", ha="left", fontsize=7.8, color="#27AE60")

# Panel D: Non-collinear hyperfine-dipolar axis amplification
ax = axes[1, 1]
x_pos = np.arange(len(df_col))
w = 0.36
ax.bar(x_pos - w / 2, 100 * df_col["base_delta_tot"], width=w, color="#95A5A6", label="Baseline RPM ΔΦ_tot (%)")
ax.bar(x_pos + w / 2, 100 * df_col["ciss_delta_tot"], width=w, color="#4F44E1", label="CISS–Zeno ΔΦ_tot (%)")
ax.bar(x_pos + w / 2, 100 * df_col["ciss_max_asym"], width=w * 0.55, color="#E67E22", label="CISS odd-parity |ΔΦ⁻| (%)")
ax.set_xticks(x_pos)
ax.set_xticklabels([f"{b:.1f}°" if b % 1 else f"{int(b)}°" for b in df_col["beta_hf_deg"]])
ax.set_ylim(0, 9.8)
ax.set_xlabel("Hyperfine–dipolar non-collinearity angle β_hf")
ax.set_ylabel("50 µT yield anisotropy / parity (%)")
ax.set_title("D. Non-Collinear Internal Axes Enable 125–132× CISS–Zeno Gain")
for i, row in df_col.iterrows():
    ax.text(i + w / 2, 100 * row["ciss_delta_tot"] + 0.25, f"{row['ciss_enhancement_ratio']:.0f}×",
            ha="center", va="bottom", fontsize=8, fontweight="bold", color="#4F44E1")
ax.legend(loc="upper left", fontsize=8, framealpha=0.94)

fig1_png = os.path.join(ASSETS_DIR, "fig1_ciss_gksl_parity_and_killswitches.png")
fig1_svg = os.path.join(ASSETS_DIR, "fig1_ciss_gksl_parity_and_killswitches.svg")
fig.savefig(fig1_png, dpi=220)
fig.savefig(fig1_svg)
plt.close(fig)

# =============================================================================
# FIGURE 2: Real 2021-2024 OMNI2 Forcing, 24-h Circadian/PHR ODE & Phase Boundaries
# =============================================================================
fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.0), dpi=220)
fig.subplots_adjust(hspace=0.38, wspace=0.25, top=0.91, bottom=0.08, left=0.11, right=0.97)
fig.suptitle("Earth-Surface Astrodynamic Time-Flow Forcing (OMNI2 2021–2024) & Quantitative Non-Coding Phase Boundaries", fontsize=12.4, fontweight="bold")

# Panel A: Real 2021-2024 OMNI2 daily geomagnetic storm & CISS-Opt repair yield time series
ax = axes[0, 0]
t_yr = df_ts["year"] + (df_ts["doy"] - 1.0) / 365.25
ax.plot(t_yr, df_ts["rel_dPhi_ciss_opt_pct"], color="#4F44E1", lw=1.0, label="CISS–Opt ΔΦ/Φ (fixed cell, %)")
ax.plot(t_yr, df_ts["rel_dPhi_base_pct"], color="#7F8C8D", lw=0.9, alpha=0.85, label="Baseline RPM ΔΦ/Φ (%)")
idx_pk = int(df_ts["rel_dPhi_ciss_opt_pct"].idxmax())
ax.scatter([t_yr.iloc[idx_pk]], [df_ts["rel_dPhi_ciss_opt_pct"].iloc[idx_pk]], color="#C0392B", s=45, zorder=5)
ax.annotate("May 2024 G5 Storm\n(−412 nT → +0.0685%)", xy=(t_yr.iloc[idx_pk], df_ts["rel_dPhi_ciss_opt_pct"].iloc[idx_pk]),
            xytext=(2022.15, 0.056), arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.2), fontsize=8.2, color="#C0392B")
ax.set_xlim(2021.0, 2025.05)
ax.set_ylim(-0.005, 0.080)
ax.set_xlabel("Year (NASA OMNI2 daily series, N = 1,461 days)")
ax.set_ylabel("Fixed-cell repair yield shift (%)")
ax.set_title("A. Real OMNI2 Forcing: Bartels (28.1 d) & Semiannual (182.6 d)")
ax.legend(loc="upper left", fontsize=8, framealpha=0.94)

# Panel B: 24-hour diurnal rotational UV + photolyase vs. human circadian XPA ODE
ax = axes[0, 1]
dt = 0.05
t_h = np.arange(int(round(24.0 / dt))) * dt
cos_z = np.maximum(0.0, np.cos(2 * np.pi * (t_h - 12.0) / 24.0))
R_uv = (cos_z ** 1.5) / np.mean(cos_z ** 1.5)

def run_ode(k_phr0, k_ner0, A_xpa, phi_xpa, phr_scale=1.0):
    U = 0.0
    U_day = np.zeros_like(t_h)
    for d in range(6):
        for i in range(len(t_h)):
            kt = k_phr0 * cos_z[i] * phr_scale + k_ner0 * (1.0 + A_xpa * np.cos(2 * np.pi * (t_h[i] - phi_xpa) / 24.0))
            U = U * np.exp(-kt * dt) + (R_uv[i] / kt) * (1.0 - np.exp(-kt * dt))
            if d == 5:
                U_day[i] = U
    return U_day

U_phr_plus = run_ode(1.2, 0.25, 0.50, 16.0, 1.0)
U_phr_minus = run_ode(1.2, 0.25, 0.50, 16.0, 1.0 - 0.0973)
U_hum_aligned = run_ode(0.0, 0.25, 0.60, 16.0, 1.0)
U_hum_misal = run_ode(0.0, 0.25, 0.60, 4.0, 1.0)

ax.fill_between(t_h, 0, R_uv * 0.45, color="#F9E79F", alpha=0.45, label="Solar UV flux (scaled)")
ax.plot(t_h, U_phr_plus, "-", color="#4F44E1", lw=2.1, label="Surface PHR+ (+50 µT)")
ax.plot(t_h, U_phr_minus, "--", color="#D35400", lw=2.0, label="Surface PHR+ (−50 µT CISS flip)")
ax.plot(t_h, U_hum_aligned, "-", color="#16A085", lw=1.8, label="Human epidermis (XPA peak 16 h)")
ax.plot(t_h, U_hum_misal, ":", color="#C0392B", lw=2.0, label="Human epidermis (XPA misaligned 04 h)")
ax.set_xlim(0, 24)
ax.set_xticks([0, 6, 12, 18, 24])
ax.set_xticklabels(["00:00", "06:00", "12:00", "18:00", "24:00"])
ax.set_ylim(0, max(U_hum_misal) * 1.15)
ax.set_xlabel("Local solar time (Earth 24.0 h rotational clock)")
ax.set_ylabel("Persistent DNA photolesion burden U(t) (a.u.)")
ax.set_title("B. Diurnal Photochemical–Circadian–Quantum Lesion Kinetics")
ax.legend(loc="upper left", fontsize=7.8, framealpha=0.94)

# Panel C: 8-Regime Earth-Surface Phase-Boundary Bar Chart (log scale, SNV vs SV/indel/TE)
ax = axes[1, 0]
short_labels = [
    "R1: Quiet Sq\n(50 nT)",
    "R2: OMNI2\n27d/6mo RMS",
    "R3: May 2024\nG5 (−412 nT)",
    "R4: Carrington\n(−2000 nT)",
    "R5: Diurnal\nSweep (60°)",
    "R6: Latitude\nSAA vs Pole",
    "R7: CISS Flip\n+50 / −50 µT",
    "R8: HMF\n50 vs 0 µT",
]
y_pos = np.arange(len(df_phase))
h = 0.38
colors_sv = ["#BDC3C7", "#BDC3C7", "#F5B041", "#F5B041", "#5DADE2", "#4F44E1", "#8E44AD", "#27AE60"]
ax.barh(y_pos + h / 2, df_phase["rel_dmu_SNV_ciss_opt_pct"], height=h, color="#ABB2B9", label="Linear SNV shift |Δμ/μ₀| (%)")
ax.barh(y_pos - h / 2, df_phase["rel_dmu_SV_Indel_TE_ciss_opt_pct"], height=h, color=colors_sv, label="Quadratic Indel/SV/Dup/TE shift (%)")
ax.axvline(1.0, color="#2C3E50", ls="--", lw=1.4, label="High-power duplex/MA gate (1%)")
ax.axvline(5.0, color="#1E8449", ls=":", lw=1.5, label="Strongly testable gate (5%)")
ax.set_xscale("log")
ax.set_xlim(3e-3, 60)
ax.set_yticks(y_pos)
ax.set_yticklabels(short_labels, fontsize=8.1)
ax.invert_yaxis()
ax.set_xlabel("Predicted non-coding mutational shift |Δμ / μ₀| (%)")
ax.set_title("C. Quantitative Earth-Surface Phase Boundary (R1–R8)")
ax.legend(loc="upper right", fontsize=7.6, framealpha=0.95)

# Panel D: Required mutation events per arm for 80% statistical power (alpha=0.01)
ax = axes[1, 1]
ax.axvspan(60, 5e4, color="#D4EFDF", alpha=0.45, label="Feasible lab duplex-seq / MA cohort (≤5×10⁴)")
ax.axvspan(5e4, 1e6, color="#FCF3CF", alpha=0.45, label="Large multi-clone / mega-cohort")
ax.axvspan(1e6, 4e10, color="#FADBD8", alpha=0.45, label="Undetectable in somatic/MA studies (>10⁶)")
ax.scatter(df_phase["req_events_80pct_SV"], y_pos, s=72, c=colors_sv, edgecolors="#1C2833", lw=0.9, zorder=5, label="Required SV/indel/TE events/arm")
ax.scatter(df_phase["req_events_80pct_SNV"], y_pos, s=44, marker="D", color="#566573", alpha=0.88, zorder=4, label="Required SNV events/arm")
for i, row in df_phase.iterrows():
    val = row["req_events_80pct_SV"]
    lbl = f"{val:,.0f}" if val < 1e5 else f"{val:.1e}"
    ax.text(val * 0.68, i, lbl, va="center", ha="right", fontsize=7.9, fontweight="bold", color="#1C2833")
ax.set_xscale("log")
ax.set_xlim(60, 4e10)
ax.set_yticks(y_pos)
ax.set_yticklabels([f"R{i+1}" for i in range(len(df_phase))], fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("Independent mutation events/arm for 80% power (α = 0.01)")
ax.set_title("D. Empirical Detectability Gate (Strict Classical Null Separation)")
ax.legend(loc="lower right", fontsize=7.5, framealpha=0.95)

fig2_png = os.path.join(ASSETS_DIR, "fig2_earth_surface_omni2_and_phase_boundaries.png")
fig2_svg = os.path.join(ASSETS_DIR, "fig2_earth_surface_omni2_and_phase_boundaries.svg")
fig.savefig(fig2_png, dpi=220)
fig.savefig(fig2_svg)
plt.close(fig)
print("\nSaved Figure 1 and Figure 2 (.png + .svg) cleanly.")
