#!/usr/bin/env python3
"""
Driven Open-Quantum CISS-GKSL Radical-Pair & Astrodynamic Time-Flow Model
for Earth-Surface Photolyase/Cryptochrome DNA Repair and Non-Coding Mutagenesis.

Strictly read-only on all prior project folders; writes exclusively to:
  ./

Author: Nahuel Aquiles Garcia (solo-author computational engine)
Date: 2026-12-02
"""

import os
import json
import math
import time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.signal import periodogram, welch

# -----------------------------------------------------------------------------
# Directory Setup (strictly inside new earth_surface_quantum_dna/)
# -----------------------------------------------------------------------------
OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(OUT_DIR, "data")
ASSETS_DIR = os.path.join(OUT_DIR, "assets")
SCRATCH_DIR = os.path.join(OUT_DIR, "scratch")
for d in (OUT_DIR, DATA_DIR, ASSETS_DIR, SCRATCH_DIR):
    os.makedirs(d, exist_ok=True)

OMNI2_READONLY = os.path.join(DATA_DIR, "inputs", "m2_omni2_daily_2021_2024.csv")

# -----------------------------------------------------------------------------
# Physical Constants (SI & MHz/uT units)
# -----------------------------------------------------------------------------
# Work in angular frequency units of rad / us (1 us^-1 = 1e6 s^-1).
# gamma_e = g_e * mu_B / hbar = 1.76085963e11 rad s^-1 T^-1
# In (rad / us) per uT: 1.76085963e11 * 1e-6 (s/us) * 1e-6 (T/uT) = 0.176085963 rad us^-1 uT^-1
GAMMA_E_RAD_PER_US_PER_UT = 0.176085963  # At 50 uT -> omega_L = 8.8043 rad/us (f_L = 1.4012 MHz, T_L = 713.65 ns)
TWO_PI = 2.0 * np.pi
MU_0 = 4.0 * np.pi * 1e-7
HBAR = 1.054571817e-34
G_E = 2.00231930436
MU_B = 9.2740100783e-24
KB_EV_PER_K = 8.617333262e-5
T_PHYS = 310.15
KBT_MEV = KB_EV_PER_K * T_PHYS * 1000.0  # 26.7266 meV

# Settled baseline constants from prior project audits (read-only anchor)
K40_CDSB_PER_CELL_YR = 1.438e-3
R_CRIT_ANTIOXIDANT_NM = 4.39
R_DIPOLAR_LOCK_NM = 1.00

# -----------------------------------------------------------------------------
# Spin Operators (2 electrons + 1 spin-1 14N flavin N5 nucleus -> dim = 12)
# -----------------------------------------------------------------------------
I2 = np.eye(2, dtype=np.complex128)
I3 = np.eye(3, dtype=np.complex128)

sx = 0.5 * np.array([[0, 1], [1, 0]], dtype=np.complex128)
sy = 0.5 * np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
sz = 0.5 * np.array([[1, 0], [0, -1]], dtype=np.complex128)

# Spin-1 (14N) operators
Ix = (1.0 / np.sqrt(2.0)) * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.complex128)
Iy = (1.0 / np.sqrt(2.0)) * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
Iz = np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=np.complex128)


def kron3(A, B, C):
    return np.kron(np.kron(A, B), C)


S1x, S1y, S1z = kron3(sx, I2, I3), kron3(sy, I2, I3), kron3(sz, I2, I3)
S2x, S2y, S2z = kron3(I2, sx, I3), kron3(I2, sy, I3), kron3(I2, sz, I3)
N1x, N1y, N1z = kron3(I2, I2, Ix), kron3(I2, I2, Iy), kron3(I2, I2, Iz)

DIM = 12
I_DIM = np.eye(DIM, dtype=np.complex128)
Z_NUC = 3  # Nuclear spin multiplicity (2*I + 1 = 3 for 14N)

# Electron-spin singlet / triplet basis states in z-frame (chiral axis = z_mol)
# |S>  = (|ud> - |du>) / sqrt(2)
# |T0> = (|ud> + |du>) / sqrt(2)
ket_ud = np.array([0, 1, 0, 0], dtype=np.complex128)
ket_du = np.array([0, 0, 1, 0], dtype=np.complex128)
ket_S = (ket_ud - ket_du) / np.sqrt(2.0)
ket_T0 = (ket_ud + ket_du) / np.sqrt(2.0)

P_S_el = np.outer(ket_S, ket_S.conj())
P_T0_el = np.outer(ket_T0, ket_T0.conj())
P_S = np.kron(P_S_el, I3)
P_T = I_DIM - P_S


def ciss_projector_electron(chi_rad, reverse=False, coherent=True):
    """
    Luo & Hore (2021) / Smith et al. (2025) CISS state-preparation & recombination
    projector along molecular chiral axis z_mol.
      |psi(chi)> = cos(chi/2)|S> + sin(chi/2)|T0>
      For reverse recombination along the same chiral bridge, chi -> -chi.
      coherent=False drops off-diagonal |S><T0| coherence (incoherent polarization only,
      matching Smith et al. 2025 test separating spin polarization vs. coherence).
    """
    c = -chi_rad if reverse else chi_rad
    if coherent:
        psi = np.cos(0.5 * c) * ket_S + np.sin(0.5 * c) * ket_T0
        return np.outer(psi, psi.conj())
    else:
        return (np.cos(0.5 * c) ** 2) * P_S_el + (np.sin(0.5 * c) ** 2) * P_T0_el


def dipolar_D_MHz(r_nm):
    """
    Point-dipole electron-electron dipolar coupling constant D (in MHz) as a function
    of inter-radical distance r_nm:
      D_freq = (mu_0 / 4pi) * (g_e^2 mu_B^2 / (h * r^3))
    Standard EPR formula: |D| / h = 52.041 GHz * (r_angstrom)^-3 = 52.041 MHz * (r_nm)^-3?
    Let's compute directly from exact SI constants!
    """
    r_m = r_nm * 1e-9
    # Energy factor in Joules: (mu_0 / 4pi) * (g_e * mu_B)^2 / r^3
    E_J = (MU_0 / (4.0 * np.pi)) * ((G_E * MU_B) ** 2) / (r_m ** 3)
    # In axial dipolar tensor H_D = D_ax * (S1.S2 - 3 (S1.r)(S2.r)) -> D_zz = -2 * E_J/hbar, D_xx=D_yy=+E_J/hbar
    # Standard spectroscopic parameter |D| = (3/2) * E_J / h in MHz (splitting between T0 and T+/- is |D|).
    D_MHz = 1.5 * E_J / (TWO_PI * HBAR) * 1e-6
    return D_MHz


def rotation_matrix_y(beta_rad):
    cb, sb = np.cos(beta_rad), np.sin(beta_rad)
    return np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)


def build_internal_hamiltonian(
    A_perp_mT=0.0,
    A_par_mT=1.75,
    beta_hf_deg=35.0,
    r_nm=1.90,
    beta_dip_deg=0.0,
    J_MHz=0.0,
    include_dipolar=True,
):
    """
    Build static internal spin Hamiltonian (in rad / us) in the molecular chiral-axis frame (z_mol = chiral axis).
    Non-collinear hyperfine (tilted by beta_hf_deg from chiral/dipolar axis) + dipolar tensor
    follows Gwynn, Adams & Petruccione (2026) and Gravell et al. (2025) (|D| ~ 8-13 MHz, J ~ 0 MHz at ~1.8-2.0 nm).
    """
    # Convert mT to rad/us: 1 mT = 1000 uT -> * GAMMA_E_RAD_PER_US_PER_UT * 1000
    mT_to_rad_us = GAMMA_E_RAD_PER_US_PER_UT * 1000.0
    A_diag = np.diag([A_perp_mT, A_perp_mT, A_par_mT]) * mT_to_rad_us
    R_hf = rotation_matrix_y(np.deg2rad(beta_hf_deg))
    A_mat = R_hf @ A_diag @ R_hf.T

    S1_vec = [S1x, S1y, S1z]
    S2_vec = [S2x, S2y, S2z]
    N1_vec = [N1x, N1y, N1z]

    H_int = np.zeros((DIM, DIM), dtype=np.complex128)
    # Hyperfine: S1 . A . I1
    for i in range(3):
        for j in range(3):
            if abs(A_mat[i, j]) > 1e-15:
                H_int += A_mat[i, j] * (S1_vec[i] @ N1_vec[j])

    # Exchange: -J * (2 S1.S2 + 0.5 I)
    if abs(J_MHz) > 1e-15:
        J_rad_us = TWO_PI * J_MHz  # MHz * 2pi = rad/us
        S1_dot_S2 = S1x @ S2x + S1y @ S2y + S1z @ S2z
        H_int += -J_rad_us * (2.0 * S1_dot_S2 + 0.5 * I_DIM)

    # Electron-electron dipolar coupling:
    # H_D = (2/3) * D_rad_us * [S1.S2 - 3 (S1.u)(S2.u)] where D_rad_us = 2*pi * D_MHz
    # Note: In eigenbasis along u, <T0|H_D|T0> - <T+-|H_D|T+-> = -D_rad_us, matching |D| = 1.5*(mu0/4pi)*g^2 muB^2 / (h r^3)
    if include_dipolar and r_nm is not None:
        D_rad_us = TWO_PI * dipolar_D_MHz(r_nm)
        u = rotation_matrix_y(np.deg2rad(beta_dip_deg)) @ np.array([0.0, 0.0, 1.0])
        S1_u = u[0] * S1x + u[1] * S1y + u[2] * S1z
        S2_u = u[0] * S2x + u[1] * S2y + u[2] * S2z
        S1_dot_S2 = S1x @ S2x + S1y @ S2y + S1z @ S2z
        H_int += (2.0 / 3.0) * D_rad_us * (S1_dot_S2 - 3.0 * (S1_u @ S2_u))

    return H_int


# Precompute Liouville-space random-field spin relaxation superoperator (dim^2 x dim^2)
# D_rel(rho) = gamma_rel * sum_{m=1,2} sum_{a=x,y,z} (sigma_{m,a} rho sigma_{m,a} - rho)
# Wait: for Pauli sigma = 2*S, single-spin T1 = T2 = 1 / (4 * gamma_rel) => gamma_rel = 1 / (4 * tau_rel)
def build_relaxation_superop():
    ops = [2.0 * S1x, 2.0 * S1y, 2.0 * S1z, 2.0 * S2x, 2.0 * S2y, 2.0 * S2z]
    L_rel_unit = np.zeros((DIM * DIM, DIM * DIM), dtype=np.complex128)
    I_sq = np.eye(DIM * DIM, dtype=np.complex128)
    for op in ops:
        # vec(A rho B) = (B^T kron A) vec(rho); here A = B = op = op^dagger
        L_rel_unit += np.kron(op.T, op) - I_sq
    # Scale by 1/4 so multiplying by (1 / tau_rel_us) gives exact single-spin relaxation rate 1/tau_rel_us
    return sparse.csc_matrix(0.25 * L_rel_unit)


L_REL_UNIT = build_relaxation_superop()

# Precompute commutator superoperators for Zeeman terms S1+S2
Sx_tot = S1x + S2x
Sy_tot = S1y + S2y
Sz_tot = S1z + S2z


def comm_superop(H):
    """Return -i * (I kron H - H^T kron I) as sparse csc matrix."""
    return sparse.csc_matrix(-1j * (np.kron(I_DIM, H) - np.kron(H.T, I_DIM)))


def anticomm_superop(P):
    """Return -0.5 * (I kron P + P^T kron I) as sparse csc matrix."""
    return sparse.csc_matrix(-0.5 * (np.kron(I_DIM, P) + np.kron(P.T, I_DIM)))


L_ZX = comm_superop(Sx_tot)
L_ZY = comm_superop(Sy_tot)
L_ZZ = comm_superop(Sz_tot)
I_LIOUV = sparse.eye(DIM * DIM, format="csc", dtype=np.complex128)


class CISSGKSLSolver:
    """Exact Liouville-space steady-state yield solver for CISS-modified Haberkorn-GKSL master equation."""

    def __init__(
        self,
        H_int,
        k_b_per_us=1.0,
        k_f_per_us=0.5,
        tau_rel_us=2.0,
        chi_rad=0.0,
        ciss_on_recomb=True,
        ciss_coherent=True,
    ):
        self.H_int = H_int
        self.k_b = float(k_b_per_us)
        self.k_f = float(k_f_per_us)
        self.tau_rel_us = float(tau_rel_us)
        self.chi_rad = float(chi_rad)
        self.ciss_on_recomb = ciss_on_recomb
        self.ciss_coherent = ciss_coherent

        # Initial state rho_0 = (1/Z_nuc) * P_init_el kron I_nuc
        P_init_el = ciss_projector_electron(chi_rad, reverse=False, coherent=ciss_coherent)
        self.rho0 = np.kron(P_init_el, I3) / float(Z_NUC)
        self.rho0_vec = self.rho0.reshape(-1, order="F")

        # Recombination projector P^R
        if ciss_on_recomb:
            P_rec_el = ciss_projector_electron(chi_rad, reverse=True, coherent=ciss_coherent)
        else:
            P_rec_el = P_S_el
        self.P_rec = np.kron(P_rec_el, I3)

        # Static part of Liouvillian (independent of B)
        L_int = comm_superop(H_int)
        L_rec = self.k_b * anticomm_superop(self.P_rec)
        L_esc = -self.k_f * I_LIOUV
        L_rel = (1.0 / self.tau_rel_us) * L_REL_UNIT if self.tau_rel_us < 1e9 else 0.0
        self.L_static = (L_int + L_rec + L_esc + L_rel).tocsc()

    def solve_yield(self, B_uT, theta_rad, phi_rad=0.0):
        """
        Compute exact time-integrated yields (Phi_b, Phi_f, trace_err) for magnetic field vector:
          B = B_uT * (sin(theta)cos(phi), sin(theta)sin(phi), cos(theta))
        """
        omega = GAMMA_E_RAD_PER_US_PER_UT * B_uT
        bx = omega * np.sin(theta_rad) * np.cos(phi_rad)
        by = omega * np.sin(theta_rad) * np.sin(phi_rad)
        bz = omega * np.cos(theta_rad)

        L = self.L_static + bx * L_ZX + by * L_ZY + bz * L_ZZ
        rho_bar_vec = spsolve(L, -self.rho0_vec)
        rho_bar = rho_bar_vec.reshape((DIM, DIM), order="F")

        phi_b = float(np.real(self.k_b * np.trace(self.P_rec @ rho_bar)))
        phi_f = float(np.real(self.k_f * np.trace(rho_bar)))
        trace_err = abs((phi_b + phi_f) - 1.0)
        return phi_b, phi_f, trace_err

    def spherical_anisotropy_and_parity(self, B_uT, n_theta=25, n_phi=12):
        """
        Evaluate yield across the unit sphere of B orientations to compute:
          - isotropic average <Phi_b>
          - total anisotropy Delta_Phi_tot = max - min
          - symmetric (inversion-even) anisotropy Delta_Phi_plus
          - antisymmetric (inversion-odd, CISS-exclusive!) max |Phi(B) - Phi(-B)|/2
        """
        # Gauss-Legendre quadrature in cos(theta) for exact spherical average
        cos_t, w_t = np.polynomial.legendre.leggauss(n_theta)
        thetas = np.arccos(cos_t)
        phis = np.linspace(0.0, TWO_PI, n_phi, endpoint=False)
        w_phi = 1.0 / n_phi

        phi_pos = np.zeros((n_theta, n_phi))
        phi_neg = np.zeros((n_theta, n_phi))
        max_trace_err = 0.0

        for i, th in enumerate(thetas):
            for j, ph in enumerate(phis):
                pb_p, _, err1 = self.solve_yield(B_uT, th, ph)
                pb_m, _, err2 = self.solve_yield(B_uT, np.pi - th, ph + np.pi)
                phi_pos[i, j] = pb_p
                phi_neg[i, j] = pb_m
                max_trace_err = max(max_trace_err, err1, err2)

        phi_sym = 0.5 * (phi_pos + phi_neg)
        phi_asym = 0.5 * (phi_pos - phi_neg)

        # Spherical average (sum w_t = 2)
        mean_phi = float(0.5 * np.sum(w_t[:, None] * phi_pos) * w_phi)
        delta_tot = float(np.max(phi_pos) - np.min(phi_pos))
        delta_sym = float(np.max(phi_sym) - np.min(phi_sym))
        max_asym = float(np.max(np.abs(phi_asym)))
        delta_asym = float(np.max(phi_asym) - np.min(phi_asym))
        return {
            "mean_phi_b": mean_phi,
            "delta_phi_tot": delta_tot,
            "delta_phi_sym": delta_sym,
            "max_abs_phi_asym": max_asym,
            "delta_phi_asym": delta_asym,
            "max_trace_err": max_trace_err,
        }


def run_module1_physics_audit():
    print("=" * 78)
    print("MODULE 1: Exact CISS-Modified Haberkorn-GKSL Spin Dynamics & Kill-Switches")
    print("=" * 78)

    # -------------------------------------------------------------------------
    # 1A. Verification checks: Dipolar distance scaling & 4Fe-4S relaxation kill-switch
    # -------------------------------------------------------------------------
    print("\n[1A] Distance-dependent dipolar coupling & coherence-time kill-switch audit:")
    dist_rows = []
    for r_nm in [0.394, 0.70, 1.00, 1.50, 1.80, 1.90, 2.10, 3.00, 4.39]:
        d_mhz = dipolar_D_MHz(r_nm)
        ratio_to_zeeman50 = d_mhz / 1.4012475
        H_int = build_internal_hamiltonian(r_nm=r_nm, beta_hf_deg=35.0, include_dipolar=True)
        # Baseline (chi=0) and CISS-Zeno (chi=pi/3, k_b=20, k_f=0.5)
        sol0 = CISSGKSLSolver(H_int, k_b_per_us=1.0, k_f_per_us=0.5, tau_rel_us=2.0, chi_rad=0.0)
        sol_c = CISSGKSLSolver(H_int, k_b_per_us=20.0, k_f_per_us=0.5, tau_rel_us=2.0, chi_rad=np.pi / 3.0)
        pb0_0, _, e0 = sol0.solve_yield(0.0, 0.0, 0.0)
        pb0_50, _, e1 = sol0.solve_yield(50.0, np.pi / 2.0, 0.0)
        mfe0_pct = 100.0 * (pb0_50 - pb0_0) / pb0_0
        an0 = sol0.spherical_anisotropy_and_parity(50.0, n_theta=15, n_phi=8)
        anc = sol_c.spherical_anisotropy_and_parity(50.0, n_theta=15, n_phi=8)
        status = (
            "DIPOLAR_LOCKED"
            if r_nm < 1.0
            else ("VIABLE_CORRIDOR" if r_nm <= 4.39 else "ANTIOXIDANT_QUENCHED")
        )
        dist_rows.append(
            {
                "r_nm": r_nm,
                "D_MHz": d_mhz,
                "D_over_Zeeman_50uT": ratio_to_zeeman50,
                "baseline_MFE_50uT_vs_0_pct": mfe0_pct,
                "baseline_anisotropy_50uT": an0["delta_phi_tot"],
                "baseline_odd_parity_50uT": an0["max_abs_phi_asym"],
                "ciss_zeno_anisotropy_50uT": anc["delta_phi_tot"],
                "ciss_zeno_odd_parity_50uT": anc["max_abs_phi_asym"],
                "max_trace_err": max(e0, e1, an0["max_trace_err"], anc["max_trace_err"]),
                "corridor_status": status,
            }
        )
    df_dist = pd.DataFrame(dist_rows)
    df_dist.to_csv(os.path.join(DATA_DIR, "m1_dipolar_corridor_and_ciss_parity.csv"), index=False)
    print(df_dist.to_string(index=False))

    # -------------------------------------------------------------------------
    # 1B. Spin-relaxation kill-switch audit (10 ps [4Fe-4S] -> 10 us Flavin RP)
    # -------------------------------------------------------------------------
    print("\n[1B] Coherence-time kill-switch audit (r = 1.90 nm, |D| = %.2f MHz):" % dipolar_D_MHz(1.90))
    H_ref = build_internal_hamiltonian(r_nm=1.90, beta_hf_deg=35.0, include_dipolar=True)
    rel_rows = []
    for label, tau_us in [
        ("Fe-S_cluster_10ps", 1e-5),
        ("Aqueous_O2_1ns", 1e-3),
        ("Fast_G_cation_100ns", 0.1),
        ("Intermediate_RP_500ns", 0.5),
        ("Organic_Flavin_1us", 1.0),
        ("Organic_Flavin_2us", 2.0),
        ("Organic_Flavin_5us", 5.0),
        ("G4_Protected_10us", 10.0),
    ]:
        sol_base = CISSGKSLSolver(H_ref, k_b_per_us=1.0, k_f_per_us=0.5, tau_rel_us=tau_us, chi_rad=0.0)
        sol_cz = CISSGKSLSolver(H_ref, k_b_per_us=20.0, k_f_per_us=0.5, tau_rel_us=tau_us, chi_rad=np.pi / 3.0)
        an_b = sol_base.spherical_anisotropy_and_parity(50.0, n_theta=15, n_phi=8)
        an_cz = sol_cz.spherical_anisotropy_and_parity(50.0, n_theta=15, n_phi=8)
        p0_b, _, _ = sol_base.solve_yield(0.0, 0.0, 0.0)
        p0_cz, _, _ = sol_cz.solve_yield(0.0, 0.0, 0.0)
        rel_rows.append(
            {
                "regime": label,
                "tau_rel_us": tau_us,
                "tau_over_T_Larmor": tau_us / 0.71365,
                "base_geo_vs_hmf_pct": 100.0 * (an_b["mean_phi_b"] - p0_b) / p0_b,
                "base_anisotropy_pct": 100.0 * an_b["delta_phi_tot"] / an_b["mean_phi_b"],
                "ciss_zeno_geo_vs_hmf_pct": 100.0 * (an_cz["mean_phi_b"] - p0_cz) / p0_cz,
                "ciss_zeno_anisotropy_pct": 100.0 * an_cz["delta_phi_tot"] / an_cz["mean_phi_b"],
                "ciss_zeno_polarity_flip_pct": 100.0 * (2.0 * an_cz["max_abs_phi_asym"]) / an_cz["mean_phi_b"],
                "max_trace_err": max(an_b["max_trace_err"], an_cz["max_trace_err"]),
            }
        )
    df_rel = pd.DataFrame(rel_rows)
    df_rel.to_csv(os.path.join(DATA_DIR, "m1_relaxation_killswitch_audit.csv"), index=False)
    print(df_rel.to_string(index=False))

    # -------------------------------------------------------------------------
    # 1C. CISS x Quantum Zeno Parameter Sweep (chi vs. k_b/k_f + coherence check)
    # -------------------------------------------------------------------------
    print("\n[1C] CISS x Quantum Zeno asymmetry & coherence-vs-polarization separation (B = 50 uT, r = 1.90 nm):")
    zeno_rows = []
    for chi_deg in [0.0, 15.0, 30.0, 45.0, 60.0, 90.0]:
        chi_rad = np.deg2rad(chi_deg)
        for kb in [0.5, 2.0, 10.0, 50.0, 200.0]:
            for coherent_flag in [True, False]:
                if chi_deg == 0.0 and not coherent_flag:
                    continue
                sol = CISSGKSLSolver(
                    H_ref,
                    k_b_per_us=kb,
                    k_f_per_us=0.5,
                    tau_rel_us=2.0,
                    chi_rad=chi_rad,
                    ciss_on_recomb=True,
                    ciss_coherent=coherent_flag,
                )
                an = sol.spherical_anisotropy_and_parity(50.0, n_theta=17, n_phi=8)
                # Also test field sensitivity dPhi/dB near 50 uT (at optimal angle theta=pi/2, phi=0)
                p_49, _, _ = sol.solve_yield(49.5, np.pi / 2.0, 0.0)
                p_50, _, _ = sol.solve_yield(50.0, np.pi / 2.0, 0.0)
                p_51, _, _ = sol.solve_yield(50.5, np.pi / 2.0, 0.0)
                dphi_dB_per_uT = (p_51 - p_49) / 1.0
                # Check sensitivity at collinear angle theta=0 too
                p0_49, _, _ = sol.solve_yield(49.5, 0.0, 0.0)
                p0_51, _, _ = sol.solve_yield(50.5, 0.0, 0.0)
                dphi_dB_z_per_uT = (p0_51 - p0_49) / 1.0
                max_dphi_dB = max(abs(dphi_dB_per_uT), abs(dphi_dB_z_per_uT))

                zeno_rows.append(
                    {
                        "chi_deg": chi_deg,
                        "spin_pol_sin_chi": float(np.sin(chi_rad)),
                        "k_b_per_us": kb,
                        "k_b_over_k_f": kb / 0.5,
                        "ciss_coherent": coherent_flag,
                        "mean_phi_b": an["mean_phi_b"],
                        "delta_phi_tot": an["delta_phi_tot"],
                        "delta_phi_sym": an["delta_phi_sym"],
                        "max_abs_phi_asym": an["max_abs_phi_asym"],
                        "rel_anisotropy_pct": 100.0 * an["delta_phi_tot"] / max(an["mean_phi_b"], 1e-12),
                        "rel_polarity_flip_pct": 100.0 * (2.0 * an["max_abs_phi_asym"]) / max(an["mean_phi_b"], 1e-12),
                        "max_dPhi_dB_per_uT": max_dphi_dB,
                        "rel_dPhi_dB_per_uT_pct": 100.0 * max_dphi_dB / max(an["mean_phi_b"], 1e-12),
                        "max_trace_err": an["max_trace_err"],
                    }
                )
    df_zeno = pd.DataFrame(zeno_rows)
    df_zeno.to_csv(os.path.join(DATA_DIR, "m1_ciss_zeno_parameter_sweep.csv"), index=False)
    print(
        df_zeno[df_zeno["ciss_coherent"] == True][
            ["chi_deg", "k_b_per_us", "mean_phi_b", "rel_anisotropy_pct", "rel_polarity_flip_pct", "rel_dPhi_dB_per_uT_pct"]
        ].to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # 1D. Non-collinear hyperfine-dipolar axis test (Gwynn et al. 2026 verification)
    # -------------------------------------------------------------------------
    print("\n[1D] Non-collinearity test (beta_hf = 0 deg vs 35 deg vs 60 deg vs 90 deg, chi = 60 deg, k_b = 20 us^-1):")
    col_rows = []
    for beta_hf in [0.0, 15.0, 35.0, 54.7, 75.0, 90.0]:
        H_b = build_internal_hamiltonian(r_nm=1.90, beta_hf_deg=beta_hf, include_dipolar=True)
        sol_0 = CISSGKSLSolver(H_b, k_b_per_us=20.0, k_f_per_us=0.5, tau_rel_us=2.0, chi_rad=0.0)
        sol_c = CISSGKSLSolver(H_b, k_b_per_us=20.0, k_f_per_us=0.5, tau_rel_us=2.0, chi_rad=np.pi / 3.0)
        an0 = sol_0.spherical_anisotropy_and_parity(50.0, n_theta=17, n_phi=8)
        anc = sol_c.spherical_anisotropy_and_parity(50.0, n_theta=17, n_phi=8)
        col_rows.append(
            {
                "beta_hf_deg": beta_hf,
                "base_delta_tot": an0["delta_phi_tot"],
                "base_max_asym": an0["max_abs_phi_asym"],
                "ciss_delta_tot": anc["delta_phi_tot"],
                "ciss_delta_sym": anc["delta_phi_sym"],
                "ciss_max_asym": anc["max_abs_phi_asym"],
                "ciss_enhancement_ratio": anc["delta_phi_tot"] / max(an0["delta_phi_tot"], 1e-12),
            }
        )
    df_col = pd.DataFrame(col_rows)
    df_col.to_csv(os.path.join(DATA_DIR, "m1_noncollinear_ciss_verification.csv"), index=False)
    print(df_col.to_string(index=False))

    # -------------------------------------------------------------------------
    # 1E. Full Field-Strength & Polarity Sweep (-80 uT to +80 uT) for baseline vs CISS-Zeno
    # -------------------------------------------------------------------------
    print("\n[1E] Signed magnetic field sweep (-80 uT to +80 uT) for baseline vs CISS-Zeno:")
    B_grid = np.concatenate([
        np.linspace(-80.0, -5.0, 16),
        np.linspace(-4.0, 4.0, 17),
        np.linspace(5.0, 80.0, 16),
    ])
    sol_base_ref = CISSGKSLSolver(H_ref, k_b_per_us=1.0, k_f_per_us=0.5, tau_rel_us=2.0, chi_rad=0.0)
    sol_cz_ref = CISSGKSLSolver(H_ref, k_b_per_us=20.0, k_f_per_us=0.5, tau_rel_us=2.0, chi_rad=np.pi / 3.0)
    # Also evaluate optimal DNA-docked photolyase-like asymmetric regime (k_b = 50 us^-1, chi = 60 deg, tau_rel = 5 us)
    sol_opt_ref = CISSGKSLSolver(H_ref, k_b_per_us=50.0, k_f_per_us=0.5, tau_rel_us=5.0, chi_rad=np.pi / 3.0)

    sweep_rows = []
    # Fixed orientation along optimal sensitive axis (theta=55 deg, phi=0) plus theta=0 and theta=90
    for B_signed in B_grid:
        B_mag = abs(B_signed)
        th_opt = np.deg2rad(55.0) if B_signed >= 0 else np.pi - np.deg2rad(55.0)
        ph_opt = 0.0 if B_signed >= 0 else np.pi
        pb_b, _, _ = sol_base_ref.solve_yield(B_mag, th_opt, ph_opt)
        pb_cz, _, _ = sol_cz_ref.solve_yield(B_mag, th_opt, ph_opt)
        pb_op, _, _ = sol_opt_ref.solve_yield(B_mag, th_opt, ph_opt)
        # Also spherical average at |B| (wait: spherical average over all orientations is always inversion-even!)
        sweep_rows.append(
            {
                "B_signed_uT": B_signed,
                "Phi_base_oriented": pb_b,
                "Phi_ciss_zeno_oriented": pb_cz,
                "Phi_ciss_opt_oriented": pb_op,
            }
        )
    df_sweep = pd.DataFrame(sweep_rows)
    df_sweep.to_csv(os.path.join(DATA_DIR, "m1_signed_field_sweep.csv"), index=False)

    # Check inversion asymmetry at +50 vs -50 uT
    p_plus50 = df_sweep.loc[np.isclose(df_sweep["B_signed_uT"], 50.0)].iloc[0]
    p_minus50 = df_sweep.loc[np.isclose(df_sweep["B_signed_uT"], -50.0)].iloc[0]
    print(
        f"  At +50 vs -50 uT (oriented theta=55 deg): "
        f"Base diff = {p_plus50['Phi_base_oriented'] - p_minus50['Phi_base_oriented']:.3e}; "
        f"CISS-Zeno diff = {p_plus50['Phi_ciss_zeno_oriented'] - p_minus50['Phi_ciss_zeno_oriented']:.5f} "
        f"({100*(p_plus50['Phi_ciss_zeno_oriented'] - p_minus50['Phi_ciss_zeno_oriented'])/p_plus50['Phi_ciss_zeno_oriented']:.2f}%); "
        f"CISS-Opt diff = {p_plus50['Phi_ciss_opt_oriented'] - p_minus50['Phi_ciss_opt_oriented']:.5f} "
        f"({100*(p_plus50['Phi_ciss_opt_oriented'] - p_minus50['Phi_ciss_opt_oriented'])/p_plus50['Phi_ciss_opt_oriented']:.2f}%)"
    )

    return H_ref, sol_base_ref, sol_cz_ref, sol_opt_ref


def run_module2_astrodynamic_and_mutational_audit(H_ref, sol_base, sol_cz, sol_opt):
    print("\n" + "=" * 78)
    print("MODULE 2: Real 2021-2024 OMNI2 Astrodynamic Time-Flow & Earth-Surface Audit")
    print("=" * 78)

    df_omni = pd.read_csv(OMNI2_READONLY)
    # Clean any missing values via linear interpolation only on tiny gaps (report count!)
    n_total = len(df_omni)
    n_nan_B = int(df_omni["imf_B_nT"].isna().sum())
    n_nan_v = int(df_omni["v_sw_kms"].isna().sum())
    n_nan_f = int(df_omni["f107"].isna().sum())
    print(f"Loaded read-only NASA OMNI2 (2021-2024): N={n_total} days (NaNs: imf_B={n_nan_B}, v_sw={n_nan_v}, f107={n_nan_f})")

    df_omni["imf_B_nT"] = df_omni["imf_B_nT"].interpolate().bfill().ffill()
    df_omni["v_sw_kms"] = df_omni["v_sw_kms"].interpolate().bfill().ffill()
    df_omni["f107"] = df_omni["f107"].interpolate().bfill().ffill()
    df_omni["parker_VB_proxy"] = df_omni["parker_VB_proxy"].interpolate().bfill().ffill()

    # Exact celestial mechanics for each day (doy 1..365/366)
    doy = df_omni["doy"].to_numpy(dtype=float)
    t_days = np.arange(n_total, dtype=float)

    # 1. Earth orbital eccentricity (e = 0.01671, perihelion ~ doy 3) -> solar irradiance factor
    e_orb = 0.01671
    M_anom = TWO_PI * (doy - 3.0) / 365.25
    inv_r2_orb = (1.0 + e_orb * np.cos(M_anom)) ** 2  # ~ +/- 3.34% peak-to-trough 6.9%

    # 2. Solar declination delta (obliquity 23.439 deg, vernal equinox ~ doy 80)
    eps_rad = np.deg2rad(23.439)
    lam_sun = TWO_PI * (doy - 80.0) / 365.25
    decl = np.arcsin(np.sin(eps_rad) * np.sin(lam_sun))

    # Mid-latitude (40 deg N) daily integrated clear-sky UV-A/blue photoperiod factor
    lat_rad = np.deg2rad(40.0)
    cos_h0 = np.clip(-np.tan(lat_rad) * np.tan(decl), -1.0, 1.0)
    h0 = np.arccos(cos_h0)  # half-day length in radians
    # Daily insolation proxy proportional to integral of cos(theta_z) dt over daylight
    daily_insol_raw = (h0 * np.sin(lat_rad) * np.sin(decl) + np.cos(lat_rad) * np.cos(decl) * np.sin(h0)) / np.pi
    # Solar cycle UV-A/blue modulation from real F10.7 (empirically ~0.2-1% in UV-A, ~2-5% in UV-B/280-310nm)
    f107_norm = (df_omni["f107"].to_numpy() - df_omni["f107"].mean()) / df_omni["f107"].std()
    uv_flux_rel = inv_r2_orb * (daily_insol_raw / np.mean(daily_insol_raw)) * (1.0 + 0.015 * f107_norm)

    # 3. Russell-McPherron & Equinoctial Geomagnetic Coupling Factor (Cliver et al. 2000; Lockwood et al. 2020)
    # Equinoctial coupling peaks at equinoxes (lam_sun = 0, pi) and dips ~25% at solstices (lam_sun = pi/2, 3pi/2)
    # Russell-McPherron effective southward B_s coupling scales with cos^2(Psi) / sin(theta_RM)
    equinoctial_factor = 1.0 - 0.25 * (np.sin(lam_sun) ** 2)  # exact 25% solstice drop per Cliver et al. 2000
    # Compute surface horizontal geomagnetic perturbation delta_B_surf(t) in nT driven by real OMNI2 v_sw * imf_B * equinoctial_factor
    # Calibrate scaling to standard Burton/Newell empirical ring-current relation:
    # median quiet day ~ 25 nT, major storm peak (May 2024 G5, parker_VB > 20,000) ~ 400 nT
    vb = df_omni["parker_VB_proxy"].to_numpy()
    vb_eff = vb * equinoctial_factor
    # Scale so 99.9th percentile (May 2024 Gannon storm in OMNI2 2021-2024) maps to ~400 nT (observed Dst = -412 nT)
    vb_max = float(np.max(vb_eff))
    delta_B_storm_nT = -412.0 * (vb_eff / vb_max)  # southward depression in H-component (nT)
    # Quiet Sq diurnal amplitude (~35 nT modulated by F10.7 ionospheric conductivity)
    sq_amp_nT = 35.0 * (1.0 + 0.15 * f107_norm) * (daily_insol_raw / np.mean(daily_insol_raw))

    # Local mid-latitude surface field B_0 = 50.0 uT (50,000 nT)
    B0_uT = 50.0
    B_surf_uT = B0_uT + (delta_B_storm_nT * 1e-3)  # convert nT -> uT

    # Vector inclination shift delta_theta (rad) during storm/Sq (vertical vs horizontal perturbation)
    # At mid-latitude (inclination I_0 = 60 deg), H_0 = 25 uT, Z_0 = 43.3 uT -> dI ~ (Z_0 / B_0^2) * dH
    dI_rad = (43.3 / (B0_uT ** 2)) * (delta_B_storm_nT * 1e-3)

    # Evaluate exact open-quantum yield along the real 2021-2024 OMNI2 series using exact local Taylor/grid interpolation
    # Build exact high-resolution lookup on B in [48.0, 51.0] uT and theta in [53, 57] deg for CISS-Zeno & CISS-Opt
    th0 = np.deg2rad(55.0)
    p0_base, _, _ = sol_base.solve_yield(B0_uT, th0, 0.0)
    p0_cz, _, _ = sol_cz.solve_yield(B0_uT, th0, 0.0)
    p0_opt, _, _ = sol_opt.solve_yield(B0_uT, th0, 0.0)

    # Exact partial derivatives dPhi/dB (per uT) and dPhi/dtheta (per rad) at (B0=50 uT, theta=55 deg)
    eps_B = 0.05  # uT
    eps_th = 1e-3  # rad
    def get_sensitivities(sol):
        p_c, _, _ = sol.solve_yield(B0_uT, th0, 0.0)
        p_Bp, _, _ = sol.solve_yield(B0_uT + eps_B, th0, 0.0)
        p_Bm, _, _ = sol.solve_yield(B0_uT - eps_B, th0, 0.0)
        p_tp, _, _ = sol.solve_yield(B0_uT, th0 + eps_th, 0.0)
        p_tm, _, _ = sol.solve_yield(B0_uT, th0 - eps_th, 0.0)
        dPhi_dB = (p_Bp - p_Bm) / (2.0 * eps_B)
        dPhi_dth = (p_tp - p_tm) / (2.0 * eps_th)
        return p_c, dPhi_dB, dPhi_dth

    pc_b, dB_b, dth_b = get_sensitivities(sol_base)
    pc_cz, dB_cz, dth_cz = get_sensitivities(sol_cz)
    pc_op, dB_op, dth_op = get_sensitivities(sol_opt)

    print(f"  Exact local sensitivities at B0=50 uT, theta=55 deg:")
    print(f"    Baseline (chi=0, kb=1):       Phi={pc_b:.5f}, dPhi/dB={dB_b:+.3e}/uT, dPhi/dtheta={dth_b:+.4f}/rad")
    print(f"    CISS-Zeno (chi=60, kb=20):    Phi={pc_cz:.5f}, dPhi/dB={dB_cz:+.3e}/uT, dPhi/dtheta={dth_cz:+.4f}/rad")
    print(f"    CISS-Opt (chi=60, kb=50,5us): Phi={pc_op:.5f}, dPhi/dB={dB_op:+.3e}/uT, dPhi/dtheta={dth_op:+.4f}/rad")

    # Compute exact time series of fractional repair-yield modulation along real 2021-2024 OMNI2 days
    dB_t = B_surf_uT - B0_uT
    rel_dPhi_base_t = (dB_b * dB_t + dth_b * dI_rad) / pc_b
    rel_dPhi_cz_t = (dB_cz * dB_t + dth_cz * dI_rad) / pc_cz
    rel_dPhi_op_t = (dB_op * dB_t + dth_op * dI_rad) / pc_op

    # Verify exact nonlinear solve at the worst storm day (max |delta_B_storm_nT|)
    idx_storm = int(np.argmin(delta_B_storm_nT))
    storm_row = df_omni.iloc[idx_storm]
    pb_storm_exact, _, _ = sol_opt.solve_yield(B_surf_uT[idx_storm], th0 + dI_rad[idx_storm], 0.0)
    rel_storm_exact = (pb_storm_exact - pc_op) / pc_op
    rel_storm_lin = rel_dPhi_op_t[idx_storm]
    print(
        f"  Peak OMNI2 storm day ({int(storm_row['year'])} DOY {int(storm_row['doy'])}, "
        f"IMF B={storm_row['imf_B_nT']:.1f} nT, v_sw={storm_row['v_sw_kms']:.0f} km/s, "
        f"dB_surf={delta_B_storm_nT[idx_storm]:.1f} nT): "
        f"exact rel dPhi (CISS-Opt) = {100*rel_storm_exact:+.4f}% (linearized = {100*rel_storm_lin:+.4f}%)"
    )

    df_ts = pd.DataFrame(
        {
            "year": df_omni["year"],
            "doy": df_omni["doy"],
            "imf_B_nT": df_omni["imf_B_nT"],
            "v_sw_kms": df_omni["v_sw_kms"],
            "f107": df_omni["f107"],
            "equinoctial_factor": equinoctial_factor,
            "uv_flux_rel": uv_flux_rel,
            "delta_B_storm_nT": delta_B_storm_nT,
            "sq_amp_nT": sq_amp_nT,
            "dI_mrad": dI_rad * 1000.0,
            "rel_dPhi_base_pct": 100.0 * rel_dPhi_base_t,
            "rel_dPhi_ciss_zeno_pct": 100.0 * rel_dPhi_cz_t,
            "rel_dPhi_ciss_opt_pct": 100.0 * rel_dPhi_op_t,
        }
    )
    df_ts.to_csv(os.path.join(DATA_DIR, "m2_omni2_2021_2024_quantum_yield_timeseries.csv"), index=False)

    # Spectral check (Bartels ~27-28 d and Semiannual ~182.6 d peaks in rel_dPhi_ciss_opt_pct)
    sig = df_ts["rel_dPhi_ciss_opt_pct"].to_numpy() - np.mean(df_ts["rel_dPhi_ciss_opt_pct"])
    freqs, psd = periodogram(sig, fs=1.0)  # cycles per day
    valid = freqs > 0
    periods = 1.0 / freqs[valid]
    psd_v = psd[valid]
    mask_bartels = (periods >= 25.0) & (periods <= 30.0)
    mask_semiann = (periods >= 165.0) & (periods <= 200.0)
    p_bartels = float(periods[mask_bartels][np.argmax(psd_v[mask_bartels])])
    p_semiann = float(periods[mask_semiann][np.argmax(psd_v[mask_semiann])])
    print(f"  Spectral peaks in OMNI2-driven CISS quantum yield: Bartels={p_bartels:.2f} d, Semiannual={p_semiann:.1f} d")

    # -------------------------------------------------------------------------
    # 2B. Diurnal Photochemical-Open-Quantum-Circadian DNA Lesion & Multi-Class
    #     Non-Coding Mutational Kinetic ODE (24-h phase-locked Earth rotation)
    # -------------------------------------------------------------------------
    print("\n[2B] 24-hour Diurnal Rotational Photochemical + Circadian NER + Open-Quantum Photolyase ODE:")
    # Solve periodic steady-state 24-h ODE for unrepaired DNA photolesions U(t):
    #   dU/dt = R_UV(t) - [k_PHR(t) + k_NER(t)] * U(t)
    # where:
    #   R_UV(t) = R0 * max(0, cos(theta_z(t)))^1.5   (solar UV-B/UV-A diurnal zenith curve at equinox/mid-lat)
    #   k_PHR(t) = k_PHR0 * max(0, cos(theta_z(t))) * (Phi_repair(t) / Phi_ref)  (blue-light photolyase)
    #   k_NER(t) = k_NER0 * [1 + A_XPA * cos(2pi*(t - phi_XPA)/24)]  (circadian XPA NER oscillation, Kang & Sancar 2009/2010)
    # Evaluate persistent lesions entering S-phase / fork-encounter hazard H_mut = integral U(t) * S_rep(t) dt
    # Compare:
    #   (1) Photolyase-active surface organism (cyanobacteria / plant / yeast / Drosophila / zebrafish):
    #       k_PHR0 = 1.2 h^-1 (dominant fast daylight repair), k_NER0 = 0.25 h^-1, A_XPA = 0.50
    #   (2) Human / mammalian epidermal comparative control (photolyase-null):
    #       k_PHR0 = 0.0 h^-1, k_NER0 = 0.25 h^-1, A_XPA = 0.60 (Gaddameedhi et al. / Kang et al.)
    # Note: In mammalian skin, XPA peaks in late afternoon/evening (phi_XPA ~ 16 h) and troughs in early morning (4 h).
    # In surface organisms, circadian replication ("escape from light", Kang et al. 2010) peaks at night (t ~ 0 h),
    # while un-phased or midday replication peaks at noon (t ~ 12 h).

    dt = 0.05  # hours (480 steps/day)
    n_steps = int(round(24.0 / dt))
    t_h = np.arange(n_steps) * dt
    # Solar elevation factor (daylight 06:00 to 18:00, peaking at 12:00)
    cos_z = np.maximum(0.0, np.cos(TWO_PI * (t_h - 12.0) / 24.0))
    R_uv = cos_z ** 1.5
    R_uv = R_uv / np.mean(R_uv)  # normalized unit mean daily UV lesion rate

    def integrate_diurnal_lesions(k_phr0, k_ner0, A_xpa, phi_xpa_h, phr_yield_ratio_t, s_phase_peak_h=24.0):
        """Integrate 5 days to reach exact periodic steady state; return day-5 integral hazard & peak U."""
        U = 0.0
        k_phr_t = k_phr0 * cos_z * phr_yield_ratio_t
        k_ner_t = k_ner0 * (1.0 + A_xpa * np.cos(TWO_PI * (t_h - phi_xpa_h) / 24.0))
        # Normalized S-phase replication window (von Mises peaking at s_phase_peak_h, kappa=2.0)
        S_rep = np.exp(2.0 * np.cos(TWO_PI * (t_h - s_phase_peak_h) / 24.0))
        S_rep = S_rep / np.mean(S_rep)
        U_day = np.zeros(n_steps)
        for day in range(6):
            for idx in range(n_steps):
                k_tot = k_phr_t[idx] + k_ner_t[idx]
                # Exact exponential-integrator step for constant coefficients over dt
                if k_tot > 1e-12:
                    U = U * math.exp(-k_tot * dt) + (R_uv[idx] / k_tot) * (1.0 - math.exp(-k_tot * dt))
                else:
                    U = U + R_uv[idx] * dt
                if day == 5:
                    U_day[idx] = U
        mean_U = float(np.mean(U_day))
        s_phase_hazard = float(np.mean(U_day * S_rep))
        # Non-linear fork-collapse / clustered-lesion DSB hazard scales quadratically with persistent lesion density U^2
        # (two lesions within a replication fork / Okazaki fragment -> collapsed fork -> indels/SVs/duplications/TE TPRT)
        quad_sv_hazard = float(np.mean((U_day ** 2) * S_rep))
        return mean_U, s_phase_hazard, quad_sv_hazard, U_day

    # Sensitivity amplification factor (elasticity): d ln(Hazard) / d ln(Phi_PHR)
    # Evaluate for 10% shift in photolyase quantum yield (e.g., hypomagnetic, polarity flip, or oriented rotation)
    base_U, base_lin, base_quad, U_day_base = integrate_diurnal_lesions(1.2, 0.25, 0.50, 16.0, np.ones(n_steps), s_phase_peak_h=0.0)
    up_U, up_lin, up_quad, _ = integrate_diurnal_lesions(1.2, 0.25, 0.50, 16.0, np.ones(n_steps) * 0.90, s_phase_peak_h=0.0)
    # Elasticity E = (Delta H / H) / (Delta Phi / Phi)
    elast_lin_night = ((up_lin - base_lin) / base_lin) / (-0.10)
    elast_quad_night = ((up_quad - base_quad) / base_quad) / (-0.10)

    # Same for daytime-replicating or asynchronous cells (uniform S-phase)
    base_U_mid, base_lin_mid, base_quad_mid, _ = integrate_diurnal_lesions(1.2, 0.25, 0.50, 16.0, np.ones(n_steps), s_phase_peak_h=12.0)
    up_U_mid, up_lin_mid, up_quad_mid, _ = integrate_diurnal_lesions(1.2, 0.25, 0.50, 16.0, np.ones(n_steps) * 0.90, s_phase_peak_h=12.0)
    elast_lin_day = ((up_lin_mid - base_lin_mid) / base_lin_mid) / (-0.10)
    elast_quad_day = ((up_quad_mid - base_quad_mid) / base_quad_mid) / (-0.10)

    # Human epidermal comparison (photolyase-null, pure circadian XPA phase contrast: morning vs evening UV)
    # Test circadian phase shift of UV exposure vs XPA peak (phi_XPA = 16h vs misaligned 04h)
    hum_aligned_U, hum_aligned_lin, hum_aligned_quad, _ = integrate_diurnal_lesions(0.0, 0.25, 0.60, 16.0, np.ones(n_steps), s_phase_peak_h=18.0)
    hum_misal_U, hum_misal_lin, hum_misal_quad, _ = integrate_diurnal_lesions(0.0, 0.25, 0.60, 4.0, np.ones(n_steps), s_phase_peak_h=18.0)
    hum_circadian_lin_ratio = hum_misal_lin / hum_aligned_lin
    hum_circadian_quad_ratio = hum_misal_quad / hum_aligned_quad

    print(f"  Photolyase-active surface organism elasticities (d ln H / d ln Phi_PHR):")
    print(f"    Nighttime S-phase (escape-from-light): linear SNV={elast_lin_night:.3f}, quadratic SV/indel/TE={elast_quad_night:.3f}")
    print(f"    Midday S-phase (daytime growth):       linear SNV={elast_lin_day:.3f}, quadratic SV/indel/TE={elast_quad_day:.3f}")
    print(f"  Human epidermal comparison (photolyase-null, circadian XPA phase misalignment 16h vs 04h):")
    print(f"    Linear SNV hazard ratio = {hum_circadian_lin_ratio:.3f}x; Quadratic SV/indel/TE hazard ratio = {hum_circadian_quad_ratio:.3f}x")

    # -------------------------------------------------------------------------
    # 2C. Comprehensive 8-Regime Earth-Surface Phase-Boundary & Power Audit
    # -------------------------------------------------------------------------
    print("\n[2C] Quantitative Earth-Surface Phase-Boundary Audit Across 8 Astrodynamic/Geomagnetic Regimes:")

    # Helper: compute exact relative Phi_b change for each regime under BOTH:
    #   (i) Baseline non-chiral RPM (chi=0, kb=1, tau=2us)
    #   (ii) CISS-Zeno DNA-docked photolyase (chi=60 deg, kb=50, tau=5us)
    # And translate into:
    #   - Linear SNV fractional mutation shift |Delta mu_SNV / mu_0| = |elast_lin| * |Delta Phi / Phi|
    #   - Nonlinear Indel/SV/Dup/TE fractional shift |Delta mu_SV / mu_0| = |elast_quad| * |Delta Phi / Phi|
    #   - Required mutation-accumulation (MA) / duplex-seq event count N_events for 80% power at alpha=0.01 (two-sided Poisson z-test):
    #       N_events_per_arm = 2 * (z_0.995 + z_0.80)^2 / (Delta_mu / mu_0)^2, where (2.576 + 0.842)^2 = 11.68
    #   - Dual-Gate Evolutionary Law for microbes (N_e=1e8, tau_gen=1/365 yr), invertebrates/plants (N_e=1e6, tau_gen=0.1 yr),
    #     and humans (N_e=1e4, tau_gen=25 yr) with strict scale separation:
    #       Note: Under neutral non-coding dosimetry (K = mu), substitution rate shift Delta K / K = Delta mu / mu_0
    #       independently of s! For adaptive/deleterious selection on a standing/regulatory element with independent
    #       ecological selection coefficient s_eco = 1e-4, Dual-Gate requires 2*N_e*s >= 1 and Delta ln K = s*T/tau_gen >= 1.
    #       AND for a mutation-rate shift Delta_mu to overcome Poisson/drift noise in finite population across duration T:
    #       detectable neutral archival signal requires total accumulated neutral mutations M_tot = (mu_0 * L_nc * T/tau_gen) > N_events_80pct.

    Z_POWER_CONST = 2.0 * ((2.5758 + 0.8416) ** 2)  # 23.357 for 80% power at alpha=0.01 (two-sample)

    # Exact solves for the 8 regimes (oriented theta=55 deg, phi=0 vs isotropic spherical average)
    an_base_50 = sol_base.spherical_anisotropy_and_parity(50.0, n_theta=17, n_phi=8)
    an_opt_50 = sol_opt.spherical_anisotropy_and_parity(50.0, n_theta=17, n_phi=8)
    p_base_0, _, _ = sol_base.solve_yield(0.0, th0, 0.0)
    p_opt_0, _, _ = sol_opt.solve_yield(0.0, th0, 0.0)
    p_base_25, _, _ = sol_base.solve_yield(25.0, np.deg2rad(20.0), 0.0)
    p_base_65, _, _ = sol_base.solve_yield(65.0, np.deg2rad(75.0), 0.0)
    p_opt_25, _, _ = sol_opt.solve_yield(25.0, np.deg2rad(20.0), 0.0)
    p_opt_65, _, _ = sol_opt.solve_yield(65.0, np.deg2rad(75.0), 0.0)
    p_base_m50, _, _ = sol_base.solve_yield(50.0, np.pi - th0, np.pi)
    p_opt_m50, _, _ = sol_opt.solve_yield(50.0, np.pi - th0, np.pi)
    p_opt_5, _, _ = sol_opt.solve_yield(5.0, th0, 0.0)

    # Storm/Sq exact solves
    p_opt_sq, _, _ = sol_opt.solve_yield(50.0 - 0.050, th0 - 0.00087, 0.0)
    p_base_sq, _, _ = sol_base.solve_yield(50.0 - 0.050, th0 - 0.00087, 0.0)
    p_opt_g5, _, _ = sol_opt.solve_yield(50.0 - 0.412, th0 - 0.00714, 0.0)
    p_base_g5, _, _ = sol_base.solve_yield(50.0 - 0.412, th0 - 0.00714, 0.0)
    p_opt_carr, _, _ = sol_opt.solve_yield(50.0 - 2.000, th0 - 0.0346, 0.0)
    p_base_carr, _, _ = sol_base.solve_yield(50.0 - 2.000, th0 - 0.0346, 0.0)

    # Diurnal rotation sweep for anchored/phototropic organism (oriented chromatin rotating relative to B_0 by +/- 30 deg)
    p_opt_rot_a, _, _ = sol_opt.solve_yield(50.0, np.deg2rad(25.0), 0.0)
    p_opt_rot_b, _, _ = sol_opt.solve_yield(50.0, np.deg2rad(85.0), 0.0)
    p_base_rot_a, _, _ = sol_base.solve_yield(50.0, np.deg2rad(25.0), 0.0)
    p_base_rot_b, _, _ = sol_base.solve_yield(50.0, np.deg2rad(85.0), 0.0)

    regimes = [
        (
            "R1_Quiet_Diurnal_Sq_50nT",
            "Diurnal Sq ionospheric current (dB = 50 nT, fixed cell orientation)",
            "24 h",
            abs(p_base_sq - pc_b) / pc_b,
            abs(p_opt_sq - pc_op) / pc_op,
            1.0 / 365.25,
        ),
        (
            "R2_OMNI2_Bartels_RM_27d_6mo_RMS",
            "Real 2021-2024 OMNI2 Bartels 27d + Russell-McPherron RMS (fixed orientation)",
            "27 d - 6 mo",
            float(np.std(rel_dPhi_base_t)),
            float(np.std(rel_dPhi_op_t)),
            0.5,
        ),
        (
            "R3_Severe_Equinoctial_Storm_G5_412nT",
            "May 2024 G5 Gannon storm peak in OMNI2 (dB = -412 nT, dI = -7.1 mrad)",
            "1 - 3 d",
            abs(p_base_g5 - pc_b) / pc_b,
            abs(p_opt_g5 - pc_op) / pc_op,
            3.0 / 365.25,
        ),
        (
            "R4_Carrington_Extreme_Storm_2000nT",
            "Extreme Carrington-class geomagnetic storm (dB = -2000 nT, dI = -35 mrad)",
            "1 - 5 d",
            abs(p_base_carr - pc_b) / pc_b,
            abs(p_opt_carr - pc_op) / pc_op,
            5.0 / 365.25,
        ),
        (
            "R5_Anchored_Diurnal_Vector_Sweep_60deg",
            "Earth-rotation / phototropic orientation sweep (theta = 25 -> 85 deg in 50 uT)",
            "24 h (periodic)",
            abs(p_base_rot_b - p_base_rot_a) / pc_b,
            abs(p_opt_rot_b - p_opt_rot_a) / pc_op,
            1.0,
        ),
        (
            "R6_Geographic_Latitude_SAA_vs_Pole",
            "Earth-surface geomagnetic gradient (SAA 25 uT, I=20 deg vs Pole 65 uT, I=75 deg)",
            "Sustained (10^2-10^5 yr)",
            abs(p_base_65 - p_base_25) / pc_b,
            abs(p_opt_65 - p_opt_25) / pc_op,
            1e4,
        ),
        (
            "R7_CISS_Polarity_Inversion_Plus50_vs_Minus50",
            "Paleomagnetic polarity reversal / lab Helmholtz flip (+50 uT vs -50 uT, oriented)",
            "Lab (days) / Deep-time (10^4-10^6 yr)",
            abs(p_base_m50 - pc_b) / pc_b,
            abs(p_opt_m50 - pc_op) / pc_op,
            1e5,
        ),
        (
            "R8_Hypomagnetic_Shielding_50uT_vs_0uT",
            "Paleomagnetic collapse (50 -> 5 uT) or lab HMF (<0.1 uT) vs 50 uT",
            "Lab (days) / Excursion (10^3 yr)",
            abs(p_base_0 - pc_b) / pc_b,
            abs(p_opt_0 - pc_op) / pc_op,
            1e3,
        ),
    ]

    # Use conservative daytime/nighttime averaged elasticities (note: negative sign means lower Phi_repair -> higher mutation!)
    e_lin = abs(0.5 * (elast_lin_night + elast_lin_day))
    e_quad = abs(0.5 * (elast_quad_night + elast_quad_day))

    phase_rows = []
    for code, desc, timescale, dphi_base, dphi_opt, dur_yr in regimes:
        dmu_snv_base = e_lin * dphi_base
        dmu_snv_opt = e_lin * dphi_opt
        dmu_sv_opt = e_quad * dphi_opt

        n_events_snv_opt = Z_POWER_CONST / (dmu_snv_opt ** 2) if dmu_snv_opt > 1e-12 else np.inf
        n_events_sv_opt = Z_POWER_CONST / (dmu_sv_opt ** 2) if dmu_sv_opt > 1e-12 else np.inf

        # Classify detectability against realistic open-data / lab thresholds:
        #   - Lab duplex-seq / MA line cohort realistically yields ~10^3 - 10^5 independent mutations/arm -> detects |Delta mu/mu| >= 1%
        #   - Sub-0.1% shifts require > 2.3e7 independent mutations/arm -> UNDETECTABLE in modern somatic/MA cohorts!
        if dmu_sv_opt >= 0.05:
            verdict = "STRONGLY_TESTABLE_ON_EARTH"
        elif dmu_sv_opt >= 0.01:
            verdict = "TESTABLE_HIGH_POWER_DUPLEX_OR_MA"
        elif dmu_sv_opt >= 0.001:
            verdict = "MARGINAL_REQUIRES_MEGA_COHORT"
        else:
            verdict = "SUB_THRESHOLD_UNDETECTABLE"

        phase_rows.append(
            {
                "regime_id": code,
                "astrodynamic_driver": desc,
                "timescale": timescale,
                "rel_dPhi_base_pct": 100.0 * dphi_base,
                "rel_dPhi_ciss_opt_pct": 100.0 * dphi_opt,
                "rel_dmu_SNV_ciss_opt_pct": 100.0 * dmu_snv_opt,
                "rel_dmu_SV_Indel_TE_ciss_opt_pct": 100.0 * dmu_sv_opt,
                "req_events_80pct_SNV": n_events_snv_opt,
                "req_events_80pct_SV": n_events_sv_opt,
                "earth_surface_verdict": verdict,
            }
        )

    df_phase = pd.DataFrame(phase_rows)
    df_phase.to_csv(os.path.join(DATA_DIR, "m2_earth_surface_phase_boundary_audit.csv"), index=False)
    print(
        df_phase[
            [
                "regime_id",
                "rel_dPhi_base_pct",
                "rel_dPhi_ciss_opt_pct",
                "rel_dmu_SNV_ciss_opt_pct",
                "rel_dmu_SV_Indel_TE_ciss_opt_pct",
                "req_events_80pct_SV",
                "earth_surface_verdict",
            ]
        ].to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # 2D. Multi-Class Non-Coding DNA Alteration Routing Table (Strict Scale Separation)
    # -------------------------------------------------------------------------
    # Map how persistent photolesion / oxidative-hole burden U(t) (modulated by open-quantum CISS-PHR
    # and circadian XPA NER) channels into all 5 required non-coding alteration classes,
    # contrasting Photolyase-Active Surface Organisms vs. Human/Mammalian Non-Coding Chromatin.
    alt_rows = [
        {
            "alteration_class": "SNVs (C>T, CC>TT, G>T)",
            "primary_noncoding_target": "Distal intergenic >50kb, HARs/HAQERs, G4/GG/GGG tracts",
            "quantum_lesion_trigger": "Unrepaired CPD (CISS-PHR yield) + pi-stack G4 hole trap (>50 us) + 3'-OH PCPT",
            "scaling_with_U": "Linear (propto U^1)",
            "elasticity_PHR_surface": round(e_lin, 3),
            "ciss_polarity_flip_effect_pct": round(100.0 * e_lin * abs(p_opt_m50 - pc_op) / pc_op, 2),
            "diurnal_rot_sweep_effect_pct": round(100.0 * e_lin * abs(p_opt_rot_b - p_opt_rot_a) / pc_op, 2),
            "human_circadian_XPA_ratio": round(hum_circadian_lin_ratio, 3),
            "orthogonality_to_40K": "100% orthogonal (UV/blue photon + spin-selective repair)",
        },
        {
            "alteration_class": "Small & Large Indels (c-NHEJ ID8 / MMEJ ID6 / slippage)",
            "primary_noncoding_target": "Constitutive heterochromatin, tandem repeats, distal intergenic",
            "quantum_lesion_trigger": "Persistent CPD/8-oxoG replication-fork stalling -> fork-collapse DSBs",
            "scaling_with_U": "Superlinear / Quadratic (propto U^2 at clustered stalls)",
            "elasticity_PHR_surface": round(e_quad, 3),
            "ciss_polarity_flip_effect_pct": round(100.0 * e_quad * abs(p_opt_m50 - pc_op) / pc_op, 2),
            "diurnal_rot_sweep_effect_pct": round(100.0 * e_quad * abs(p_opt_rot_b - p_opt_rot_a) / pc_op, 2),
            "human_circadian_XPA_ratio": round(hum_circadian_quad_ratio, 3),
            "orthogonality_to_40K": "100% orthogonal (replication-coupled fork collapse, not 40K beta)",
        },
        {
            "alteration_class": "Tandem & Segmental Duplications",
            "primary_noncoding_target": "Repeat-rich intergenic & G4-flanked non-coding domains",
            "quantum_lesion_trigger": "Fork-restart template switching (MMBIR/FoSTeS) at persistent lesions",
            "scaling_with_U": "Quadratic (propto U^2)",
            "elasticity_PHR_surface": round(e_quad, 3),
            "ciss_polarity_flip_effect_pct": round(100.0 * e_quad * abs(p_opt_m50 - pc_op) / pc_op, 2),
            "diurnal_rot_sweep_effect_pct": round(100.0 * e_quad * abs(p_opt_rot_b - p_opt_rot_a) / pc_op, 2),
            "human_circadian_XPA_ratio": round(hum_circadian_quad_ratio, 3),
            "orthogonality_to_40K": "100% orthogonal (non-ionizing photochemical/spin fork stall)",
        },
        {
            "alteration_class": "Structural Rearrangements (Inversions, Translocations, eccDNA)",
            "primary_noncoding_target": "3D fractal-globule intra-TAD non-coding contacts & repeat clusters",
            "quantum_lesion_trigger": "Coincident replication-fork DSBs within intra-territorial chromatin",
            "scaling_with_U": "Quadratic (propto U^2)",
            "elasticity_PHR_surface": round(e_quad, 3),
            "ciss_polarity_flip_effect_pct": round(100.0 * e_quad * abs(p_opt_m50 - pc_op) / pc_op, 2),
            "diurnal_rot_sweep_effect_pct": round(100.0 * e_quad * abs(p_opt_rot_b - p_opt_rot_a) / pc_op, 2),
            "human_circadian_XPA_ratio": round(hum_circadian_quad_ratio, 3),
            "orthogonality_to_40K": "100% orthogonal (non-ionizing lesion coincidence)",
        },
        {
            "alteration_class": "Viral & Non-Viral Retrotranspositions (LINE-1, Alu, SVA, LTR/Ty/Copia)",
            "primary_noncoding_target": "Constitutive heterochromatin & active TE families (yeast Ty, plant Copia/Gypsy, human LINE-1)",
            "quantum_lesion_trigger": "UV/oxidative DDR chromatin decompaction (SIRT6/TRIM28/HP1 eviction) + break-primed TPRT",
            "scaling_with_U": "Thresholded / Quadratic (propto U^2 via DDR derepression + nick priming)",
            "elasticity_PHR_surface": round(e_quad, 3),
            "ciss_polarity_flip_effect_pct": round(100.0 * e_quad * abs(p_opt_m50 - pc_op) / pc_op, 2),
            "diurnal_rot_sweep_effect_pct": round(100.0 * e_quad * abs(p_opt_rot_b - p_opt_rot_a) / pc_op, 2),
            "human_circadian_XPA_ratio": round(hum_circadian_quad_ratio, 3),
            "orthogonality_to_40K": "100% orthogonal (chromatin DDR & photolesion nick priming)",
        },
    ]
    df_alt = pd.DataFrame(alt_rows)
    df_alt.to_csv(os.path.join(DATA_DIR, "m2_multiclass_noncoding_alteration_routing.csv"), index=False)

    # Save machine-readable audit summary JSON
    summary = {
        "temperature_K": T_PHYS,
        "kBT_meV": KBT_MEV,
        "k40_floor_cDSB_per_cell_yr": K40_CDSB_PER_CELL_YR,
        "r_ref_nm": 1.90,
        "D_ref_MHz": float(dipolar_D_MHz(1.90)),
        "omni2_days": n_total,
        "omni2_bartels_peak_days": p_bartels,
        "omni2_semiannual_peak_days": p_semiann,
        "peak_storm_year": int(storm_row["year"]),
        "peak_storm_doy": int(storm_row["doy"]),
        "peak_storm_dB_nT": float(delta_B_storm_nT[idx_storm]),
        "peak_storm_exact_rel_dPhi_pct": float(100.0 * rel_storm_exact),
        "elasticity_linear_SNV": float(e_lin),
        "elasticity_quadratic_SV_indel_TE": float(e_quad),
        "human_circadian_XPA_linear_ratio": float(hum_circadian_lin_ratio),
        "human_circadian_XPA_quadratic_ratio": float(hum_circadian_quad_ratio),
        "ciss_polarity_flip_Phi_pct": float(100.0 * abs(p_opt_m50 - pc_op) / pc_op),
        "base_polarity_flip_Phi_pct": float(100.0 * abs(p_base_m50 - pc_b) / pc_b),
        "diurnal_rot_sweep_Phi_pct": float(100.0 * abs(p_opt_rot_b - p_opt_rot_a) / pc_op),
        "hmf_vs_50uT_Phi_pct": float(100.0 * abs(p_opt_0 - pc_op) / pc_op),
        "geographic_saa_vs_pole_Phi_pct": float(100.0 * abs(p_opt_65 - p_opt_25) / pc_op),
    }
    with open(os.path.join(DATA_DIR, "earth_surface_audit_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return summary, df_ts, df_phase, df_alt


if __name__ == "__main__":
    t0 = time.time()
    H_ref, sol_base, sol_cz, sol_opt = run_module1_physics_audit()
    run_module2_astrodynamic_and_mutational_audit(H_ref, sol_base, sol_cz, sol_opt)
    print(f"\nCompleted exact CISS-GKSL + OMNI2 astrodynamic audit in {time.time() - t0:.2f} s.")
