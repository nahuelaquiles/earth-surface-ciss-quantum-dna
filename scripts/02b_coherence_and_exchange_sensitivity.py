#!/usr/bin/env python3
"""
Standalone verification script for ESM Table S1 (Panels B & C):
  1. Four-way CISS coherence decomposition crossing coherent vs diagonal-only
     preparation (P_init) and recombination (P_rec) projectors, tracking local
     single-spin polarization <2 S_1z>.
  2. Exchange-coupling sensitivity J in [-3, 0, +3, +10] MHz on regime R7.
  3. Extended inter-radical distance sensitivity r in [1.90, 4.39, 6.00, 10.00] nm on R7.

Writes: data/m1_coherence_and_exchange_sensitivity.csv
"""

import os
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(REPO_ROOT, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# Exact CODATA physical constants
G_E = 2.00231930436
MU_B = 9.2740100783e-24
HBAR = 1.054571817e-34
MU_0 = 4.0 * np.pi * 1e-7
TWO_PI = 2.0 * np.pi
GAMMA_E_RAD_PER_US_PER_UT = (G_E * MU_B / HBAR) * 1e-12  # 0.176085963 rad / (us * uT)

# Spin-1/2 and spin-1 operators in dim H = 12 (e1 x e2 x 14N)
I2 = np.eye(2, dtype=np.complex128)
I3 = np.eye(3, dtype=np.complex128)
sx = 0.5 * np.array([[0, 1], [1, 0]], dtype=np.complex128)
sy = 0.5 * np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
sz = 0.5 * np.array([[1, 0], [0, -1]], dtype=np.complex128)

Ix = (1.0 / np.sqrt(2.0)) * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.complex128)
Iy = (1.0 / np.sqrt(2.0)) * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
Iz = np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=np.complex128)


def kron3(a, b, c):
    return np.kron(np.kron(a, b), c)


S1x, S1y, S1z = kron3(sx, I2, I3), kron3(sy, I2, I3), kron3(sz, I2, I3)
S2x, S2y, S2z = kron3(I2, sx, I3), kron3(I2, sy, I3), kron3(I2, sz, I3)
N1x, N1y, N1z = kron3(I2, I2, Ix), kron3(I2, I2, Iy), kron3(I2, I2, Iz)

DIM = 12
Z_NUC = 3
I_DIM = np.eye(DIM, dtype=np.complex128)
I_LIOUV = sparse.eye(DIM * DIM, format="csc", dtype=np.complex128)

# Electronic |S> and |T0> states
ket_S = np.array([0.0, 1.0, -1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0)
ket_T0 = np.array([0.0, 1.0, 1.0, 0.0], dtype=np.complex128) / np.sqrt(2.0)


def ciss_projector_electron(chi_rad, reverse=False, coherent=True):
    angle = -chi_rad if reverse else chi_rad
    c = np.cos(0.5 * angle)
    s = np.sin(0.5 * angle)
    if coherent:
        psi = c * ket_S + s * ket_T0
        return np.outer(psi, psi.conj())
    return (c * c) * np.outer(ket_S, ket_S.conj()) + (s * s) * np.outer(ket_T0, ket_T0.conj())


def dipolar_D_MHz(r_nm):
    r_m = r_nm * 1e-9
    E_J = (MU_0 / (4.0 * np.pi)) * ((G_E * MU_B) ** 2) / (r_m ** 3)
    return 1.5 * E_J / (TWO_PI * HBAR) * 1e-6


def rotation_matrix_y(beta_rad):
    cb, sb = np.cos(beta_rad), np.sin(beta_rad)
    return np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)


def build_H_int(A_par_mT=1.75, beta_hf_deg=35.0, r_nm=1.90, J_MHz=0.0):
    mT_to_rad_us = GAMMA_E_RAD_PER_US_PER_UT * 1000.0
    A_diag = np.diag([0.0, 0.0, A_par_mT]) * mT_to_rad_us
    R = rotation_matrix_y(np.deg2rad(beta_hf_deg))
    A_mat = R @ A_diag @ R.T
    S1_vec = [S1x, S1y, S1z]
    N1_vec = [N1x, N1y, N1z]
    H_int = np.zeros((DIM, DIM), dtype=np.complex128)
    for i in range(3):
        for j in range(3):
            if abs(A_mat[i, j]) > 1e-15:
                H_int += A_mat[i, j] * (S1_vec[i] @ N1_vec[j])
    S1_dot_S2 = S1x @ S2x + S1y @ S2y + S1z @ S2z
    if abs(J_MHz) > 1e-15:
        H_int += -(TWO_PI * J_MHz) * (2.0 * S1_dot_S2 + 0.5 * I_DIM)
    D_rad_us = TWO_PI * dipolar_D_MHz(r_nm)
    H_int += (2.0 / 3.0) * D_rad_us * (S1_dot_S2 - 3.0 * (S1z @ S2z))
    return H_int


def comm_superop(H):
    return sparse.csc_matrix(-1j * (np.kron(I_DIM, H) - np.kron(H.T, I_DIM)))


def anticomm_superop(P):
    return sparse.csc_matrix(-0.5 * (np.kron(I_DIM, P) + np.kron(P.T, I_DIM)))


L_ZX = comm_superop(S1x + S2x)
L_ZY = comm_superop(S1y + S2y)
L_ZZ = comm_superop(S1z + S2z)

L_REL_UNIT = np.zeros((DIM * DIM, DIM * DIM), dtype=np.complex128)
I_sq = np.eye(DIM * DIM, dtype=np.complex128)
for op in [2 * S1x, 2 * S1y, 2 * S1z, 2 * S2x, 2 * S2y, 2 * S2z]:
    L_REL_UNIT += np.kron(op.T, op) - I_sq
L_REL_UNIT = sparse.csc_matrix(0.25 * L_REL_UNIT)


def solve_phi_b(H_int, B_uT, theta_rad, phi_rad, k_b, k_f, tau_rel_us, chi_rad, prep_coh, rec_coh):
    P_init = ciss_projector_electron(chi_rad, reverse=False, coherent=prep_coh)
    P_rec = ciss_projector_electron(chi_rad, reverse=True, coherent=rec_coh)
    rho0 = np.kron(P_init, I3) / float(Z_NUC)
    P_rec_full = np.kron(P_rec, I3)
    local_pol = float(np.real(np.trace(rho0 @ (2.0 * S1z))))

    L_base = comm_superop(H_int) + k_b * anticomm_superop(P_rec_full) - k_f * I_LIOUV
    if tau_rel_us is not None and np.isfinite(tau_rel_us):
        L_base = L_base + (1.0 / tau_rel_us) * L_REL_UNIT

    w = GAMMA_E_RAD_PER_US_PER_UT * B_uT
    wx = w * np.sin(theta_rad) * np.cos(phi_rad)
    wy = w * np.sin(theta_rad) * np.sin(phi_rad)
    wz = w * np.cos(theta_rad)
    L = L_base + wx * L_ZX + wy * L_ZY + wz * L_ZZ
    rho_int = spsolve(-L, rho0.reshape(-1, order="F")).reshape((DIM, DIM), order="F")
    phi_b = float(np.real(k_b * np.trace(P_rec_full @ rho_int)))
    phi_f = float(np.real(k_f * np.trace(rho_int)))
    assert abs((phi_b + phi_f) - 1.0) < 1e-12
    return phi_b, local_pol


def main():
    rows = []
    chi_rad = np.deg2rad(60.0)

    # 1. Four-way coherence decomposition (k_b=50, k_f=0.5, tau_rel=2 us, r=1.9 nm, 17x8 Gauss-Legendre sphere)
    H_ref = build_H_int(A_par_mT=1.75, beta_hf_deg=35.0, r_nm=1.90, J_MHz=0.0)
    cos_t, w_t = np.polynomial.legendre.leggauss(17)
    thetas = np.arccos(cos_t)
    phis = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    for prep_coh, rec_coh in [(True, True), (True, False), (False, True), (False, False)]:
        mean_phi = 0.0
        max_abs_diff = 0.0
        pol = 0.0
        for i, th in enumerate(thetas):
            for ph in phis:
                pb_p, pol = solve_phi_b(H_ref, 50.0, th, ph, 50.0, 0.5, 2.0, chi_rad, prep_coh, rec_coh)
                pb_n, _ = solve_phi_b(H_ref, -50.0, th, ph, 50.0, 0.5, 2.0, chi_rad, prep_coh, rec_coh)
                mean_phi += 0.5 * w_t[i] * (1.0 / len(phis)) * pb_p
                max_abs_diff = max(max_abs_diff, abs(pb_p - pb_n))
        rel_pol = 100.0 * max_abs_diff / mean_phi
        rows.append({
            "test": "coherence_4way",
            "prep_coh": prep_coh,
            "rec_coh": rec_coh,
            "J_MHz": 0.0,
            "r_nm": 1.9,
            "local_spin_pol": pol,
            "rel_pol_pct": rel_pol,
            "rel_pol_ref_pct": np.nan,
        })

    # 2. Exchange J sensitivity on R7 (k_b=50, k_f=0.5, tau_rel=5 us, theta=55 deg, r=1.9 nm)
    th_r7 = np.deg2rad(55.0)
    for J_MHz in [-3.0, 0.0, 3.0, 10.0]:
        H_j = build_H_int(A_par_mT=1.75, beta_hf_deg=35.0, r_nm=1.90, J_MHz=J_MHz)
        pb_p, pol = solve_phi_b(H_j, 50.0, th_r7, 0.0, 50.0, 0.5, 5.0, chi_rad, True, True)
        pb_n, _ = solve_phi_b(H_j, -50.0, th_r7, 0.0, 50.0, 0.5, 5.0, chi_rad, True, True)
        rel_mean = 100.0 * abs(pb_p - pb_n) / (0.5 * (pb_p + pb_n))
        rel_ref = 100.0 * abs(pb_p - pb_n) / pb_p
        rows.append({
            "test": "exchange_J_R7",
            "prep_coh": True,
            "rec_coh": True,
            "J_MHz": J_MHz,
            "r_nm": 1.9,
            "local_spin_pol": pol,
            "rel_pol_pct": rel_mean,
            "rel_pol_ref_pct": rel_ref,
        })

    # 3. Extended distance r sensitivity on R7 (r = 1.9, 4.39, 6.0, 10.0 nm)
    for r_nm in [1.9, 4.39, 6.0, 10.0]:
        H_r = build_H_int(A_par_mT=1.75, beta_hf_deg=35.0, r_nm=r_nm, J_MHz=0.0)
        pb_p, pol = solve_phi_b(H_r, 50.0, th_r7, 0.0, 50.0, 0.5, 5.0, chi_rad, True, True)
        pb_n, _ = solve_phi_b(H_r, -50.0, th_r7, 0.0, 50.0, 0.5, 5.0, chi_rad, True, True)
        rel_mean = 100.0 * abs(pb_p - pb_n) / (0.5 * (pb_p + pb_n))
        rel_ref = 100.0 * abs(pb_p - pb_n) / pb_p
        rows.append({
            "test": "distance_ext_R7",
            "prep_coh": True,
            "rec_coh": True,
            "J_MHz": 0.0,
            "r_nm": r_nm,
            "local_spin_pol": pol,
            "rel_pol_pct": rel_mean,
            "rel_pol_ref_pct": rel_ref,
        })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(DATA_DIR, "m1_coherence_and_exchange_sensitivity.csv")
    df.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv} ({len(df)} rows)")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
