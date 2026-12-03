#!/usr/bin/env python3
"""
Stage 2A: Multi-Nucleus Hyperfine Broadening, G-Quadruplex G(N2-H)*, and
Chromatin-Tethered LSD1/KDM1A Open-Quantum CISS-GKSL Solver.

Builds directly on Stage 1 (01_ciss_gksl_astrodynamic_engine.py) while keeping all
prior folders strictly read-only. Writes structured outputs exclusively to:
  ./data/

Modules:
  M3: Exact 2-nucleus sparse Liouvillian (dim H = 36, dim L = 1296):
      - Flavin N5 + Flavin N10 on radical 1 (FAD*-)
      - Flavin N5 (FAD*-) + Indole N1 (TrpH*+) [Photolyase / Cryptochrome]
      - Flavin N5 (FAD*-) + Exocyclic N2 (G(N2-H)*) [G-quadruplex DNA]
  M4: Semiclassical multi-nucleus Overhauser nuclear spin-bath broadening
      (sigma_bath = 0.0 to 2.0 mT, i.e., 0 to 56.05 MHz) via antithetic
      3D Gaussian quadrature on both radical sites, quantifying attenuation
      of baseline MFE, CISS-Zeno directional anisotropy, CISS polarity-flip
      odd parity (B -> -B), and Earth-surface geomagnetic latitude/intensity
      contrast (23 uT SAA vs 65 uT poles).
  M5: Biological chromatin channels at T = 310.15 K:
      - Channel A: Surface photolyase/cryptochrome [FAD*- - TrpH*+]
      - Channel B: G-quadruplex [FAD*- - G(N2-H)*] (tau_rel = 0.5-25 us,
        r = 1.6-3.0 nm; grounded in Chatgilialoglu & Peluso 2024 long-lived
        G(N2-H)* lifetime 30 ns to >50 us vs duplex G*+ < 2 us)
      - Channel C1: Mammalian chromatin LSD1 [FADH* - O2*-] asymmetric
        spin-relaxation kill-switch (sweeping tau_rel(O2*-) = 1 ns to 2 us
        with tau_rel(FADH*) = 2 us)
      - Channel C2: Mammalian chromatin-tethered LSD1 [FAD*- - Trp*/G(N2-H)*]
        organic charge-transfer radical pair within r < 4.39 nm.

Author: Nahuel Aquiles Garcia (solo-author computational engine)
Date: 2026-12-02
"""

import os
import json
import time
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse.linalg import spsolve

OUT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(OUT_DIR, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# -----------------------------------------------------------------------------
# Physical Constants (matching Stage 1 identically)
# -----------------------------------------------------------------------------
GAMMA_E_RAD_PER_US_PER_UT = 0.176085963  # rad us^-1 uT^-1
MT_TO_RAD_US = GAMMA_E_RAD_PER_US_PER_UT * 1000.0
MT_TO_MHZ = 28.0249514242  # g_e * mu_B / h in MHz/mT
TWO_PI = 2.0 * np.pi
MU_0 = 4.0 * np.pi * 1e-7
HBAR = 1.054571817e-34
G_E = 2.00231930436
MU_B = 9.2740100783e-24

# Basic spin matrices
I2 = np.eye(2, dtype=np.complex128)
I3 = np.eye(3, dtype=np.complex128)
sx = 0.5 * np.array([[0, 1], [1, 0]], dtype=np.complex128)
sy = 0.5 * np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
sz = 0.5 * np.array([[1, 0], [0, -1]], dtype=np.complex128)

Ix1 = (1.0 / np.sqrt(2.0)) * np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=np.complex128)
Iy1 = (1.0 / np.sqrt(2.0)) * np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]], dtype=np.complex128)
Iz1 = np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], dtype=np.complex128)

ket_ud = np.array([0, 1, 0, 0], dtype=np.complex128)
ket_du = np.array([0, 0, 1, 0], dtype=np.complex128)
ket_S = (ket_ud - ket_du) / np.sqrt(2.0)
ket_T0 = (ket_ud + ket_du) / np.sqrt(2.0)
P_S_el = np.outer(ket_S, ket_S.conj())
P_T0_el = np.outer(ket_T0, ket_T0.conj())


def dipolar_D_MHz(r_nm):
    r_m = r_nm * 1e-9
    E_J = (MU_0 / (4.0 * np.pi)) * ((G_E * MU_B) ** 2) / (r_m ** 3)
    return 1.5 * E_J / (TWO_PI * HBAR) * 1e-6


def rot_y(beta_deg):
    b = np.deg2rad(beta_deg)
    cb, sb = np.cos(b), np.sin(b)
    return np.array([[cb, 0.0, sb], [0.0, 1.0, 0.0], [-sb, 0.0, cb]], dtype=np.float64)


def rot_z(alpha_deg):
    a = np.deg2rad(alpha_deg)
    ca, sa = np.cos(a), np.sin(a)
    return np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def ciss_proj_el(chi_rad, reverse=False, coherent=True):
    c = -chi_rad if reverse else chi_rad
    if coherent:
        psi = np.cos(0.5 * c) * ket_S + np.sin(0.5 * c) * ket_T0
        return np.outer(psi, psi.conj())
    return (np.cos(0.5 * c) ** 2) * P_S_el + (np.sin(0.5 * c) ** 2) * P_T0_el


def kron_list(mats):
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


class GeneralizedCISSGKSL:
    """
    Sparse Liouville-space CISS-GKSL solver supporting:
      - 1 spin-1 nucleus (dim = 12, L = 144x144)
      - 2 spin-1 nuclei (dim = 36, L = 1296x1296)
      - Asymmetric single-spin relaxation rates tau_rel_1_us, tau_rel_2_us
        (critical for testing [FADH* - O2*-] superoxide spin-orbit kill-switch)
      - Arbitrary static Overhauser bath fields B_bath_1_mT, B_bath_2_mT on radicals 1 & 2.
    """

    def __init__(self, n_nuclei=1):
        assert n_nuclei in (1, 2)
        self.n_nuclei = n_nuclei
        self.Z_nuc = 3 ** n_nuclei
        self.dim = 4 * self.Z_nuc
        self.I_nuc = np.eye(self.Z_nuc, dtype=np.complex128)
        self.I_dim = np.eye(self.dim, dtype=np.complex128)

        if n_nuclei == 1:
            self.S1 = [kron_list([s, I2, I3]) for s in (sx, sy, sz)]
            self.S2 = [kron_list([I2, s, I3]) for s in (sx, sy, sz)]
            self.N1 = [kron_list([I2, I2, op]) for op in (Ix1, Iy1, Iz1)]
            self.N2 = None
        else:
            self.S1 = [kron_list([s, I2, I3, I3]) for s in (sx, sy, sz)]
            self.S2 = [kron_list([I2, s, I3, I3]) for s in (sx, sy, sz)]
            self.N1 = [kron_list([I2, I2, op, I3]) for op in (Ix1, Iy1, Iz1)]
            self.N2 = [kron_list([I2, I2, I3, op]) for op in (Ix1, Iy1, Iz1)]

        # Precompute sparse commutator superoperators for S1, S2, and total S
        self.L_S1 = [self._comm(op) for op in self.S1]
        self.L_S2 = [self._comm(op) for op in self.S2]
        self.L_Stot = [self.L_S1[i] + self.L_S2[i] for i in range(3)]
        self.I_liouv = sparse.eye(self.dim * self.dim, format="csc", dtype=np.complex128)

        # Precompute separate random-field relaxation superoperators for electron 1 and electron 2
        self.L_rel_1 = self._build_single_spin_rel(self.S1)
        self.L_rel_2 = self._build_single_spin_rel(self.S2)

    def _comm(self, H):
        H_sp = sparse.csc_matrix(H)
        I_sp = sparse.eye(self.dim, format="csc", dtype=np.complex128)
        return (-1j) * (sparse.kron(I_sp, H_sp, format="csc") - sparse.kron(H_sp.T, I_sp, format="csc"))

    def _anticomm(self, P):
        P_sp = sparse.csc_matrix(P)
        I_sp = sparse.eye(self.dim, format="csc", dtype=np.complex128)
        return (-0.5) * (sparse.kron(I_sp, P_sp, format="csc") + sparse.kron(P_sp.T, I_sp, format="csc"))

    def _build_single_spin_rel(self, S_vec):
        I_sq = sparse.eye(self.dim * self.dim, format="csc", dtype=np.complex128)
        L_acc = sparse.csc_matrix((self.dim * self.dim, self.dim * self.dim), dtype=np.complex128)
        for S_op in S_vec:
            sig = sparse.csc_matrix(2.0 * S_op)
            L_acc = L_acc + (sparse.kron(sig.T, sig, format="csc") - I_sq)
        return 0.25 * L_acc  # T1 = T2 = tau_rel when multiplied by (1 / tau_rel)

    def build_H_int(
        self,
        A1_diag_mT=(0.0, 0.0, 1.75),
        A1_euler_deg=(0.0, 35.0),  # (alpha_z, beta_y)
        A2_diag_mT=None,
        A2_euler_deg=(0.0, 35.0),
        A2_on_radical=1,  # 1 -> FAD N10; 2 -> Trp N1 or G(N2-H)* N2
        r_nm=1.90,
        J_MHz=0.0,
        include_dipolar=True,
    ):
        H = np.zeros((self.dim, self.dim), dtype=np.complex128)

        # Nucleus 1 always on radical 1
        R1 = rot_z(A1_euler_deg[0]) @ rot_y(A1_euler_deg[1])
        A1 = R1 @ np.diag(A1_diag_mT) @ R1.T * MT_TO_RAD_US
        for i in range(3):
            for j in range(3):
                if abs(A1[i, j]) > 1e-14:
                    H += A1[i, j] * (self.S1[i] @ self.N1[j])

        # Nucleus 2 if 2-nucleus model
        if self.n_nuclei == 2 and A2_diag_mT is not None:
            R2 = rot_z(A2_euler_deg[0]) @ rot_y(A2_euler_deg[1])
            A2 = R2 @ np.diag(A2_diag_mT) @ R2.T * MT_TO_RAD_US
            S_target = self.S1 if A2_on_radical == 1 else self.S2
            for i in range(3):
                for j in range(3):
                    if abs(A2[i, j]) > 1e-14:
                        H += A2[i, j] * (S_target[i] @ self.N2[j])

        # Exchange
        S1_dot_S2 = self.S1[0] @ self.S2[0] + self.S1[1] @ self.S2[1] + self.S1[2] @ self.S2[2]
        if abs(J_MHz) > 1e-14:
            H += -TWO_PI * J_MHz * (2.0 * S1_dot_S2 + 0.5 * self.I_dim)

        # Dipolar along chiral z-axis
        if include_dipolar and r_nm is not None:
            D_rad = TWO_PI * dipolar_D_MHz(r_nm)
            H += (2.0 / 3.0) * D_rad * (S1_dot_S2 - 3.0 * (self.S1[2] @ self.S2[2]))

        return H

    def prepare_base(
        self,
        H_int,
        k_b_per_us=50.0,
        k_f_per_us=0.5,
        tau_rel_1_us=2.0,
        tau_rel_2_us=2.0,
        chi_deg=60.0,
        ciss_on_recomb=True,
        ciss_coherent=True,
    ):
        chi_rad = np.deg2rad(chi_deg)
        P_init_el = ciss_proj_el(chi_rad, reverse=False, coherent=ciss_coherent)
        rho0 = np.kron(P_init_el, self.I_nuc) / float(self.Z_nuc)
        rho0_vec = rho0.reshape(-1, order="F")

        P_rec_el = ciss_proj_el(chi_rad, reverse=True, coherent=ciss_coherent) if ciss_on_recomb else P_S_el
        P_rec = np.kron(P_rec_el, self.I_nuc)

        L_static = self._comm(H_int) + k_b_per_us * self._anticomm(P_rec) - k_f_per_us * self.I_liouv
        if tau_rel_1_us is not None and np.isfinite(tau_rel_1_us) and tau_rel_1_us > 0:
            L_static = L_static + (1.0 / tau_rel_1_us) * self.L_rel_1
        if tau_rel_2_us is not None and np.isfinite(tau_rel_2_us) and tau_rel_2_us > 0:
            L_static = L_static + (1.0 / tau_rel_2_us) * self.L_rel_2

        # Row vector for Tr(P_rec @ rho) and Tr(rho)
        rec_bra = P_rec.T.reshape(-1, order="F")
        tr_bra = self.I_dim.T.reshape(-1, order="F")

        out = {
            "L_static": L_static.tocsc(),
            "rho0_vec": rho0_vec,
            "rec_bra": rec_bra,
            "tr_bra": tr_bra,
            "k_b": float(k_b_per_us),
            "k_f": float(k_f_per_us),
        }
        if self.n_nuclei == 1:
            out["L_static_dense"] = L_static.toarray()
            if not hasattr(self, "L_Stot_dense"):
                self.L_Stot_dense = [m.toarray() for m in self.L_Stot]
                self.L_S1_dense = [m.toarray() for m in self.L_S1]
                self.L_S2_dense = [m.toarray() for m in self.L_S2]
        return out

    def solve_yield(self, prep, B_uT, theta_deg=0.0, phi_deg=0.0, B_bath_1_mT=None, B_bath_2_mT=None):
        th = np.deg2rad(theta_deg)
        ph = np.deg2rad(phi_deg)
        om = GAMMA_E_RAD_PER_US_PER_UT * B_uT
        bx, by, bz = om * np.sin(th) * np.cos(ph), om * np.sin(th) * np.sin(ph), om * np.cos(th)
        if self.n_nuclei == 1:
            L = prep["L_static_dense"] + bx * self.L_Stot_dense[0] + by * self.L_Stot_dense[1] + bz * self.L_Stot_dense[2]
            if B_bath_1_mT is not None:
                o1 = MT_TO_RAD_US * np.asarray(B_bath_1_mT, dtype=np.float64)
                L = L + o1[0] * self.L_S1_dense[0] + o1[1] * self.L_S1_dense[1] + o1[2] * self.L_S1_dense[2]
            if B_bath_2_mT is not None:
                o2 = MT_TO_RAD_US * np.asarray(B_bath_2_mT, dtype=np.float64)
                L = L + o2[0] * self.L_S2_dense[0] + o2[1] * self.L_S2_dense[1] + o2[2] * self.L_S2_dense[2]
            x = np.linalg.solve(-L, prep["rho0_vec"])
        else:
            L = prep["L_static"] + bx * self.L_Stot[0] + by * self.L_Stot[1] + bz * self.L_Stot[2]
            if B_bath_1_mT is not None:
                o1 = MT_TO_RAD_US * np.asarray(B_bath_1_mT, dtype=np.float64)
                L = L + o1[0] * self.L_S1[0] + o1[1] * self.L_S1[1] + o1[2] * self.L_S1[2]
            if B_bath_2_mT is not None:
                o2 = MT_TO_RAD_US * np.asarray(B_bath_2_mT, dtype=np.float64)
                L = L + o2[0] * self.L_S2[0] + o2[1] * self.L_S2[1] + o2[2] * self.L_S2[2]
            x = spsolve(-L.tocsc(), prep["rho0_vec"])
        phi_b = float(np.real(prep["k_b"] * np.dot(prep["rec_bra"], x)))
        phi_f = float(np.real(prep["k_f"] * np.dot(prep["tr_bra"], x)))
        err = abs(phi_b + phi_f - 1.0)
        return phi_b, phi_f, err


def run_stage_2a():
    t0 = time.time()
    print("=" * 80)
    print("STAGE 2A: MULTI-NUCLEUS HYPERFINE BROADENING, G-QUADRUPLEX & LSD1 CISS-GKSL")
    print("=" * 80)

    solver1 = GeneralizedCISSGKSL(n_nuclei=1)
    solver2 = GeneralizedCISSGKSL(n_nuclei=2)

    # -------------------------------------------------------------------------
    # MODULE M3: Exact 2-Nucleus Sparse Liouvillian Benchmark (dim H=36, L=1296)
    # -------------------------------------------------------------------------
    print("\n[M3] Exact 2-nucleus sparse Liouvillian benchmark (dim=36, L=1296x1296)...")
    thetas_13 = np.linspace(0.0, 180.0, 13)  # 15 deg resolution

    m3_configs = [
        # (name, solver, H_kwargs, k_b, k_f, tau1, tau2, chi_deg)
        ("1N_FAD_N5_base", solver1, dict(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), r_nm=1.90), 50.0, 0.5, 2.0, 2.0, 0.0),
        ("1N_FAD_N5_CISS60", solver1, dict(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), r_nm=1.90), 50.0, 0.5, 2.0, 2.0, 60.0),
        ("2N_FAD_N5_N10_base", solver2, dict(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), A2_diag_mT=(0, 0, 0.605), A2_euler_deg=(0, 35), A2_on_radical=1, r_nm=1.90), 50.0, 0.5, 2.0, 2.0, 0.0),
        ("2N_FAD_N5_N10_CISS60", solver2, dict(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), A2_diag_mT=(0, 0, 0.605), A2_euler_deg=(0, 35), A2_on_radical=1, r_nm=1.90), 50.0, 0.5, 2.0, 2.0, 60.0),
        ("2N_FAD_N5_Trp_N1_base", solver2, dict(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), A2_diag_mT=(0, 0, 1.08), A2_euler_deg=(40, 65), A2_on_radical=2, r_nm=1.90), 50.0, 0.5, 2.0, 2.0, 0.0),
        ("2N_FAD_N5_Trp_N1_CISS60", solver2, dict(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), A2_diag_mT=(0, 0, 1.08), A2_euler_deg=(40, 65), A2_on_radical=2, r_nm=1.90), 50.0, 0.5, 2.0, 2.0, 60.0),
        ("2N_FAD_N5_G4_N2_base", solver2, dict(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), A2_diag_mT=(0, 0, 1.30), A2_euler_deg=(30, 60), A2_on_radical=2, r_nm=2.00), 50.0, 0.5, 5.0, 5.0, 0.0),
        ("2N_FAD_N5_G4_N2_CISS60", solver2, dict(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), A2_diag_mT=(0, 0, 1.30), A2_euler_deg=(30, 60), A2_on_radical=2, r_nm=2.00), 50.0, 0.5, 5.0, 5.0, 60.0),
        ("2N_FAD_N5_G4_N2_CISS60_tau20us", solver2, dict(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), A2_diag_mT=(0, 0, 1.30), A2_euler_deg=(30, 60), A2_on_radical=2, r_nm=2.00), 50.0, 0.5, 20.0, 20.0, 60.0),
    ]

    m3_rows = []
    for name, slv, h_kw, kb, kf, t1, t2, chi in m3_configs:
        ts = time.time()
        H_int = slv.build_H_int(**h_kw)
        prep = slv.prepare_base(H_int, k_b_per_us=kb, k_f_per_us=kf, tau_rel_1_us=t1, tau_rel_2_us=t2, chi_deg=chi)
        phi0, _, e0 = slv.solve_yield(prep, 0.0, 0.0)
        phis_pos = []
        phis_neg = []
        max_err = e0
        for th in thetas_13:
            pb_p, _, ep = slv.solve_yield(prep, 50.0, th, 0.0)
            pb_m, _, em = slv.solve_yield(prep, -50.0, th, 0.0)
            phis_pos.append(pb_p)
            phis_neg.append(pb_m)
            max_err = max(max_err, ep, em)
        phis_pos = np.array(phis_pos)
        phis_neg = np.array(phis_neg)
        phis_all = np.concatenate([phis_pos, phis_neg])
        # True full-vector magnetic-field inversion: B -> -B at each orientation (theta, phi=0)
        mean_50 = float(np.mean(phis_all))
        rel_aniso_pct = 100.0 * (np.max(phis_all) - np.min(phis_all)) / mean_50
        rel_pol_pct = 100.0 * np.max(np.abs(phis_pos - phis_neg)) / mean_50
        # Geographic SAA (23 uT, I=-40 deg -> theta = 90 - I = 130 deg from downward vertical)
        # vs Pole (65 uT, I=+85 deg -> theta = 90 - I = 5 deg) and Equator (35 uT, I=0 -> theta = 90 deg)
        p_saa, _, e_saa = slv.solve_yield(prep, 23.0, 130.0, 0.0)
        p_pole, _, e_pol = slv.solve_yield(prep, 65.0, 5.0, 0.0)
        p_eq, _, e_eq = slv.solve_yield(prep, 35.0, 90.0, 0.0)
        max_err = max(max_err, e_saa, e_pol, e_eq)
        rel_geo_saa_pole_pct = 100.0 * (p_pole - p_saa) / (0.5 * (p_pole + p_saa))
        rel_geo_eq_pole_pct = 100.0 * (p_pole - p_eq) / (0.5 * (p_pole + p_eq))
        rel_hmf_pct = 100.0 * (mean_50 - phi0) / phi0
        dt = time.time() - ts
        row = {
            "model": name,
            "n_nuclei": slv.n_nuclei,
            "hilbert_dim": slv.dim,
            "chi_deg": chi,
            "r_nm": h_kw["r_nm"],
            "tau_rel_us": t1,
            "phi_0uT": phi0,
            "phi_mean_50uT": mean_50,
            "rel_hmf_vs_50uT_pct": rel_hmf_pct,
            "rel_anisotropy_50uT_pct": rel_aniso_pct,
            "rel_polarity_flip_50uT_pct": rel_pol_pct,
            "rel_geo_pole_vs_saa_pct": rel_geo_saa_pole_pct,
            "rel_geo_pole_vs_eq_pct": rel_geo_eq_pole_pct,
            "max_trace_err": max_err,
            "wall_s": dt,
        }
        m3_rows.append(row)
        print(
            f"  {name:30s} | dim={slv.dim:2d} | aniso={rel_aniso_pct:6.3f}% | "
            f"pol_flip={rel_pol_pct:6.3f}% | pole_vs_saa={rel_geo_saa_pole_pct:+6.3f}% | "
            f"err={max_err:.1e} ({dt:.2f}s)"
        )

    df_m3 = pd.DataFrame(m3_rows)
    df_m3.to_csv(os.path.join(DATA_DIR, "m3_exact_2nucleus_ciss_benchmark.csv"), index=False)

    # -------------------------------------------------------------------------
    # MODULE M4: Multi-Nucleus Overhauser Nuclear Spin-Bath Broadening Sweep
    # -------------------------------------------------------------------------
    print("\n[M4] Semiclassical multi-nucleus Overhauser bath broadening (0 - 2.0 mT / 0 - 56 MHz)...")
    # Deterministic antithetic 3D Gaussian samples (48 pairs -> 96 bath realizations per site!)
    rng = np.random.default_rng(20261202)
    n_half = 48
    Z1_half = rng.standard_normal((n_half, 3))
    Z2_half = rng.standard_normal((n_half, 3))
    Z1 = np.vstack([Z1_half, -Z1_half])  # exact zero mean, N = 96
    Z2 = np.vstack([Z2_half, -Z2_half])
    # Exact unit variance standardization per axis for zero Monte Carlo variance drift
    Z1 = Z1 / np.std(Z1, axis=0, keepdims=True)
    Z2 = Z2 / np.std(Z2, axis=0, keepdims=True)

    H_1n = solver1.build_H_int(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), r_nm=1.90)
    prep_base_1n = solver1.prepare_base(H_1n, k_b_per_us=50.0, k_f_per_us=0.5, tau_rel_1_us=2.0, tau_rel_2_us=2.0, chi_deg=0.0)
    prep_ciss45_1n = solver1.prepare_base(H_1n, k_b_per_us=50.0, k_f_per_us=0.5, tau_rel_1_us=2.0, tau_rel_2_us=2.0, chi_deg=45.0)
    prep_ciss60_1n = solver1.prepare_base(H_1n, k_b_per_us=50.0, k_f_per_us=0.5, tau_rel_1_us=2.0, tau_rel_2_us=2.0, chi_deg=60.0)

    sigma_list_mT = [0.0, 0.1, 0.25, 0.45, 0.65, 1.0, 1.5, 2.0]
    m4_rows = []
    # Evaluate 4 canonical field vectors per bath realization:
    #   +z (50 uT, th=0), -z (50 uT, th=180), eq (35 uT, th=90), pole (65 uT, th=5), saa (23 uT, th=50), HMF (0 uT)
    for sig_mT in sigma_list_mT:
        for label, prep, chi in [
            ("Baseline_chi0", prep_base_1n, 0.0),
            ("CISS_chi45", prep_ciss45_1n, 45.0),
            ("CISS_chi60", prep_ciss60_1n, 60.0),
        ]:
            if sig_mT == 0.0:
                b1_arr = np.zeros((1, 3))
                b2_arr = np.zeros((1, 3))
            else:
                b1_arr = sig_mT * Z1
                b2_arr = sig_mT * Z2

            n_samp = len(b1_arr)
            p_plus = np.zeros(n_samp)
            p_minus = np.zeros(n_samp)
            p_eq = np.zeros(n_samp)
            p_pole = np.zeros(n_samp)
            p_saa = np.zeros(n_samp)
            p_hmf = np.zeros(n_samp)
            max_err = 0.0
            for idx in range(n_samp):
                b1, b2 = b1_arr[idx], b2_arr[idx]
                p_plus[idx], _, e1 = solver1.solve_yield(prep, 50.0, 0.0, 0.0, b1, b2)
                p_minus[idx], _, e2 = solver1.solve_yield(prep, 50.0, 180.0, 0.0, b1, b2)
                p_eq[idx], _, e3 = solver1.solve_yield(prep, 35.0, 90.0, 0.0, b1, b2)
                p_pole[idx], _, e4 = solver1.solve_yield(prep, 65.0, 5.0, 0.0, b1, b2)
                p_saa[idx], _, e5 = solver1.solve_yield(prep, 23.0, 50.0, 0.0, b1, b2)
                p_hmf[idx], _, e6 = solver1.solve_yield(prep, 0.0, 0.0, 0.0, b1, b2)
                max_err = max(max_err, e1, e2, e3, e4, e5, e6)

            mp, mm, meq, mpol, msaa, mhmf = (
                float(np.mean(p_plus)),
                float(np.mean(p_minus)),
                float(np.mean(p_eq)),
                float(np.mean(p_pole)),
                float(np.mean(p_saa)),
                float(np.mean(p_hmf)),
            )
            mean_50 = 0.5 * (mp + mm)
            rel_pol_pct = 100.0 * abs(mp - mm) / mean_50
            rel_pol_se_pct = 100.0 * float(np.std(p_plus - p_minus, ddof=1) / np.sqrt(n_samp)) / mean_50 if n_samp > 1 else 0.0
            rel_aniso_z_eq_pct = 100.0 * abs(mp - meq) / (0.5 * (mp + meq))
            rel_pole_vs_saa_pct = 100.0 * (mpol - msaa) / (0.5 * (mpol + msaa))
            rel_pole_vs_eq_pct = 100.0 * (mpol - meq) / (0.5 * (mpol + meq))
            rel_hmf_pct = 100.0 * (mean_50 - mhmf) / mhmf

            m4_rows.append({
                "regime": label,
                "chi_deg": chi,
                "sigma_bath_mT": sig_mT,
                "sigma_bath_MHz": sig_mT * MT_TO_MHZ,
                "n_bath_samples": n_samp,
                "phi_plus50uT": mp,
                "phi_minus50uT": mm,
                "phi_0uT": mhmf,
                "rel_polarity_flip_pct": rel_pol_pct,
                "rel_polarity_flip_se_pct": rel_pol_se_pct,
                "rel_aniso_z_vs_eq_pct": rel_aniso_z_eq_pct,
                "rel_geo_pole_vs_saa_pct": rel_pole_vs_saa_pct,
                "rel_geo_pole_vs_eq_pct": rel_pole_vs_eq_pct,
                "rel_hmf_vs_50uT_pct": rel_hmf_pct,
                "max_trace_err": max_err,
            })

    df_m4 = pd.DataFrame(m4_rows)
    # Compute survival fraction relative to sigma=0 for each regime
    for reg in df_m4["regime"].unique():
        mask = df_m4["regime"] == reg
        base_pol = float(df_m4.loc[mask & (df_m4["sigma_bath_mT"] == 0.0), "rel_polarity_flip_pct"].iloc[0])
        base_geo = float(df_m4.loc[mask & (df_m4["sigma_bath_mT"] == 0.0), "rel_geo_pole_vs_saa_pct"].iloc[0])
        df_m4.loc[mask, "polarity_retention_frac"] = (
            df_m4.loc[mask, "rel_polarity_flip_pct"] / base_pol if base_pol > 1e-9 else np.nan
        )
        df_m4.loc[mask, "geo_retention_frac"] = (
            df_m4.loc[mask, "rel_geo_pole_vs_saa_pct"] / base_geo if abs(base_geo) > 1e-9 else np.nan
        )
    df_m4.to_csv(os.path.join(DATA_DIR, "m4_overhauser_multinucleus_broadening.csv"), index=False)
    print(
        df_m4[df_m4["regime"] == "CISS_chi60"][
            ["sigma_bath_mT", "sigma_bath_MHz", "rel_polarity_flip_pct", "polarity_retention_frac", "rel_geo_pole_vs_saa_pct", "geo_retention_frac"]
        ].to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # MODULE M5A: G-Quadruplex [FAD*- - G(N2-H)*] Lifetime & Distance Map
    #   (Including realistic flavin + guanine Overhauser bath: sig1=0.45 mT, sig2=0.35 mT)
    # -------------------------------------------------------------------------
    print("\n[M5A] G-quadruplex [FAD*- - G(N2-H)*] parameter map with realistic nuclear spin bath...")
    b1_g4 = 0.45 * Z1[:48]
    b2_g4 = 0.35 * Z2[:48]  # 48 samples (24 antithetic pairs)
    b1_g4 = np.vstack([0.45 * Z1_half[:24], -0.45 * Z1_half[:24]])
    b2_g4 = np.vstack([0.35 * Z2_half[:24], -0.35 * Z2_half[:24]])

    m5a_rows = []
    for r_nm in [1.6, 2.0, 2.5, 3.0]:
        H_g4 = solver1.build_H_int(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), r_nm=r_nm)
        for tau_us in [0.5, 2.0, 5.0, 10.0, 25.0]:
            for chi in [0.0, 45.0, 60.0]:
                prep = solver1.prepare_base(H_g4, k_b_per_us=50.0, k_f_per_us=0.5, tau_rel_1_us=tau_us, tau_rel_2_us=tau_us, chi_deg=chi)
                pp = np.zeros(len(b1_g4))
                pm = np.zeros(len(b1_g4))
                ppole = np.zeros(len(b1_g4))
                psaa = np.zeros(len(b1_g4))
                peq = np.zeros(len(b1_g4))
                max_err = 0.0
                for idx in range(len(b1_g4)):
                    pp[idx], _, e1 = solver1.solve_yield(prep, 50.0, 0.0, 0.0, b1_g4[idx], b2_g4[idx])
                    pm[idx], _, e2 = solver1.solve_yield(prep, 50.0, 180.0, 0.0, b1_g4[idx], b2_g4[idx])
                    ppole[idx], _, e3 = solver1.solve_yield(prep, 65.0, 5.0, 0.0, b1_g4[idx], b2_g4[idx])
                    psaa[idx], _, e4 = solver1.solve_yield(prep, 23.0, 50.0, 0.0, b1_g4[idx], b2_g4[idx])
                    peq[idx], _, e5 = solver1.solve_yield(prep, 35.0, 90.0, 0.0, b1_g4[idx], b2_g4[idx])
                    max_err = max(max_err, e1, e2, e3, e4, e5)
                mean50 = 0.5 * (float(np.mean(pp)) + float(np.mean(pm)))
                rel_pol = 100.0 * abs(float(np.mean(pp)) - float(np.mean(pm))) / mean50
                rel_saa_pole = 100.0 * (float(np.mean(ppole)) - float(np.mean(psaa))) / (0.5 * (float(np.mean(ppole)) + float(np.mean(psaa))))
                rel_eq_pole = 100.0 * (float(np.mean(ppole)) - float(np.mean(peq))) / (0.5 * (float(np.mean(ppole)) + float(np.mean(peq))))
                m5a_rows.append({
                    "channel": "G4_FAD_GN2H",
                    "r_nm": r_nm,
                    "D_MHz": dipolar_D_MHz(r_nm),
                    "tau_rel_us": tau_us,
                    "chi_deg": chi,
                    "sigma_bath_1_mT": 0.45,
                    "sigma_bath_2_mT": 0.35,
                    "rel_polarity_flip_pct": rel_pol,
                    "rel_geo_pole_vs_saa_pct": rel_saa_pole,
                    "rel_geo_pole_vs_eq_pct": rel_eq_pole,
                    "SV_polarity_shift_pct": rel_pol * 1.6653866846940093,  # Stage 1 quadratic elasticity
                    "SV_geo_pole_vs_saa_pct": abs(rel_saa_pole) * 1.6653866846940093,
                    "max_trace_err": max_err,
                })

    df_m5a = pd.DataFrame(m5a_rows)
    df_m5a.to_csv(os.path.join(DATA_DIR, "m5a_gquadruplex_ciss_bath_map.csv"), index=False)
    print(
        df_m5a[(df_m5a["chi_deg"] == 60.0) & (df_m5a["r_nm"].isin([2.0, 2.5]))][
            ["r_nm", "D_MHz", "tau_rel_us", "rel_polarity_flip_pct", "rel_geo_pole_vs_saa_pct", "SV_polarity_shift_pct"]
        ].to_string(index=False)
    )

    # -------------------------------------------------------------------------
    # MODULE M5B: Mammalian Chromatin LSD1 / KDM1A
    #   Compare [FADH* - O2*-] (asymmetric superoxide spin-orbit kill-switch)
    #   vs. chromatin-tethered organic pair [FAD*- - Trp*/G(N2-H)*]
    # -------------------------------------------------------------------------
    print("\n[M5B] Mammalian chromatin LSD1/KDM1A: [FADH* - O2*-] kill-switch vs organic radical pair...")
    H_lsd1 = solver1.build_H_int(A1_diag_mT=(0, 0, 1.75), A1_euler_deg=(0, 35), r_nm=2.00)
    # Bath on radical 1 (FADH* ~ 0.45 mT); zero nuclear hyperfine on 16O2*- (I=0)
    b1_lsd = np.vstack([0.45 * Z1_half[:24], -0.45 * Z1_half[:24]])
    b2_zero = np.zeros_like(b1_lsd)
    b2_org = np.vstack([0.45 * Z2_half[:24], -0.45 * Z2_half[:24]])

    m5b_rows = []
    for subchannel, b2_arr, tau2_list in [
        ("LSD1_FADH_O2_superoxide", b2_zero, [0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0]),
        ("LSD1_FAD_organic_chromatin", b2_org, [0.5, 1.0, 2.0, 5.0, 10.0]),
    ]:
        for tau2 in tau2_list:
            tau1 = 2.0 if "superoxide" in subchannel else tau2
            for chi in [0.0, 60.0]:
                prep = solver1.prepare_base(H_lsd1, k_b_per_us=50.0, k_f_per_us=0.5, tau_rel_1_us=tau1, tau_rel_2_us=tau2, chi_deg=chi)
                pp = np.zeros(len(b1_lsd))
                pm = np.zeros(len(b1_lsd))
                ppole = np.zeros(len(b1_lsd))
                psaa = np.zeros(len(b1_lsd))
                phmf = np.zeros(len(b1_lsd))
                max_err = 0.0
                for idx in range(len(b1_lsd)):
                    pp[idx], _, e1 = solver1.solve_yield(prep, 50.0, 0.0, 0.0, b1_lsd[idx], b2_arr[idx])
                    pm[idx], _, e2 = solver1.solve_yield(prep, 50.0, 180.0, 0.0, b1_lsd[idx], b2_arr[idx])
                    ppole[idx], _, e3 = solver1.solve_yield(prep, 65.0, 5.0, 0.0, b1_lsd[idx], b2_arr[idx])
                    psaa[idx], _, e4 = solver1.solve_yield(prep, 23.0, 50.0, 0.0, b1_lsd[idx], b2_arr[idx])
                    phmf[idx], _, e5 = solver1.solve_yield(prep, 0.0, 0.0, 0.0, b1_lsd[idx], b2_arr[idx])
                    max_err = max(max_err, e1, e2, e3, e4, e5)
                mean50 = 0.5 * (float(np.mean(pp)) + float(np.mean(pm)))
                rel_pol = 100.0 * abs(float(np.mean(pp)) - float(np.mean(pm))) / mean50
                rel_saa_pole = 100.0 * (float(np.mean(ppole)) - float(np.mean(psaa))) / (0.5 * (float(np.mean(ppole)) + float(np.mean(psaa))))
                rel_hmf = 100.0 * (mean50 - float(np.mean(phmf))) / float(np.mean(phmf))
                status = (
                    "KILLED (<0.1%)" if (rel_pol < 0.1 and abs(rel_saa_pole) < 0.1)
                    else ("MARGINAL (0.1-1%)" if (rel_pol < 1.0 and abs(rel_saa_pole) < 1.0) else "VIABLE (>=1%)")
                )
                m5b_rows.append({
                    "subchannel": subchannel,
                    "chi_deg": chi,
                    "tau_rel_1_us": tau1,
                    "tau_rel_2_us": tau2,
                    "tau2_over_T_Larmor": tau2 / 0.71365,
                    "rel_polarity_flip_pct": rel_pol,
                    "rel_geo_pole_vs_saa_pct": rel_saa_pole,
                    "rel_hmf_vs_50uT_pct": rel_hmf,
                    "status": status,
                    "max_trace_err": max_err,
                })

    df_m5b = pd.DataFrame(m5b_rows)
    df_m5b.to_csv(os.path.join(DATA_DIR, "m5b_lsd1_superoxide_vs_organic_chromatin.csv"), index=False)
    print(
        df_m5b[df_m5b["chi_deg"] == 60.0][
            ["subchannel", "tau_rel_1_us", "tau_rel_2_us", "rel_polarity_flip_pct", "rel_geo_pole_vs_saa_pct", "status"]
        ].to_string(index=False)
    )

    # Save compact Stage 2A JSON summary
    summary_2a = {
        "wall_seconds": round(time.time() - t0, 2),
        "exact_2N_FAD_N5_N10_CISS60_pol_flip_pct": float(df_m3.loc[df_m3["model"] == "2N_FAD_N5_N10_CISS60", "rel_polarity_flip_50uT_pct"].iloc[0]),
        "exact_2N_FAD_N5_Trp_N1_CISS60_pol_flip_pct": float(df_m3.loc[df_m3["model"] == "2N_FAD_N5_Trp_N1_CISS60", "rel_polarity_flip_50uT_pct"].iloc[0]),
        "exact_2N_FAD_N5_G4_N2_CISS60_tau5us_pol_flip_pct": float(df_m3.loc[df_m3["model"] == "2N_FAD_N5_G4_N2_CISS60", "rel_polarity_flip_50uT_pct"].iloc[0]),
        "exact_2N_FAD_N5_G4_N2_CISS60_tau20us_pol_flip_pct": float(df_m3.loc[df_m3["model"] == "2N_FAD_N5_G4_N2_CISS60_tau20us", "rel_polarity_flip_50uT_pct"].iloc[0]),
        "overhauser_CISS60_pol_flip_at_0mT_pct": float(df_m4.loc[(df_m4["regime"] == "CISS_chi60") & (df_m4["sigma_bath_mT"] == 0.0), "rel_polarity_flip_pct"].iloc[0]),
        "overhauser_CISS60_pol_flip_at_0.45mT_pct": float(df_m4.loc[(df_m4["regime"] == "CISS_chi60") & (df_m4["sigma_bath_mT"] == 0.45), "rel_polarity_flip_pct"].iloc[0]),
        "overhauser_CISS60_pol_flip_at_1.0mT_pct": float(df_m4.loc[(df_m4["regime"] == "CISS_chi60") & (df_m4["sigma_bath_mT"] == 1.0), "rel_polarity_flip_pct"].iloc[0]),
        "overhauser_CISS60_pol_flip_at_2.0mT_pct": float(df_m4.loc[(df_m4["regime"] == "CISS_chi60") & (df_m4["sigma_bath_mT"] == 2.0), "rel_polarity_flip_pct"].iloc[0]),
        "lsd1_O2_1ns_CISS60_pol_flip_pct": float(df_m5b.loc[(df_m5b["subchannel"] == "LSD1_FADH_O2_superoxide") & (df_m5b["chi_deg"] == 60.0) & (df_m5b["tau_rel_2_us"] == 0.001), "rel_polarity_flip_pct"].iloc[0]),
        "lsd1_O2_10ns_CISS60_pol_flip_pct": float(df_m5b.loc[(df_m5b["subchannel"] == "LSD1_FADH_O2_superoxide") & (df_m5b["chi_deg"] == 60.0) & (df_m5b["tau_rel_2_us"] == 0.01), "rel_polarity_flip_pct"].iloc[0]),
        "lsd1_O2_500ns_CISS60_pol_flip_pct": float(df_m5b.loc[(df_m5b["subchannel"] == "LSD1_FADH_O2_superoxide") & (df_m5b["chi_deg"] == 60.0) & (df_m5b["tau_rel_2_us"] == 0.5), "rel_polarity_flip_pct"].iloc[0]),
        "lsd1_organic_5us_CISS60_pol_flip_pct": float(df_m5b.loc[(df_m5b["subchannel"] == "LSD1_FAD_organic_chromatin") & (df_m5b["chi_deg"] == 60.0) & (df_m5b["tau_rel_2_us"] == 5.0), "rel_polarity_flip_pct"].iloc[0]),
        "max_trace_err_all": float(max(df_m3["max_trace_err"].max(), df_m4["max_trace_err"].max(), df_m5a["max_trace_err"].max(), df_m5b["max_trace_err"].max())),
    }
    with open(os.path.join(DATA_DIR, "stage2a_quantum_summary.json"), "w") as f:
        json.dump(summary_2a, f, indent=2)
    print("\nSaved Stage 2A tables & stage2a_quantum_summary.json in", round(time.time() - t0, 2), "s")


if __name__ == "__main__":
    run_stage_2a()
