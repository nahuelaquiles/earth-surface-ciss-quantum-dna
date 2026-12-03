# Phase Boundaries for Astrodynamic Chirality-Induced Spin Selectivity in Earth-Surface DNA Mutagenesis

**Author:** Nahuel Aquiles Garcia  
**Affiliations:**  
1. Independent Researcher, GECORP, Av. Juan Manuel de Rosas 899, San Miguel del Monte, Buenos Aires, Argentina  
2. Department of Clinical Biochemistry, Aalborg University Hospital, Aalborg, Denmark  
**Correspondence:** gecorpinfo@gmail.com  
**Target Journal:** *Journal of the Royal Society Interface* (Research Article + Electronic Supplementary Material)

---

## Plain-Language Overview

Can subtle planetary and solar rhythms—such as Earth's magnetic polarity, daily rotation, or solar-wind storms—nudge how DNA mutates at Earth's surface without involving ionizing radiation?

This repository contains the complete open-quantum spin-dynamics solvers, astrodynamic forcing pipelines, open-data terrestrial genomics audits, publication figures, and LaTeX manuscript sources establishing **exact quantitative phase boundaries** for Chirality-Induced Spin Selectivity (CISS) in DNA- and chromatin-tethered radical pairs:

- **What is ruled out:** Everyday solar-wind ripples, quiet diurnal magnetic variations, even the extreme May 2024 G5 geomagnetic storm (`-412 nT`), fast-relaxing `[4Fe-4S]` repair clusters (`10 ps`), freely diffusing aqueous superoxide (`1 ns`), randomly tumbling cells, and symmetric two-site nuclear hyperfine baths cannot produce detectable mutational modulation on Earth's surface.
- **What survives (Three-Condition Selection Principle):** Detectable (`~1.6%–4.9%`) magnetic-polarity and directional modulation survives strictly inside a narrow physical window requiring:
  1. Mesoscopic donor–acceptor separation `r = 1.0–4.39 nm` with spin relaxation `tau_rel >= 0.5–1.0 us` (evaluated conservatively at `T = 310.15 K / 37 C`, which also bounds cooler ambient-temperature plants, ectotherms, and microbes at `15–25 C`);
  2. Non-zero cellular/chromatin molecular alignment (`f_align >= 6.17%` in the single-nucleus reference limit); and
  3. A strongly asymmetric **Reference–Probe** nuclear hyperfine bath (`sigma_2 << sigma_1`), where one radical partner is hyperfine-silent or nearly hyperfine-free.
- **Multi-class non-coding amplification:** Because replication-fork-collapse indels, tandem/segmental duplications, intra-TAD structural rearrangements, and DDR-primed retrotranspositions scale superlinearly (`e_quad = 1.665`) relative to point mutations (`e_lin = 0.809`), non-coding structural classes amplify spin-yield shifts by `2.06x` and reduce 80%-power event budgets by `4.24x`, completely orthogonal to the endogenous `40K` ionizing floor (`1.438e-3` cDSB cell^-1 yr^-1).
- **Empirical genomics audit & decisive laboratory test:** Auditing wild *Arabidopsis thaliana* (`n = 191`, `190` complete climate cases) and *Thlaspi arvense* (`n = 278`) transposable-element cohorts against IGRF-14 geomagnetic vectors shows that apparent raw geomagnetic correlations collapse after biogeographic control and are `6x–50x` underpowered (`MDE_80% = 23.2%–177.7%`). By contrast, *A. thaliana* UV-B/UV-C NanoSeq duplex sequencing and the `27,206`-locus epigenomic mutation-bias map confirm strong photochemical and chromatin-state mutational funnels—pointing directly to a decisive controlled laboratory test using Helmholtz magnetic-polarity inversion (`+50 uT` vs `-50 uT`) paired with duplex DNA sequencing.

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── scripts/
│   ├── 01_ciss_gksl_astrodynamic_engine.py       # Exact 1N CISS-GKSL solver, kill-switches, OMNI2 forcing & multi-class routing
│   ├── 02_verify_ciss_coherence_and_plot.py      # Coherent vs incoherent-polarization controls & Figures 1-2
│   ├── 03_multinucleus_g4_lsd1_ciss_gksl.py      # Exact 2N Liouvillians (dim H = 36), Overhauser baths, G4 & chromatin LSD1
│   ├── 03b_bath_architecture_refinement.py       # N = 256 antithetic Overhauser bath comparison & distance rescue
│   ├── 04_open_data_terrestrial_genomics_audit.py # IGRF-14 synthesis + A. thaliana, T. arvense, NanoSeq & Monroe audits
│   └── 05_stage2_publication_figures.py          # Publication Figures 3-4 (PNG + SVG)
├── data/
│   ├── inputs/
│   │   └── m2_omni2_daily_2021_2024.csv          # NASA/GSFC OMNI2 daily geomagnetic/solar-wind series (2021-2024, N = 1,461 days)
│   ├── external/
│   │   └── igrf14coeffs.txt                      # Official IAGA IGRF-14 Gauss spherical harmonic coefficients (n = 1..13)
│   ├── m1_*.csv, m2_*.csv                        # Single-nucleus kill-switches, OMNI2 time series, phase boundaries, routing
│   ├── m3_*.csv, m4*.csv, m5*.csv                # Multi-nucleus 2N, N=256 Overhauser baths, G4 & chromatin LSD1 tables
│   ├── m6_*.csv, m7*.csv, m8_*.csv, m9_*.csv     # Open-data terrestrial genomics regression & chromatin-bias tables
│   └── *.json                                    # Consolidated machine-readable numerical summaries
├── assets/
│   ├── fig1_ciss_gksl_parity_and_killswitches.{png,svg}
│   ├── fig2_earth_surface_omni2_and_phase_boundaries.{png,svg}
│   ├── fig3_multinucleus_bath_g4_lsd1_selection_principle.{png,svg}
│   └── fig4_open_data_terrestrial_genomics_audit.{png,svg}
└── manuscript/
    ├── rsif_earth_surface_ciss_quantum_dna.tex   # Main Manuscript LaTeX source (J. R. Soc. Interface format)
    ├── rsif_earth_surface_ciss_quantum_dna.pdf   # Compiled Main Manuscript PDF (22 pages)
    ├── rsif_electronic_supplementary_material.tex # Electronic Supplementary Material LaTeX source (Sections S1-S3, Tables S1-S5)
    ├── rsif_electronic_supplementary_material.pdf # Compiled Electronic Supplementary Material PDF (9 pages)
    └── references.bib                            # Complete 71-entry BibTeX database
```

---

## Reproducing the Calculations

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Reproduce All Open-Quantum Simulations, OMNI2 Forcing, and Figures 1–3

```bash
python3 scripts/01_ciss_gksl_astrodynamic_engine.py
python3 scripts/02_verify_ciss_coherence_and_plot.py
python3 scripts/03_multinucleus_g4_lsd1_ciss_gksl.py
python3 scripts/03b_bath_architecture_refinement.py
```

All outputs are written into `data/` and `assets/`. Exact numerical trace conservation holds to `< 5e-14` across all dipolar and multi-nucleus sweeps (`< 2.3e-11` at the ultra-stiff `10 ps` `[4Fe-4S]` relaxation extreme).

### 3. Reproduce the Open-Data Terrestrial Genomics Audit and Figure 4

All derived accession-level geomagnetic tables and regression outputs (`data/m6_*.csv` through `data/m9_*.csv`) are already archived in `data/`, so Figure 4 can be regenerated immediately via:

```bash
python3 scripts/05_stage2_publication_figures.py
```

To re-run `scripts/04_open_data_terrestrial_genomics_audit.py` from raw third-party archives, download the following strictly open-access datasets into `data/external/` (zero controlled-access cohorts are used):

1. **IAGA IGRF-14 coefficients** (included in `data/external/igrf14coeffs.txt`, DOI: `10.5281/zenodo.14218973`).
2. ***Arabidopsis thaliana* 1001 Genomes / TEPID & WorldClim 2.0:** Stuart et al. (2016) TEPID tables (`10.5281/zenodo.4983044`) and Clauw et al. (2022) 1001 Genomes accession & WorldClim 2.0 tables (`10.5281/zenodo.6076948`).
3. ***Thlaspi arvense* global TE polymorphism archive:** Contreras-Garrido et al. (2023) (`10.5281/zenodo.10161730`).
4. ***Arabidopsis thaliana* UV-B/UV-C NanoSeq duplex calls:** Meyer & Schmitz (2025) (`10.5281/zenodo.17155160`).
5. ***Arabidopsis thaliana* epigenomic mutation-bias dataset:** Monroe et al. (2022) (`https://github.com/greymonroe/mutation_bias_analysis`).

### 4. Recompile Manuscript & Electronic Supplementary Material PDFs

From the repository root (so `assets/` resolves cleanly for the main manuscript):

```bash
TEXINPUTS=.:./manuscript: BIBINPUTS=./manuscript: latexmk -pdf -outdir=manuscript manuscript/rsif_earth_surface_ciss_quantum_dna.tex
TEXINPUTS=.:./manuscript: BIBINPUTS=./manuscript: latexmk -pdf -outdir=manuscript manuscript/rsif_electronic_supplementary_material.tex
```

---

## Citation

If you use this code, data, or mathematical framework, please cite:

```bibtex
@misc{garcia2026_github,
  author       = {Garcia, Nahuel Aquiles},
  title        = {Code, data, and {LaTeX} sources for phase boundaries of astrodynamic chirality-induced spin selectivity in {Earth}-surface {DNA} mutagenesis},
  year         = {2026},
  howpublished = {GitHub},
  url          = {https://github.com/nahuelaquiles/earth-surface-ciss-quantum-dna}
}
```

## License

Released under the MIT License (see `LICENSE`). Third-party datasets retain their original open licenses and attributions.
