# Phase Boundaries for Astrodynamic Chirality-Induced Spin Selectivity in Earth-Surface DNA Mutagenesis

**Author:** Nahuel Aquiles Garcia  
**ORCID:** [0000-0001-6903-9972](https://orcid.org/0000-0001-6903-9972)  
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
- **What survives (Three-Condition Selection Principle):** Detectable (`1.65%–4.90%`) magnetic-polarity and directional modulation survives strictly inside a narrow physical window requiring:
  1. Mesoscopic donor–acceptor separation `r = 1.0–4.39 nm` with spin relaxation `tau_rel >= 0.5–1.0 us` (swept parametrically across `10 ps–25 us` at the `T = 310.15 K` reference point, bracketing warm-blooded mammals and `15–25 C` ambient-temperature plants, ectotherms, and microbes);
  2. Non-zero cellular/chromatin molecular alignment (`f_align >= 6.17%` in the single-nucleus reference limit); and
  3. A strongly asymmetric **Reference–Probe** nuclear hyperfine bath (`sigma_2 << sigma_1`), where one radical partner is hyperfine-silent or nearly hyperfine-free. Exact two-nucleus benchmarks under full-vector inversion (`+50 uT` vs `-50 uT`) give `8.46%` single-site (`FAD N5+N10`) vs `3.16%` two-site (`FAD N5+Trp N1`, a `2.67x` reduction), and `N = 256` antithetic Overhauser baths (`128` independent pairs) collapse isotropic two-site pairs (`<= 0.11%`) while Reference–Probe pairs rescue `1.65 ± 0.16%` (`1.9 nm`) to `4.90 ± 0.89%` (`2.5 nm, sigma_1 = 1.00 mT`).
- **Photolyase kinetic bridge & multi-class routing:** Distinguishing ultrafast catalytic CPD cleavage (`~700 ps`) from the microsecond-scale flavin–tryptophan photoactivation/redox radical pair that sustains the catalytically active `FADH-` pool, quadratic lesion-interaction scaling (`e_quad = 1.666` vs linear `e_lin = 0.809`) provides a working scenario in which fork-collapse indels, duplications, intra-TAD rearrangements, and DDR-primed retrotranspositions amplify spin-yield shifts `2.06x` relative to point mutations—strictly orthogonal to endogenous cellular `40K` ionizing radiation.
- **Empirical genomics audit & decisive laboratory test:** Auditing wild *Arabidopsis thaliana* (`n = 191`, `190` complete climate cases) and *Thlaspi arvense* (`n = 278`) transposable-element cohorts against IGRF-14 geomagnetic vectors shows no robust geomagnetic association after biogeographic control. On a matched `1-SD |B|` scale, primary intensity models (`MDE_80% = 23.2%–177.7%`) are `~70x–370x` underpowered to detect the `<= 0.6%` per-SD open-quantum prediction. This motivates a staged benchtop test led by **Stage 1 direct CPD photorepair-yield assays** under Helmholtz inversion (`+50 uT` vs `-50 uT` vs hypomagnetic, plus clinostat negative control), followed by **Stage 2 powered duplex sequencing** (`2,336` independent events/arm for `10%`, `9,344` for `5%`, `25,954` for `3%`, `233,580` for `1%` at `alpha = 0.01, 80%` power) evaluated with pre-specified equivalence (TOST) confidence-interval bounds.

---

## Repository Structure

```text
.
├── README.md
├── LICENSE
├── requirements.txt
├── scripts/
│   ├── 01_ciss_gksl_astrodynamic_engine.py          # Exact 1N CISS-GKSL solver, kill-switches, OMNI2 forcing & multi-class routing
│   ├── 02_verify_ciss_coherence_and_plot.py         # Coherence verification & Figures 1-2
│   ├── 02b_coherence_and_exchange_sensitivity.py    # 4-way coherence decomposition, J in [-3,+10] MHz & r = 6, 10 nm (ESM Table S1 B-C)
│   ├── 03_multinucleus_g4_lsd1_ciss_gksl.py         # Exact 2N Liouvillians (full-vector +50/-50 uT), Overhauser baths, G4 & LSD1
│   ├── 03b_bath_architecture_refinement.py          # N = 256 (128 antithetic pairs, ratio delta-method SEs) Overhauser bath comparison
│   ├── 04_open_data_terrestrial_genomics_audit.py   # IGRF-14 synthesis + A. thaliana, T. arvense, NanoSeq & Monroe audits
│   └── 05_stage2_publication_figures.py             # Publication Figures 3-4 (PNG + SVG, matched-scale 1-SD |B| overlay)
├── data/
│   ├── inputs/
│   │   └── m2_omni2_daily_2021_2024.csv             # NASA/GSFC OMNI2 daily geomagnetic/solar-wind series (2021-2024, N = 1,461 days)
│   ├── external/
│   │   └── igrf14coeffs.txt                         # Official IAGA IGRF-14 Gauss spherical harmonic coefficients (n = 1..13)
│   ├── m1_*.csv, m2_*.csv                           # Single-nucleus kill-switches, coherence/J/r sensitivity, OMNI2 & routing tables
│   ├── m3_*.csv, m4*.csv, m5*.csv                   # Multi-nucleus 2N, N=256 Overhauser baths, G4 & chromatin LSD1 tables
│   ├── m6_*.csv, m7*.csv, m8_*.csv, m9_*.csv        # Open-data terrestrial genomics regression & chromatin-bias tables
│   └── *.json                                       # Consolidated machine-readable numerical summaries
├── assets/
│   ├── fig1_ciss_gksl_parity_and_killswitches.{png,svg}
│   ├── fig2_earth_surface_omni2_and_phase_boundaries.{png,svg}
│   ├── fig3_multinucleus_bath_g4_lsd1_selection_principle.{png,svg}
│   └── fig4_open_data_terrestrial_genomics_audit.{png,svg}
└── manuscript/
    ├── rsif_earth_surface_ciss_quantum_dna.tex      # Main Manuscript LaTeX source (J. R. Soc. Interface format)
    ├── rsif_electronic_supplementary_material.tex   # Electronic Supplementary Material LaTeX source (Sections S1-S3, Tables S1-S5)
    ├── rsif_electronic_supplementary_material.pdf   # Compiled Electronic Supplementary Material PDF (10 pages)
    └── references.bib                               # Complete 73-entry BibTeX database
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
python3 scripts/02b_coherence_and_exchange_sensitivity.py
python3 scripts/03_multinucleus_g4_lsd1_ciss_gksl.py
python3 scripts/03b_bath_architecture_refinement.py
```

All outputs are written into `data/` and `assets/`. Exact numerical trace conservation holds to `< 5e-14` across all dipolar and multi-nucleus sweeps (`< 3.4e-14` across all multi-nucleus/Overhauser/LSD1 runs; `< 2.3e-11` at the ultra-stiff `10 ps` `[4Fe-4S]` relaxation extreme).

#### Provenance of `data/inputs/m2_omni2_daily_2021_2024.csv`

The archived daily forcing table (`N = 1,461` days, 2021-01-01 to 2024-12-31) was aggregated from NASA/GSFC SPDF OMNI2 hourly ASCII records (`omni2_2021.dat` through `omni2_2024.dat`, `https://spdf.gsfc.nasa.gov/pub/data/omni/low_res_omni/`) by taking daily arithmetic means over non-fill hourly values (`hour` mean `11.5`) for:
- `imf_B_nT`: OMNI2 vector-average field magnitude (`B`, nT; fill `999.9`),
- `v_sw_kms`: bulk solar-wind flow speed (`V`, km/s; fill `9999.`),
- `ssn`: daily sunspot number (`R`; fill `999`),
- `f107`: solar 10.7 cm radio flux (`F10.7`, sfu; fill `999.9`), and
- `parker_VB_proxy = imf_B_nT * v_sw_kms` (computed from the daily means; remaining sparse daily gaps are linearly interpolated inside `01_ciss_gksl_astrodynamic_engine.py`).

### 3. Reproduce the Open-Data Terrestrial Genomics Audit and Figure 4

All derived accession-level geomagnetic tables and regression outputs (`data/m6_*.csv` through `data/m9_*.csv`) are already archived in `data/`, so Figures 3 and 4 can be regenerated immediately via:

```bash
python3 scripts/05_stage2_publication_figures.py
```

To re-run `scripts/04_open_data_terrestrial_genomics_audit.py` from raw third-party open archives (zero controlled-access cohorts are used), place the upstream files into `data/external/` using the exact filename mapping below (`igrf14coeffs.txt` is already bundled in `data/external/`):

| Public record / repository | Upstream filename | Local filename in `data/external/` |
|---|---|---|
| IAGA IGRF-14 (`10.5281/zenodo.14218973`) | `igrf14coeffs.txt` | `igrf14coeffs.txt` *(bundled)* |
| Stuart et al. 2016 TEPID (`10.5281/zenodo.4983044`) | `TEPID_TEPAV.tsv.gz` | `tepid_tepav.tsv.gz` |
| Stuart et al. 2016 TEPID (`10.5281/zenodo.4983044`) | `insertions.tsv.gz` | `tepid_insertions.tsv.gz` |
| Clauw et al. 2022 1001G (`10.5281/zenodo.6076948`) | `1001genomes-accessions.csv` | `1001genomes-accessions.csv` |
| Clauw et al. 2022 WorldClim (`10.5281/zenodo.6076948`) | `2029_modified_MN_SH_wc2.0_30s_bilinear.csv` | `1001genomes-worldclim2.csv` |
| Contreras-Garrido et al. 2023 (`10.5281/zenodo.10161730`) | `Thlaspi_arvense_accessions.tsv` (Suppl. S3B) | `thlaspi_accessions.tsv` |
| Contreras-Garrido et al. 2023 (`10.5281/zenodo.10161730`) | `TIPs.tsv` (Suppl. S3D) | `thlaspi_tips.tsv` |
| Meyer & Schmitz 2025 NanoSeq (`10.5281/zenodo.17155160`) | `UVB_1_pre-filter_variants.tsv.gz` | `nanoseq_UVB_1.tsv.gz` |
| Meyer & Schmitz 2025 NanoSeq (`10.5281/zenodo.17155160`) | `UVC_01_pre-filter_variants.tsv.gz` | `nanoseq_UVC_01.tsv.gz` |
| Monroe et al. 2022 (`greymonroe/mutation_bias_analysis`, commit `2d9bf995`) | `data/gene_level_data.csv` | `monroe_gene_level.csv` |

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
