# LV-TB: a Lotka–Volterra model of the tuberculous lesion

Code and data for the article *"A Lotka–Volterra model of the tuberculous lesion reveals a fragile early equilibrium set by the Th1/Th17 balance and regulatory T cells"* (PLOS Computational Biology, submitted).

LV-TB describes a single tuberculous lesion as a predator–prey system: peripheral bacilli are the prey and IFN-γ-activated macrophages the predator. The model starts when the adaptive response is established (day 0, a lesion of 10^6 bacilli) and follows the lesion for 120 days with 17 ordinary differential equations. Macrophages that fill with bacilli become foamy and issue calls that recruit macrophages or neutrophils; dying neutrophils build a necrotic core where bacilli are out of the predator's reach until macrophages erode it. Regulatory T cells (Treg) appear with inflammation and restrain the Th17 arm and, with a fraction θ of that strength, the Th1 arm.

Three hypotheses differ only in the mean number of macrophages per call, *k* (Th1/Th17 balance):

| Hypothesis | *k* | Proportion of calls with neutrophils, *p_N* | Escapes in 1,000 iterations |
|---|---|---|---|
| H#1 | 9 | 0.250 | 0% |
| H#2 | 5.5 | 0.542 | 29.2% |
| H#3 | 5 | 0.583 | 42.7% |

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pjcardona-sketch/LV-TB/blob/main/LV-TB_colab.ipynb)


## Repository contents

| File | Content |
|---|---|
| `lvtb_model.py` | The model (Eqs 1–68 of the article), nominal simulations, iterations, escape analysis, scan of *k*, lesion schematics, LHS–PRCC and one-at-a-time sensitivity analyses, Th1/Th17 grid, CaliPro calibration, and virtual hosts. Command-line entry point. |
| `lv_core.py` | Two-equation Lotka–Volterra core of each hypothesis (Eqs 69–77) and comparison with the full model; writes `lv_core.json`. |
| `fig_full_vs_core.py` | Fig 1 (full model versus Lotka–Volterra core). Requires `lv_core.py` first. |
| `fig_schematic.py` | Fig 2 (model schematic). |
| `treg_analysis.py` | Escapes of H#2 and H#3 under different Treg strengths and Th1 fractions (Table 3); writes `treg.json`. |
| `extra_analysis.py` | Nominal ablations (no NETosis, no Treg, θ = 0 or 1, no necrosis of foamy macrophages), nominal *k* threshold (S1 Table), and escape by *k*; writes `extra.json`. |
| `escape_analysis.py` | Accessible fraction and escape point statistics; writes `escape.json`. |
| `make_plos_figures.py` | Converts the PNG figures into PLOS-ready TIFF files (`Fig1.tif`–`Fig12.tif`, `S1_Fig.tif`–`S19_Fig.tif`). |
| `run_all.sh` | Runs the whole pipeline. |
| `LV-TB_colab.ipynb` | Google Colab notebook (self-contained; regenerate it with `python3 build_notebook.py` after editing the code). |
| `data/` | JSON outputs of the analyses used in the article (S1 Data). |
| `requirements.txt` | Python dependencies. |

## Quick start

```bash
git clone https://github.com/pjcardona-sketch/LV-TB.git
cd LV-TB
pip install -r requirements.txt
python3 lvtb_model.py figures      # nominal simulations (about 1 min)
```

A single simulation from Python:

```python
import lvtb_model as m
pN, over = m.HYP["H#3"]                  # proportion of calls with neutrophils and parameter overrides
p, f, S = m.run(pN, days=60, **over)     # S is a scipy OdeResult; time in hours from the onset of the adaptive response
viable = m.Bv(S)                          # core + peripheral + intraneutrophilic bacilli
```

State vector (`S.y` rows): `Bc, Bp, Ma, MF, Mdead, N, NX, D, NF, K, MFdr, Ddr, Bn, T, Mtr, ac, MFX, Q` (core bacilli, peripheral bacilli, active macrophages, foamy macrophages, dead macrophages, live neutrophils, necrotic neutrophils, dormant bacilli, phagocytosed necrotic neutrophils, killed bacilli, drained foamy macrophages, drained dormant bacilli, bacilli in neutrophils, Treg activity, monocytes in transit, core residence time, necrotic foamy macrophages, necrotic load of active macrophages). Parameters are in the dictionary `P` (see Table 5 of the article).

## Reproducing the article

```bash
bash run_all.sh
```

| Step | Command | Output | Approximate time (2 cores) |
|---|---|---|---|
| Nominal simulations | `python3 lvtb_model.py figures` | `nominal.json`, Figs 3–4, S1–S5 Figs | 1 min |
| Iterations (3 × 1,000) | `python3 lvtb_model.py iterations` | `iterations.json`, `traj.pkl`, Figs 5–8 and 10, S6–S9, S11–S12 Figs | 8 min |
| Scan of *k* (9 × 1,000) | `python3 lvtb_model.py kscan` | `kscan.json` | 15 min |
| LHS–PRCC (3 × 1,000) | `python3 lvtb_model.py sensitivity` | `sensitivity.json` | 6 min |
| CaliPro | `python3 lvtb_model.py calibration` | `calibration.json` | 12 min |
| One-at-a-time (40 × 600) | `python3 lvtb_model.py oat` | `oat.json` | 45 min |
| Th1/Th17 grid (60 × 100) | `python3 lvtb_model.py th1` | `th1th17.json` | 12 min |
| Virtual hosts | `python3 lvtb_model.py population` | `population.json` | <1 min |
| Figures from JSON | `python3 lvtb_model.py fig_json` | Figs 9, 11, 12, S10, S13–S19 Figs | 1 min |
| Lotka–Volterra core and Fig 1 | `python3 lv_core.py && python3 fig_full_vs_core.py` | `lv_core.json`, Fig 1 | 2 min |
| Schematic | `python3 fig_schematic.py` | Fig 2 | <1 min |
| Treg, ablations, escape statistics | `python3 treg_analysis.py`, `python3 extra_analysis.py`, `python3 escape_analysis.py` | `treg.json`, `extra.json`, `escape.json` | 30 min |
| PLOS TIFF files | `python3 make_plos_figures.py` | `plos_figures/` | <1 min |

PNG figures are written to `figures_png/` (change with the environment variable `LVTB_FIGDIR`). All random draws use fixed seeds, so the results are reproducible. Environment variables: `LVTB_NPROC` (number of parallel processes; default, all cores) and `LVTB_TMAX` (time limit per simulation in seconds; default 60; a simulation that exceeds it is classified as a numerical error and counted as an escape, so increase it on slow machines).

## Figure style

Inside the figures, apart from the panel letters, only hypothesis labels (H#1–H#3), numeric cell values, scale bars, and the PRCC colorbar label are kept; everything else is described in the captions. This is enforced by `_clean()` in `lvtb_model.py` (`STRICT = True`).

## Requirements

Python ≥ 3.9 with NumPy, SciPy, Matplotlib, and Pillow (`requirements.txt`). Tested with Python 3.13, NumPy 2.5, SciPy 1.18, Matplotlib 3.11, and Pillow 12.

## Citation

[Authors]. A Lotka–Volterra model of the tuberculous lesion reveals a fragile early equilibrium set by the Th1/Th17 balance and regulatory T cells. PLOS Computational Biology (submitted).

## License

MIT License (see `LICENSE`).
