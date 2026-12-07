"""Build LV-TB_colab.ipynb: a self-contained Google Colab notebook that writes the code files and runs the model."""
import json

FILES = ["lvtb_model.py", "lv_core.py", "fig_full_vs_core.py", "fig_schematic.py", "treg_analysis.py", "extra_analysis.py",
         "escape_analysis.py", "make_plos_figures.py", "run_all.sh"]


def md(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip("\n").splitlines(keepends=True)}


cells = [md("""
# LV-TB: a Lotka–Volterra model of the tuberculous lesion

This notebook reproduces the simulations of the article *"A Lotka–Volterra model of the tuberculous lesion reveals a fragile early
equilibrium set by the Th1/Th17 balance and regulatory T cells"* (PLOS Computational Biology, submitted).

Bacilli are the prey and IFN-γ-activated macrophages the predator. The model starts when the adaptive response is established
(day 0, a lesion of 10^6 bacilli) and follows the lesion for 120 days with 17 ordinary differential equations. Three hypotheses differ only
in the mean number of macrophages per call, *k* = 9 (H#1), 5.5 (H#2), and 5 (H#3); all include Treg acting on the Th17 arm and, with a
fraction θ = 0.5, on the Th1 arm.

**How to use it.** Run the cells in order. Section 1 writes the code files (the same as in the GitHub repository). Sections 2–4 run in a
few minutes. Section 5 reproduces the whole article and takes about 2.5 hours on the two cores of a standard Colab runtime.
"""),
         md("## 0. Requirements\nNumPy, SciPy, Matplotlib, and Pillow are preinstalled in Colab; the next cell only makes sure."),
         code("!pip -q install numpy scipy matplotlib pillow"),
         md("## 1. Write the code files\nEach cell writes one file of the repository to the Colab working directory.")]
for f in FILES:
    src = open(f).read()
    cells.append(code("%%writefile " + f + "\n" + src))
cells += [
    md("## 2. One simulation\nNominal H#3 lesion over 60 days. Time is in hours from the onset of the adaptive response."),
    code("""
import importlib, numpy as np
import lvtb_model as m
importlib.reload(m)
import matplotlib.pyplot as plt
%matplotlib inline
pN, over = m.HYP["H#3"]
p, f, S = m.run(pN, days=60, **over)
d = S.t/24
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for row, lab in ((0, "core bacilli"), (1, "peripheral bacilli"), (2, "active macrophages"), (5, "live neutrophils")):
    ax[0].semilogy(d, np.maximum(S.y[row], 1), label=lab)
ax[0].semilogy(d, m.Bv(S), "k", lw=2, label="viable bacilli"); ax[0].set_xlabel("days"); ax[0].legend(fontsize=8)
ax[1].loglog(m.Bv(S), S.y[2]); ax[1].set_xlabel("viable bacilli"); ax[1].set_ylabel("active macrophages")
plt.show()
print("maximum viable bacilli: %.2e on day %.1f" % (m.Bv(S).max(), d[np.argmax(m.Bv(S))]))
"""),
    md("## 3. Nominal figures\nWrites the nominal simulations (`nominal.json`) and their figures to `figures_png/`."),
    code("""
!python3 lvtb_model.py figures
from IPython.display import Image, display
display(Image("figures_png/lesion_bacilli_diameter.png", width=700))
display(Image("figures_png/phase_planes_d60.png", width=700))
"""),
    md("## 4. A quick set of iterations\n200 parameter-perturbed lesions per hypothesis (CV 20%); the article uses 1,000 (Section 5)."),
    code("""
summary, traj = m.iterations(n=200)
for nm in m.NAMES:
    e = m.is_escape(traj[nm])
    print(nm, "escapes: %d of %d (%.1f%%)" % (e.sum(), len(e), 100*e.mean()))
"""),
    md("## 5. Reproduce the whole article (about 2.5 h)\nRuns every analysis and writes the PLOS-ready TIFF figures to `plos_figures/`."),
    code("!bash run_all.sh"),
    md("## 6. Download the results"),
    code("""
!zip -q -r lvtb_results.zip figures_png plos_figures *.json
from google.colab import files
files.download("lvtb_results.zip")
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}, "colab": {"provenance": []}},
      "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open("LV-TB_colab.ipynb", "w"), indent=1, ensure_ascii=False)
print("LV-TB_colab.ipynb written with", len(cells), "cells")
