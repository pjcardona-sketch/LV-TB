"""Fig 2: schematic of the LV-TB model (interactions and Lotka-Volterra core)."""
import os, sys
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
import numpy as np
import lvtb_model as m
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

INK = m.INK
CB, CM, CN, CT, CF, CL = "#b5651d", "#3d6fb6", "#c0392b", "#7b52ab", "#d4a017", "#008a17"
FS = 9.5
W, H = 72, 62


def equations(fn):
    """Equations of the Lotka-Volterra core in bold (separate image, because mathtext does not mix styles)."""
    with matplotlib.rc_context({"mathtext.fontset": "custom", "mathtext.rm": "DejaVu Sans:bold", "mathtext.it": "DejaVu Sans:bold:italic",
                                "mathtext.bf": "DejaVu Sans:bold"}):
        f = plt.figure(figsize=(6.0, 0.62)); a = f.add_axes([0, 0, 1, 1]); a.axis("off")
        a.text(0.5, 0.5, r"$\frac{dB_p}{dt}=r_2\,B_p-\beta\,M_a\,B_p\qquad\qquad \frac{dM_a}{dt}=e\,\beta\,M_a\,B_p-\mu_M\,M_a+\mu_M\,M_0$",
               ha="center", va="center", fontsize=15, color=INK)
        f.savefig(fn, dpi=400, transparent=True, sense_neteja=True); plt.close(f)


fig = plt.figure(figsize=(6.3, 6.3*H/W))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")


def box(x, y, w, h, txt, fc, ec, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec, lw=1.3))
    if sub:
        ax.text(x + w/2, y + h*0.66, txt, ha="center", va="center", fontsize=FS + 0.5, fontweight="bold", color=INK)
        ax.text(x + w/2, y + h*0.3, sub, ha="center", va="center", fontsize=FS - 1, color="#444444", linespacing=1.15)
    else:
        ax.text(x + w/2, y + h/2, txt, ha="center", va="center", fontsize=FS + 0.5, fontweight="bold", color=INK)


def arr(p0, p1, col=INK, rad=0.0, ls="-", lw=1.5, style="-|>"):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=12, color=col, lw=lw, ls=ls,
                                 connectionstyle="arc3,rad=%g" % rad, shrinkA=1.5, shrinkB=1.5))


def T(x, y, s, col=INK, fs=FS - 0.5, **k):
    ax.text(x, y, s, fontsize=fs, color=col, **k)


# Lotka-Volterra core
ax.add_patch(FancyBboxPatch((24.5, 33.0), 45, 28.5, boxstyle="round,pad=0,rounding_size=1.8", fc="#eef6ec", ec=CL, lw=1.2, ls="--"))
T(47, 59.6, "LOTKA-VOLTERRA CORE", col=CL, fs=FS + 0.3, fontweight="bold", ha="center", va="center")
box(1, 44, 18.5, 9, "Core $B_c$", "#f4e3cf", CB, sub="refuge out of reach")
box(27, 44, 16.5, 9, "Bacilli $B_p$", "#f4e3cf", CB, sub="prey")
box(51.5, 44, 17, 9, "Macrophages $M_a$", "#dce8f7", CM, sub="predator")
ax.add_patch(FancyArrowPatch((4.5, 53.2), (11.5, 53.2), arrowstyle="-|>", mutation_scale=11, color=CB, lw=1.3, connectionstyle="arc3,rad=-1.0"))
T(12.6, 55.4, "$r_{2,c}$ (16→1000 h)", col=CB, fs=FS - 1.5)
ax.add_patch(FancyArrowPatch((31.8, 53.2), (38.8, 53.2), arrowstyle="-|>", mutation_scale=11, color=CB, lw=1.3, connectionstyle="arc3,rad=-1.0"))
T(35.3, 57.3, "$r_2$ (16 h)", col=CB, fs=FS - 1, ha="center")
arr((19.7, 48.5), (26.8, 48.5), col=CB)
T(21.8, 47.4, "erosion $\\Phi$", col=CB, ha="center", fs=FS - 1.5, va="top", bbox=dict(fc="white", ec="none", pad=0.2), zorder=6)
arr((43.7, 48.5), (51.3, 48.5), col=CM, lw=2.2)
T(47.5, 49.6, "phagocytosis", col=CM, ha="center", fs=FS - 1.5, va="bottom")
T(47.5, 47.2, "$\\beta M_aB_p$", col=CM, ha="center", fs=FS - 1, va="top")
arr((60, 43.8), (60, 41.1), col=CF)
T(61, 42.4, "$F$", col=CF, fs=FS - 0.5, va="center")
box(51.5, 35, 17, 6, "Foamy $M_F$", "#fff3c4", CF)
arr((51.3, 38), (36.7, 38), col=CF)
box(27, 35, 9.5, 6, "call", "#fff3c4", CF)
arr((34.5, 41.2), (53, 43.8), col=CM, rad=-0.25)
T(38.2, 42.6, "$k_{ef}$ macrophages", col=CM, fs=FS - 1, va="center")
# neutrophils and necrosis
box(23.5, 17, 17, 9, "Neutrophils $N$", "#f9dcd8", CN, sub="do not kill bacilli")
arr((31.5, 34.8), (31.5, 26.2), col=CN)
T(32.3, 28.4, "$n_{ef}$ neutrophils", col=CN, fs=FS - 1, va="center")
box(1, 17, 16, 9, "Necrosis", "#ead2c8", CN, sub="$N_X$, $M_{dead}$")
arr((23.3, 21.5), (17.2, 21.5), col=CN)
T(20.2, 22.6, "death", col=CN, ha="center", fs=FS - 1.5, va="bottom")
arr((9, 26.2), (9, 43.8), col=CN, ls="--")
T(9.8, 35, "forms the\ncore", col=CN, fs=FS - 1.5, va="center")
ax.add_patch(FancyArrowPatch((29, 16.8), (35, 16.8), arrowstyle="-|>", mutation_scale=11, color=CN, lw=1.3, connectionstyle="arc3,rad=0.8"))
T(37, 14.2, "NETosis", col=CN, fs=FS - 1, va="center")
arr((53.5, 34.8), (17.2, 24.5), col="#8a6d3b", ls="--", lw=1.1, rad=0.1)
T(50.5, 32.4, "efferocytosis (max. 3 $N_X$ or 1 $M_{dead}$)", col="#8a6d3b", fs=FS - 1.5, ha="center", va="center",
  bbox=dict(fc="white", ec="none", pad=0.3), zorder=6)
# Treg
box(51.5, 17, 17, 9, "Treg $T$", "#ebe2f4", CT, sub="activated by\nlive neutrophils")
arr((40.7, 23.5), (51.3, 23.5), col=CT, ls=":", lw=1.2)
arr((51.3, 20), (40.9, 20), col=CT, style="-[", lw=1.6)
T(46.1, 18.8, "$g_N=1+s_TT$", col=CT, ha="center", fs=FS - 1.5, va="top")
ax.plot([68.7, 70.9, 70.9], [21.5, 21.5, 48.5], color=CT, lw=1.6, solid_capstyle="butt")
arr((70.9, 48.5), (68.8, 48.5), col=CT, style="-[", lw=1.6)
T(70.2, 30.5, "$g_M=1+\\theta s_TT$", col=CT, fs=FS - 1.5, va="center", ha="right")
# formulas
ax.add_patch(FancyBboxPatch((1, 0.8), 70, 11.2, boxstyle="round,pad=0,rounding_size=1", fc="white", ec=CL, lw=1.2))
T(36, 10.4, "Lotka-Volterra core", fs=FS, fontweight="bold", col=CL, ha="center", va="center")
eq = "_eq1.png"; equations(eq)
img = plt.imread(eq); ia = fig.add_axes([0.07, 2.7/H, 0.84, 6.2/H]); ia.imshow(img); ia.axis("off")
T(36, 2.1, "$\\beta=v/(K_M\\,g_M)$,   $e=(k_{ef}-1)/c_M$,   $k_{ef}=(1-p_N)\\,n_M/g_M$,   $n_{ef}=p_N\\,n_N/g_N$",
  fs=FS - 1, ha="center", va="center", col="#333333")
fig.savefig(m._out("schematic.png"), dpi=300, sense_neteja=True)
print("ok")
