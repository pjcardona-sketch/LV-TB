"""
LV-TB model: a Lotka-Volterra-type predator-prey model of a single tuberculous lesion.

This single file contains the model (17 ordinary differential equations), the nominal simulations, the
parameter-perturbed iterations, the escape analysis, the scan of macrophages per call (k), the lesion schematics,
the global (LHS-PRCC) and one-at-a-time sensitivity analyses, the Th1/Th17 grid, the CaliPro calibrations, and the
virtual-host (population of lesions) analysis.

Usage:
  python3 lvtb_model.py figures        -> nominal simulations and figures (nominal.json)
  python3 lvtb_model.py iterations     -> 1,000 iterations per hypothesis, iteration figures, iterations.json (and traj.pkl)
  python3 lvtb_model.py kscan          -> escapes and day-60 state for k = 9-5 (1,000 iterations per value), kscan.json
  python3 lvtb_model.py sensitivity    -> LHS + PRCC (1,000 samples per hypothesis), sensitivity.json
  python3 lvtb_model.py oat            -> one-at-a-time sensitivity of 8 parameters (200 iterations per value), oat.json
  python3 lvtb_model.py th1            -> Th1/Th17 grid: macrophages per call x bacterial killing, th1th17.json
  python3 lvtb_model.py calibration    -> CaliPro calibration (Vilaplana, Marzo, and Luciw data), calibration.json
  python3 lvtb_model.py population     -> virtual hosts built from the iterations (requires iterations), population.json
  python3 lvtb_model.py fig_json       -> figures drawn from the saved JSON files
  python3 lvtb_model.py all            -> all of the above

One model and three hypotheses, which differ only in the mean number of macrophages brought by each call of a foamy
macrophage (k = 9, 5.5, and 5; Th1/Th17 balance). All three include inflammation-activated regulatory T cells
(Treg), which act on the Th17 arm (neutrophils of the calls and NETosis; strength s_T) and, with a fraction theta of
that strength, on the Th1 arm (macrophages of the calls, microbicidal activation, phagocytosis efficiency, and
resident macrophages). Time is in hours from the onset of the adaptive response (t = 0).
Equation numbers (Eq N) refer to the Materials and methods of the manuscript.
"""
import sys, json, os
import numpy as np
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.integrate import solve_ivp
from scipy.stats import rankdata, t as tdist
from multiprocessing import Pool

LN2 = np.log(2)
V_REF = 1e5   # um^3: reference volume for the continuous transition when the inaccessible core vanishes
V_MAC = 4/3*np.pi*10**3; V_NEU = 4/3*np.pi*6**3; V_BAC = np.pi*0.2**2*3.0; PACK = 0.64
NPROC = int(os.environ.get("LVTB_NPROC", os.cpu_count() or 2))   # parallel processes for the iterations
TMAX_RUN = int(os.environ.get("LVTB_TMAX", 60))   # s: an integration that does not finish within this time is classified as a numerical error

P = dict(
    r2=LN2/16,        # peripheral extracellular growth rate (h^-1)  (Eq 53)
    Bini=1e6,         # bacilli in the lesion at the onset of the adaptive response  (Eq 1)
    xf=0.19,          # fraction of the initial bacilli that are extracellular  (Eq 1)
    n=64,             # bacilli in an infected macrophage when it bursts  (Eq 3)
    v=3600.0,         # phagocytosis: 1 bacillus per second and cell (h^-1)  (Eq 32)
    cap=64*3,         # bacilli phagocytosed by a macrophage before it becomes foamy (c_M)  (Eq 38)
    nE=3,             # dead neutrophils phagocytosed by a macrophage before it becomes foamy (n_E)  (Eq 35)
    eps=0.90,         # fraction of phagocytosed bacilli that are killed (epsilon)  (Eq 28)
    nN=20, nM=12,     # neutrophils or macrophages brought by each call: cells needed to surround the calling macrophage  (Eq 8)
    pN=0.01,          # nominal proportion of calls that bring neutrophils (set by each hypothesis)  (Eq 7)
    dN=LN2/2,         # neutrophil death rate (h^-1)  (Eq 42)
    shell=300.0,      # macrophage penetration depth into the necrotic mass (um)  (Eq 18)
    dshell=300.0,     # thickness of the periphery from which foamy macrophages can be drained (um)  (Eq 20)
    drain=-np.log(0.95)/6, # drainage: 5% of peripheral foamy macrophages every 6 h  (Eq 39)
    fnec=-np.log(0.95)/6,  # necrosis of foamy macrophages: 5% every 6 h (periphery and core)  (Eq 40)
    Bmax=1e13,        # global ceiling of bacilli  (Eq 45)
    KM=3e10,          # phagocytosis scale (beta = v/KM, encounter rate)  (Eq 31)
    muM=1/(6*24),     # turnover of active macrophages (h^-1)  (Eq 55)
    M0=1e5,           # basal pool of resident (alveolar) macrophages  (Eq 55)
    Treg=1,           # Treg present (1 = yes; all three hypotheses)
    sT=0.5,           # strength of the Treg effect (Th17 arm), s_T  (Eq 24)
    thT=0.5,          # fraction theta of the Treg effect that acts on the Th1 arm  (Eq 25)
    KT=1e3,           # Treg activation by inflammation (live neutrophils), K_T  (Eq 23)
    tauT=72.0,        # Treg activation time constant (h), tau_T  (Eq 61)
    tau_arr=1e-3,     # arrival time of recruited monocytes (h; practically instantaneous)
    vX=0.5,           # phagocytosis of necrotic material: neutrophil units per hour and macrophage at saturation (handling time 2 h)  (Eq 35)
    KX=1e6,           # accessible necrotic material (neutrophil units) at which phagocytosis is half-maximal (search time)  (Eq 35)
    mX=3.0,           # neutrophil units equivalent to one dead macrophage (1 dead macrophage fills the capacity n_E = 3)  (Eq 34)
    fD=0.1,           # fraction of the bacillary capacity c_M filled by one phagocytosed dead macrophage (10% of 192)  (Eq 38)
    t1000=120.0,      # core residence time (days) at which the doubling time reaches 1,000 h (semilogarithmic growth)  (Eq 47)
    Tmax=1000.0,      # maximum doubling time in the core (steady state, h)  (Eq 47)
    nNET=12,          # new neutrophils attracted by each infected neutrophil that dies by NETosis (maximum): cells needed to surround a neutrophil  (Eq 44)
    KNET=3e3,         # neutrophils present at which NETosis recruitment is halved  (Eq 44)
)
# Three hypotheses. They differ in the mean number of macrophages brought by each call of a foamy macrophage,
# k = 9 (H#1), 5.5 (H#2), and 5 (H#3), which represent the balance between the Th1 and Th17 responses:
# pN = 1 - k/nM (nM = 12), and the neutrophils per call are pN*nN (5, 10.8, and 11.7). All include Treg (s_T = 0.5, theta = 0.5).
K_MAC = [9, 5.5, 5]
HYP = {"H#1": (1 - 9/12, {}), "H#2": (1 - 5.5/12, {}), "H#3": (1 - 5/12, {})}
NAMES = list(HYP)
SHORT = {nm: nm for nm in NAMES}
FN = {nm: "H%d" % (i + 1) for i, nm in enumerate(NAMES)}
KTXT = {"H#1": "9", "H#2": "5.5", "H#3": "5"}
DESC = dict(zip(NAMES, ["Th1 > Th17, 9 macrophages/call", "Th1 >~ Th17, 5.5 macrophages/call", "Th1 ~ Th17, 5 macrophages/call"]))


# =====================================================================
# MODEL
# =====================================================================
def initial_conditions(p):
    """Composition of the lesion at the onset of the adaptive response (Eqs 1-14)."""
    B = p["Bini"]; Bf = p["xf"]*B; Bi = B - Bf
    load = (p["n"] - 1)/(np.log2(p["n"])*LN2)                    # mean load of an infected macrophage
    return dict(Bf=Bf, Bi=Bi, Mi=Bi/load, Mdead=Bi/(p["n"] - 1), load=load)


def volume(y):
    """Lesion volume."""
    Bc, Bp, Ma, MF, Md, N, NX, Dm = y[:8]
    return ((Ma+MF+Md)*V_MAC + (N+NX)*V_NEU + (Bc+Bp+Dm+y[12])*V_BAC)/PACK


def shellfrac(V, d):
    """Fraction of a sphere of volume V that lies within an outer shell of thickness d."""
    R = (3*max(V, 0.0)/(4*np.pi))**(1/3)
    return 1.0 if R <= d else 1-((R-d)/R)**3


def access(y, p):
    """Accessible fraction of the necrotic mass, f_a."""
    return shellfrac((y[6]*V_NEU + y[4]*V_MAC)/PACK, p["shell"])


def periph(y, p):
    """Peripheral fraction of the lesion from which foamy macrophages can be drained, f_p."""
    return shellfrac(volume(y), p["dshell"])


def treg_factors(T, p):
    """Treg factors on the Th17 arm (gN) and the Th1 arm (gM)."""
    TT = p["Treg"]*max(T, 0.0)
    return 1 + p["sT"]*TT, 1 + p["thT"]*p["sT"]*TT


def effective_call(T, p):
    """Effective macrophages and neutrophils per call (k_ef, n_ef)."""
    gN, gM = treg_factors(T, p)
    return (1 - p["pN"])*p["nM"]/gM, p["pN"]*p["nN"]/gN


# y = [Bc, Bp, Ma, MF, Md, N, NX, Dm, NF, Kill, MFdr, Dmdr, Bn, T, Mtr, ac, MFX, Lx]
def core_geom(NX, Md, p):
    """Volume of the inaccessible core V_c and its derivative with respect to the necrotic volume."""
    Vn = (max(NX, 0)*V_NEU + max(Md, 0)*V_MAC)/PACK
    R = (3*Vn/(4*np.pi))**(1/3)
    if R <= p["shell"]:
        return 0.0, 0.0
    q = (R - p["shell"])/R
    return Vn*q**3, q**2


def rhs(t, y, p):
    Bc, Bp, Ma, MF, Md, N, NX, Dm, NF, Kill, MFdr, Dmdr, Bn, T, Mtr, ac, MFX, Lx = y
    gN, gM = treg_factors(T, p)                                     # #7, #8
    KM_, eps_, M0_ = p["KM"]*gM, p["eps"]/gM, p["M0"]/gM       # Th1 arm: phagocytosis scale, killing, and resident macrophages divided by gM
    callM, callN = (1 - p["pN"])*p["nM"]/gM, p["pN"]*p["nN"]/gN   # effective macrophages and neutrophils per call
    Bc = max(Bc, 0); Bp = max(Bp, 0); Ma = max(Ma, 0); ac = max(ac, 0)
    fa = access(y, p)
    lg = 1 - (Bc + Bp + max(Bn, 0))/p["Bmax"]                 # #27
    sat = Bp/(Bp + KM_)                                   # #20
    E = p["v"]*Ma*sat                                         # #21
    EN = p["v"]*max(N, 0)*sat                                 # #22
    relN = p["dN"]*Bn                                         # #30
    death = p["dN"]*N
    finf = 1 - np.exp(-max(Bn, 0)/max(N, 1e-9)) if N > 1e-9 else 0.0          # infected neutrophils
    net = finf*death                                                            # NETosis
    Rnet = p["nNET"]*net*p["KNET"]/(p["KNET"] + max(N, 0))/gN   # NETosis call (Th17 arm)
    # phagocytosis of accessible necrotic material (necrotic neutrophils and dead macrophages), with search time (K_X)
    # and handling time (1/v_X), limited by the capacity of each macrophage (n_E = 3 neutrophil units; 1 dead macrophage = 3)
    NXp = max(NX, 0); Mdp = max(Md, 0)
    Xu = NXp + p["mX"]*Mdp                                    # necrotic material in neutrophil units
    Xa = fa*Xu                                                # part accessible
    lam = max(Lx, 0)/(Ma + 1e-9)                              # mean necrotic load per active macrophage
    free = max(0.0, 1.0 - lam/p["nE"])                        # free capacity
    U = p["vX"]*Ma*free*Xa/(Xa + p["KX"])                     # neutrophil units phagocytosed per hour
    fag = U*NXp/Xu if Xu > 0 else 0.0                         # necrotic neutrophils phagocytosed
    effM = U*Mdp/Xu if Xu > 0 else 0.0                        # efferocytosis (dead macrophages phagocytosed)
    F = E/p["cap"] + p["fD"]*effM                             # a phagocytosed dead macrophage fills 10% of the bacillary capacity
    dLx = U - (F + p["muM"]*Ma)*lam                           # the load leaves with macrophages that become foamy and with turnover
    dNX = death - fag                                         # #45
    fp = periph(y, p)
    drn = p["drain"]*fp*MF                                    # drainage (periphery only)
    nec = p["fnec"]*max(MF, 0)                                # necrosis of foamy macrophages (periphery and core)
    dpm = Dm/(MF+Ma+1e-9)                                     # dormant bacilli per macrophage
    relD = nec*dpm                                            # dormant bacilli released by the necrosis of foamy macrophages
    # core bacilli are immobile: they move to the periphery only when macrophages erode the core
    Vc, dVdVn = core_geom(NX, Md, p)
    dVc = dVdVn*(dNX*V_NEU + (nec - effM)*V_MAC)/PACK
    # erosion; when the core tends to zero, the remaining bacilli move to the periphery within ~0.1 h (continuous form)
    Phi = Bc*max(0.0, -dVc)/(Vc + V_REF) + Bc*(V_REF/(Vc + V_REF))/0.1
    T2 = LN2/p["r2"]
    Tc = min(p["Tmax"], T2*np.exp(np.log(p["Tmax"]/T2)*ac/(24*p["t1000"])))   # core doubling time (semilogarithmic, ceiling Tmax)
    r2c = LN2/Tc
    inflow = (1-fa)*relN
    dac = (1.0 - ac*inflow/Bc) if Bc > 1e-6 else -ac/1.0      # mean residence time in the core
    lgc = max(0.0, 1 - Bc*V_BAC/(PACK*Vc)) if Vc > 0 else 0.0      # space available in the core
    # below 1 bacillus the population is considered extinct and cannot regrow (avoids regrowth from fractions of a bacillus)
    dBc = r2c*Bc*min(1.0, Bc)*lg*lgc - Phi + inflow + (1-fp)*relD # dormant bacilli of internal foamy macrophages that become necrotic grow at the core rate
    dBp = p["r2"]*Bp*min(1.0, Bp)*lg + Phi - E - EN + fa*relN + fp*relD     # #39
    arr = Mtr/p["tau_arr"]
    dMa = arr - F + p["muM"]*(M0_ - Ma)                   # (instantaneous transit)
    dMtr = callM*F - arr
    dMF = F - drn - nec                                       # #42
    dN = callN*F + Rnet - death                          # #44
    dDm = (1-eps_)*E - drn*dpm - relD                     # #48
    A = max(N, 0)/(max(N, 0) + p["KT"])                       # #26
    dT = (p["Treg"]*A - T)/p["tauT"]                          # #47
    return [dBc, dBp, dMa, dMF, nec - effM, dN, dNX, dDm, fag, eps_*E, drn, drn*dpm, EN - relN, dT, dMtr, dac, nec, dLx]   # Md receives the necrotic foamy macrophages; MFX counts them


def run(pN, days=60, npts=3000, **over):
    p = {**P, **over, "pN": pN}
    f = initial_conditions(p)
    C = f["Mi"] + f["Mdead"]                                                    # #9
    Ma0 = f["Mi"]*(1 - (f["Bi"]/f["Mi"])/p["cap"]) + (1-pN)*p["nM"]*C           # #11
    y0 = [0, f["Bf"], Ma0, f["Bi"]/p["cap"], f["Mdead"], pN*p["nN"]*C, 0,       # #10, #12
          (1-p["eps"])*f["Bi"], 0, p["eps"]*f["Bi"], 0, 0, 0, 0, 0, 0, 0, 0]     # #13
    fa0 = access(y0, p); y0[0] = (1-fa0)*f["Bf"]; y0[1] = fa0*f["Bf"]           # #14
    t1 = 0.0; t = np.linspace(t1, days*24, npts)
    import signal
    def _too_slow(*_):
        raise TimeoutError("integration too slow")
    old_handler = signal.signal(signal.SIGALRM, _too_slow); signal.alarm(TMAX_RUN)
    try:
        S = solve_ivp(rhs, (t1, days*24), y0, args=(p,), method="LSODA", t_eval=t, rtol=1e-7, atol=1e-6)
    finally:
        signal.alarm(0); signal.signal(signal.SIGALRM, old_handler)
    return p, f, S


def Bv(S):
    return S.y[0] + S.y[1] + S.y[12]


def lesion(S):
    Yp = np.maximum(S.y, 0)
    V = np.array([volume(y) for y in Yp.T])
    diam = (6*V/np.pi)**(1/3)/1000
    nec = Yp[6]*V_NEU/(V*PACK)*100
    cas = (Yp[6]*V_NEU + Yp[4]*V_MAC + (Yp[0] + Yp[1] + Yp[12])*V_BAC)/(V*PACK)*100
    return diam, nec, cas


# =====================================================================
# STYLE
# =====================================================================
DAYS = 60
C_FX = "#8a5a00"
COL = dict(zip(NAMES, ["#257de0", "#b07a00", "#ec4647"]))
LS = dict(zip(NAMES, ["-", "-", "-"]))
C_BAC, C_MAC, C_DOR, C_ESC, C_NEC, C_NEU, C_MORT = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#555555"
INK, GRID = "#222222", "#e7e7e7"
cl = lambda x: np.where(np.asarray(x) >= 1, x, np.nan)
plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold",
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.8})


# All figures are saved at the PLOS width (<= 7.5 in) with a minimum font size of 8 pt
FIGW = 6.3
import os
OUT = os.environ.get("LVTB_FIGDIR", "figures_png")


def _out(name):
    """Path of an output figure (PNG, 300 dpi) in the figure folder."""
    os.makedirs(OUT, exist_ok=True)
    return os.path.join(OUT, name)

import re as _re
STRICT = True   # PLOS figure style (see _clean)
_ALLOWED = _re.compile(r"H#\d|[-−]?\d+(\.\d+)?%?|\d+ mm|PRCC|")
_HLAB = _re.compile(r"H#\d")
import matplotlib.figure as _mf
import matplotlib.text as _mt
from matplotlib.lines import Line2D as _L2
_orig_savefig = _mf.Figure.savefig


def _clean(fig):
    """Figure style: no titles or annotations inside the figure (they go to the caption), square panels, and bold
    panel letters A, B, C... at the upper right corner of each panel when there is more than one. Only texts with
    gid="keep" (hypothesis labels H#1-H#3, scale bars, cell values) are kept."""
    for t in list(fig.texts):
        if t.get_gid() != "keep":
            t.remove()
    if getattr(fig, "_suptitle", None) is not None:
        fig._suptitle.remove(); fig._suptitle = None
    greys = {"#555555", "grey", "gray", "#8a8a8a", "#444444", "#999999", "#a02020", "#777777"}
    for ax in fig.axes:
        for t in list(ax.texts):
            c = t.get_color()
            if t.get_gid() != "keep" and isinstance(c, str) and c.lower() in greys:
                t.remove()
    if STRICT:
        # PLOS style: inside the figure, besides the panel letters, only the hypothesis labels (H#1-H#3), numeric cell
        # values, scale bars, and the PRCC colorbar label are allowed; legends are kept only if they list hypotheses.
        for t in list(fig.texts):
            if not _ALLOWED.fullmatch(t.get_text().strip()):
                t.remove()
        for ax in fig.axes:
            for t in list(ax.texts):
                if not _ALLOWED.fullmatch(t.get_text().strip()):
                    t.remove()
            lg = ax.get_legend()
            if lg is not None and not all(_HLAB.fullmatch(x.get_text().strip()) for x in lg.get_texts()):
                lg.remove()
        for lg in list(fig.legends):
            if not all(_HLAB.fullmatch(x.get_text().strip()) for x in lg.get_texts()):
                lg.remove(); fig.legends.remove(lg) if lg in fig.legends else None
    panels = []
    for ax in fig.axes:
        if ax.get_label() == "<colorbar>" or ax.get_gid() == "nolletra" or getattr(ax, "_colorbar", None) is not None:
            continue
        is3d = ax.name == "3d"
        if not ax.axison and not is3d and ax.get_gid() != "letter":
            continue
        ax.set_title(""); ax.set_title("", loc="left"); ax.set_title("", loc="right")
        if not is3d and not ax.images and ax.get_gid() not in ("noquadrat", "letter") and ax.get_aspect() == "auto":
            ax.set_box_aspect(1)
        if ax.images and ax.get_gid() != "noquadrat":
            ax.set_box_aspect(1)
        panels.append(ax)
    if len(panels) > 1:
        fig.canvas.draw()
        pos = [(round(-ax.get_position().y1, 2), round(ax.get_position().x0, 2)) for ax in panels]
        for i, j in enumerate(sorted(range(len(panels)), key=lambda q: pos[q])):
            ax = panels[j]
            if ax.name == "3d":
                ax.text2D(0.98, 0.98, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i], transform=ax.transAxes, ha="right", va="top", fontsize=11, fontweight="bold", color=INK)
            else:
                ax.text(1.0, 1.015, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[i], transform=ax.transAxes, ha="right", va="bottom", fontsize=11, fontweight="bold", color=INK, clip_on=False)


def _single_xlabel(fig):
    """A single 'days' label per row of panels, centered below the row."""
    axs = [ax for ax in fig.axes if ax.name != "3d" and ax.get_xlabel() and ax.get_visible()]
    files = {}
    for ax in axs:
        files.setdefault((round(ax.get_position().y0, 2), ax.get_xlabel()), []).append(ax)
    for row in files.values():
        if len(row) < 2:
            continue
        row.sort(key=lambda a_: a_.get_position().x0); lab = row[0].get_xlabel()
        for ax in row:
            ax.set_xlabel("")
        xm = 0.5*(row[0].get_position().x0 + row[-1].get_position().x1)
        ax = row[(len(row) - 1)//2]; ax.set_xlabel(lab)
        pos = ax.get_position(); ax.xaxis.label.set_x((xm - pos.x0)/pos.width)


def _raise_legends(fig):
    """Figure legends at the bottom are placed just below the panels (no gap)."""
    if not fig.legends:
        return
    fig.canvas.draw(); r = fig.canvas.get_renderer()
    axs = [ax for ax in fig.axes if ax.get_visible() and ax.axison]
    if not axs:
        return
    ymin = min(ax.get_tightbbox(r).transformed(fig.transFigure.inverted()).y0 for ax in axs)
    for lg in fig.legends:
        if lg._loc in (8, "lower center"):
            lg.set_bbox_to_anchor((0.5, ymin - 0.005), transform=fig.transFigure); lg.set_loc("upper center")


def _savefig_pub(self, fn, *a, **k):
    if not k.pop("sense_neteja", False):
        _clean(self)
        _single_xlabel(self)
    w, h = self.get_size_inches(); s = 1.0
    if w > FIGW + 0.05:
        s = FIGW/w; self.set_size_inches(FIGW, h*s)
    for t in self.findobj(_mt.Text):
        t.set_fontsize(max(8.3, t.get_fontsize()*s))
    for l in self.findobj(_L2):
        l.set_linewidth(max(0.6, l.get_linewidth()*s**0.5)); l.set_markersize(max(2.5, l.get_markersize()*s**0.5))
    _raise_legends(self)
    k["dpi"] = 300; k["bbox_inches"] = "tight"; k["pad_inches"] = 0.04
    return _orig_savefig(self, fn, *a, **k)


_mf.Figure.savefig = _savefig_pub


def tag(fig, n, title=None):
    fig.text(0.012, 0.992, "Fig. %s" % n, fontsize=15, fontweight="bold", va="top", ha="left", color=INK)
    if title:
        avail = fig.get_figwidth() - 1.0
        fs = min(11.5, avail*72/(0.5*len(title)))
        if fs < 9:
            import textwrap
            title = "\n".join(textwrap.wrap(title, int(avail*72/(0.5*9.5)))); fs = 9.5
        fig.text(0.012 + 0.85/fig.get_figwidth(), 0.992, title, fontsize=fs, va="top", ha="left", color=INK)


def grid_log(a):
    a.grid(True, which="major", color=GRID, lw=0.8)
    a.grid(True, which="minor", axis="x", color=GRID, lw=0.4)
    a.minorticks_on()


def end_labels(a, items, xend, xlab, ylo, yhi, gap=0.42):
    items = sorted([(np.log10(v), txt, c) for v, txt, c in items if np.isfinite(v) and v >= 1])
    pos = []
    for lv, txt, c in items:
        pos.append(max(lv, np.log10(ylo) + 0.15) if not pos else max(lv, pos[-1] + gap))
    over = pos[-1] - (np.log10(yhi) - 0.15) if pos else 0
    if over > 0:
        pos = [y - over for y in pos]
        for i in range(len(pos) - 2, -1, -1):
            pos[i] = min(pos[i], pos[i + 1] - gap)
    for (lv, txt, c), y in zip(items, pos):
        a.annotate(txt, xy=(xend, 10**lv), xytext=(xlab, 10**y), textcoords="data", fontsize=8.3, color=INK,
                   va="center", ha="left", annotation_clip=False,
                   arrowprops=dict(arrowstyle="-", color=c, lw=0.9, shrinkA=0, shrinkB=2))


# =====================================================================
# FIGURES OF THE NOMINAL SIMULATIONS
# =====================================================================
def fig_series(res, nm, num):
    p, f, S = res[nm]
    d = S.t/24
    ylo, yhi = (1, 1e9) if np.nanmax(Bv(S)) < 1e9 else (1, 1e12)
    fig, (a_, b_) = plt.subplots(1, 2, figsize=(6.3, 4.9))
    lines = [(d, Bv(S), C_BAC, "-", 2.6, "viable bacilli"),
             (d, S.y[0], C_BAC, ":", 1.4, "bacilli in the necrotic core"),
             (d, S.y[7], C_DOR, "-", 1.8, "dormant bacilli"),
             (d, S.y[11], C_DOR, ":", 1.6, "drained dormant bacilli (cum.)"),
             (d, S.y[2], C_MAC, "-", 2.0, "active macrophages"),
             (d, S.y[4], C_MORT, "-", 1.2, "dead macrophages"),
             (d, S.y[3], C_ESC, "--", 1.8, "foamy macrophages"),
             (d, S.y[10], C_ESC, ":", 1.6, "drained foamy macrophages (cum.)"),
             (d, S.y[16], C_ESC, "-.", 1.4, "necrotic foamy macrophages (cum.)"),
             (d, S.y[5], C_NEU, "-", 1.6, "live neutrophils"),
             (d, S.y[6], C_NEC, "--", 1.8, "necrotic neutrophils"),
             (d, S.y[8], C_NEC, ":", 1.6, "phagocytosed neutrophils (cum.)")]
    for x, y, c, ls, lw, lab in lines:
        a_.semilogy(x, cl(y), color=c, ls=ls, lw=lw, label=lab)
    if yhi > 1e9:
        a_.axhline(1e9, color="#8a8a8a", ls="--", lw=0.8)
    a_.set_ylim(ylo, yhi); a_.set_xlim(0, DAYS); a_.set_xticks([0, 20, 40, 60])
    a_.set_yticks([10.0**k for k in range(int(np.log10(ylo)), int(np.log10(yhi)) + 1)])
    grid_log(a_)
    a_.set_ylabel("cells or bacilli"); a_.set_xlabel("days")
    fig.legend(*a_.get_legend_handles_labels(), fontsize=8, ncol=3, loc="lower center", frameon=False, handlelength=2.2, columnspacing=1.0)
    km = np.array([effective_call(T, p)[0] for T in S.y[13]]); kn = np.array([effective_call(T, p)[1] for T in S.y[13]])
    b_.plot(d, km, color=C_MAC, lw=2, label="macrophages per call")
    b_.plot(d, kn, color=C_NEU, lw=2, label="neutrophils per call")
    b_.axhline((1 - p["pN"])*p["nM"], color=C_MAC, lw=0.8, ls=":"); b_.axhline(p["pN"]*p["nN"], color=C_NEU, lw=0.8, ls=":")
    b_.set_ylim(0, 1.15*max((1 - p["pN"])*p["nM"], p["pN"]*p["nN"])); b_.set_ylabel("effective cells per call")
    b_.grid(True, color=GRID); b_.set_xlabel("days"); b_.set_xlim(0, DAYS); b_.set_xticks([0, 20, 40, 60])
    b_.legend(fontsize=8, loc="lower right", frameon=False)
    fig.subplots_adjust(left=0.12, right=0.98, top=0.97, bottom=0.31, wspace=0.35)
    fn = _out("series_%s.png" % FN[nm]); fig.savefig(fn, dpi=150); plt.close(fig)
    return fn


def fig_lesion(res, num, which):
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.5))
    for nm in NAMES:
        p, f, S = res[nm]; d = S.t/24
        diam, nec, cas = lesion(S); lab = nm
        if which == "A":
            ax[0].semilogy(d, np.clip(Bv(S), 1, None), color=COL[nm], lw=2, label=lab)
            ax[1].semilogy(d, diam, color=COL[nm], lw=2, label=lab)
        else:
            ax[0].plot(d, nec, color=COL[nm], lw=2, label=lab)
            ax[1].plot(d, cas, color=COL[nm], lw=2, label=lab)
    if which == "A":
        ax[0].set_ylabel("viable bacilli"); ax[0].axhline(1e9, color="#8a8a8a", ls="--", lw=0.8)
        ax[0].set_ylim(1e4, 1e10); ax[0].set_yticks([10.0**k for k in range(4, 11)])
        ax[1].set_ylabel("estimated lesion diameter (mm)"); ax[1].set_ylim(0.5, 20)
    else:
        for a_ in ax:
            a_.set_ylabel("% of lesion volume"); a_.set_ylim(0, 100)
    for a_ in ax:
        a_.set_xlabel("days"); a_.set_xlim(0, DAYS); a_.set_xticks([0, 20, 40, 60])
        a_.grid(True, color=GRID)
    fig.legend(*ax[0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=3, frameon=False, handlelength=2.4)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.9, bottom=0.25, wspace=0.32)
    fn = _out("lesion_%s.png" % ("bacilli_diameter" if which == "A" else "necrosis")); fig.savefig(fn, dpi=150); plt.close(fig)
    return fn


def fig_phase_planes(res, num, xmax=60):
    """Phase planes viable bacilli - active macrophages from day 0 to day xmax, with the same axes."""
    fig, ax = plt.subplots(1, 3, figsize=(9.4, 3.6), sharex=True, sharey=True)
    for a_, nm in zip(ax, NAMES):
        p, f, S = res[nm]
        t = S.t/24; k = t <= xmax + 1e-6; t = t[k]
        x = np.log10(Bv(S)[k]); y = np.log10(S.y[2][k])
        sc = a_.scatter(x, y, c=t, cmap="viridis", s=5, vmin=0, vmax=xmax)
        for t0 in np.arange(1, xmax - 1, 2.0):
            i = np.argmin(abs(t - t0)); j = min(i + 3, len(t) - 1)
            a_.annotate("", (x[j], y[j]), (x[i], y[i]), arrowprops=dict(arrowstyle="->", color="k", lw=0.9))
        for dd in range(5, int(xmax) + 1, 5):
            i = np.argmin(abs(t - dd)); a_.plot(x[i], y[i], "o", ms=4, mfc="white", mec="k")
        a_.plot(x[0], y[0], "ko", ms=7)
        a_.plot(x[-1], y[-1], "s", color=COL[nm], ms=8)
        a_.axhline(np.log10(3.61e5), color="#999999", ls=":", lw=0.8)
        a_.text(0.04, 0.96, nm, transform=a_.transAxes, color=COL[nm], fontsize=10, fontweight="bold", va="top", gid="keep")
        a_.grid(True, color=GRID); a_.set_xlabel("log$_{10}$ viable bacilli")
    ax[0].set_xlim(4.4, 9.2); ax[0].set_ylim(5.2, 7.2)
    ax[0].set_ylabel("log$_{10}$ active macrophages")
    fig.subplots_adjust(left=0.07, right=0.91, top=0.9, bottom=0.15, wspace=0.08)
    cax = fig.add_axes([0.925, 0.15, 0.012, 0.75]); fig.colorbar(sc, cax=cax, label="days")
    fn = _out("phase_planes_d%d.png" % xmax); fig.savefig(fn); plt.close(fig)
    return fn


def fig_series_d60(res, num, xmax=60):
    fig, ax = plt.subplots(1, 3, figsize=(9.4, 3.6), sharey=True, sharex=True)
    for a_, nm in zip(ax, NAMES):
        p, f, S = res[nm]; t = S.t/24
        a_.semilogy(t, Bv(S), color=C_BAC, lw=2.2, label="viable bacilli")
        a_.semilogy(t, S.y[2], color=C_MAC, lw=2.2, label="active macrophages")
        a_.set_xlim(0, xmax); a_.set_ylim(1e4, 1e10); grid_log(a_)
        a_.text(0.04, 0.96, nm, transform=a_.transAxes, color=COL[nm], fontsize=10, fontweight="bold", va="top", gid="keep")
        a_.set_xticks([0, 20, 40, 60]); a_.set_xlabel("days")
    ax[0].set_ylabel("cells or bacilli")
    fig.legend(*ax[0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.22, wspace=0.08)
    fn = _out("series_d%d.png" % xmax); fig.savefig(fn); plt.close(fig)
    return fn


def figures():
    res = {nm: run(pN, days=DAYS, npts=6000, **ov) for nm, (pN, ov) in HYP.items()}
    out = [fig_series(res, nm, k + 2) for k, nm in enumerate(NAMES)]             # 2-4
    out += [fig_lesion(res, 5, "A"), fig_lesion(res, 6, "B")]                       # 5-6
    out += [fig_phase_planes(res, 7, 60), fig_series_d60(res, 8, 60)]              # 7-8
    nominals = {}
    for nm in NAMES:
        p, f, S = res[nm]; d = S.t/24; B = Bv(S); diam, nec, cas = lesion(S)
        t9 = float(d[np.argmax(B >= 1e9)]) if B.max() >= 1e9 else None
        mins = [round(float(d[k]), 1) for k in _minima(np.log10(B), d)]
        maxs = [round(float(d[k]), 1) for k in _minima(-np.log10(B), d)]
        rows = {}
        for dd in (0, 5, 10, 20, 30, 40, 50, 60):
            i = np.argmin(abs(d - dd)); y = S.y[:, i]; km, kn = effective_call(y[13], p)
            Vc, _ = core_geom(y[6], y[4], p); T2 = LN2/p["r2"]
            Tc = min(p["Tmax"], T2*np.exp(np.log(p["Tmax"]/T2)*max(y[15], 0)/(24*p["t1000"]))) if Vc > 0 else None
            rows[dd] = dict(B=float(B[i]), Bc=float(y[0]), Bp=float(y[1]), Ma=float(y[2]), MF=float(y[3]), MFdr=float(y[10]), MFX=float(y[16]),
                            Md=float(y[4]), N=float(y[5]), NX=float(y[6]), Dm=float(y[7]), Dmdr=float(y[11]), kill=float(y[9]), T=float(y[13]),
                            kM=float(km), kN=float(kn), Q=float(y[17]/max(y[2], 1)), fa=float(access(y, p)), diam=float(diam[i]),
                            nec=float(nec[i]), cas=float(cas[i]), Tc=Tc)
        nominals[nm] = dict(t9=t9, minima=mins, maxima=maxs, Bmax=float(B.max()), dBmax=float(d[np.argmax(B)]), Mamax=float(S.y[2].max()),
                            dMamax=float(d[np.argmax(S.y[2])]), nec_max=float(nec.max()), cas_max=float(cas.max()), diam_max=float(diam.max()), ndays=rows)
        print(nm, json.dumps({k: v for k, v in nominals[nm].items() if k != "ndays"}, ensure_ascii=False))
    f0 = initial_conditions(P)
    json.dump(dict(initial=f0, nominals=nominals), open("nominal.json", "w"), ensure_ascii=False, indent=1)
    return out


# =====================================================================
# ITERATIONS (parallel)
# =====================================================================
VARIABLES = ["pN", "KM", "t1000", "shell", "muM", "M0", "r2", "KNET", "vX", "KX", "sT", "KT", "tauT"]
NIT, CV, DIT, NPTS = 1000, 0.20, 120, 600


def classify(S):
    d = S.t/24; lb = np.log10(np.maximum(np.nan_to_num(Bv(S), nan=0.0), 1e-3))
    if not S.success or lb.max() >= 9:
        return "escape (>10^9 bacilli)"
    if lb.min() < 0:
        return "elimination (<1 bacillus)"
    if S.y[1][-1] + max(S.y[12][-1], 0) < 1 and S.y[0][-1] >= 1:
        return "static caseous focus (core bacilli only)"
    early = lb[d <= 40]; late = lb[d >= d[-1] - 40]
    a1 = early.max() - early.min(); a2 = late.max() - late.min()
    wide = "wide (>=2 log)" if a1 >= 2 else "narrow (<2 log)"
    return ("centripetal spiral, oscillation " if a2 < 0.6*a1 else "sustained or growing cycle, oscillation ") + wide


def _worker(args):
    pN, over, days, npts = args
    try:
        _, _, S = run(pN, days=days, npts=npts, **over)
        Y = np.full((18, npts), np.nan); Y[:, :len(S.t)] = S.y
        return Y.astype(np.float32), classify(S)
    except Exception:
        return np.full((18, npts), np.nan, np.float32), "numerical error"


def samples(nm, n=NIT, cv=CV, seed=1, extra=None, pN0=None):
    """Log-normal parameters (median = nominal, CV = cv). The same seed is used for all hypotheses."""
    rng = np.random.default_rng(seed)
    pN_, ov = HYP[nm]; ov = {**ov, **(extra or {})}; pN0 = pN_ if pN0 is None else pN0
    base = {**P, **ov, "pN": pN0}
    sig = np.sqrt(np.log(1 + cv**2))
    jobs, par = [], {k: np.full(n, np.nan) for k in VARIABLES}
    for i in range(n):
        over = dict(ov)
        for k in VARIABLES:
            fac = rng.lognormal(-sig**2/2, sig)
            over[k] = base[k]*fac
        for k in VARIABLES:
            par[k][i] = over.get(k, base[k])
        pN = min(over.pop("pN", pN0), 0.99)
        jobs.append((pN, over, DIT, NPTS))
    return base, par, jobs


def iterations(names=None, n=NIT, extra=None, seed=1, save=True):
    names = names or NAMES
    traj, summary = {}, {}
    with Pool(NPROC) as pool:
        for nm in names:
            base, par, jobs = samples(nm, n, seed=seed, extra=extra)
            out = pool.map(_worker, jobs, chunksize=10)
            Y = np.array([o[0] for o in out]); cls = np.array([o[1] for o in out])
            t = np.linspace(0, DIT*24, NPTS)/24
            traj[nm] = dict(t=t, Y=Y, B=Y[:, 0] + Y[:, 1] + Y[:, 12], M=Y[:, 2], par=par, base=base, cls=cls)
            cnt = {c: int((cls == c).sum()) for c in np.unique(cls)}
            summary[nm] = cnt
            print(nm, "(n=%d)" % n); [print("   %-50s %5d (%.1f %%)" % (c, k, 100*k/n)) for c, k in sorted(cnt.items(), key=lambda kv: -kv[1])]
    return summary, traj


def is_escape(T):
    return np.char.startswith(T["cls"], "escape") | (T["cls"] == "numerical error")


def geo_mean_band(X):
    L = np.log10(np.maximum(X, 1.0))
    mu = np.nanmean(L, axis=0); sd = np.nanstd(L, axis=0, ddof=1)
    return 10**mu, 10**(mu - sd), 10**(mu + sd)


def _minima(x, t, tmin=-np.inf):
    return [k for k in range(1, len(x) - 1) if x[k] <= x[k-1] and x[k] < x[k+1] and t[k] > tmin]


def analyze_escapes(traj):
    """t_esc = last minimum of viable bacilli before exceeding 10^9; t9 = first day with >= 10^9 bacilli."""
    A = {}
    for nm, T in traj.items():
        t = T["t"]; esc = is_escape(T); n = len(esc)
        lb = np.log10(np.maximum(np.nan_to_num(T["B"]), 1)); lm = np.log10(np.maximum(np.nan_to_num(T["M"]), 1))
        Bc = T["Y"][:, 0]; Bper = T["Y"][:, 1] + T["Y"][:, 12]
        r2, lk, KM, sh = T["par"]["r2"], T["par"]["t1000"], T["par"]["KM"], T["par"]["shell"]
        famin = np.full(n, np.nan)
        for i in range(n):
            p = {**T["base"], **{k: T["par"][k][i] for k in T["par"]}}
            ok = np.where(np.isfinite(T["Y"][i, 0]))[0][::3]
            famin[i] = min(access(T["Y"][i, :, j], p) for j in ok) if len(ok) else np.nan
        R = dict(esc=esc, r2=r2, sc=lk, shell=sh, fa_min=famin, core=(np.nanmax(Bc, 1) > 0), cls=np.asarray(T["cls"]),
                 t_esc=np.full(n, np.nan), t9=np.full(n, np.nan), t_core=np.full(n, np.nan),
                 rat_esc=np.full(n, np.nan), MsM=np.full(n, np.nan), sB=np.full(n, np.nan), sM=np.full(n, np.nan),
                 frac_core=np.full(n, np.nan), cross=[], t_cross=np.full(n, np.nan), rat_troughs=[])
        for i in range(n):
            cr = np.where(np.sign(lb[i] - lm[i])[1:] != np.sign(lb[i] - lm[i])[:-1])[0]
            R["cross"].append(t[cr]); c45 = t[cr][t[cr] <= 25]
            if len(c45) >= 2:
                R["t_cross"][i] = np.mean(np.diff(c45))
            if esc[i] and np.nanmax(lb[i]) >= 9:
                j9 = np.argmax(lb[i] >= 9); R["t9"][i] = t[j9]
                mins = _minima(lb[i, :j9+1], t); k = mins[-1] if mins else 0
                R["t_esc"][i] = t[k]; R["rat_esc"][i] = lm[i, k] - lb[i, k]
                R["MsM"][i] = T["M"][i, k]/(r2[i]*KM[i]/P["v"])
                k2 = np.argmin(abs(t - (t[k] + 10)))
                R["sB"][i] = (lb[i, k2] - lb[i, k])/(t[k2] - t[k]); R["sM"][i] = (lm[i, k2] - lm[i, k])/(t[k2] - t[k])
                R["frac_core"][i] = Bc[i, k2]/T["B"][i, k2]
                q = np.where(Bc[i] > Bper[i])[0]
                if len(q):
                    R["t_core"][i] = t[q[0]]
            elif not esc[i]:
                R["rat_troughs"] += [lm[i, k] - lb[i, k] for k in _minima(lb[i], t, 5)]
        A[nm] = R
    return A


def summarize_escapes(A, traj):
    """Summary statistics (saved to the JSON file)."""
    out = {}
    for nm, R in A.items():
        e = R["esc"]; elim = np.char.startswith(traj[nm]["cls"], "elimination"); g = 1.0 - R["fa_min"]
        d = dict(n=int(len(e)), esc=int(e.sum()), elim=int(elim.sum()), core_esc=int((g[e] > 1e-3).sum()),
                 core_all=int((g > 1e-3).sum()))
        if e.sum() >= 1:
            te, t9 = R["t_esc"][e], R["t9"][e]
            q = lambda x, a: float(np.nanpercentile(x, a))
            d.update(t_esc=dict(median=q(te, 50), p25=q(te, 25), p75=q(te, 75), min=float(np.nanmin(te)), max=float(np.nanmax(te))),
                     t9=dict(median=q(t9, 50), p25=q(t9, 25), p75=q(t9, 75), min=float(np.nanmin(t9)), max=float(np.nanmax(t9))),
                     t_esc_list=[float(x) for x in te], t9_list=[float(x) for x in t9])
        if e.sum() >= 2 and (~e).sum() >= 2:
            c = ~e & ~elim
            rel = lambda k: float(np.median(R[k][e])/np.median(R[k][c]) - 1)
            d.update(rel_r2=rel("r2"), rel_sc=rel("sc"), rel_shell=rel("shell"),
                     rat_esc=float(np.nanmedian(R["rat_esc"])), rat_troughs=float(np.median(R["rat_troughs"])) if R["rat_troughs"] else None,
                     MsM=[float(np.nanmedian(R["MsM"])), float(np.nanmin(R["MsM"])), float(np.nanmax(R["MsM"]))],
                     sB=float(np.nanmedian(R["sB"])), sM=float(np.nanmedian(R["sM"])), frac_core=float(np.nanmedian(R["frac_core"])),
                     t_cross_esc=float(np.nanmedian(R["t_cross"][e])) if np.isfinite(R["t_cross"][e]).any() else None,
                     t_cross_ctrl=float(np.nanmedian(R["t_cross"][~e])), fa_min_esc=float(np.nanmedian(R["fa_min"][e])),
                     t_core_minus_esc=float(np.nanmedian(R["t_core"][e] - R["t_esc"][e])),
                     corr_tcore_tesc=float(np.corrcoef(R["t_esc"][e][np.isfinite(R["t_core"][e])], R["t_core"][e][np.isfinite(R["t_core"][e])])[0, 1]) if np.isfinite(R["t_core"][e]).sum() > 2 else None)
            if elim.sum() >= 2:
                d.update(elim_rel_r2=float(np.median(R["r2"][elim])/np.median(R["r2"][c]) - 1),
                         elim_rel_sc=float(np.median(R["sc"][elim])/np.median(R["sc"][c]) - 1),
                         elim_rel_shell=float(np.median(R["shell"][elim])/np.median(R["shell"][c]) - 1))
        out[nm] = d
    return out


# ---------------------------------------------------------------------
# Figures of the iterations
# ---------------------------------------------------------------------
def fig_escaped_vs_controlled(traj, num, nm=None, seed=5, nmax=50):
    """Individual trajectories of a random sample of nmax iterations with escape (top row) and nmax without escape
    (bottom row); the geometric mean is computed with all the iterations of each group."""
    nm = nm or NAMES[1]; T = traj[nm]; t = T["t"]
    esc = is_escape(T); elim = np.char.startswith(T["cls"], "elimination"); ie = np.where(esc)[0]; ctrl = np.where(~esc & ~elim)[0]
    rng = np.random.default_rng(seed)
    sel_e = np.sort(rng.choice(ie, size=min(nmax, len(ie)), replace=False)); sel_c = np.sort(rng.choice(ctrl, size=min(nmax, len(ctrl)), replace=False))
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 5.9), sharex=True, sharey=True)
    for r, (idx, total) in enumerate(((sel_e, ie), (sel_c, ctrl))):
        for c_, (key, col, lab) in enumerate((("B", C_BAC, "viable bacilli"), ("M", C_MAC, "active macrophages"))):
            a_ = ax[r, c_]
            for i in idx:
                a_.semilogy(t, np.maximum(T[key][i], 1.0), color=col, lw=0.7, alpha=0.5)
            mu, _, _ = geo_mean_band(T[key][total]); a_.semilogy(t, mu, color=INK, lw=1.6, ls="--", label="geometric mean")
            a_.axhline(1e9, color="#8a8a8a", ls=":", lw=0.9)
            a_.set_xlim(0, DIT); a_.set_ylim(1e2, 1e14); grid_log(a_)
            a_.text(0.04, 0.96, "%d of %d" % (len(idx), len(total)), transform=a_.transAxes, fontsize=8, color=INK, va="top", gid="keep")
            a_.set_yticks([1e2, 1e5, 1e8, 1e11, 1e14]); a_.set_xticks([0, 40, 80, 120])
            if c_ == 0:
                a_.set_ylabel("number (log)")
            if r == 1:
                a_.set_xlabel("days")
    ax[0, 0].legend(fontsize=8, loc="lower right")
    fig.subplots_adjust(left=0.12, right=0.98, top=0.97, bottom=0.08, wspace=0.06, hspace=0.1)
    fn = _out("escaped_vs_controlled_%s.png" % FN[nm]); fig.savefig(fn); plt.close(fig)
    return fn


def fig_escape_pairs(traj, num, vars_, name_, nmax=50, seed=7, xmax=60):
    names = [nm for nm in NAMES if is_escape(traj[nm]).sum() >= 2]
    fig, ax = plt.subplots(len(names), 2, figsize=(6.3, 2.75*len(names) + 0.5), sharex=True, squeeze=False)
    for c_, (fn_var, col, lab, ylim) in enumerate(vars_):
        for r, nm in enumerate(names):
            T = traj[nm]; t = T["t"]; esc = is_escape(T); a_ = ax[r, c_]; X = fn_var(T)
            ie = np.where(esc)[0]; sub = np.random.default_rng(seed).choice(ie, size=min(nmax, len(ie)), replace=False)
            for x in X[sub]:
                a_.semilogy(t, np.maximum(x, 1), color=col, lw=0.6, alpha=0.5)
            mu, _, _ = geo_mean_band(X[esc]); a_.semilogy(t, mu, color=INK, lw=1.6, ls="--", label="geometric mean (escapes)")
            mc, lo, hi = geo_mean_band(X[~esc]); a_.fill_between(t, lo, hi, color="#8a8a8a", alpha=0.15, lw=0)
            a_.semilogy(t, mc, color="#6b6b6b", lw=1.6, label="no escape (mean +/- 1 SD)")
            a_.set_xlim(0, xmax); a_.set_ylim(*ylim); grid_log(a_)
            a_.text(0.03, 0.97, nm, transform=a_.transAxes, fontsize=9, color=COL[nm], fontweight="bold", va="top", gid="keep")
            a_.set_xticks([0, 20, 40, 60])
            if c_ == 0:
                a_.set_ylabel("number (log)")
            if r == len(names) - 1:
                a_.set_xlabel("days")
    h, l = ax[0, 0].get_legend_handles_labels(); fig.legend(h, l, fontsize=8, loc="lower center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.12, right=0.98, top=1 - 0.1/fig.get_figheight(), bottom=0.7/fig.get_figheight(), wspace=0.25, hspace=0.1)
    fn = _out("escapes_%s.png" % name_); fig.savefig(fn); plt.close(fig)
    return fn


def fig_iteration_phase_planes(traj, num, kind, n=10, seed=11, xmax=60):
    """Phase planes of n iterations of each hypothesis up to day xmax: viable bacilli - active macrophages (top row) and
    viable bacilli - live neutrophils (bottom row). kind="controlled": iterations without escape of H#1-H#3;
    kind="escaped": iterations with escape of H#2 and H#3. Color: day; black dot: start; square in the color of the
    hypothesis: day xmax."""
    from matplotlib.collections import LineCollection
    if kind == "controlled":
        names_ = list(NAMES); select = lambda T: ~is_escape(T)
    else:
        names_ = [nm for nm in NAMES if is_escape(traj[nm]).sum() >= n]; select = is_escape
    files = [(lambda T: T["M"], "log$_{10}$ active macrophages"), (lambda T: T["Y"][:, 5], "log$_{10}$ live neutrophils")]
    sel = {}
    for nm in names_:
        idx = np.where(select(traj[nm]))[0]
        sel[nm] = np.sort(np.random.default_rng(seed).choice(idx, size=min(n, len(idx)), replace=False))
    nc = len(names_)
    fig, ax = plt.subplots(2, nc, figsize=(3.1*nc + 0.5, 6.4), squeeze=False)
    norm = plt.Normalize(0, xmax); lc = None
    for r, (fvar, ylab) in enumerate(files):
        xs, ys = [], []
        for c, nm in enumerate(names_):
            T = traj[nm]; t = T["t"]; k = t <= xmax + 1e-6; a_ = ax[r, c]
            Bv_ = np.log10(np.maximum(np.nan_to_num(T["B"]), 1)); Yv = np.log10(np.maximum(np.nan_to_num(fvar(T)), 1))
            for i in sel[nm]:
                x = Bv_[i][k]; y = Yv[i][k]; tt = t[k]
                pts = np.column_stack([x, y]).reshape(-1, 1, 2); seg = np.concatenate([pts[:-1], pts[1:]], axis=1)
                lc = LineCollection(seg, cmap="viridis", norm=norm, lw=1.1, alpha=0.9, clip_on=True); lc.set_array(tt[:-1]); a_.add_collection(lc)
                a_.plot(x[0], y[0], "o", color="k", ms=3.5, zorder=4)
                a_.plot(x[-1], y[-1], "s", color=COL[nm], ms=5, mec="white", mew=0.4, zorder=5)
                xs += [x.min(), x.max()]; ys += [y.min(), y.max()]
            a_.text(0.04, 0.96, nm, transform=a_.transAxes, color=COL[nm], fontsize=9, fontweight="bold", va="top", gid="keep")
            if r == 0:
                a_.axhline(np.log10(3.61e5), color="#bbbbbb", ls=":", lw=0.8)
            if kind == "escaped":
                a_.axvline(9, color="#bbbbbb", ls="--", lw=0.8)
            a_.grid(True, color=GRID)
            for sp in ("top", "right"):
                a_.spines[sp].set_visible(False)
            if r == 1:
                a_.set_xlabel("log$_{10}$ viable bacilli")
            if c == 0:
                a_.set_ylabel(ylab)
            else:
                a_.tick_params(labelleft=False)
        x0, x1 = np.floor(min(xs)*2)/2, np.ceil(max(xs)*2)/2; y0, y1 = np.floor(min(ys)*2)/2, np.ceil(max(ys)*2)/2
        if kind == "controlled":      # same axes as the nominal phase planes (abscissa from 4 to 9)
            x0, x1 = 4, 9; y0, y1 = ((5, 7.2), (1, 6.5))[r]
        for a_ in ax[r]:
            a_.set_xlim(x0, x1); a_.set_ylim(y0, y1)
    fig.subplots_adjust(left=0.1, right=0.88, top=0.95, bottom=0.09, wspace=0.12, hspace=0.3)
    cax = fig.add_axes([0.9, 0.09, 0.015, 0.86]); cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap="viridis"), cax=cax)
    cb.set_label("days")
    fn = _out("iteration_phase_planes_%s.png" % kind); fig.savefig(fn); plt.close(fig)
    return fn


def fig_escape_analysis(A, num):
    nm = _focus_A(A); R = A[nm]; e = R["esc"]; cls = R["cls"]
    foc = np.char.startswith(cls, "focus"); eli = np.char.startswith(cls, "elimin"); ctl = ~e & ~foc & ~eli
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 6.6)); jit = np.random.default_rng(0)
    groups = [(ctl, "#b9b9b9", 7, "controlled (spiral or cycle)"), (foc, "#d9a07c", 7, "static caseous focus"),
             (eli, INK, 9, "elimination"), (e, COL[nm], 22, "escape (n = %d)" % e.sum())]
    a_ = ax[0, 0]
    for g, c, sz, lab in groups:
        a_.scatter(R["sc"][g], R["shell"][g], s=sz, color=c, alpha=0.75 if c != COL[nm] else 1, lw=0, label=lab)
    a_.set_xscale("log"); a_.set_xlim(60, 240); a_.set_xticks([60, 90, 120, 180, 240]); a_.set_xticklabels(["60", "90", "120", "180", "240"]); a_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    a_.set_xlabel("$t_{1000}$ (days to 1,000 h)"); a_.set_ylabel("penetration $\\delta$ ($\\mu$m)"); a_.grid(True, color=GRID)
    a_.set_title("a) Fate of the iterations", loc="left", fontsize=9)
    a_.legend(fontsize=8, loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=2, frameon=False)
    a_ = ax[0, 1]
    for g, c, sz, lab in groups:
        a_.scatter(R["sc"][g], R["fa_min"][g], s=sz, color=c, alpha=0.75 if c != COL[nm] else 1, lw=0)
    a_.set_xscale("log"); a_.set_xlim(60, 240); a_.set_xticks([60, 90, 120, 180, 240]); a_.set_xticklabels(["60", "90", "120", "180", "240"]); a_.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); a_.set_ylim(0.0, 1.02)
    a_.set_xlabel("$t_{1000}$ (days to 1,000 h)"); a_.set_ylabel("minimum accessible fraction $f_a$"); a_.grid(True, color=GRID)
    a_.set_title("b) Maximum core size", loc="left", fontsize=9)
    a_ = ax[1, 0]
    for x, vals, fc, txt in ((0, R["rat_troughs"], "#9a9a9a", "troughs\n(no escape)"), (1, R["rat_esc"][e], COL[nm], "escapes at\n$t_{esc}$")):
        vals = np.asarray(vals, float); vals = vals[np.isfinite(vals)]
        a_.boxplot(vals, positions=[x], widths=0.4, showfliers=False, medianprops=dict(color=INK), boxprops=dict(color=fc), whiskerprops=dict(color=fc), capprops=dict(color=fc))
        a_.scatter(x + jit.uniform(-0.1, 0.1, len(vals)), vals, s=3 if len(vals) > 200 else 14, color=fc, alpha=0.35 if len(vals) > 200 else 1, zorder=3)
    a_.set_xticks([0, 1]); a_.set_xticklabels(["troughs\n(no escape)", "escapes at\n$t_{esc}$"], fontsize=8)
    a_.axhline(0, color=INK, lw=0.8, ls=":"); a_.set_ylabel("log$_{10}$ (macrophages / bacilli)"); a_.grid(True, axis="y", color=GRID)
    a_.set_title("c) Macrophage/bacillus ratio", loc="left", fontsize=9)
    a_ = ax[1, 1]
    a_.scatter(R["t_esc"][e], R["t_core"][e], s=22, color=COL[nm])
    hi_ = np.nanmax(np.r_[R["t_esc"][e], R["t_core"][e], 10]) + 3
    a_.plot([-2, hi_], [-2, hi_], color=INK, lw=1, ls="--"); a_.set_xlim(-2, hi_); a_.set_ylim(-2, hi_); a_.grid(True, color=GRID)
    a_.set_xlabel("escape point $t_{esc}$ (day)"); a_.set_ylabel("day core exceeds periphery")
    a_.set_title("d) The core dominates before $t_{esc}$", loc="left", fontsize=9)
    fig.subplots_adjust(left=0.11, right=0.99, top=0.9, bottom=0.08, wspace=0.34, hspace=0.75)
    tag(fig, num, "Escape analysis")
    fn = _out("escape_analysis.png"); fig.savefig(fn, dpi=150); plt.close(fig)
    return fn


def fig_escape_day(A, num):
    """Distribution of the day of escape per hypothesis: a) cumulative proportion of escaped iterations (day on which
    10^9 is reached); b) distribution of the escape point t_esc; c) histogram of the day on which 10^9 is reached."""
    fig, axx = plt.subplots(2, 2, figsize=(6.3, 5.9)); jit = np.random.default_rng(1); ax = [axx[0, 0], axx[0, 1], axx[1, 0]]
    bins = np.arange(0, DIT + 2, 2)
    for k, nm in enumerate(NAMES):
        R = A[nm]; e = R["esc"]; n = len(e)
        t9 = np.sort(R["t9"][e]); te = R["t_esc"][e]
        tt = np.r_[0, t9, DIT]; yy = np.r_[0, np.arange(1, len(t9) + 1), len(t9)]/n*100
        ax[0].step(tt, yy, where="post", color=COL[nm], ls=LS[nm], lw=2.0, label=SHORT[nm])
        if e.sum() >= 1:
            if e.sum() >= 5:
                vp = ax[1].violinplot([te], positions=[k], widths=0.7, showextrema=False)
                for b in vp["bodies"]:
                    b.set_facecolor(COL[nm]); b.set_alpha(0.18); b.set_edgecolor("none")
            ax[1].scatter(k + jit.uniform(-0.12, 0.12, len(te)), te, s=6, color=COL[nm], alpha=0.5, zorder=3)
            ax[1].boxplot(te, positions=[k], widths=0.18, showfliers=False, medianprops=dict(color=INK, lw=1.6), zorder=4)
            ax[2].hist(R["t9"][e], bins=bins, weights=np.full(e.sum(), 100.0/e.sum()), histtype="step", color=COL[nm], ls=LS[nm], lw=1.8, label=SHORT[nm])
        else:
            ax[1].text(k, 60, "cap", ha="center", color=INK, fontsize=8, gid="keep")
    ax[0].set_xlim(0, DIT); ax[0].set_ylim(0, 100); ax[0].set_xlabel("day"); ax[0].set_ylabel("% of iterations with ≥10$^9$ bacilli")
    ax[0].grid(True, color=GRID); ax[0].legend(fontsize=8, loc="upper left", ncol=1); ax[0].set_title("a) Cumulative proportion of escapes", loc="left")
    ax[1].set_xlim(-0.5, len(NAMES) - 0.5); ax[1].set_xticks(range(len(NAMES))); ax[1].set_xticklabels([SHORT[nm] for nm in NAMES], fontsize=8)
    ax[1].set_ylim(-2, DIT); ax[1].set_ylabel("escape point $t_{esc}$ (day)"); ax[1].grid(True, axis="y", color=GRID)
    ax[1].set_title("b) Escape point (last minimum before 10^9)", loc="left")
    ax[2].set_xlim(0, DIT); ax[2].set_xlabel("day 10$^9$ bacilli is reached"); ax[2].set_ylabel("% of escapes")
    ax[2].grid(True, color=GRID); ax[2].legend(fontsize=8); ax[2].set_title("c) Distribution of the day 10^9 is reached", loc="left")
    axx[1, 1].axis("off")
    fig.subplots_adjust(left=0.12, right=0.98, top=0.96, bottom=0.08, hspace=0.4, wspace=0.38)
    fn = _out("escape_day.png"); fig.savefig(fn, dpi=140); plt.close(fig)
    return fn


# =====================================================================
# LESION SCHEMATICS
# =====================================================================
def layers(y, p):
    Bc, Bp, Ma, MF, Md, N, NX, Dm = [max(v, 0) for v in y[:8]]
    Bn = max(y[12], 0)
    vNec = (NX*V_NEU + Md*V_MAC)/PACK; vMF = MF*V_MAC/PACK; vOut = (Ma*V_MAC + N*V_NEU)/PACK
    vBac = (Bc + Bp + Bn + Dm)*V_BAC/PACK; Vt = vNec + vMF + vOut + vBac
    r = lambda V: (3*V/(4*np.pi))**(1/3)
    fa = access(y, p); Rnec = r(vNec + (Bc + Bn)*V_BAC/PACK)
    MFX = max(y[16], 0) if len(y) > 16 else 0.0; Md0 = initial_conditions(p)["Mdead"]
    vFX = Md*MFX/(MFX + Md0 + 1e-9)*V_MAC/PACK      # share of dead macrophages that are necrotic foamy macrophages (removed in proportion)
    return dict(Rfx=min(r(vFX), Rnec), MFX=MFX, R=r(Vt), Rin=Rnec*(1 - fa)**(1/3), Rnec=Rnec, fbac=(Bc + Bn)*V_BAC/PACK/max(vNec + (Bc + Bn)*V_BAC/PACK, 1e-9),
                Rmf=r(vNec + vMF + (Bc + Bn)*V_BAC/PACK), Ma=Ma, MF=MF, N=N, NX=NX, Md=Md, Bc=Bc, Bp=Bp + Bn, Dm=Dm, fa=fa)


def _glyph(a_, kind, x, y, s, rng):
    from matplotlib.patches import Circle, Ellipse
    if kind == "Ma":
        a_.add_patch(Circle((x, y), s, fc=C_MAC, ec="#b04e17", lw=0.4, alpha=0.95)); a_.add_patch(Ellipse((x + 0.25*s, y), 0.7*s, 0.5*s, fc="#7a3510", lw=0))
    elif kind == "MF":
        a_.add_patch(Circle((x, y), 1.15*s, fc=C_ESC, ec="#a87300", lw=0.4))
        for _ in range(4):
            ang = rng.uniform(0, 2*np.pi); rr = rng.uniform(0.2, 0.65)*s
            a_.add_patch(Circle((x + rr*np.cos(ang), y + rr*np.sin(ang)), 0.22*s, fc="white", lw=0))
        a_.add_patch(Circle((x - 0.55*s, y + 0.4*s), 0.18*s, fc="#6b4a00", lw=0))
    elif kind == "Dm":
        _glyph(a_, "MF", x, y, s, rng)
        for k in range(2):
            a_.plot([x - 0.3*s + 0.35*s*k, x - 0.05*s + 0.35*s*k], [y - 0.35*s, y - 0.15*s], color=C_DOR, lw=1.3, solid_capstyle="round")
    elif kind == "N":
        a_.add_patch(Circle((x, y), 0.7*s, fc="#c9bff4", ec=C_NEU, lw=0.6))
        for dx, dy in ((-0.25, 0.1), (0.05, -0.15), (0.3, 0.12)):
            a_.add_patch(Circle((x + dx*s, y + dy*s), 0.17*s, fc=C_NEU, lw=0))
    elif kind == "NX":
        for _ in range(3):
            ang = rng.uniform(0, 2*np.pi); rr = rng.uniform(0, 0.35)*s
            a_.add_patch(Circle((x + rr*np.cos(ang), y + rr*np.sin(ang)), rng.uniform(0.12, 0.25)*s, fc=C_NEC, lw=0, alpha=0.9))
    elif kind == "Md":
        a_.add_patch(Circle((x, y), s, fc="none", ec="#8a8a8a", lw=0.6, ls=(0, (2, 1.5))))
    elif kind == "B":
        ang = rng.uniform(0, np.pi); L = 0.55*s
        a_.plot([x - L*np.cos(ang), x + L*np.cos(ang)], [y - L*np.sin(ang), y + L*np.sin(ang)], color=C_BAC, lw=1.6, solid_capstyle="round")
    elif kind == "Mi":
        _glyph(a_, "Ma", x, y, s, rng)
        for k in range(3):
            ang = rng.uniform(0, np.pi); xx, yy = x - 0.3*s + 0.25*s*k, y - 0.3*s + 0.2*s*(k % 2)
            a_.plot([xx - 0.18*s*np.cos(ang), xx + 0.18*s*np.cos(ang)], [yy - 0.18*s*np.sin(ang), yy + 0.18*s*np.sin(ang)], color=C_BAC, lw=1.2, solid_capstyle="round")


def _scatter_glyphs(a_, r0, r1, n, kinds, w, rng, s):
    if n <= 0 or r1 - r0 < 1e-3:
        return
    w = np.asarray(w, float); w = w/w.sum() if w.sum() > 0 else w
    for _ in range(n):
        rr = np.sqrt(rng.uniform(r0**2, r1**2)); ang = rng.uniform(0, 2*np.pi)
        _glyph(a_, rng.choice(kinds, p=w), rr*np.cos(ang), rr*np.sin(ang), s, rng)


def _nbac(B, nmax=30):
    return int(np.clip(round(3*(np.log10(max(B, 1)) - 4)), 0, nmax))


def draw_lesion(a_, c, rng, s=0.045):
    from matplotlib.patches import Circle
    R = c["R"]; rin, rnec, rmf = c["Rin"]/R, c["Rnec"]/R, c["Rmf"]/R
    rmf = max(rmf, rnec + 0.035)
    a_.add_patch(Circle((0, 0), 1.0, fc="#fde3d3", ec="#d9a07c", lw=1.0)); a_.add_patch(Circle((0, 0), rmf, fc="#fdf0c4", lw=0))
    if rnec > 0.02:
        a_.add_patch(Circle((0, 0), rnec, fc="#f9dce8" if c["fbac"] < 0.5 else "#cfe0f7", ec="none" if c["fbac"] < 0.5 else C_BAC, lw=0.6))
    if rin > 0.02:
        a_.add_patch(Circle((0, 0), rin, fc="#e9b9cd", ec="#c97a9b", lw=0.6, ls="--"))
    area = lambda r0, r1: max(r1**2 - r0**2, 0); total = 260
    nN = c["N"]/(c["N"] + c["Ma"] + 1e-9)
    _scatter_glyphs(a_, rmf + 0.03, 0.97, int(total*area(rmf, 1)), ["Ma", "N"], [1 - nN, nN], rng, s)
    fd = min(0.5, c["Dm"]/(c["MF"]*20 + 1e-9))
    _scatter_glyphs(a_, rnec + 0.01, rmf - 0.01, max(int(total*area(rnec, rmf)), 4 if c["MF"] > 1e3 else 0), ["MF", "Dm"], [1 - fd, fd], rng, s*0.9)
    wNX = c["NX"]; wMd = c["Md"]*(V_MAC/V_NEU)*0.3
    if rnec > 0.02:
        _scatter_glyphs(a_, rin + 0.01, rnec - 0.01, int(total*area(rin, rnec)), ["NX", "Md", "Ma"], [wNX + 1, wMd, 0.15*(wNX + wMd + 1)], rng, s*0.9)
    if rin > 0.02:
        _scatter_glyphs(a_, 0, rin - 0.01, int(total*area(0, rin)), ["NX", "Md"], [wNX + 1, wMd], rng, s*0.9)
    if c["fbac"] >= 0.5 and rnec > 0.02:
        a_.add_patch(Circle((0, 0), rnec + 0.02, fc="#cfe0f7", ec=C_BAC, lw=0.8, zorder=5))
        for _ in range(_nbac(c["Bc"])):
            rr = np.sqrt(rng.uniform(0, rnec**2)); ang = rng.uniform(0, 2*np.pi); b = rng.uniform(0, np.pi); L = 0.25*rnec
            x0, y0 = rr*np.cos(ang), rr*np.sin(ang)
            a_.plot([x0 - L*np.cos(b), x0 + L*np.cos(b)], [y0 - L*np.sin(b), y0 + L*np.sin(b)], color=C_BAC, lw=1.0, zorder=6)
    else:
        _scatter_glyphs(a_, 0, max(rin, rnec*0.9, 0.05), _nbac(c["Bc"]), ["B"], [1], rng, s)
    _scatter_glyphs(a_, rnec, 0.97, _nbac(c["Bp"], 12), ["B"], [1], rng, s)
    _foamy_zone(a_, c["Rfx"]/R)


def _foamy_zone(a_, rfx, lw=0.8):
    """Area of the necrotic foamy macrophages that remain in the necrotic mass: central hatched circle."""
    from matplotlib.patches import Circle
    if rfx > 0.004:
        a_.add_patch(Circle((0, 0), rfx, fc="none", ec=C_FX, hatch="////", lw=lw, zorder=7))


def _lesion_key(fig, rng, h=1.45):
    from matplotlib.patches import Rectangle
    Wl = 0.98*fig.get_figwidth()
    lg = fig.add_axes([0.01, 0.003, 0.98, h/fig.get_figheight()]); lg.set_xlim(0, Wl); lg.set_ylim(0, h); lg.set_aspect("equal"); lg.axis("off")
    items = [("Ma", "active macrophage"), ("MF", "foamy macrophage"), ("Dm", "foamy with dormant bacilli"), ("N", "live neutrophil"),
             ("NX", "necrotic neutrophil"), ("Md", "dead macrophage"), ("B", "extracellular bacillus")]
    for k, (kind, txt) in enumerate(items):
        x = 0.12 + 2.05*(k % 3); y = h - 0.16 - 0.27*(k // 3)
        _glyph(lg, kind, x, y, 0.075*(2.2 if kind == "NX" else 1), rng); lg.text(x + 0.14, y, txt, va="center", fontsize=8.3)
    zones = [("#fde3d3", "active macrophage layer"), ("#fdf0c4", "foamy macrophage ring"), ("#f9dce8", "peripheral necrosis (≤300 µm)"),
             ("#e9b9cd", "necrotic core (slow $r_{2,c}$)"), ("#cfe0f7", "bacilli-rich core"), ("fx", "necrotic foamy macrophages")]
    for k, (fc, txt) in enumerate(zones):
        x = 0.04 + 2.05*(k % 3); y = h - 0.16 - 0.27*(3 + k // 3)
        if fc == "fx":
            lg.add_patch(Rectangle((x, y - 0.07), 0.16, 0.14, fc="white", ec=C_FX, hatch="////", lw=0.8))
        else:
            lg.add_patch(Rectangle((x, y - 0.07), 0.16, 0.14, fc=fc, ec="#bbbbbb", lw=0.5))
        lg.text(x + 0.22, y, txt, va="center", fontsize=8.3)


def _lesion_grid(files, ndays, h_leg=1.5, row_h=1.48):
    nr, nc = len(ndays), len(files)
    H = row_h*nr + 0.35 + h_leg
    fig, ax = plt.subplots(nr, nc, figsize=(6.3, H), squeeze=False)
    fig.subplots_adjust(left=0.07, right=0.995, top=1 - 0.3/H, bottom=(h_leg + 0.05)/H, wspace=0.03, hspace=0.18)
    for r in range(nr):
        for c_ in range(nc):
            ax[r, c_].set_gid("nolletra")
    for c_, row in enumerate(files):
        ax[0, c_].text(0.5, 1.02, row[0].split(" ")[0], transform=ax[0, c_].transAxes, ha="center", va="bottom", fontsize=8.5,
                       fontweight="bold", color=row[1], gid="keep", zorder=20)
    for r, dd in enumerate(ndays):
        ax[r, 0].annotate("day %d" % dd, xy=(0, 0.5), xycoords="axes fraction", xytext=(-6, 0), textcoords="offset points",
                          rotation=90, ha="right", va="center", fontsize=9, color=INK)
    return fig, ax


def fig_lesion_key():
    """Key to the symbols and layers of the lesion schematics (a separate figure, so that the schematics themselves
    carry no text)."""
    rng = np.random.default_rng(3)
    fig = plt.figure(figsize=(6.3, 1.55)); _lesion_key(fig, rng, h=1.5)
    fn = _out("lesion_key.png"); fig.savefig(fn, sense_neteja=True, dpi=300); plt.close(fig)
    return fn


def fig_lesions(files, num, ndays=(5, 20, 40, 60, 120), key=False):
    from matplotlib.patches import Rectangle
    rng = np.random.default_rng(3)
    fig, ax = _lesion_grid(files, ndays, h_leg=1.5 if key else 0.05)
    for k_, (lab, col, p, f, S) in enumerate(files):
        d = S.t/24
        for r, dd in enumerate(ndays):
            a_ = ax[r, k_]; a_.set_xlim(-1.18, 1.18); a_.set_ylim(-1.62, 1.12); a_.set_aspect("equal"); a_.axis("off")
            i = np.argmin(abs(d - dd)); c = layers(S.y[:, i], p); draw_lesion(a_, c, rng)
            D = 2*c["R"]/1000
            txt = "%s mm\n%.0e" % ("%.1f" % D if D < 10 else "%.0f" % D, c["Bc"] + c["Bp"])
            a_.text(0.5, 0.0, txt, transform=a_.transAxes, ha="center", va="bottom", fontsize=8.3, color="#555555", gid="keep")
    if key:
        _lesion_key(fig, rng)
    tag(fig, num, "Lesion schematics by layers (normalized size)")
    fn = _out("lesion_schematics.png"); fig.savefig(fn, dpi=150); plt.close(fig)
    return fn


def _rings(c):
    R = c["R"]; rnec = c["Rnec"]; rmf = max(c["Rmf"], rnec + 0.035*R)
    return R, c["Rin"], rnec, rmf


def draw_lesion_scaled(a_, c, rng, Rref, s=0.028, dens=230.0, W=1.0):
    from matplotlib.patches import Circle
    R, Rin, Rnec, Rmf = [v/Rref for v in _rings(c)]; bac = c["fbac"] >= 0.5
    a_.add_patch(Circle((0, 0), R, fc="#fde3d3", ec="#d9a07c", lw=1.0)); a_.add_patch(Circle((0, 0), Rmf, fc="#fdf0c4", lw=0))
    if Rnec > 0.004:
        a_.add_patch(Circle((0, 0), Rnec, fc="#cfe0f7" if bac else "#f9dce8", ec=C_BAC if bac else "none", lw=0.6))
    if Rin > 0.004:
        a_.add_patch(Circle((0, 0), Rin, fc="#e9b9cd", ec="#c97a9b", lw=0.6, ls="--"))
    n = rng.poisson(dens*(2*W)**2); xy = rng.uniform(-W, W, (n, 2)); rr = np.hypot(xy[:, 0], xy[:, 1])
    nN = c["N"]/(c["N"] + c["Ma"] + 1e-9); fd = min(0.5, c["Dm"]/(c["MF"]*20 + 1e-9)); wNX = c["NX"] + 1; wMd = c["Md"]*(V_MAC/V_NEU)*0.3
    for (x, y), r in zip(xy, rr):
        if r > R - 0.6*s:
            continue
        if r > Rmf + 0.5*s:
            k = rng.choice(["Ma", "N"], p=[1 - nN, nN]); ss = s
        elif r > Rnec + 0.3*s:
            k = rng.choice(["MF", "Dm"], p=[1 - fd, fd]); ss = 0.9*s
        elif bac:
            continue
        elif r > Rin:
            w = np.array([wNX, wMd, 0.15*(wNX + wMd)]); k = rng.choice(["NX", "Md", "Ma"], p=w/w.sum()); ss = 0.9*s
        else:
            w = np.array([wNX, wMd]); k = rng.choice(["NX", "Md"], p=w/w.sum()); ss = 0.9*s
        _glyph(a_, k, x, y, ss, rng)
    def bacilli(nb, r0, r1, L):
        k = 0; tries = 0
        while k < nb and tries < 50*nb:
            tries += 1; x, y = rng.uniform(-W, W, 2); r = np.hypot(x, y)
            if r0 <= r <= r1:
                b = rng.uniform(0, np.pi)
                a_.plot([x - L*np.cos(b), x + L*np.cos(b)], [y - L*np.sin(b), y + L*np.sin(b)], color=C_BAC, lw=1.3, solid_capstyle="round", zorder=6); k += 1
    vis = lambda r0, r1: 1.0 if r1 > W else min(1.0, max(0.0, (min(r1, W*1.41)**2 - r0**2))/max(r1**2 - r0**2, 1e-12))
    rcore = max(Rin, Rnec)
    bacilli(int(_nbac(c["Bc"], 40)*vis(0, rcore)), 0, rcore, min(0.6*s, 0.3*rcore) if rcore > 0 else 0.6*s)
    bacilli(int(_nbac(c["Bp"], 12)*vis(Rnec, R)), Rnec, R, 0.6*s)
    _foamy_zone(a_, c["Rfx"]/Rref)
    return R


def _inset_whole(a_, c, Rref, W):
    from matplotlib.patches import Circle, Rectangle
    R, Rin, Rnec, Rmf = [v/Rref for v in _rings(c)]
    ia = a_.inset_axes([0.62, 0.62, 0.38, 0.38]); ia.set_xlim(-1.05*R, 1.05*R); ia.set_ylim(-1.05*R, 1.05*R); ia.set_aspect("equal")
    ia.set_xticks([]); ia.set_yticks([])
    for sp in ia.spines.values():
        sp.set_visible(True); sp.set_color("#bbbbbb"); sp.set_linewidth(0.6)
    bac = c["fbac"] >= 0.5
    ia.add_patch(Circle((0, 0), R, fc="#fde3d3", ec="#d9a07c", lw=0.6)); ia.add_patch(Circle((0, 0), Rmf, fc="#fdf0c4", lw=0))
    ia.add_patch(Circle((0, 0), Rnec, fc="#cfe0f7" if bac else "#f9dce8", lw=0))
    if Rin > 0:
        ia.add_patch(Circle((0, 0), Rin, fc="#e9b9cd", lw=0))
    _foamy_zone(ia, c["Rfx"]/Rref, lw=0.5)
    ia.add_patch(Rectangle((-W, -W), 2*W, 2*W, fc="none", ec=INK, lw=0.8))


def fig_lesions_scaled(files, num, ndays=(5, 20, 40, 60, 120), field_mm=6.0, key=False):
    rng = np.random.default_rng(3); Rref = field_mm*1000/2; W = 1.0
    fig, ax = _lesion_grid(files, ndays, h_leg=1.5 if key else 0.05)
    for k_, (lab, col, p, f, S) in enumerate(files):
        d = S.t/24
        for r, dd in enumerate(ndays):
            a_ = ax[r, k_]; a_.set_xlim(-W, W); a_.set_ylim(-W*1.7, W); a_.set_aspect("equal"); a_.set_xticks([]); a_.set_yticks([])
            for sp in a_.spines.values():
                sp.set_visible(False)
            from matplotlib.patches import Rectangle
            field = Rectangle((-W, -W), 2*W, 2*W, fc="white", ec="none", lw=0, zorder=0); a_.add_patch(field)
            i = np.argmin(abs(d - dd)); c = layers(S.y[:, i], p)
            big = draw_lesion_scaled(a_, c, rng, Rref, W=W) > W
            for art in list(a_.patches) + list(a_.lines) + list(a_.collections):
                if art is not field:
                    art.set_clip_path(field)
            if big:
                _inset_whole(a_, c, Rref, W)
            D = 2*c["R"]/1000; txt = "%s mm\n%.0e" % ("%.1f" % D if D < 10 else "%.0f" % D, c["Bc"] + c["Bp"])
            a_.text(0.5, 0.0, txt, transform=a_.transAxes, ha="center", va="bottom", fontsize=8.3, color="#555555", gid="keep")
            L = 1000/Rref
            a_.plot([-0.82, -0.82 + L], [-0.88, -0.88], color=INK, lw=2, solid_capstyle="butt", zorder=8)
            a_.text(-0.82 + L/2, -0.84, "1 mm", ha="center", va="bottom", fontsize=8.3, color=INK, zorder=8)
    if key:
        _lesion_key(fig, rng)
    tag(fig, num, "Lesions to scale (%g x %g mm field)" % (field_mm, field_mm))
    fn = _out("lesion_schematics_scaled.png"); fig.savefig(fn, dpi=150); plt.close(fig)
    return fn


def _focus_A(A):
    fr = {nm: float(np.mean(A[nm]["esc"])) for nm in A}
    cand = [nm for nm in fr if np.sum(A[nm]["esc"]) >= 2]
    return min(cand, key=lambda nm: abs(fr[nm] - 0.5)) if cand else max(fr, key=fr.get)


def focus(traj):
    """Hypothesis used for the escape analyses: the one whose proportion of escapes is closest to 50% among those with
    at least 2 escapes (if none has 2 or more non-escaping iterations, the one with most escapes)."""
    fr = {nm: is_escape(traj[nm]).mean() for nm in NAMES if nm in traj}
    cand = [nm for nm in fr if is_escape(traj[nm]).sum() >= 2]
    return min(cand, key=lambda nm: abs(fr[nm] - 0.5)) if cand else max(fr, key=fr.get)


def escaped_iteration(traj, A, nm):
    """Representative escaping iteration: the one whose day of reaching 10^9 is closest to the median."""
    R = A[nm]; e = R["esc"] & np.isfinite(R["t9"])
    med = np.nanmedian(R["t9"][e]); idx = np.where(e)[0]
    return int(idx[np.argmin(abs(R["t9"][idx] - med))])


def lesion_rows(traj, A):
    rows = [("%s (k = %s)" % (nm, KTXT[nm]), COL[nm]) + run(pN, days=DIT, **ov) for nm, (pN, ov) in HYP.items()]
    for nm, col in (("H#2", "#6b4a00"), ("H#3", "#9c1414")):
        T = traj[nm]; i = escaped_iteration(traj, A, nm)
        over = {**HYP[nm][1], **{k: T["par"][k][i] for k in T["par"]}}; pN = min(over.pop("pN"), 0.99)
        rows.append(("%s escaped" % nm, col) + run(pN, days=DIT, **over))
    return rows


def compute_iterations():
    import os, pickle
    if os.path.exists("traj.pkl"):
        summary, traj = pickle.load(open("traj.pkl", "rb"))
    else:
        summary, traj = iterations()
        pickle.dump((summary, traj), open("traj.pkl", "wb"), protocol=4)
    A = analyze_escapes(traj); E = summarize_escapes(A, traj)
    rows = lesion_rows(traj, A)
    diam = {}
    for lab, col, p, f, S in rows:
        dm, _, _ = lesion(S); d = S.t/24
        diam[lab] = {str(dd): float(dm[np.argmin(abs(d - dd))]) for dd in (5, 20, 40, 60, 120)}
    les_ = {}
    for nm, T in traj.items():
        t = T["t"]; B = np.nan_to_num(T["B"]); i60 = np.argmin(abs(t - 60)); e = is_escape(T)
        Mmin = np.array([np.nanmin(T["M"][i][t > 10]) for i in range(len(e))])
        E[nm].update(collapse=int((e & (Mmin < 1e4)).sum()), esc_d60=int((np.nanmax(B[:, t <= 60], axis=1) >= 1e9).sum()))
        les_[nm] = dict(cls=[str(c) for c in T["cls"]], t9=[None if not np.isfinite(x) else float(x) for x in A[nm]["t9"]],
                       B60=[float(x) for x in B[:, i60]], B120=[float(x) for x in B[:, -1]], Bmax=[float(x) for x in np.nanmax(B, 1)])
    json.dump(dict(classification=summary, escape=E, diameters=diam, lesions=les_), open("iterations.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps({nm: {k: v for k, v in d.items() if not k.endswith("list")} for nm, d in E.items()}, ensure_ascii=False, indent=1))
    return traj, A, rows


def iteration_figures():
    traj, A, rows = compute_iterations()
    out = [fig_escaped_vs_controlled(traj, 9, focus(traj))]
    out += [fig_iteration_phase_planes(traj, 10, "controlled"), fig_iteration_phase_planes(traj, 11, "escaped")]
    out.append(fig_escape_pairs(traj, 12, [(lambda T: T["Y"][:, 5], C_NEU, "live neutrophils", (1, 1e8)),
                                                  (lambda T: T["Y"][:, 6], C_NEC, "necrotic neutrophils", (1, 1e10))], "neutrophils"))
    out.append(fig_escape_pairs(traj, 13, [(lambda T: T["Y"][:, 3], C_ESC, "foamy", (1e3, 1e8)),
                                                  (lambda T: T["B"], C_BAC, "viable bacilli", (1e3, 1e13))], "foamy"))
    out.append(fig_escape_pairs(traj, 14, [(lambda T: T["M"], C_MAC, "active macrophages", (1e1, 1e8)),
                                                  (lambda T: T["B"], C_BAC, "viable bacilli", (1e3, 1e13))], "macrophages"))
    out += [fig_escape_analysis(A, 15), fig_escape_day(A, 16)]
    out += [fig_lesions(rows, 19), fig_lesions_scaled(rows, 20), fig_lesion_key()]
    return out


# =====================================================================
# GLOBAL SENSITIVITY ANALYSIS (LHS + PRCC; Marino et al., 2008)
# =====================================================================
SPARAMS = [  # (key, symbol, nominal value, minimum, maximum, scale, hypotheses)
    ("pN", r"p_N", None, None, None, "lin", "123"),
    ("r2", r"r_2", LN2/16, LN2/24, LN2/12, "log", "123"),
    ("shell", r"\delta", 300.0, 150.0, 600.0, "lin", "123"),
    ("KM", r"K_M", 3e10, 1e10, 9e10, "log", "123"),
    ("muM", r"\mu_M", 1/(6*24), 1/(12*24), 1/(3*24), "log", "123"),
    ("M0", r"M_0", 1e5, 5e4, 2e5, "log", "123"),
    ("nN", r"n_N", 20, 10, 30, "lin", "123"),
    ("nM", r"n_M", 12, 6, 18, "lin", "123"),
    ("eps", r"\varepsilon", 0.90, 0.50, 0.95, "lin", "123"),
    ("cap", r"c_M", 192.0, 96.0, 576.0, "log", "123"),
    ("nE", r"n_E", 3.0, 1.5, 9.0, "log", "123"),
    ("drain", r"d", -np.log(0.95)/6, -np.log(0.975)/6, -np.log(0.5)/6, "log", "123"),
    ("dshell", r"\delta_d", 300.0, 150.0, 450.0, "lin", "123"),
    ("Bini", r"B_{ini}", 1e6, 3e5, 3e6, "log", "123"),
    ("dN", r"\delta_N", LN2/2, LN2/24, LN2/1, "log", "123"),
    ("t1000", r"t_{1000}", 120.0, 30.0, 480.0, "log", "123"),
    ("fnec", r"d_X", -np.log(0.95)/6, -np.log(0.99)/6, -np.log(0.8)/6, "log", "123"),
    ("nNET", r"n_{NET}", 12, 4, 20, "lin", "123"),
    ("KNET", r"K_{NET}", 3e3, 3e2, 3e4, "log", "123"),
    ("vX", r"v_X", 0.5, 0.125, 2.0, "log", "123"),
    ("KX", r"K_X", 1e6, 1e5, 1e7, "log", "123"),
    ("sT", r"s_T", 0.5, 0.125, 2.0, "log", "123"),
    ("thT", r"\theta", 0.5, 0.125, 2.0, "log", "123"),
    ("KT", r"K_T", 1e3, 1e2, 1e4, "log", "123"),
    ("tauT", r"\tau_T", 72.0, 24.0, 216.0, "log", "123"),
]
PN_RANGE = {"1": (1 - 10/12, 1 - 8/12), "2": (1 - 6.5/12, 1 - 4.5/12), "3": (1 - 6/12, 1 - 4/12)}   # 8-10, 4.5-6.5, and 4-6 macrophages per call
SOUTS = [("logB60", "log$_{10}$ viable bacilli (d60)"), ("logB120", "log$_{10}$ viable bacilli (d120)"), ("logBmax", "log$_{10}$ maximum bacilli"),
         ("esc", "escape (>10$^9$)"), ("elim", "elimination (<1 bacillus)"), ("t9", "day 10$^9$ is reached"),
         ("diam60", "lesion diameter (d60)"), ("nec60", "% necrotic material (d60)"), ("logMa60", "log$_{10}$ active macrophages (d60)"),
         ("logMF60", "log$_{10}$ foamy macrophages (d60)"), ("logD60", "log$_{10}$ dormant bacilli (d60)"),
         ("logDdr60", "log$_{10}$ drained dormant bacilli (d60)"), ("logNX60", "log$_{10}$ necrotic neutrophils (d60)")]


def _sens_worker(args):
    pN, over = args
    try:
        _, _, S = run(pN, days=DIT, npts=600, **over)
        d = S.t/24; B = np.nan_to_num(Bv(S), nan=0.0); lb = np.log10(np.maximum(B, 1e-3)); i60 = np.argmin(abs(d - 60))
        diam, nec, cas = lesion(S); y = S.y[:, i60]
        return [lb[i60], lb[-1], lb.max(), float(lb.max() >= 9), float(lb.min() < 0 and lb.max() < 9),
                d[np.argmax(lb >= 9)] if lb.max() >= 9 else DIT + 10, diam[i60], cas[i60],
                np.log10(max(y[2], 1)), np.log10(max(y[3], 1)), np.log10(max(y[7], 1)), np.log10(max(y[11], 1)), np.log10(max(y[6], 0) + 1)]
    except Exception:
        return [np.nan]*len(SOUTS)


def prcc(X, Y):
    n, k = X.shape
    R = np.column_stack([rankdata(c) for c in X.T])
    C = np.full((k, Y.shape[1]), np.nan); pv = np.full_like(C, np.nan)
    for o in range(Y.shape[1]):
        if np.nanstd(Y[:, o]) == 0:
            continue
        ry = rankdata(Y[:, o])
        for j in range(k):
            Z = np.column_stack([np.ones(n), np.delete(R, j, axis=1)])
            rx = R[:, j] - Z @ np.linalg.lstsq(Z, R[:, j], rcond=None)[0]
            rr = ry - Z @ np.linalg.lstsq(Z, ry, rcond=None)[0]
            r = np.corrcoef(rx, rr)[0, 1]; df = n - k - 1
            C[j, o] = r; pv[j, o] = 2*tdist.sf(abs(r*np.sqrt(df/max(1 - r**2, 1e-12))), df)
    return C, pv


def sensitivity(N=1000, seed=7):
    rng = np.random.default_rng(seed); res = {}
    with Pool(NPROC) as pool:
        for s, nm in zip("123", NAMES):
            pN0, ov = HYP[nm]; ps = [p for p in SPARAMS if s in p[6]]
            U = (rng.permuted(np.tile(np.arange(N), (len(ps), 1)), axis=1).T + rng.uniform(size=(N, len(ps))))/N   # #57
            X = np.empty_like(U)
            for j, (k, sym, name_, lo, hi, sc, _) in enumerate(ps):
                if k == "pN":
                    lo, hi = PN_RANGE[s]
                X[:, j] = lo + U[:, j]*(hi - lo) if sc == "lin" else lo*(hi/lo)**U[:, j]
            jobs = []
            for i in range(N):
                over = dict(ov); over.update({p[0]: X[i, j] for j, p in enumerate(ps)}); pN = over.pop("pN"); jobs.append((pN, over))
            Y = np.array(pool.map(_sens_worker, jobs, chunksize=10), float)
            ok = np.all(np.isfinite(Y), axis=1); C, pv = prcc(X[ok], Y[ok])                                        # #58-#59
            res[s] = dict(hypothesis=nm, params=[p[0] for p in ps], outputs=[o for o, _ in SOUTS], X=X.tolist(), Y=Y.tolist(),
                          prcc=C.tolist(), p=pv.tolist(), n_ok=int(ok.sum()), esc=float(np.nanmean(Y[:, 3])), elim=float(np.nanmean(Y[:, 4])))
            print(nm, "n =", ok.sum(), "escapes %.1f %%, eliminations %.1f %%" % (100*res[s]["esc"], 100*res[s]["elim"]))
    json.dump(dict(intervals=[dict(key=p[0], symbol=p[1], nominal=p[2], min=p[3], max=p[4], scale=p[5], hypotheses=p[6]) for p in SPARAMS],
                   pN_intervals=PN_RANGE, ndays=DIT, results=res), open("sensitivity.json", "w"), ensure_ascii=False)
    return res


def fig_sensitivity(res, num=23, group="123"):
    cols = [p[0] for p in SPARAMS if any(g in p[6] for g in group)]; lab = {p[0]: "$%s$" % p[1] for p in SPARAMS}
    outs = [o for o, _ in SOUTS]; olab = dict(SOUTS)
    olab.update({"esc": "escape (>10$^9$ bacilli)"})
    cmap = LinearSegmentedColormap.from_list("div", ["#b2182b", "#ef8a62", "#fbe3d6", "#f7f7f7", "#d1e5f0", "#67a9cf", "#2166ac"])
    L, R = 1.95, 0.12            # inches
    top0 = 0.45; ph = 1.6; gap = 0.25
    W, H = 6.8, 1.25 + top0 + 3*ph + 2*(gap + 0.28)
    fig = plt.figure(figsize=(W, H))
    for k, s in enumerate(group):
        r = res[s]; C = np.array(r["prcc"], float); Pv = np.array(r["p"], float)
        M = np.full((len(outs), len(cols)), np.nan); Pm = np.full_like(M, np.nan)
        for j, kk in enumerate(r["params"]):
            if kk in cols:
                M[:, cols.index(kk)] = C[j]; Pm[:, cols.index(kk)] = Pv[j]
        y0 = H - top0 - (k + 1)*ph - k*(gap + 0.28)
        a = fig.add_axes([L/W, y0/H, (W - L - R)/W, ph/H]); a.set_gid("noquadrat")
        a.set_facecolor("#e9e9e9"); im = a.imshow(M, cmap=cmap, vmin=-1, vmax=1, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]) and Pm[i, j] < 0.001 and abs(M[i, j]) >= 0.2:
                    a.text(j, i, ("%.1f" % M[i, j]).replace("-", "−"), ha="center", va="center", fontsize=8,
                           color="white" if abs(M[i, j]) > 0.6 else INK, fontfamily="Liberation Sans Narrow")
                elif not np.isfinite(M[i, j]):
                    a.text(j, i, "–", ha="center", va="center", fontsize=8, color="#9a9a9a")
        a.set_xticks(range(len(cols))); a.set_xticklabels([lab[c] for c in cols], fontsize=9, rotation=90)
        if k < 2:
            a.tick_params(axis="x", labelbottom=False)
        a.set_yticks(range(len(outs))); a.set_yticklabels([olab[o] for o in outs], fontsize=8)
        a.set_xticks(np.arange(-.5, len(cols)), minor=True); a.set_yticks(np.arange(-.5, len(outs)), minor=True)
        a.grid(which="minor", color="white", lw=1.0); a.tick_params(which="minor", length=0); a.tick_params(which="major", length=2, pad=2)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_title("%s | n = %d | escape %s%% | elimination %s%%" % (r["hypothesis"], r["n_ok"], ("%.1f" % (100*r["esc"])), ("%.1f" % (100*r["elim"]))),
                    loc="left", color=COL[r["hypothesis"]], fontweight="bold", fontsize=9.5, pad=4)
    cax = fig.add_axes([L/W, 0.28/H, (W - L - R)/W*0.6, 0.11/H])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal"); cb.ax.tick_params(labelsize=8, length=2)
    cb.set_ticks([-1, -0.5, 0, 0.5, 1]); cb.set_ticklabels(["−1", "−0.5", "0", "0.5", "1"])
    fig.text((L + (W - L - R)*0.6 + 0.15)/W, 0.33/H, "PRCC", fontsize=8, va="center", color=INK, gid="keep")
    fig.text(0.1/W, (H - 0.12)/H, "Fig. %d" % num, fontsize=13, fontweight="bold", va="top")
    fig.text(0.95/W, (H - 0.12)/H, "Global sensitivity analysis (LHS-PRCC)", fontsize=10.5, fontweight="bold", va="top")
    fig.text(0.95/W, (H - 0.36)/H, "1,000 samples per hypothesis, %d parameters, 120 days" % len(SPARAMS), fontsize=8.5, va="top", color="#444444")
    fig.text(0.95/W, (H - 0.56)/H, "Numbers: PRCC with |PRCC| >= 0.2 and p < 0.001.", fontsize=8, color="#555555", va="top")
    fn = _out("sensitivity_prcc.png"); fig.savefig(fn); plt.close(fig)
    return fn


# =====================================================================
# CALIBRATION WITH CaliPro (Joslyn et al., 2021; Nanda and Kirschner, 2023)
# =====================================================================
D = 24.0
CAL = {
    "Vilaplana": dict(
        hypothesis=NAMES[0], title="Vilaplana et al. (2014): C57BL/6, low-dose aerosol -> H#1",
        params=[("t0", 14.1, 18.7, "lin"), ("Bini", 1e4, 1e7, "log"), ("KM", 1e10, 9e10, "log"), ("t1000", 30.0, 480.0, "log"),
                ("shell", 150.0, 450.0, "lin"), ("muM", 1/(12*24), 1/(3*24), "log"), ("M0", 5e4, 2e5, "log"), ("r2", LN2/24, LN2/12, "log"),
                ("pN", 1 - 11/12, 1 - 8/12, "lin"), ("vX", 0.125, 2.0, "log")],
        criteria=[("B@21", 1e5, 1e7, "control of the burden from the onset of the response (10^5-10^7)"),
                  ("B@28", 1e5, 1e7, "same"), ("B@35", 1e5, 1e7, "same"), ("B@42", 1e5, 1e7, "same")]),
    "Marzo": dict(
        hypothesis=NAMES[2], title="Marzo et al. (2014): C3HeB/FeJ, intravenous (2x10^4 CFU) -> H#3",
        params=[("t0", 10.0, 18.0, "lin"), ("Bini", 1e4, 1e7, "log"), ("pN", 0.50, 0.99, "lin"), ("nN", 10.0, 30.0, "lin"), ("KM", 1e10, 9e10, "log"),
                ("t1000", 30.0, 480.0, "log"), ("shell", 150.0, 450.0, "lin"), ("muM", 1/(12*24), 1/(3*24), "log"), ("M0", 5e4, 2e5, "log"),
                ("r2", LN2/24, LN2/12, "log"), ("KNET", 3e2, 3e5, "log"), ("vX", 0.125, 2.0, "log")],
        criteria=[("B@28", 5e8, 1e10, "more than 5x10^8 CFU on day 28"),
                  ("B@34", 5e8, 1e11, "remains at this level until day 34")]),
    "Luciw": dict(
        hypothesis=NAMES[1], title="Luciw et al. (2011): rhesus macaques, bronchoscopy (500 CFU) -> H#2", ndays=170,
        params=[("t0", 14.0, 28.0, "lin"), ("Bini", 1e3, 1e7, "log"), ("pN", 0.40, 0.70, "lin"), ("KM", 1e10, 1e13, "log"), ("t1000", 30.0, 480.0, "log"),
                ("shell", 150.0, 450.0, "lin"), ("muM", 1/(12*24), 1/(3*24), "log"), ("M0", 1e5, 1e9, "log"),
                ("r2", LN2/24, LN2/12, "log"), ("KNET", 3e2, 3e4, "log"), ("vX", 0.125, 2.0, "log")],
        criteria=[("B@105", 5.5e3, 4.7e7, "15 weeks: range of the 6 macaques (1.7x10^4-1.5x10^7 CFU) +/- 0.5 log"),
                  ("B@168", 5.5e3, 3.5e6, "24 weeks: 4 surviving macaques (1.7x10^4-1.1x10^6 CFU) +/- 0.5 log"),
                  ("LC@105", -1.4, 1.4, "CFU-lesion volume curve (log10 CFU = 4.56 + 1.08 log10 V) +/- 2 SD, 15 weeks"),
                  ("LC@168", -1.4, 1.4, "same, 24 weeks")]),
}
LUCIW_CFU = [240250, 0, 53426, 2016, 102484, 0, 0, 7140, 1680, 3864, 616585, 3864, 0, 166327, 28225, 0, 865235, 80475,
             0, 0, 0, 0, 17473, 0, 47042, 0, 4704, 102484, 436817, 1848, 104164, 25285, 169687, 1512060, 12415697, 787952]
LUCIW_VOL = [2.291, 1.034, 1.238, 0.669, 11.625, 0.022, 0.459, 1.630, 0.170, 0.0, 8.587, 1.437, 0.094, 0.532, 3.635, 6.869, 15.673, 3.156,
             0, 0, 0, 0, 1.647, 0.009, 0.224, 0, 0.148, 1.755, 14.885, 0.041, 1.749, 2.756, 3.025, 2.998, 34.005, 1.360]
LUCIW_A, LUCIW_B, LUCIW_SD = 4.556, 1.076, 0.698   # regression of log10 CFU on log10 granuloma volume (cm^3), 24 lung lobes of Luciw et al. (2011)
CAL_DAYS = [7, 10, 14, 17, 21, 24, 28, 31, 34, 35, 38, 42, 49, 56, 60, 70, 84, 98, 105, 112, 126, 140, 154, 168]


def _cal_worker(args):
    """Simulation of one calibration sample. Model time starts at the onset of the adaptive response, which occurs on
    day t0 after infection; the criteria are compared in days since infection."""
    pN, over, ndays = args
    over = dict(over); t0 = over.pop("t0")
    try:
        p, f, S = run(pN, days=ndays - t0, npts=int(20*ndays) + 1, **over)
        d = S.t/24 + t0; B = np.nan_to_num(Bv(S), nan=0.0)
        val = lambda day: float(np.interp(day, d, B)) if day >= t0 else float("nan")
        out = dict(t0=t0, **{"B@%d" % k: val(k) for k in CAL_DAYS if k <= ndays})
        for k in (105, 168):
            if k <= ndays:
                i = int(np.argmin(abs(d - k))); V = volume(np.maximum(S.y[:, i], 0))*1e-12          # cm³
                out["V@%d" % k] = V; out["LC@%d" % k] = float(np.log10(max(out["B@%d" % k], 1)) - (LUCIW_A + LUCIW_B*np.log10(V)))
        return out
    except Exception:
        return None


def _sample_ranges(ranges, n, rng):
    U = (rng.permuted(np.tile(np.arange(n), (len(ranges), 1)), axis=1).T + rng.uniform(size=(n, len(ranges))))/n
    X = np.empty_like(U)
    for j, (k, lo, hi, sc) in enumerate(ranges):
        X[:, j] = lo + U[:, j]*(hi - lo) if sc == "lin" else lo*(hi/lo)**U[:, j]
    return X


def calibration(n=500, iters=8, target=0.75, seed=11):
    """CaliPro: (1) LHS within the ranges; (2) simulation; (3) pass set = simulations that meet all criteria; (4) new
    ranges = 5th-95th percentiles of the parameters of the pass set; repeated until the pass set reaches the target or
    the maximum number of iterations."""
    rng = np.random.default_rng(seed); res = {}
    with Pool(NPROC) as pool:
        for name_, C in CAL.items():
            pN0, ov = HYP[C["hypothesis"]]
            ranges = [list(r) for r in C["params"]]; hist = []
            for it in range(iters):
                X = _sample_ranges(ranges, n, rng)
                jobs = []
                for i in range(n):
                    over = dict(ov); over.update({r[0]: X[i, j] for j, r in enumerate(ranges)}); pN = over.pop("pN", pN0); jobs.append((pN, over, C.get("ndays", 60)))
                out = pool.map(_cal_worker, jobs, chunksize=10)
                ok = np.array([o is not None and all(lo <= o[c] <= hi for c, lo, hi, _ in C["criteria"]) for o in out])
                frac = ok.mean(); passc = {c: float(np.mean([o is not None and lo <= o[c] <= hi for o in out])) for c, lo, hi, _ in C["criteria"]}
                hist.append(dict(iteration=it + 1, ranges_=[list(r) for r in ranges], pass_frac=float(frac), n_pass=int(ok.sum()), pass_per_criterion=passc))
                print("%s | iteration %d: %d/%d (%.0f%%) meet all criteria; %s" % (name_, it + 1, ok.sum(), n, 100*frac,
                      ", ".join("%s %.0f%%" % (c, 100*v) for c, v in passc.items())))
                Xp = X[ok]; traj_ok = [o for o, k in zip(out, ok) if k]
                if frac >= target or it == iters - 1:
                    break
                sel = Xp
                if ok.sum() < 10:   # too few passing simulations: narrow toward the 50 closest to the criteria
                    def dist(o):
                        if o is None:
                            return np.inf
                        dd = 0.0
                        for c, lo, hi, _ in C["criteria"]:
                            v = o[c]; lg_ = not c.startswith("LC")
                            f_ = (lambda x: np.log10(max(x, 1e-9))) if lg_ else (lambda x: x)
                            dd += max(0.0, f_(lo) - f_(v), f_(v) - f_(hi))
                        return dd
                    sc_ = np.array([dist(o) for o in out]); sel = X[np.argsort(sc_)[:50]]
                for j, r in enumerate(ranges):
                    lo, hi = np.percentile(sel[:, j], [5, 95])
                    r[1], r[2] = float(lo), float(hi)
            res[name_] = dict(title=C["title"], hypothesis=C["hypothesis"], criteria=C["criteria"], initial=C["params"], final=ranges,
                            history=hist, pass_set=[dict(zip([r[0] for r in ranges], map(float, x))) for x in Xp],
                            pass_outputs=traj_ok[:200], median={r[0]: float(np.median(Xp[:, j])) for j, r in enumerate(ranges)} if len(Xp) else {})
    json.dump(res, open("calibration.json", "w"), ensure_ascii=False, indent=1)
    return res


def _nominal(k, nm):
    pN0, ov = HYP[nm]
    return pN0 if k == "pN" else {**P, **ov}.get(k)


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _fmt(v):
    if 0.01 <= abs(v) < 1e4:
        return ("%.3g" % v)
    e = int(np.floor(np.log10(abs(v)))); mnt = v/10**e
    return ("%.2f" % mnt) + "x10" + str(e).translate(SUP)


def fig_calibration_ranges(res, num=28, names_=("Vilaplana", "Marzo"), title="CaliPro calibration: parameter ranges compatible with the data"):
    names_ = [n for n in names_ if n in res]
    fig, ax = plt.subplots(1, len(names_), figsize=(6.3 if len(names_) > 1 else 3.8, 4.6), squeeze=False); ax = ax[0, :]
    lab = {"t0": "$t_0$", "Bini": "$B_{ini}$", "KM": "$K_M$", "t1000": "$t_{1000}$", "KT": "$K_T$", "shell": r"$\delta$", "muM": r"$\mu_M$", "M0": "$M_0$", "r2": "$r_2$",
           "sT": "$s_T$", "tauT": r"$\tau_T$", "vX": "$v_X$", "KX": "$K_X$", "pN": "$p_N$", "nN": "$n_N$", "KNET": "$K_{NET}$"}
    for a_, name_ in zip(ax, names_):
        R = res[name_]; ini = R["initial"]; fin = R["final"]
        for j, ((k, lo, hi, sc), (_, lo2, hi2, _)) in enumerate(zip(ini, fin)):
            tr = (lambda x: np.log10(x/lo)/np.log10(hi/lo)) if sc == "log" else (lambda x: (x - lo)/(hi - lo))
            y = len(ini) - 1 - j
            a_.barh(y, 1, left=0, height=0.55, color="#e3e3e3")
            a_.barh(y, tr(hi2) - tr(lo2), left=tr(lo2), height=0.55, color=COL[R["hypothesis"]], alpha=0.85)
            nv = _nominal(k, R["hypothesis"])
            if nv is not None:
                a_.plot(tr(nv), y, "kD", ms=6)
            med = R["median"].get(k)
            if med:
                a_.plot(tr(med), y, "|", color="white", ms=14, mew=2)
        a_.set_xlim(0, 1.0); a_.tick_params(labelsize=8); a_.set_ylim(-0.7, len(ini) - 0.3); a_.set_xticks([0, 0.5, 1]); a_.set_xticklabels(["minimum", "", "maximum"])
        a_.set_yticks([len(ini) - 1 - j for j in range(len(ini))]); a_.set_yticklabels([lab.get(r[0], r[0]) for r in ini], fontsize=9)
        a_.tick_params(axis="y", length=0); a_.set_gid("noquadrat")
        for sp in ("left", "top", "right"):
            a_.spines[sp].set_visible(False)
        h = R["history"]
        a_.set_title("%s\n%d CaliPro iterations | pass set: %.0f%% -> %.0f%%" % (R["title"], len(h), 100*h[0]["pass_frac"], 100*h[-1]["pass_frac"]),
                     loc="left", fontsize=9, color=COL[R["hypothesis"]], x=-0.12)
    h = [plt.Rectangle((0, 0), 1, 1, color="#e3e3e3"), plt.Rectangle((0, 0), 1, 1, color="#777777"),
         plt.Line2D([], [], ls="", marker="D", color="k"), plt.Line2D([], [], ls="", marker="|", color="#555555", ms=12, mew=2)]
    fig.legend(h, ["initial (explored) range", "calibrated range (5th-95th percentiles)", "nominal model value",
                   "median of the pass set"], loc="lower center", ncol=2 if len(names_) > 1 else 1, fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.1 if len(names_) > 1 else 0.2, right=0.98, top=0.95, bottom=0.22 if len(names_) > 1 else 0.3, wspace=0.3)
    tag(fig, num, title)
    fn = _out("calibration_ranges%s.png" % ("" if "Vilaplana" in names_ else "_" + names_[0])); fig.savefig(fn); plt.close(fig)
    return fn


def fig_calibration_trajectories(res, num=29, names_=("Vilaplana", "Marzo"), title="Calibration: trajectories compatible with the experimental data"):
    names_ = [n for n in names_ if n in res]
    luc = names_ == ["Luciw"]
    fig, ax = plt.subplots(1, 2 if luc else len(names_), figsize=(6.3, 4.6), sharex=False, squeeze=False); ax = ax[0, :]
    if luc:
        a_ = ax[1]; R = res["Luciw"]
        cfu = np.array(LUCIW_CFU, float); vg = np.array(LUCIW_VOL); mk = (cfu > 0) & (vg > 0)
        xx = np.logspace(-4, 2, 50)
        a_.fill_between(xx, 10**(LUCIW_A + LUCIW_B*np.log10(xx) - 2*LUCIW_SD), 10**(LUCIW_A + LUCIW_B*np.log10(xx) + 2*LUCIW_SD), color="#8a8a8a", alpha=0.18, lw=0, label="regression +/- 2 SD")
        a_.loglog(xx, 10**(LUCIW_A + LUCIW_B*np.log10(xx)), color=INK, lw=1.2)
        a_.scatter(vg[mk], cfu[mk], s=22, color=INK, marker="s", label="lung lobes of Luciw et al. (2011)", zorder=4)
        for k, mkr in ((105, "o"), (168, "^")):
            pts = [(o["V@%d" % k], o["B@%d" % k]) for o in R["pass_outputs"][:150] if "V@%d" % k in o]
            if pts:
                pts = np.array(pts); a_.scatter(pts[:, 0], np.maximum(pts[:, 1], 1), s=8, marker=mkr, color=COL[R["hypothesis"]], alpha=0.5, label="pass set, day %d" % k)
        a_.set_xlim(1e-4, 1e2); a_.set_ylim(1, 1e9); grid_log(a_)
        a_.set_xlabel("lesion or lobe volume (cm$^3$)"); a_.set_ylabel("CFU or viable bacilli")
        a_.set_title("b) CFU-volume curve and model lesions", loc="left", fontsize=9)
        a_.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)
        ax = ax[:1]
    for a_, name_ in zip(ax, names_):
        R = res[name_]; nm = R["hypothesis"]; ndays = CAL.get(name_, {}).get("ndays", 60); days = np.array([k for k in CAL_DAYS if k <= ndays])
        for o in R["pass_outputs"][:150]:
            dd_ = [k for k in days if np.isfinite(o["B@%d" % k])]
            a_.semilogy([o["t0"]] + dd_, [np.nan] + [o["B@%d" % k] for k in dd_], color=COL[nm], lw=0.6, alpha=0.35)
        pN0, ov = HYP[nm]
        if R["median"]:
            over = dict(ov); over.update({k: v for k, v in R["median"].items()}); pN = over.pop("pN", pN0); t0 = over.pop("t0")
            p, f, S = run(pN, days=ndays - t0, **over)
            a_.semilogy(S.t/24 + t0, Bv(S), color=INK, lw=2.2, label="median calibrated parameters")
        if not R["median"]:
            p, f, S = run(pN0, days=ndays - 20, **ov)
            a_.semilogy(S.t/24 + 20, Bv(S), color=INK, lw=1.8, ls="--", label="nominal model (onset on day 20)")
        if name_ == "Vilaplana":
            a_.axvspan(14.1, 18.7, color="#8a8a8a", alpha=0.15, lw=0)
        for c, lo, hi, txt in R["criteria"]:
            if c.startswith("B@"):
                k = int(c.split("@")[1]); a_.plot([k, k], [lo, hi], color="#d03b3b", lw=3, solid_capstyle="butt", zorder=5)
        a_.plot([], [], color="#d03b3b", lw=3, label="experimental criterion (accepted interval)")
        a_.plot([], [], color=COL[nm], lw=1, label="pass-set simulations")
        a_.set_yscale("log"); a_.set_xlim(0, ndays); a_.set_ylim(1, 1e12); grid_log(a_); a_.set_xlabel("days since infection")
        a_.set_title(R["title"], loc="left", fontsize=9, color=COL[nm]); a_.set_ylabel("viable bacilli")
    ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5 if luc else 1.1, -0.2), frameon=False, ncol=1 if luc else 2)
    fig.subplots_adjust(left=0.1, right=0.98, top=0.95, bottom=0.33, wspace=0.35)
    tag(fig, num, title)
    fn = _out("calibration_trajectories%s.png" % ("" if "Vilaplana" in names_ else "_" + names_[0])); fig.savefig(fn, dpi=140); plt.close(fig)
    return fn


# =====================================================================
# POPULATION OF LESIONS WITHIN A HOST (in the manner of HostSim; Joslyn et al., 2022)
# =====================================================================
SEG = "H#3"   # hypothesis combined with H#1 to build the virtual hosts (the escaping one)
COMPOSITIONS = [("100% H#1", 1.0), ("99% H#1 + 1% H#3", 0.99), ("97.5% H#1 + 2.5% H#3", 0.975), ("95% H#1 + 5% H#3", 0.95), ("90% H#1 + 10% H#3", 0.9)]


def population(nhost=500, nles=10, seed=21):
    """Virtual hosts made of nles lesions drawn at random from the 1,000 iterations of each hypothesis. A host has active
    disease if any lesion escapes (>10^9 bacilli) before day 120; it is a clearer if all lesions are eliminated; the
    rest are latent."""
    L = json.load(open("iterations.json"))["lesions"]; rng = np.random.default_rng(seed)
    def arr(nm):
        x = L[nm]; esc = np.array([c.startswith("escape") or c == "numerical error" for c in x["cls"]]); el = np.array([c.startswith("elimination") for c in x["cls"]])
        t9 = np.array([np.nan if v is None else v for v in x["t9"]]); B = np.array(x["B120"]); B = np.where(esc, np.maximum(np.array(x["Bmax"]), 1e9), B)
        return esc, el, t9, B
    S = {nm: arr(nm) for nm in NAMES}
    p = {k: float(S[k][0].mean()) for k in S}
    out = dict(p_lesion=p, nles=nles, nhost=nhost, compositions={})
    hosts = {}
    for lab, f1 in COMPOSITIONS:
        act = []; elim = []; Btot = []; tact = []; steril_in_active = []
        for h in range(nhost):
            n1 = rng.binomial(nles, f1); idx1 = rng.integers(0, 1000, n1); idx2 = rng.integers(0, 1000, nles - n1)
            e = np.r_[S["H#1"][0][idx1], S[SEG][0][idx2]]; el = np.r_[S["H#1"][1][idx1], S[SEG][1][idx2]]
            t9 = np.r_[S["H#1"][2][idx1], S[SEG][2][idx2]]; B = np.r_[S["H#1"][3][idx1], S[SEG][3][idx2]]
            a = bool(e.any()); act.append(a); elim.append(bool(el.all())); Btot.append(float(np.nansum(np.where(el, 0, B))))
            tact.append(float(np.nanmin(t9)) if a else np.nan); steril_in_active.append(bool(el.any()) if a else None)
        act = np.array(act); elim = np.array(elim); tact = np.array(tact)
        out["compositions"][lab] = dict(active=float(act.mean()), clearers=float(elim.mean()), latent=float((~act & ~elim).mean()),
                                        activation_day_median=float(np.nanmedian(tact)) if act.any() else None,
                                        activation_day_p25=float(np.nanpercentile(tact, 25)) if act.any() else None,
                                        activation_day_p75=float(np.nanpercentile(tact, 75)) if act.any() else None,
                                        active_with_sterilized_lesion=float(np.mean([s for s in steril_in_active if s is not None])) if act.any() else None,
                                        Btot_median_latent=float(np.median(np.array(Btot)[~act & ~elim])) if (~act & ~elim).any() else None)
        hosts[lab] = dict(act=act, Btot=np.array(Btot), tact=tact)
    json.dump(out, open("population.json", "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return out, hosts


def fig_population(out, hosts, num=32):
    fig, ax = plt.subplots(2, 2, figsize=(6.3, 7.4)); ax = ax.ravel()
    n = np.arange(1, 61); pS1 = out["p_lesion"]["H#1"]; pS2 = out["p_lesion"][SEG]
    cols = dict(zip([c[0] for c in COMPOSITIONS], ["#257de0", "#5aa0d8", "#8a8a8a", "#6b9e5a", "#008a17"]))
    ax[0].fill_between(n, 0, 100*(1 - (1 - 3/1000)**n), color="#257de0", alpha=0.15, lw=0, label="100% H#1 (upper limit)")
    for lab, f1 in COMPOSITIONS[1:]:
        pl = f1*pS1 + (1 - f1)*pS2
        ax[0].plot(n, 100*(1 - (1 - pl)**n), color=cols[lab], lw=2, label="%s" % lab)
    ax[0].axhspan(5, 10, color="#d03b3b", alpha=0.12, lw=0); ax[0].text(59, 2.0, "human progression (5-10%)", ha="right", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5), va="center", fontsize=8, color="#a02020")
    for xv in (10, 42):
        ax[0].axvline(xv, color="grey", ls=":", lw=1)
    ax[0].set_xlim(1, 60); ax[0].set_ylim(0, 100); ax[0].set_xlabel("lesions per host", fontsize=8.5); ax[0].set_ylabel("% active hosts", fontsize=8.5)
    ax[0].grid(True, color=GRID); ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), frameon=False)
    ax[0].set_title("a) Host risk by number of lesions", loc="left", fontsize=9)
    bins = np.linspace(5, 12, 36)
    for lab, _ in COMPOSITIONS:
        B = np.log10(np.maximum(hosts[lab]["Btot"], 1))
        ax[1].hist(B, bins=bins, histtype="step", lw=1.8, color=cols[lab], label=lab)
    ax[1].axvline(9, color="#8a8a8a", ls="--", lw=0.8); ax[1].set_xlim(5, 12)
    ax[1].set_xlabel("log$_{10}$ bacilli per host (day 120)", fontsize=8.5); ax[1].set_ylabel("hosts (of 500)", fontsize=8.5)
    ax[1].grid(True, color=GRID); ax[1].set_title("b) Total bacterial burden of the virtual hosts", loc="left", fontsize=9)
    for lab, _ in COMPOSITIONS[1:]:
        t = np.sort(hosts[lab]["tact"][np.isfinite(hosts[lab]["tact"])]); nh = len(hosts[lab]["tact"])
        ax[2].step(np.r_[0, t, 120], 100*np.r_[0, np.arange(1, len(t) + 1), len(t)]/nh, where="post", color=cols[lab], lw=2, label=lab)
    ax[2].set_xlim(0, 120); ax[2].set_ylim(0, 100); ax[2].set_xlabel("day", fontsize=8.5); ax[2].set_ylabel("% active hosts", fontsize=8.5)
    ax[2].grid(True, color=GRID); ax[2].set_title("c) Time at which the host becomes active (10 lesions)", loc="left", fontsize=9)
    labs = [c[0] for c in COMPOSITIONS]; y = np.arange(len(labs))[::-1]
    A = np.array([out["compositions"][l]["active"] for l in labs])*100; L_ = np.array([out["compositions"][l]["latent"] for l in labs])*100
    ax[3].barh(y, L_, color="#9ab8d8", height=0.6, label="latent")
    ax[3].barh(y, A, left=L_, color="#d03b3b", height=0.6, label="active")
    for yi, a_, l_ in zip(y, A, L_):
        if l_ >= 12:
            ax[3].text(l_/2, yi, "%d %%" % round(l_), ha="center", va="center", fontsize=8.5, color=INK)
        ax[3].text(101, yi, "%s %%" % ("%.1f" % a_), ha="left", va="center", fontsize=8.5, color="#a02020", gid="keep")
    ax[3].axvline(78, color="grey", ls=":", lw=1); ax[3].text(77.5, len(labs) - 0.45, "HostSim: 22% active", fontsize=8, color="grey", ha="right", va="bottom")
    ax[3].set_yticks(y); ax[3].set_yticklabels([l.replace(" + ", "\n+ ") for l in labs], fontsize=8); ax[3].set_xlim(0, 100); ax[3].set_ylim(-0.6, len(labs) - 0.1); ax[3].set_xlabel("% of hosts (no clearers)", fontsize=8.5)
    ax[3].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.4, -0.22), ncol=1, frameon=False); ax[3].set_title("d) Classification of the virtual hosts (10 lesions)", loc="left", fontsize=9)
    fig.subplots_adjust(left=0.1, right=0.95, top=0.96, bottom=0.17, hspace=0.75, wspace=0.55)
    fn = _out("population.png"); fig.savefig(fn, dpi=150); plt.close(fig)
    return fn


# =====================================================================
# ONE-AT-A-TIME SENSITIVITY ANALYSIS
# =====================================================================
OAT = [  # (key, title, values, function returning the parameter dictionary, label of each value)
    ("eps", "Killing of phagocytosed bacilli ($\\varepsilon$)", [0.9, 0.8, 0.7, 0.6, 0.5], lambda v: dict(eps=v), lambda v: "%d %%" % round(100*v)),
    ("foam", "Induction of foamy macrophages ($c_M$ and $n_E$)", [0.5, 1.0, 2.0, 3.0], lambda v: dict(cap=192*v, nE=3*v),
     lambda v: "%d bacilli + %s neutrophils" % (round(192*v), ("%g" % (3*v)))),
    ("r2", "Peripheral extracellular growth ($r_2$)", [16, 20, 22, 24], lambda v: dict(r2=LN2/v), lambda v: "doubling %d h" % v),
    ("t1000", "Slowdown in the necrotic core ($t_{1000}$)", [30, 60, 120, 240, 480], lambda v: dict(t1000=float(v)), lambda v: "%d days" % v),
    ("drain", "Drainage of peripheral foamy macrophages ($d$)", [0.05, 0.10, 0.20, 0.30, 0.50], lambda v: dict(drain=-np.log(1 - v)/6), lambda v: "%d %% / 6 h" % round(100*v)),
    ("fnec", "Necrosis of foamy macrophages ($d_X$)", [0.0, 0.025, 0.05, 0.10, 0.20], lambda v: dict(fnec=-np.log(1 - v)/6), lambda v: "%g %% / 6 h" % (100*v)),
    ("shell", "Macrophage penetration depth ($\\delta$)", [150, 225, 300, 450, 600], lambda v: dict(shell=float(v)), lambda v: "%d µm" % v),    ("vX", "Phagocytosis of necrotic material ($v_X$)", [0.125, 0.25, 0.5, 1.0, 2.0], lambda v: dict(vX=v), lambda v: ("%g units/h" % v)),
]
NOAT = 200


def oat(n=NOAT):
    """For each parameter and value, n iterations of each hypothesis (CV 20%): % escape, % elimination, median t9."""
    out = {}
    for k, tit, vals, fpar, flab in OAT:
        out[k] = dict(title=tit, values=vals, labels=[flab(v) for v in vals], res={})
        for v in vals:
            ex = fpar(v)
            r, traj = iterations(NAMES, n, extra=ex, seed=3)
            d = {}
            for nm in NAMES:
                T = traj[nm]; e = is_escape(T); el = np.char.startswith(T["cls"], "elimination")
                lb = np.log10(np.maximum(np.nan_to_num(T["B"]), 1)); t = T["t"]
                t9 = [t[np.argmax(x >= 9)] for x in lb[e] if x.max() >= 9]
                d[nm] = dict(esc=float(e.mean()), elim=float(el.mean()), t9=float(np.median(t9)) if t9 else None,
                             B120=float(np.median(lb[:, -1])))
            out[k]["res"][str(v)] = d
            print(k, v, {SHORT[nm]: (round(100*d[nm]["esc"], 1), round(100*d[nm]["elim"], 1)) for nm in NAMES})
    json.dump(out, open("oat.json", "w"), ensure_ascii=False, indent=1)
    return out


def fig_oat(out, num=25, what="esc"):
    short = {"eps": lambda v: "%d" % round(100*v), "foam": lambda v: ("%g" % v), "r2": lambda v: "%d" % v,
             "t1000": lambda v: "%d" % v, "drain": lambda v: "%d" % round(100*v), "fnec": lambda v: ("%g" % (100*v)), "shell": lambda v: "%d" % v, "vX": lambda v: ("%g" % v)}
    xlab = {"eps": "killing $\\varepsilon$ (%)", "foam": "foamy induction (x)", "r2": "peripheral doubling (h)",
            "t1000": "$t_{1000}$ (days)", "drain": "drainage (% per 6 h)", "fnec": "foamy necrosis (% per 6 h)", "shell": "penetration $\\delta$ ($\\mu$m)", "vX": "necrosis phagocytosis $v_X$ (h$^{-1}$)"}
    nominal_values = {"eps": 0.9, "foam": 1.0, "r2": 16, "t1000": 120, "drain": 0.05, "fnec": 0.05, "shell": 300, "vX": 0.5}
    fig, axx = plt.subplots(3, 3, figsize=(6.3, 6.9)); axf = axx.ravel()
    for r, (k, tit, vals, _, _) in enumerate(OAT):
        O = out[k]; x = np.arange(len(vals)); w = 0.8/len(NAMES); a_ = axf[r]
        for j, nm in enumerate(NAMES):
            if what == "esc":
                e = [100*O["res"][str(v)][nm]["esc"] for v in vals]
                a_.bar(x + (j - (len(NAMES) - 1)/2)*w, e, width=w, color=COL[nm], label=nm.split(" (")[0])
            else:
                b120 = [O["res"][str(v)][nm]["B120"] for v in vals]
                a_.plot(x, b120, marker="o", color=COL[nm], ls=LS[nm], ms=3, lw=1.3, label=nm.split(" (")[0])
        a_.set_xticks(x); a_.set_xticklabels([short[k](v) for v in vals], fontsize=8)
        i_nom = list(vals).index(nominal_values[k]); a_.get_xticklabels()[i_nom].set_fontweight("bold")
        a_.set_xlabel(xlab[k], fontsize=8)
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        if what == "esc":
            a_.set_ylim(0, 105); a_.set_yticks([0, 50, 100])
            if r % 3 == 0:
                a_.set_ylabel("% escape", fontsize=8)
        else:
            a_.set_ylim(0, 12); a_.set_yticks([0, 3, 6, 9, 12]); a_.grid(True, axis="y", color=GRID, lw=0.6); a_.axhline(9, color="#999999", lw=0.7, ls=":")
            if r % 3 == 0:
                a_.set_ylabel("log$_{10}$ bacilli (day 120)", fontsize=8)
    for a_ in axf[len(OAT):]:
        a_.axis("off")
    axf[len(OAT)].legend(*axf[0].get_legend_handles_labels(), fontsize=8, loc="center", frameon=False, ncol=2)
    fig.subplots_adjust(left=0.1, right=0.99, top=0.96, bottom=0.08, hspace=0.6, wspace=0.42)
    fn = _out("oat_%s.png" % ("escape" if what == "esc" else "bacilli")); fig.savefig(fn, dpi=300); plt.close(fig)
    return fn


# =====================================================================
# Th1/Th17 BALANCE: NEUTROPHILS OF THE CALLS vs BACTERIAL KILLING (Lyadova and Panteleev, 2015)
# =====================================================================
TH_K = [11, 10, 9, 8, 7, 6, 5.5, 5, 4, 3, 2, 1]          # macrophages per call
TH_PN = [round(1 - k/12, 4) for k in TH_K]
TH_EPS = [0.5, 0.6, 0.7, 0.8, 0.9]
NTH = 100


def th1th17(n=NTH):
    out = dict(pN=TH_PN, eps=TH_EPS, n=n)
    for lab, base in (("esc", {}),):
        M = np.zeros((len(TH_EPS), len(TH_PN))); EL = np.zeros_like(M); T9 = np.full_like(M, np.nan)
        for i, e in enumerate(TH_EPS):
            jobs = []
            rng = np.random.default_rng(5); sig = np.sqrt(np.log(1 + CV**2))
            for j, pN in enumerate(TH_PN):
                for _ in range(n):
                    over = dict(base); over["eps"] = e
                    for k in ("KM", "t1000", "shell", "muM", "M0", "r2", "KNET"):
                        over[k] = P[k]*rng.lognormal(-sig**2/2, sig)
                    jobs.append((min(pN*rng.lognormal(-sig**2/2, sig), 0.99), over, DIT, NPTS))
            with Pool(NPROC) as pool:
                res = pool.map(_worker, jobs, chunksize=10)
            for j in range(len(TH_PN)):
                cls = np.array([r[1] for r in res[j*n:(j+1)*n]])
                M[i, j] = np.mean([c.startswith("escape") or c == "numerical error" for c in cls])
                EL[i, j] = np.mean([c.startswith("elimination") for c in cls])
            print(lab, "eps", e, " ".join("%.2f" % x for x in M[i]))
        out["grid"] = dict(esc=M.tolist(), elim=EL.tolist())
    json.dump(out, open("th1th17.json", "w"), ensure_ascii=False, indent=1)
    return out


def fig_th1th17(out, num=27):
    M = 100*np.array(out["grid"]["esc"])
    fig = plt.figure(figsize=(6.3, 3.3))
    a = fig.add_axes([0.11, 0.25, 0.74, 0.68]); a.set_gid("noquadrat")
    cmap = LinearSegmentedColormap.from_list("esc", ["#2166ac", "#f7f7f7", "#b2182b"])
    im = a.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto", origin="lower")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, "%d" % round(M[i, j]), ha="center", va="center", fontsize=8, color="white" if abs(M[i, j] - 50) > 35 else INK, gid="keep")
    a.set_xticks(range(len(TH_K))); a.set_xticklabels([("%g" % k) for k in TH_K], fontsize=8)
    a.set_yticks(range(len(TH_EPS))); a.set_yticklabels(["%d" % round(100*e) for e in TH_EPS], fontsize=8)
    a.set_xlabel("macrophages per call, $k$ ($p_N = 1 - k/12$)", fontsize=8.5)
    a.set_ylabel("bacterial killing, $\\varepsilon$ (%)", fontsize=8.5)
    for k_, nm in zip(K_MAC, NAMES):
        j = TH_K.index(k_)
        a.add_patch(plt.Rectangle((j - 0.5, len(TH_EPS) - 1.5), 1, 1, fill=False, ec=COL[nm], lw=2.2))
        a.text(j, len(TH_EPS) - 0.38, nm, ha="center", va="bottom", fontsize=8, color=COL[nm], fontweight="bold", gid="keep")
    fig.text(0.11, 0.035, "← Th1 > Th17", fontsize=8.5, ha="left", color="#2166ac", gid="keep")
    fig.text(0.85, 0.035, "Th1 < Th17 →", fontsize=8.5, ha="right", color="#b2182b", gid="keep")
    cax = fig.add_axes([0.88, 0.25, 0.022, 0.68]); cb = fig.colorbar(im, cax=cax)
    cb.ax.tick_params(labelsize=8); cb.set_label("% of iterations with escape", fontsize=8)
    fn = _out("th1_th17_grid.png"); fig.savefig(fn); plt.close(fig)
    return fn


# =====================================================================
# DEPENDENCE ON THE MACROPHAGES PER CALL (k = 9-5)
# =====================================================================
KSCAN = [9, 8.5, 8, 7.5, 7, 6.5, 6, 5.5, 5]


def kscan(n=NIT, seed=1):
    """For each k, n iterations (same seed as the main iterations): escape (>10^9 by day 120), collapse of active
    macrophages (Ma < 10^4 after day 10 in an escaping iteration), and state of each lesion on day 60."""
    out = {}
    with Pool(NPROC) as pool:
        for k in KSCAN:
            base, par, jobs = samples("H#1", n, seed=seed, pN0=1 - k/12)
            res = pool.map(_worker, jobs, chunksize=10)
            Y = np.array([r[0] for r in res]); cls = np.array([r[1] for r in res])
            t = np.linspace(0, DIT*24, NPTS)/24; i60 = np.argmin(abs(t - 60))
            esc = np.char.startswith(cls, "escape") | (cls == "numerical error")
            M = Y[:, 2]; B = Y[:, 0] + Y[:, 1] + Y[:, 12]
            Mmin = np.nanmin(np.where(np.isfinite(M), M, np.inf)[:, t > 10], axis=1); col = esc & (Mmin < 1e4)
            out[str(k)] = dict(n=int(n), esc=esc.tolist(), col=col.tolist(), esc_d60=(np.nanmax(B[:, t <= 60], axis=1) >= 1e9).tolist(),
                               B60=np.nan_to_num(B[:, i60]).tolist(), M60=np.nan_to_num(M[:, i60]).tolist(), N60=np.nan_to_num(Y[:, 5, i60]).tolist())
            print("k = %g: %d escapes, %d collapses" % (k, esc.sum(), col.sum()), flush=True)
    json.dump(out, open("kscan.json", "w"))
    return out


def _wilson(x, n, z=1.96):
    p = x/n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/d
    return 100*c, 100*(c - h), 100*(c + h)


def fig_kscan(out, num=15):
    from matplotlib.lines import Line2D
    D = {float(k): {kk: np.array(v) for kk, v in d.items() if kk != "n"} for k, d in out.items()}; ks = sorted(D, reverse=True)
    CE, CC, CO = COL["H#3"], "#333333", COL["H#1"]
    klab = [("%g" % k) for k in ks]
    fig, ax = plt.subplots(2, 1, figsize=(6.3, 5.4), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    for a_ in ax:
        a_.set_gid("noquadrat")
    for a_, key, col, lab in ((ax[0], "esc", CE, "% of lesions with escape"), (ax[1], "col", CC, "% of lesions with macrophage\ncollapse (Ma < 10$^4$)")):
        v = np.array([_wilson(D[k][key].sum(), len(D[k][key])) for k in ks])
        a_.plot(ks, v[:, 0], color=col, lw=1, alpha=0.6)
        a_.errorbar(ks, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="o", color=col, ms=6, capsize=3, lw=1)
        for k, (c, _, hi) in zip(ks, v):
            a_.annotate("%d" % D[k][key].sum(), (k, hi), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=7.5, color=INK)
        a_.set_ylabel(lab); a_.grid(True, color=GRID)
    ax[0].set_ylim(0, max(55, 1.15*max(100*D[k]["esc"].mean() for k in ks) + 5)); ax[1].set_ylim(0, max(3.5, 1.3*max(100*D[k]["col"].mean() for k in ks) + 1))
    ax[1].set_xlabel("k (macrophages per call)"); ax[1].set_xlim(9.3, 4.7); ax[1].set_xticks(ks); ax[1].set_xticklabels(klab)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.95, bottom=0.11, hspace=0.12)
    fn1 = _out("kscan_escapes_collapses.png"); fig.savefig(fn1, dpi=150); plt.close(fig)
    rng = np.random.default_rng(1)
    fig, ax = plt.subplots(3, 1, figsize=(6.3, 8.0), sharex=True)
    for a_ in ax:
        a_.set_gid("noquadrat")
    for a_, (key, yl) in zip(ax, (("B60", "log$_{10}$ viable bacilli"), ("M60", "log$_{10}$ active macrophages"), ("N60", "log$_{10}$ live neutrophils"))):
        for k in ks:
            y = np.log10(np.maximum(D[k][key], 1)); e = D[k]["esc"].astype(bool); c = D[k]["col"].astype(bool)
            jx = k + rng.uniform(-0.17, 0.17, len(y))
            a_.scatter(jx[~e], y[~e], s=3, color=CO, alpha=0.35, lw=0)
            a_.scatter(jx[e & ~c], y[e & ~c], s=3, color=CE, alpha=0.5, lw=0)
            a_.scatter(jx[c], y[c], s=9, marker="x", color=CC, lw=0.8)
            for sel, col in ((~e, CO), (e, CE)):
                if sel.sum() >= 3:
                    a_.plot([k - 0.2, k + 0.2], [np.median(y[sel])]*2, color=col, lw=2.2, solid_capstyle="butt")
        a_.set_ylabel(yl); a_.grid(True, color=GRID)
    ax[0].axhline(9, color="#999999", ls="--", lw=0.8); ax[1].axhline(np.log10(3.61e5), color="#999999", ls=":", lw=0.8)
    ax[2].set_xlabel("k (macrophages per call)"); ax[2].set_xlim(9.3, 4.7); ax[2].set_xticks(ks); ax[2].set_xticklabels(klab)
    h = [Line2D([], [], marker="o", ls="", color=CO, label="controlled"), Line2D([], [], marker="o", ls="", color=CE, label="escape"),
         Line2D([], [], marker="x", ls="", color=CC, label="escape with collapse"), Line2D([], [], color="#777777", lw=2.2, label="group median")]
    fig.legend(handles=h, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.97, bottom=0.1, hspace=0.1)
    fn2 = _out("kscan_state_d60.png"); fig.savefig(fn2, dpi=150); plt.close(fig)
    summary = {}
    for k in ks:
        e = D[k]["esc"].astype(bool); med = lambda key, s_: float(np.median(np.log10(np.maximum(D[k][key][s_], 1)))) if s_.sum() else None
        summary[str(k)] = dict(esc=int(e.sum()), col=int(D[k]["col"].sum()), esc_d60=int(D[k]["esc_d60"].sum()),
                             ctrl=dict(B=med("B60", ~e), M=med("M60", ~e), N=med("N60", ~e)), escp=dict(B=med("B60", e), M=med("M60", e), N=med("N60", e)))
    json.dump(summary, open("kscan_summary.json", "w"), ensure_ascii=False, indent=1)
    return [fn1, fn2]


def figures_json():
    """Figures drawn from the saved JSON files."""
    out = fig_kscan(json.load(open("kscan.json")), 17)
    S_ = json.load(open("sensitivity.json"))["results"]
    out += [fig_sensitivity(S_, 21, "123")]
    E_ = json.load(open("oat.json")); out += [fig_oat(E_, 22), fig_oat(E_, 23, "B120")]
    out.append(fig_th1th17(json.load(open("th1th17.json")), 24))
    r = json.load(open("calibration.json")); out += [fig_calibration_ranges(r, 25), fig_calibration_trajectories(r, 26)]
    out += [fig_calibration_ranges(r, 27, ("Luciw",), "Calibration with macaque data (Luciw et al., 2011)"),
            fig_calibration_trajectories(r, 28, ("Luciw",), "Macaques: trajectories compatible with Luciw et al. (2011)")]
    out.append(fig_population(*population(), 29))
    return out


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "figures"
    if action in ("figures", "all"):
        [print("figure:", f) for f in figures()]
    if action in ("iterations", "all"):
        [print("figure:", f) for f in iteration_figures()]
    if action in ("kscan", "all"):
        kscan()
    if action in ("sensitivity", "all"):
        sensitivity()
    if action in ("calibration", "all"):
        calibration()
    if action in ("th1", "all"):
        th1th17()
    if action in ("oat", "all"):
        oat()
    if action in ("population", "all"):
        population()
    if action in ("fig_json", "all"):
        [print("figure:", f) for f in figures_json()]
