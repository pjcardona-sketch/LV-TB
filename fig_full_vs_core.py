import os, sys, json, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
import lvtb_model as m
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8})
D = json.load(open("lv_core.json"))
fig, ax = plt.subplots(3, 3, figsize=(6.3, 6.0))
for i, nm in enumerate(m.NAMES):
    d = np.load("lv_core_traj_%d.npz" % i); c = m.COL[nm]
    pN, ov = m.HYP[nm]; p, f, S = m.run(pN, days=120, npts=3000, **ov); tf = S.t/24
    t = d["t"]; ok = np.isfinite(d["B"]) & (d["B"] > 0)
    a = ax[i, 0]
    a.semilogy(t[ok], d["B"][ok], color=c, lw=1.6)
    a.semilogy(t[ok], np.maximum(d["Bp"][ok], 1e-3), color=c, lw=0.8, alpha=0.55)
    a.semilogy(t[ok], np.maximum(d["Bc"][ok], 1e-3), color="#b5651d", lw=1.1, ls=":")
    a.semilogy(d["tr"], d["Br"], color="k", lw=0.9, ls="--")
    a.set_xlim(0, 120); a.set_ylim(1e3, 1e10); a.set_yticks([1e3, 1e6, 1e9]); a.set_xticks([0, 40, 80, 120]); a.minorticks_off()
    a.grid(True, color=m.GRID, lw=0.6); a.set_ylabel("bacilli")
    a.text(0.03, 0.95, nm, transform=a.transAxes, color=c, fontsize=8.5, fontweight="bold", va="top", gid="keep")
    a = ax[i, 1]
    a.loglog(d["B"][ok], d["Ma"][ok], color=c, lw=1.3)
    a.loglog(d["Br"], d["Mr"], color="k", lw=0.8, ls="--")
    L = D[nm]["linear"]
    a.axhline(L["Mstar"], color="#888888", lw=0.7, ls=":"); a.axvline(L["Bstar"], color="#888888", lw=0.7, ls=":")
    a.plot(d["B"][ok][0], d["Ma"][ok][0], "o", color=c, ms=3)
    a.set_xlim(1e4, 1e10); a.set_ylim(1e5, 1e7); a.set_xticks([1e4, 1e7, 1e10]); a.minorticks_off()
    a.grid(True, color=m.GRID, lw=0.6); a.set_ylabel("active macrophages")
    a = ax[i, 2]
    T2 = m.LN2/p["r2"]
    Tc = np.array([min(p["Tmax"], T2*np.exp(np.log(p["Tmax"]/T2)*max(S.y[15, k], 0)/(24*p["t1000"]))) if m.core_geom(S.y[6, k], S.y[4, k], p)[0] > 0 else np.nan for k in range(S.y.shape[1])])
    has = np.isfinite(Tc)
    a.fill_between(tf, 10, 1200, where=has, color="#b5651d", alpha=0.13, lw=0)
    a.semilogy(tf, Tc, color="#b5651d", lw=1.4); a.axhline(16, color="k", lw=0.8, ls="--")
    a.set_xlim(0, 120); a.set_ylim(10, 1200); a.grid(True, color=m.GRID, lw=0.6); a.set_xticks([0, 40, 80, 120])
    a.set_yticks([16, 100, 1000]); a.set_yticklabels(["16", "100", "1000"]); a.minorticks_off(); a.set_ylabel("$T_c$ (h)")
    if i < 2:
        for a in ax[i]:
            a.tick_params(labelbottom=False)
ax[2, 0].set_xlabel("days"); ax[2, 1].set_xlabel("viable bacilli (prey)"); ax[2, 2].set_xlabel("days ")
H_ = [Line2D([], [], color="#555555", lw=1.6), Line2D([], [], color="#555555", lw=0.8, alpha=0.55), Line2D([], [], color="#b5651d", lw=1.1, ls=":"),
      Line2D([], [], color="k", lw=0.9, ls="--"), Line2D([], [], color="#b5651d", lw=1.4)]
fig.legend(H_, ["full model: total (hypothesis color)", "full model: periphery", "full model: core", "Lotka-Volterra core", "core doubling time $T_c$ (right column)"],
           loc="lower center", ncol=2, fontsize=8, frameon=False)
fig.subplots_adjust(left=0.1, right=0.99, top=0.98, bottom=0.08, hspace=0.22, wspace=0.42)
for a in ax.flat:
    a.set_gid("noquadrat")
fig.savefig(m._out("full_vs_core.png"), dpi=300)
print("ok")
