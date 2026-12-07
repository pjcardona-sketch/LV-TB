"""Lotka-Volterra core of each hypothesis (Eqs 69-77) and comparison with the full model (Fig 1)."""
import os, sys, json, numpy as np
_D = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, _D)
import lvtb_model as m
from scipy.integrate import solve_ivp
P = m.P; out = {}
al = P["r2"]; mu = P["muM"]
def linear(be, e, M0):
    Ms = al/be; Bs = mu*(Ms - M0)/(e*be*Ms)
    J = np.array([[0, -be*Bs], [e*be*Ms, -mu*M0/Ms]]); ev = np.linalg.eigvals(J)
    return dict(Mstar=Ms, Bstar=Bs, eig=[str(x) for x in ev], period_d=float(2*np.pi/abs(ev[0].imag)/24) if abs(ev[0].imag) > 0 else None,
                damping_d=float(-1/ev[0].real/24))
out["sense_treg"] = linear(P["v"]/P["KM"], (P["nM"] - 1)/P["cap"], P["M0"])
for k, nm in enumerate(m.NAMES):
    pN, ov = m.HYP[nm]
    p, f, S = m.run(pN, days=120, npts=6000, **ov)
    t = S.t/24; Bc, Bp, Ma = S.y[0], S.y[1], S.y[2]; B = m.Bv(S)
    gM = np.array([m.treg_factors(T, p)[1] for T in S.y[13]]); kM = np.array([m.effective_call(T, p)[0] for T in S.y[13]])
    gf = lambda tt: np.interp(tt, S.t, gM); kf = lambda tt: np.interp(tt, S.t, kM)
    def rr(tt, y):
        b, M = y; g = gf(tt); E = P["v"]*M*b/(b + P["KM"]*g)
        return [al*b - E, (kf(tt) - 1)*E/P["cap"] + mu*(P["M0"]/g - M)]
    y0 = [S.y[0][0] + S.y[1][0], S.y[2][0]]
    R = solve_ivp(rr, (S.t[0], 120*24), y0, t_eval=S.t, method="LSODA", rtol=1e-8, atol=1e-6)
    g120, k120 = gM[-1], kM[-1]
    L = linear(P["v"]/(P["KM"]*g120), (k120 - 1)/P["cap"], P["M0"]/g120)
    lr = np.log10(np.maximum(R.y[0], 1e-3)); tr = R.t/24
    rmins = [tr[i] for i in range(1, len(tr) - 1) if lr[i] < lr[i - 1] and lr[i] <= lr[i + 1]]
    lb = np.log10(np.maximum(B, 1e-3)); fmins = [t[i] for i in range(1, len(t) - 1) if lb[i] < lb[i - 1] and lb[i] <= lb[i + 1]]
    dif = np.abs(lb - lr)
    out[nm] = dict(gM120=float(g120), kef120=float(k120), e120=float((k120 - 1)/P["cap"]), linear=L,
                   reduced_minima=[round(x, 1) for x in rmins[:8]], full_minima=[round(x, 1) for x in fmins[:8]],
                   reduced_Bfinal=float(R.y[0][-1]), reduced_Mfinal=float(R.y[1][-1]), Bfinal=float(B[-1]), Mafinal=float(Ma[-1]),
                   Bp_max=float(np.nanmax(Bp)), BpKM_max=float(np.nanmax(Bp/(P["KM"]*gM))),
                   diff_mean=float(np.mean(dif)), diff_max=float(np.max(dif)), diff_mean60=float(np.mean(dif[t <= 60])),
                   frac_core60=float(Bc[np.argmin(abs(t - 60))]/B[np.argmin(abs(t - 60))]), Ma_mean_last60=float(10**np.mean(np.log10(Ma[t >= 60]))))
    np.savez("lv_core_traj_%d.npz" % k, t=t, B=B, Bc=Bc, Bp=Bp, Ma=Ma, tr=tr, Br=R.y[0], Mr=R.y[1], gM=gM, kM=kM)
print(json.dumps(out, ensure_ascii=False, indent=1))
json.dump(out, open("lv_core.json", "w"), ensure_ascii=False, indent=1)
