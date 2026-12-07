import lvtb_model as m, numpy as np, json, pickle
P = m.P; out = {}
def flux(p, S):
    """Neutrophils recruited by calls and by NETosis (cumulative) along a simulation."""
    t = S.t; Y = S.y; rc = []; rn = []
    for j in range(len(t)):
        y = Y[:, j]; Bc, Bp, Ma, MF, Md, N, NX, Dm, NF, Kill, MFdr, Dmdr, Bn, T, Mtr, ac, MFX, Lx = y
        gN, gM = m.treg_factors(T, p); KM_ = p["KM"]*gM
        Bp = max(Bp, 0); Ma = max(Ma, 0); sat = Bp/(Bp + KM_); E = p["v"]*Ma*sat
        fa = m.access(y, p); NXp = max(NX, 0); Mdp = max(Md, 0); Xu = NXp + p["mX"]*Mdp; Xa = fa*Xu
        lam = max(Lx, 0)/(Ma + 1e-9); free = max(0.0, 1 - lam/p["nE"]); U = p["vX"]*Ma*free*Xa/(Xa + p["KX"])
        effM = U*Mdp/Xu if Xu > 0 else 0.0; F = E/p["cap"] + p["fD"]*effM
        death = p["dN"]*N; finf = 1 - np.exp(-max(Bn, 0)/max(N, 1e-9)) if N > 1e-9 else 0.0
        rn.append(p["nNET"]*finf*death*p["KNET"]/(p["KNET"] + max(N, 0))/gN); rc.append(p["pN"]*p["nN"]/gN*F)
    ic = lambda r: np.r_[0, np.cumsum(0.5*(np.array(r)[1:] + np.array(r)[:-1])*np.diff(t))]
    return t/24, ic(rc), ic(rn)
for nm, (pN, ov) in m.HYP.items():
    p, f, S = m.run(pN, days=60, npts=3000, **ov)
    d, cc, cn = flux(p, S); i30 = np.argmin(abs(d - 30))
    r = dict(net60=float(cn[-1]), frac60=float(cn[-1]/(cn[-1] + cc[-1] + p["pN"]*p["nN"]*(f["Mi"] + f["Mdead"]))), frac30=float(cn[i30]/(cn[i30] + cc[i30] + p["pN"]*p["nN"]*(f["Mi"] + f["Mdead"]))))
    for lab, ex in (("no_NETosis", dict(nNET=0)), ("no_Treg", dict(Treg=0)), ("theta0", dict(thT=0.0)), ("theta1", dict(thT=1.0)), ("no_foamy_necrosis", dict(fnec=0.0))):
        p2, f2, S2 = m.run(pN, days=120, npts=3000, **{**ov, **ex}); B = m.Bv(S2); dd = S2.t/24
        r[lab] = dict(Bmax=float(B.max()), t9=float(dd[np.argmax(B >= 1e9)]) if B.max() >= 1e9 else None, B60=float(B[np.argmin(abs(dd - 60))]), B120=float(B[-1]))
    p2, f2, S2 = m.run(pN, days=120, npts=3000, **ov); B = m.Bv(S2); r["B120"] = float(B[-1]); r["Ma120"] = float(S2.y[2][-1])
    out[nm] = r; print(nm, json.dumps(r))
# k threshold with nominal parameters
ks = np.round(np.arange(3.0, 7.01, 0.1), 2); th = {}
for k in ks:
    p, f, S = m.run(1 - k/12, days=120, npts=2000); B = m.Bv(S); d = S.t/24
    th[str(k)] = dict(Bmax=float(B.max()), t9=float(d[np.argmax(B >= 1e9)]) if B.max() >= 1e9 else None, B120=float(B[-1]))
out["threshold"] = th; print({k: (round(np.log10(v["Bmax"]), 2), v["t9"] and round(v["t9"], 1)) for k, v in th.items()})
# iterations: split by k
summary, traj = pickle.load(open("traj.pkl", "rb")); it = {}
for nm in ("H#2", "H#3"):
    T = traj[nm]; e = m.is_escape(T); k = 12*(1 - T["par"]["pN"]); t = T["t"]; i60 = np.argmin(abs(t - 60))
    bins = [(0, 4), (4, 4.5), (4.5, 5), (5, 5.5), (5.5, 6), (6, 6.5), (6.5, 7), (7, 99)]
    rel = {kk: float(np.median(T["par"][kk][e])/np.median(T["par"][kk][~e]) - 1) for kk in m.VARIABLES}
    Tm = T["Y"][:, 13, i60]; base = T["base"]
    gM = 1 + T["par"]["thT"]*T["par"]["sT"]*Tm if "thT" in T["par"] else 1 + base["thT"]*T["par"]["sT"]*Tm
    kef = (1 - T["par"]["pN"])*base["nM"]/gM
    it[nm] = dict(per_k={"%g-%g" % b: [int((e & (k >= b[0]) & (k < b[1])).sum()), int(((k >= b[0]) & (k < b[1])).sum())] for b in bins},
                  rel=rel, T60=float(np.nanmedian(Tm)), kef60_esc=float(np.nanmedian(kef[e])), kef60_ctrl=float(np.nanmedian(kef[~e])),
                  kef60=[float(np.nanmedian(kef)), float(np.nanpercentile(kef, 5)), float(np.nanpercentile(kef, 95))],
                  B120med_ctrl=float(np.nanmedian(T["B"][~e, -1])), B120med=float(np.nanmedian(T["B"][:, -1])),
                  persist=int((T["B"][e, -1] >= 1e9).sum()))
    print(nm, json.dumps(it[nm]))
T = traj["H#1"]; t = T["t"]; i60 = np.argmin(abs(t - 60))
it["H#1"] = dict(T60=float(np.nanmedian(T["Y"][:, 13, i60])), B120med=float(np.nanmedian(T["B"][:, -1])))
out["iter"] = it
json.dump(out, open("extra.json", "w"), ensure_ascii=False, indent=1)
