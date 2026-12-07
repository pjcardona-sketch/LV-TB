"""Role of Treg: escapes of H#2 and H#3 according to the Treg strength (s_T) and the fraction acting on the Th1 arm
(theta), with 300 iterations per combination (the first 300 of the main iterations)."""
import lvtb_model as m, numpy as np, json
N = 300
COMB = [("no Treg", dict(Treg=0)), ("theta = 0", dict(thT=0.0)), ("theta = 0.25", dict(thT=0.25)), ("theta = 0.5 (nominal)", {}),
        ("theta = 0.75", dict(thT=0.75)), ("theta = 1", dict(thT=1.0)), ("s_T = 0.25", dict(sT=0.25)), ("s_T = 1", dict(sT=1.0))]
out = {}
for lab, ex in COMB:
    r, traj = m.iterations(["H#2", "H#3"], N, extra=ex, seed=1, save=False)
    d = {}
    for nm in ("H#2", "H#3"):
        T = traj[nm]; e = m.is_escape(T); t = T["t"]
        Mmin = np.array([np.nanmin(T["M"][i][t > 10]) for i in range(len(e))])
        lb = np.log10(np.maximum(np.nan_to_num(T["B"]), 1)); t9 = [t[np.argmax(x >= 9)] for x in lb[e] if x.max() >= 9]
        d[nm] = dict(esc=int(e.sum()), col=int((e & (Mmin < 1e4)).sum()), t9=float(np.median(t9)) if t9 else None,
                     B120=float(np.median(lb[:, -1])), Ma60=float(np.nanmedian(np.log10(np.maximum(T["M"][:, np.argmin(abs(t - 60))], 1)))))
    out[lab] = d; print(lab, d, flush=True)
json.dump(dict(n=N, res=out), open("treg.json", "w"), ensure_ascii=False, indent=1)
