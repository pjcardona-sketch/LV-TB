import lvtb_model as m, numpy as np, pickle, json
summary, traj = pickle.load(open("traj.pkl", "rb"))
A = m.analyze_escapes({nm: traj[nm] for nm in ("H#1", "H#2", "H#3")}); out = {}
for nm, R in A.items():
    e = R["esc"]; c = ~e
    d = dict(fa_min_ctrl=float(np.nanmedian(R["fa_min"][c])), frac_ctrl_fa06=float(np.mean(R["fa_min"][c] > 0.6)),
             fa_min_esc=float(np.nanmedian(R["fa_min"][e])) if e.any() else None)
    if e.any():
        te = R["t_esc"][e]; d.update(tesc0=float(np.mean(te < 0.2)), n_esc=int(e.sum()))
        i = m.escaped_iteration(traj, A, nm); d.update(iter_repr=i, t9_repr=float(R["t9"][i]))
    out[nm] = d; print(nm, d)
json.dump(out, open("escape.json", "w"), indent=1)
