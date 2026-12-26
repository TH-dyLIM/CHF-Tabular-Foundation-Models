"""Query rows for the ATE trend tests (water in uniformly heated round tubes): four one-variable sweeps next to measurements, and +/-10% perturbations of 600 held-out points.
All derived features and CHF-PT anchors are recomputed from D, L, P, G, inlet subcooling; the recomputation is checked against the database first.  -> results/ate_extra/queries.pkl"""
import importlib.util, numpy as np, pandas as pd, energy as E, chf_lib as C
_sp = importlib.util.spec_from_file_location('chfpt_physics', E.REL / 'demo/physics.py'); H = importlib.util.module_from_spec(_sp); import sys; sys.modules['chfpt_physics'] = H; _sp.loader.exec_module(H)      # the released code's Bowring implementation, so that the input column is the one CHF-PT was trained on
from iapws import IAPWS97
out = E.R / "results/ate_extra"; d = E.load().reset_index(drop=True); g = 9.81; PR = [c for c in d if c.startswith("P_") and c != "P_kPa"] + ["rho_ratio", "Pr_l", "capillary_length_m", "anchor_zuber_kW_m2", "anchor_zuber_scaled_kW_m2"]
t = d[(d.fluid == "water") & (d.geometry_type == "tube")]; ptab = t.groupby("P_kPa")[PR].median().sort_index()
def derive(b):                                           # b: rows with P_kPa, tube_Di_mm, heated_length_m, G_kg_m2s, DH_in_kJ_kg set
    b = b.copy(); D = b.tube_Di_mm / 1e3
    for c in PR: b[c] = np.interp(b.P_kPa, ptab.index, ptab[c])
    b["DH_norm"] = b.DH_in_kJ_kg / b.P_hfg; b["char_length_m"] = D; b["Re_l"] = b.G_kg_m2s * D / b.P_mu_l; b["We_l"] = b.G_kg_m2s ** 2 * D / (b.P_rho_l * b.P_sigma); b["L_over_D"] = b.heated_length_m / D
    b["Bond"] = g * (b.P_rho_l - b.P_rho_v) * D ** 2 / b.P_sigma; b["confinement_Co"] = b.capillary_length_m / D
    b["anchor_bowe_kW_m2"] = .62 * (b.P_rho_v / b.P_rho_l) ** .1 * b.We_l ** -.4 * b.G_kg_m2s * b.P_hfg
    b["anchor_bowring_kW_m2"] = [H.bowring_kW_m2(p, G, x, L, h) for p, G, x, L, h in zip(b.P_kPa, b.G_kg_m2s, D, b.heated_length_m, b.DH_in_kJ_kg)]
    T = []
    for p, h in zip(b.P_kPa / 1e3, b.DH_in_kJ_kg): s = IAPWS97(P=p, x=0); T.append((s.T, IAPWS97(P=p, h=s.h - h).T if h > 0 else s.T))
    T = np.array(T); b["T_in_C"] = T[:, 1] - 273.15; b["DT_sub_K"] = b.DH_in_kJ_kg / b.P_cp_l; b["_log_anchor"] = np.log(b.anchor_zuber_kW_m2); b["lut"] = np.log(np.maximum(C.lut_hbm(D, b.heated_length_m, b.P_kPa, b.G_kg_m2s, -b.DH_norm), 1e-3)); return b
if __name__ == "__main__":
    ok = t[(t.G_kg_m2s > 0) & t.heated_length_m.notna() & (t.DH_in_kJ_kg > 5) & t.P_kPa.between(200, 19000)]; s = ok.sample(400, random_state=1); q = derive(s)
    for c in ["Re_l", "We_l", "Bond", "DH_norm", "P_hfg", "anchor_zuber_kW_m2", "anchor_bowe_kW_m2", "anchor_bowring_kW_m2", "_log_anchor", "T_in_C", "DT_sub_K"]: e = (q[c] / s[c] - 1).abs(); print(c, "median %.4f 95%% %.4f max %.3f" % (e.median(), e.quantile(.95), e.max()))
    base = ok[ok.lut.notna()].iloc[0]; R = []
    def sweep(k, var, xs, **fx): b = pd.DataFrame([base] * len(xs)); [b.__setitem__(c, v) for c, v in fx.items()]; b[var] = xs; b["kind"] = k; b["base"] = -1; R.append(b)
    sweep("G", "G_kg_m2s", np.geomspace(300, 7000, 60), P_kPa=17600., tube_Di_mm=10., heated_length_m=4.97, DH_in_kJ_kg=150.); sweep("P", "P_kPa", np.linspace(1500, 18800, 60), tube_Di_mm=13.4, heated_length_m=3.66, G_kg_m2s=2000., DH_in_kJ_kg=200.)
    sweep("L", "heated_length_m", np.geomspace(.7, 6.5, 60), P_kPa=9800., tube_Di_mm=8., G_kg_m2s=1000., DH_in_kJ_kg=150.); sweep("dh", "DH_in_kJ_kg", np.linspace(30, 1350, 60), P_kPa=13700., tube_Di_mm=8., heated_length_m=3., G_kg_m2s=2000.)
    h = ok[(ok.split != "train") & (ok.DH_in_kJ_kg > 50) & (ok.T_in_C > 40) & ok.lut.notna() & ok.P_kPa.between(250, 17000)].sample(600, random_state=0)
    for var in ("base", "G_kg_m2s", "heated_length_m", "DH_in_kJ_kg", "tube_Di_mm"):
        for f in ((1.,) if var == "base" else (.9, 1.1)):
            b = h.copy(); b["base"] = h.row_id.values; b["kind"] = f"p_{var}_{f}"
            if var != "base": b[var] = b[var] * f
            R.append(b)
    q = derive(pd.concat(R, ignore_index=True)); q["split"] = "q"; q["y"] = 0.; q["row_id"] = -np.arange(1, len(q) + 1); q.to_pickle(out / "queries.pkl"); print(len(q), q.kind.value_counts().to_dict())
