"""Corrected multi-fluid database: released table + data/database_corrections.csv -> data/chfpt_corrected.pkl, results/ate_extra/shift.pkl.
282 rows from the NRC table have displaced columns (CHF, mass flux, inlet subcooling, inlet temperature); 76 fusion-tube rows have a wrong diameter. Derived columns are recomputed."""
import numpy as np, pandas as pd, energy as E, chf_lib as C
from trend_queries import H, g

def main():
    d = E.load().set_index("row_id"); c = pd.read_csv(E.R / "data/database_corrections.csv", encoding="utf-8-sig")
    for r in c.itertuples():
        old = d.at[r.row_id, r.column]; assert np.isclose(old, r.released, rtol=1e-4, atol=1e-4), (r.row_id, r.column, old, r.released)
        d.at[r.row_id, r.column] = r.corrected
    n = c[c.source_dataset.str.startswith("NRC")].row_id.unique(); a = c.row_id.unique(); b = d.loc[a]; D = b.char_length_m
    b["Re_l"] = b.G_kg_m2s * D / b.P_mu_l; b["We_l"] = b.G_kg_m2s ** 2 * D / (b.P_rho_l * b.P_sigma); b["L_over_D"] = b.heated_length_m / D
    b["Bond"] = g * (b.P_rho_l - b.P_rho_v) * D ** 2 / b.P_sigma; b["confinement_Co"] = b.capillary_length_m / D; d.loc[a] = b
    b = d.loc[n].copy(); b["DH_norm"] = b.DH_in_kJ_kg / b.P_hfg; b["DT_sub_K"] = b.DH_in_kJ_kg / b.P_cp_l
    b["anchor_bowe_kW_m2"] = .62 * (b.P_rho_v / b.P_rho_l) ** .1 * b.We_l ** -.4 * b.G_kg_m2s * b.P_hfg
    b["anchor_bowring_kW_m2"] = [H.bowring_kW_m2(p, G, x, L, h) for p, G, x, L, h in zip(b.P_kPa, b.G_kg_m2s, b.char_length_m, b.heated_length_m, b.DH_in_kJ_kg)]
    b["lut"] = np.log(np.maximum(C.lut_hbm(b.tube_Di_mm / 1e3, b.heated_length_m, b.P_kPa, b.G_kg_m2s, -b.DH_norm), 1e-3)); d.loc[n] = b
    d["y"] = np.log(d.CHF_kW_m2); d["_resid"] = d.y - d._log_anchor; return d.reset_index(), n

if __name__ == "__main__":
    d, n = main(); d.to_pickle(E.R / "data/chfpt_corrected.pkl"); (E.R / "results/ate_extra").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(dict(row_id=n)).to_pickle(E.R / "results/ate_extra/shift.pkl"); print(len(d), "rows,", len(n), "displaced rows corrected")
