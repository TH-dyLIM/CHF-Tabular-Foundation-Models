"""Mitra-2 (seed 0, plain table) with all 22,600 context rows instead of the 8,192 rows that its package reads by default."""
import time, pandas as pd, energy as E, run_bench_fm as B, mitra_finetune.patches as P
d = E.load().reset_index(drop=True); tr, te = d[d.split == "train"], d[d.split != "train"]; f = P.install_use_hf_patch; P.install_use_hf_patch = lambda: (f(), P.install_predict_support_cap_patch(32768, 8192))      # the cap patch has to come after the decoding patch
t = time.time(); p = B.predict("Mitra-2", tr, te, "raw", 0)
pd.DataFrame(dict(row_id=te.row_id.values, pred=p)).to_parquet(E.R / "results/ate_extra/mitra_full_context.parquet"); x = (te.split == "test").values; hot = (te.DH_norm < -1e-6).values
print("Mitra-2 full context", f"{time.time()-t:.0f}s", "test %.2f/%.2f held-out %.2f/%.2f" % (E.ape(te[x], p[x]).mean(), E.macro(te[x], p[x]).mean(), E.ape(te, p).mean(), E.macro(te, p).mean()), "x_in>0 rRMSE %.1f" % ((E.ape(te, p)[hot] ** 2).mean() ** .5), flush=True)
