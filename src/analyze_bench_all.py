"""Summary of every model on the CHF-PT partitions."""
import glob, re, json, sys, numpy as np, pandas as pd, energy as E
d = E.load().set_index("row_id"); h = d[d.split != "train"]; y = h.CHF_kW_m2.values; dom = h.dom.values; te = (h.split == "test").values; va = (h.split == "val").values; hot = (h.DH_norm < -1e-6).values
def preds():
    D = {}
    for p in sorted(glob.glob(str(E.R / "results/bench_all/*_s*.parquet"))):
        n = re.match(r".*[\\/](.+)_s\d+\.parquet", p)[1]
        if "@" not in n: D.setdefault(n, []).append(pd.read_parquet(p).set_index("row_id").pred.reindex(h.index).values)
    for v in ("bench_hpo", "bench_hpo30"):                       # networks and GP: larger search once all five seeds exist; bench_hpo30 (30 distinct settings) wins over version 1
        for q in glob.glob(str(E.R / f"results/{v}/tune_*.json")):
            n = re.match(r".*tune_(.+)\.json", q)[1]; f = sorted(glob.glob(str(E.R / f"results/{v}/{n}_s*.parquet")))
            if len(f) == 5: D[n] = [pd.read_parquet(z).set_index("row_id").pred.reindex(h.index).values for z in f]
    D["CHF-PT"] = list(np.load(E.R / "results/chfpt_heldout_pred.npy")); return D
def met(p, m): a = 100 * abs(p[m] / y[m] - 1); g = pd.Series(a).groupby(dom[m]).mean(); return dict(micro=a.mean(), macro=g.mean(), worst=g.max(), med=np.median(a), rmspe=np.sqrt((a ** 2).mean()), in20=100 * (a <= 20).mean())
def table(D, m): return pd.DataFrame({n: pd.DataFrame([met(p, m) for p in P]).agg(["mean", "std"]).stack() for n, P in D.items()}).T
def geo(P): return np.exp(np.mean([np.log(np.maximum(p, 1e-3)) for p in P], 0))
if __name__ == "__main__":
    pd.set_option("display.width", 220); D = preds(); print({k: len(v) for k, v in D.items()})
    for n, m in (("val", va), ("test", te), ("held-out", np.ones(len(h), bool)), ("x_in>0", hot)): t = table(D, m); t.columns = ["_".join(c) for c in t.columns.swaplevel()]; print("\n==", n, m.sum()); print(t[[c for c in t if "mean" in c or c in ("micro_std", "macro_std", "std_micro", "std_macro")]].sort_values(t.columns[0]).round(2).to_string())
    print("\nseed-averaged (geometric mean of seeds)"); print(pd.DataFrame({n: {**{"test_" + k: v for k, v in met(geo(P), te).items()}, **{"all_" + k: v for k, v in met(geo(P), te | ~te).items()}} for n, P in D.items()}).T.sort_values("all_micro").round(2).to_string())
