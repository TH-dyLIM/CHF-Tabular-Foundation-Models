"""General-purpose tabular foundation models on the CHF-PT partitions: frozen weights, the 22,600 training rows as context.
usage: run_bench_fm.py <model> [seeds]   -> results/bench_all/<model>_s<seed>.parquet (chosen form) and <model>@<form>_s<seed>.parquet
Target form (raw = ln CHF without anchor columns | anchor = ln CHF with the correlations as input columns | zuber = residual to the Zuber correlation with anchor columns) chosen by validation macro-MAPE at seed 0, as for every other model."""
import sys, json, time, warnings, os
import numpy as np, pandas as pd
import energy as E
warnings.filterwarnings("ignore"); W = E.R / "models_fm"; out = E.R / "results" / "bench_all"; out.mkdir(parents=True, exist_ok=True); FORM = dict(raw=(False, 0), anchor=(True, 0), zuber=(True, 1))

def codes(A, B):                                          # numeric table; categories -> ordinal codes; returns arrays and categorical positions
    keep = [c for c in A if A[c].nunique() > 1]; a, b, cat = [], [], []
    for j, c in enumerate(keep):
        if pd.api.types.is_numeric_dtype(A[c]): a.append(A[c].values.astype(np.float32)); b.append(B[c].values.astype(np.float32))
        else: lv = {v: i for i, v in enumerate(sorted(set(A[c].astype(str))))}; a.append(A[c].astype(str).map(lv).values.astype(np.float32)); b.append(B[c].astype(str).map(lv).values.astype(np.float32)); cat.append(j)
    return np.column_stack(a), np.column_stack(b), cat, keep

def tabicl(A, y, B, s, cat, F):
    from tabicl import TabICLRegressor
    k = [c for c in F[0] if F[0][c].nunique() > 1]; return TabICLRegressor(random_state=s, device="cuda", batch_size=1).fit(F[0][k], y).predict(F[1][k])
def tabpfn(ver):
    def f(A, y, B, s, cat, F):
        from tabpfn import TabPFNRegressor
        p = W / ("Prior-Labs__tabpfn_3/tabpfn-v3-regressor-v3_default.ckpt" if ver == 3 else "Prior-Labs__TabPFN-v2-reg/tabpfn-v2-regressor.ckpt")
        m = TabPFNRegressor(model_path=str(p), device="cuda", random_state=s, ignore_pretraining_limits=True, categorical_features_indices=cat, n_estimators=8, fit_mode="low_memory", **(dict(memory_saving_mode=True) if ver == 2 else {})).fit(A, y); return np.concatenate([m.predict(b) for b in np.array_split(B, max(1, len(B) // (2500 if ver == 3 else 1000)))])
    return f
def tabdpt(A, y, B, s, cat, F):
    from tabdpt import TabDPTRegressor
    m = TabDPTRegressor(model_weight_path=str(W / "Layer6__TabDPT/tabdpt1_3.safetensors"), device="cuda", use_flash=False, compile=False, verbose=False, missing_indicators=False); m.fit(A, y); return np.asarray(m.predict(B, n_ensembles=8, context_size=None, batch_size=1024, seed=s)).ravel()
def nori(A, y, B, s, cat, F):
    from synthefy_nori import NoriRegressor
    np.random.seed(s); k = [c for c in F[0] if F[0][c].nunique() > 1]; m = NoriRegressor(model_path=str(W / "Synthefy__Nori-1-5/nori.pt"), device="cuda", categorical_columns=[k[j] for j in cat], large_context_seed=s); m.fit(F[0][k].reset_index(drop=True), y); return np.asarray(m.predict(F[1][k].reset_index(drop=True))).ravel()
def tabfm(A, y, B, s, cat, F):
    import torch; from tabfm import TabFMRegressor; from tabfm.src.pytorch.tabfm_v1_0_0 import TabFM_HF; from safetensors.torch import load_file
    c = dict(col_nhead=4, col_num_blocks=3, col_num_inds=256, embed_dim=128, feature_group_size=3, ff_factor=4, icl_nhead=8, icl_num_blocks=24, is_classifier=False, max_classes=10, num_freq=32, row_nhead=8, row_num_blocks=3, row_num_cls=8)   # released config of v1.1; decoder_hidden=2048 equals this code's default, checked by the strict load
    m = TabFM_HF(**c); m.load_state_dict(load_file(str(W / "google__tabfm-1.1.0-pytorch/regression/model.safetensors")), strict=True); m = m.to(torch.bfloat16).cuda().eval(); k = [c for c in F[0] if F[0][c].nunique() > 1]
    return np.asarray(TabFMRegressor(model=m, n_estimators=8, random_state=s).fit(F[0][k], y).predict(F[1][k])).ravel()
def exaone(f, ver):
    def g(A, y, B, s, cat, F):
        import torch; from exaonetabular import EXAONETabularRegressor
        from safetensors import safe_open; import exaonetabular.model.attention as EA; from torch.nn.attention import SDPBackend as SB; from torch.nn.attention import sdpa_kernel as SK
        EA.sdpa_kernel = lambda _: SK([SB.EFFICIENT_ATTENTION, SB.MATH])      # flash attention is not built into PyTorch for Windows; same operation, slower kernel
        if not hasattr(torch, "_ls"):                         # the loader demands bit-identical quantile levels; torch.linspace differs in the last bit between platforms, so take the stored ones
            lv = safe_open(str(W / "LG-AI-Research__EXAONE-Tabular" / f), "pt").get_tensor("quantile_levels"); torch._ls = torch.linspace; assert (torch._ls(.001, .999, 999) - lv).abs().max() < 1e-6
            torch.linspace = lambda *a, device=None, **k: (lv.clone() if len(a) > 2 and a[2] == 999 else torch._ls(*a, **k)).to(device or "cpu")
        kw = {}; m = EXAONETabularRegressor.from_pretrained(str(W / "LG-AI-Research__EXAONE-Tabular" / f), device="cuda:0", seed=s, **kw); mk = np.zeros(A.shape[1], bool); mk[cat] = True
        m.fit(A.astype(float), y.astype(float), categorical_mask=mk); return np.concatenate([m.predict(b.astype(float)) for b in np.array_split(B, max(1, len(B) // 2500))])
    return g
def kumo(A, y, B, s, cat, F):
    import torch, sdm
    dv = torch.device("cuda"); k = [c for c in F[0] if F[0][c].nunique() > 1]; D = pd.concat([F[0][k], F[1][k]], ignore_index=True)
    for c in D: D[c] = D[c].astype("float32") if pd.api.types.is_numeric_dtype(D[c]) else D[c].astype(object)
    mu, sd = y.mean(), y.std(); D["target"] = np.r_[(y - mu) / sd, np.zeros(len(B))].astype("float32"); t = sdm.TableTensor.from_pandas(df=D, stypes=sdm.infer_stypes(D, overrides={"target": "numerical"}), device=dv)
    import sdm.models.kumo.tabular.model as KM; KM.download_checkpoint = lambda **k: str(W / "nvidia__Kumo-Tabular/large/regressor.pt")
    m = sdm.models.KumoTabular(task="regression", size="large", pretrained=True, device=dv); n = len(A); o = []
    for i in range(n, len(D), 2500):
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16): r = m(x_context=t[:n].drop_columns("target"), y_context=t[:n, "target"], x_query=t[i:i + 2500].drop_columns("target"), num_estimators=8, generator=torch.Generator(device="cuda").manual_seed(s))
        q = r.numerical.float(); q = q.mean(0) if q.dim() > 2 else q; o.append(q.mean(-1).cpu().numpy())
    return np.concatenate(o) * sd + mu
def mitra(A, y, B, s, cat, F):
    import torch; from mitra_finetune.patches import install_reg_ce_patches, install_use_hf_patch, install_d2h_sync_patch; install_d2h_sync_patch(); install_reg_ce_patches(1000); install_use_hf_patch(); from autogluon.tabular.models.mitra.sklearn_interface import MitraRegressor
    A, B = (np.where(np.isfinite(Z), Z, np.nan) for Z in (A, B)); md = np.nanmedian(A, 0); A, B = np.where(np.isnan(A), md, A), np.where(np.isnan(B), md, B)
    # the package reads at most 8,192 random context rows per query batch; src/check_mitra_context.py repeats seed 0 with all rows
    m = MitraRegressor(hf_model=str(W / "autogluon__mitra-regressor-2"), fine_tune=False, n_estimators=1, device="cuda", seed=s, verbose=False); m.fit(A, y); return np.concatenate([np.asarray(m.predict(b)).ravel() for b in np.array_split(B, max(1, len(B) // 2500))])
FM = {"TabICLv2": tabicl, "TabPFN-3": tabpfn(3), "TabPFN-v2": tabpfn(2), "TabDPT": tabdpt, "Nori": nori, "TabFM": tabfm, "EXAONE": exaone("exaone-tabular-regressor-v1_default.safetensors", 1), "Kumo": kumo, "Mitra-2": mitra}

def predict(name, tr, te, form, s):
    a, r = FORM[form]; F = (E.X(tr, a), E.X(te, a)); A, B, cat, _ = codes(*F); y = (tr.y - r * tr._log_anchor).values.astype(np.float32); return np.exp(np.asarray(FM[name](A, y, B, s, cat, F), float) + r * te._log_anchor.values)
if __name__ == "__main__":
    import torch
    name = sys.argv[1]; d = E.load().reset_index(drop=True); tr, te = d[d.split == "train"], d[d.split != "train"]; x, v = (te.split == "test").values, (te.split == "val").values
    if len(sys.argv) > 2 and sys.argv[2] == "smoke":
        t = time.time(); a, b = tr.sample(2000, random_state=0), te.sample(1000, random_state=0); p = predict(name, a, b, "zuber", 0); print("SMOKE", name, "micro %.1f macro %.1f  %.0fs peak %.1f GB" % (E.ape(b, p).mean(), E.macro(b, p).mean(), time.time() - t, torch.cuda.max_memory_allocated() / 1e9), flush=True); sys.exit()
    js = out / f"tune_{name}.json"; res = {}
    for form in FORM:
        fn = out / f"{name}@{form}_s0.parquet"
        if not fn.exists(): t = time.time(); p = predict(name, tr, te, form, 0); pd.DataFrame(dict(row_id=te.row_id.values, pred=p, sec=time.time() - t)).to_parquet(fn)
        p = pd.read_parquet(fn).pred.values; res[form] = E.macro(te[v], p[v]).mean(); print(name, form, "val macro %.2f | test micro %.2f macro %.2f | held-out micro %.2f macro %.2f" % (res[form], E.ape(te[x], p[x]).mean(), E.macro(te[x], p[x]).mean(), E.ape(te, p).mean(), E.macro(te, p).mean()), f"peak {torch.cuda.max_memory_allocated()/1e9:.1f} GB {pd.read_parquet(fn).sec[0]:.0f}s", flush=True)
    best = min(res, key=res.get); json.dump(dict(params=dict(form=best), val_macro=res), open(js, "w"))
    for s in range(5):
        fn = out / f"{name}@{best}_s{s}.parquet"
        if not fn.exists(): t = time.time(); p = predict(name, tr, te, best, s); pd.DataFrame(dict(row_id=te.row_id.values, pred=p, sec=time.time() - t)).to_parquet(fn); print(name, best, s, "test micro %.2f macro %.2f | held-out micro %.2f macro %.2f" % (E.ape(te[x], p[x]).mean(), E.macro(te[x], p[x]).mean(), E.ape(te, p).mean(), E.macro(te, p).mean()), flush=True)
        pd.read_parquet(fn).to_parquet(out / f"{name}_s{s}.parquet")
