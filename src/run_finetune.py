"""Phase 3c: adapt TabICLv2 weights to CHF, with every evaluated source unseen in training.
GroupKFold(5) over sources; the weights for fold f are trained on the other folds only.
Modes: lora   - rank-8 LoRA on the in-context predictor, source-held-out episodes
       full   - all weights, source-held-out episodes
       full-rand - all weights, random context/query split (the usual recipe)
Episode: query rows come from 4 sources that are absent from the context except for k in {0,5,20,50} shots each.
Best step is chosen on validation sources taken from the training folds.  Weights -> results/phase3_ft/<mode>_f<fold>.ckpt
"""
import argparse, copy, time, warnings
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.nn.utils import parametrize
from sklearn.model_selection import GroupKFold
from common import DF, features
warnings.filterwarnings("ignore")


class LoRA(nn.Module):
    def __init__(self, w, r=8):
        super().__init__()
        self.A = nn.Parameter(torch.randn(r, w.shape[1], device=w.device) / np.sqrt(r)); self.B = nn.Parameter(torch.zeros(w.shape[0], r, device=w.device))
    def forward(self, w):
        return w + self.B @ self.A


def add_lora(model):
    for p in model.parameters():
        p.requires_grad = False
    n = 0
    for m in list(model.icl_predictor.modules()):
        for name in ("in_proj_weight", "weight"):
            w = m._parameters.get(name) if hasattr(m, "_parameters") else None
            if w is not None and w.ndim == 2 and min(w.shape) > 16:
                parametrize.register_parametrization(m, name, LoRA(w)); n += 1
    print("LoRA on", n, "weights;", sum(p.numel() for p in model.parameters() if p.requires_grad), "trainable", flush=True)


def plain_state(model):
    """state dict with LoRA merged into the base weights (no parametrization keys)"""
    out, mods = {}, dict(model.named_modules())
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if ".parametrizations." in k:
                if k.endswith(".original"):
                    mod, name = k[:-len(".original")].split(".parametrizations.")
                    out[f"{mod}.{name}"] = getattr(mods[mod], name).detach().cpu().clone()
            else:
                out[k] = v.detach().cpu().clone()
    return out


def episode(rng, by, X, y, episodic, n_ctx=2500, n_q=400, dev="cuda"):
    names = list(by); allrows = np.concatenate(list(by.values()))
    if episodic:
        qs = rng.choice(names, 4, replace=False); q, shots = [], []
        for s in qs:
            i = rng.permutation(by[s]); k = min(int(rng.choice([0, 5, 20, 50])), len(i) // 2)
            shots.append(i[:k]); q.append(i[k:k + n_q // 4])
        rest = np.concatenate([by[s] for s in names if s not in set(qs)])
        shots = np.concatenate(shots); ctx = np.concatenate([rng.choice(rest, min(n_ctx, len(rest)) - len(shots), replace=False), shots]); q = np.concatenate(q)
    else:
        i = rng.permutation(allrows)[:n_ctx + n_q]; ctx, q = i[:-n_q], i[-n_q:]
    mu, sd = X[ctx].mean(0), X[ctx].std(0) + 1e-6; ym, ys = y[ctx].mean(), y[ctx].std() + 1e-6
    Z = np.clip((X[np.concatenate([ctx, q])] - mu) / sd, -10, 10)[:, rng.permutation(X.shape[1])]
    t = lambda a: torch.tensor(a, dtype=torch.float32, device=dev)[None]
    return t(Z), t((y[ctx] - ym) / ys), t((y[q] - ym) / ys)


def loss_fn(model, ep):
    X, yc, yq = ep
    with torch.autocast("cuda", dtype=torch.float16):
        q = model(X, yc)
    q = q.float(); n = q.shape[-1]; a = torch.linspace(0, 1, n + 2, device=q.device)[1:-1]; d = yq.unsqueeze(-1) - q
    return torch.maximum(a * d, (a - 1) * d).mean()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--modes", default="lora,full,full-rand"); ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--folds", default="0,1,2,3,4"); ap.add_argument("--kind", default="LUT"); ap.add_argument("--out", default="results/phase3_ft"); a = ap.parse_args()
    from tabicl import TabICLRegressor
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    X, o = features(DF, a.kind); y = np.log(DF.CHF.values).astype(np.float32) - o; src = DF.source.values; log = []
    for f, (tr, _) in enumerate(GroupKFold(5).split(X, groups=src)):
        if str(f) not in a.folds.split(","):
            continue
        by = {s: tr[src[tr] == s] for s in np.unique(src[tr])}; by = {s: i for s, i in by.items() if len(i) >= 20}
        val = list(np.random.default_rng(100 + f).choice(sorted(by), max(6, len(by) // 6), replace=False))
        btr = {s: i for s, i in by.items() if s not in val}
        for mode in a.modes.split(","):
            torch.manual_seed(0); rng = np.random.default_rng(f); t0 = time.time()
            ld = TabICLRegressor(device="cuda"); ld._resolve_device(); ld._load_model(); model = ld.model_.to("cuda")
            if mode == "lora":
                add_lora(model)
            else:
                for p in model.parameters(): p.requires_grad = True
            model.train()
            opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4 if mode == "lora" else 1e-5, weight_decay=.01)
            sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 40) * .5 * (1 + np.cos(np.pi * s / a.steps)))
            scaler = torch.amp.GradScaler("cuda"); veps = []
            vr = np.random.default_rng(7)
            for _ in range(24):                                    # context = training sources, query = validation sources
                qs = {s: by[s] for s in val}
                veps.append(val_episode(vr, btr, qs, X, y))
            def vloss():
                with torch.no_grad(): return float(np.mean([loss_fn(model, e).item() for e in veps]))
            best, state, bstep = vloss(), plain_state(model), 0; v0 = best
            for s in range(1, a.steps + 1):
                l = loss_fn(model, episode(rng, btr, X, y, mode != "full-rand")); opt.zero_grad(); scaler.scale(l).backward(); scaler.unscale_(opt)
                nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0); scaler.step(opt); scaler.update(); sch.step()
                if s % 50 == 0:
                    v = vloss()
                    if v < best: best, state, bstep = v, plain_state(model), s
                    print(f"f{f} {mode} step {s} train {l.item():.4f} val {v:.4f} (start {v0:.4f}, best {best:.4f}@{bstep}) {time.time()-t0:.0f}s mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
            torch.save(dict(config=ld.model_config_, state_dict=state, curr_step=bstep), out / f"{mode}_f{f}.ckpt")
            log.append(dict(fold=f, mode=mode, val0=v0, best=best, step=bstep, sec=time.time() - t0)); pd.DataFrame(log).to_csv(out / f"train_log_{a.modes.replace(',', '_')}.csv", index=False)
            del model, opt, ld; torch.cuda.empty_cache()


def val_episode(rng, btr, bval, X, y, n_ctx=2500, n_q=400):
    qs = rng.choice(list(bval), min(4, len(bval)), replace=False); q, sh = [], []
    for s in qs:
        i = rng.permutation(bval[s]); k = min(int(rng.choice([0, 5, 20, 50])), len(i) // 2); sh.append(i[:k]); q.append(i[k:k + n_q // 4])
    rest = np.concatenate(list(btr.values())); sh = np.concatenate(sh); q = np.concatenate(q)
    ctx = np.concatenate([rng.choice(rest, n_ctx - len(sh), replace=False), sh])
    mu, sd = X[ctx].mean(0), X[ctx].std(0) + 1e-6; ym, ys = y[ctx].mean(), y[ctx].std() + 1e-6
    t = lambda a: torch.tensor(a, dtype=torch.float32, device="cuda")[None]
    return t(np.clip((X[np.concatenate([ctx, q])] - mu) / sd, -10, 10)), t((y[ctx] - ym) / ys), t((y[q] - ym) / ys)


if __name__ == "__main__":
    main()
