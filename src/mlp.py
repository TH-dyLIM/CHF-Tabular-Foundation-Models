"""Batched MLP: M networks trained at once on the same rows with different per-row weights (0 = held out)."""
import math, numpy as np, torch, torch.nn.functional as F
def fit_predict(X, y, W, Xt, width=256, depth=3, lr=2e-3, wd=1e-4, drop=0., epochs=150, bs=1024, seed=0):
    """X [N,d], y [N], W [M,N], Xt [T,d] -> [M,T]"""
    g = torch.Generator("cuda").manual_seed(seed); torch.manual_seed(seed); dv = "cuda"
    X, y, W, Xt = (torch.as_tensor(np.asarray(a, np.float32), device=dv) for a in (X, y, W, Xt)); M, N = W.shape
    s = W.sum(1, keepdim=True); mu = (W @ X) / s; sd = ((W @ X ** 2) / s - mu ** 2).clamp_min(1e-10).sqrt(); my = (W @ y) / s[:, 0]; sy = ((W @ y ** 2) / s[:, 0] - my ** 2).clamp_min(1e-10).sqrt()
    dims = [X.shape[1]] + [width] * depth + [1]; P = []
    for a, b in zip(dims, dims[1:]): P += [torch.randn(M, a, b, device=dv, generator=g).mul_(math.sqrt(2 / a) if b > 1 else .01).requires_grad_(), torch.zeros(M, 1, b, device=dv, requires_grad=True)]
    def net(x, tr):
        h = ((x[None] - mu[:, None]) / sd[:, None]).clamp(-8, 8)
        for i in range(0, len(P) - 2, 2): h = F.dropout(F.silu(torch.baddbmm(P[i + 1], h, P[i])), drop, tr)
        return torch.baddbmm(P[-1], h, P[-2])[..., 0]
    spe = N // bs; T = epochs * spe; opt = torch.optim.AdamW([dict(params=P[::2], weight_decay=wd), dict(params=P[1::2], weight_decay=0)], lr=lr, fused=True)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1, (t + 1) / 200) * (.01 + .495 * (1 + math.cos(math.pi * t / T)))); w = W * (N / s)
    for e in range(epochs):
        pm = torch.randperm(N, device=dv, generator=g)
        for i in range(spe):
            j = pm[i * bs:(i + 1) * bs]; l = (F.huber_loss(net(X[j], True), (y[j][None] - my[:, None]) / sy[:, None], reduction="none", delta=1.) * w[:, j]).mean(1).sum()
            opt.zero_grad(set_to_none=True); l.backward(); opt.step(); sch.step()
    with torch.no_grad(): return (torch.cat([net(c, False) for c in Xt.split(20000)], 1) * sy[:, None] + my[:, None]).cpu().numpy()
