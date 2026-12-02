"""Step 5. Round 2 of the benchmark: MLP trained with L1 (absolute error) loss, alone and blended with LightGBM. Choices on 2024 val."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np, pandas as pd, torch
from importlib import import_module
from paths import PREPARED, RESULTS, BENCH
_tm = import_module("3_train_mlp")
train = _tm.train

def score(y, p, info):
    e = y - p
    wk = info.season.astype(str) + "-" + info.week.astype(str)
    rc = pd.DataFrame({"y": y, "p": p, "wk": wk.values}).groupby("wk")[["y", "p"]] \
        .apply(lambda g: g.y.corr(g.p, method="spearman")).mean()
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), "rank_corr": rc}


def mlp_preds(cfg, d, seeds, splits=("val", "test")):
    out = {s: [] for s in splits}
    for sd in seeds:
        m, _, _ = train(cfg, d, seed=sd)
        m.eval()
        with torch.no_grad():
            for s in splits:
                out[s].append(m(d[s]["X"]).numpy())
    return {s: np.array(v) for s, v in out.items()}



rows = []
for pos in ["qb", "rb", "wr", "te", "dst"]:
    d = torch.load(PREPARED / f"{pos}.pt", weights_only=False)
    st = torch.load(BENCH / f"{pos}_settings.pt", weights_only=False)
    P = dict(np.load(BENCH / f"{pos}.npz"))
    cfg = {**st["mlp_cfg"], "loss": "l1"}
    mp = mlp_preds(cfg, d, [0, 1, 2, 3, 4])
    for s in ("val", "test"):
        P[f"MLP L1 loss (5-seed avg)|{s}"] = mp[s].mean(0)
    y = {s: d[s]["y"].numpy() for s in ("val", "test")}
    for a in ["MLP L1 loss (5-seed avg)", "MLP re-tuned (5-seed avg)"]:
        ws = np.arange(0, 1.01, 0.1)
        w = min(ws, key=lambda w: np.abs(w * P[f"{a}|val"] + (1 - w) * P["LightGBM|val"] - y["val"]).mean())
        name = f"Blend {a.split(' (')[0]} + GBM"
        for s in ("val", "test"):
            P[f"{name}|{s}"] = w * P[f"{a}|{s}"] + (1 - w) * P[f"LightGBM|{s}"]
        rows.append({"position": pos.upper(), "model": name, "split": "weight", "MAE": w})
    for k, v in P.items():
        m, s = k.split("|")
        sc = score(y[s], v, d[s]["info"])
        rows.append({"position": pos.upper(), "model": m, "split": s, **sc, "mean_pred": v.mean(), "mean_actual": y[s].mean()})
    np.savez(BENCH / f"{pos}.npz", **P)
    print(pos, "done", flush=True)
r = pd.DataFrame(rows)
r.to_csv(RESULTS / "benchmark_round2.csv", index=False)
