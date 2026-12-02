"""Step 4. Benchmark (about 45 minutes for all five positions): tuned MLP, MLP seed ensemble, random forest, LightGBM, NN+tree blends and a hybrid
(MLP fed out-of-fold GBM predictions). Same v1 features and splits. Every choice is made on 2024 validation;
2025 test is only scored. Writes results/benchmark_{pos}.csv and results/bench_preds/{pos}.npz."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import itertools, random, sys
import numpy as np
import pandas as pd
import torch
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
from importlib import import_module
from paths import PREPARED, RESULTS, MODELS, BENCH
_tm = import_module("3_train_mlp")
train, START = _tm.train, _tm.START

POS = sys.argv[1:] or ["qb", "rb", "wr", "te", "dst"]
SEEDS = [0, 1, 2, 3, 4]
N_SEARCH = 25
OUT = BENCH
OUT.mkdir(parents=True, exist_ok=True)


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


def gbm(Xtr, ytr, Xva, yva, obj, leaves, mcs, seed=0, n=None):
    p = dict(objective=obj, learning_rate=0.03, num_leaves=leaves, min_child_samples=mcs, subsample=0.8,
             subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0, random_state=seed, verbose=-1)
    if n is None:
        g = lgb.LGBMRegressor(n_estimators=3000, **p)
        g.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_metric="l1",
              callbacks=[lgb.early_stopping(150, verbose=False)])
        return g, g.best_iteration_
    return lgb.LGBMRegressor(n_estimators=n, **p).fit(Xtr, ytr), n


rows = []
for pos in POS:
    d = torch.load(PREPARED / f"{pos}.pt", weights_only=False)
    X = {s: d[s]["X"].numpy() for s in ("train", "val", "test")}
    y = {s: d[s]["y"].numpy() for s in ("train", "val", "test")}
    info = {s: d[s]["info"] for s in ("val", "test")}
    P = {}                                    # model name -> {"val": pred, "test": pred}
    cur = torch.load(MODELS / f"{pos}_mlp.pt", weights_only=False)["cfg"]

    # 1. current MLP config, 5 seeds (single-seed score = mean over seeds; ensemble = mean prediction)
    mp = mlp_preds(cur, d, SEEDS)
    P["MLP current (1 seed)"] = {s: mp[s] for s in mp}          # kept per seed, scored per seed below
    P["MLP current (5-seed avg)"] = {s: mp[s].mean(0) for s in mp}

    # 2. wider random search (25 configs incl. MSE loss / deeper nets), top 3 re-checked on 3 seeds
    rng = random.Random(1000 + ["qb", "rb", "wr", "te", "dst"].index(pos))
    trials = []
    for t in range(N_SEARCH):
        n_l, w = rng.choice([1, 2, 3]), rng.choice([32, 64, 128, 256, 512])
        c = {"layers": [max(w // 2 ** i, 16) for i in range(n_l)], "dropout": rng.uniform(0.05, 0.5),
             "lr": 10 ** rng.uniform(-4, -2.5), "weight_decay": 10 ** rng.uniform(-5, -2.5),
             "batch": rng.choice([64, 128, 256, 512]), "loss": rng.choice(["mse", "huber"]),
             "epochs": 200, "patience": 20}
        trials.append((train(c, d, seed=t)[1], c))
    top = sorted(trials, key=lambda z: z[0])[:3] + [(None, cur)]
    best_cfg, best_mae = cur, np.inf
    for _, c in top:
        v = np.mean([train(c, d, seed=s)[1] for s in (0, 1, 2)])
        if v < best_mae:
            best_cfg, best_mae = c, v
    if best_cfg is not cur:
        mp2 = mlp_preds(best_cfg, d, SEEDS)
        P["MLP re-tuned (5-seed avg)"] = {s: mp2[s].mean(0) for s in mp2}
    else:
        P["MLP re-tuned (5-seed avg)"] = P["MLP current (5-seed avg)"]
    print(f"{pos.upper()} MLP search best: {best_cfg}")

    # 3. random forest, grid on val
    best = (np.inf, None)
    for leaf, mf in itertools.product([5, 10, 20, 40], [0.2, 0.33, 0.5]):
        rf = RandomForestRegressor(300, min_samples_leaf=leaf, max_features=mf, n_jobs=-1, random_state=0)
        rf.fit(X["train"], y["train"])
        pv = rf.predict(X["val"])
        mae = np.abs(pv - y["val"]).mean()
        if mae < best[0]:
            best = (mae, rf, (leaf, mf))
    P["Random forest"] = {s: best[1].predict(X[s]) for s in ("val", "test")}
    rf_par = best[2]
    print(f"{pos.upper()} RF best leaf/max_features: {rf_par}")

    # 4. LightGBM, grid on val (objective, leaves, min child samples), 3-seed avg at the chosen settings
    best = (np.inf, None)
    for obj, leaves, mcs in itertools.product(["l2", "huber", "l1"], [7, 15, 31], [20, 50, 100]):
        g, n = gbm(X["train"], y["train"], X["val"], y["val"], obj, leaves, mcs)
        mae = np.abs(g.predict(X["val"]) - y["val"]).mean()
        if mae < best[0]:
            best = (mae, (obj, leaves, mcs, n))
    obj, leaves, mcs, n = best[1]
    gs = [gbm(X["train"], y["train"], None, None, obj, leaves, mcs, seed=s, n=n)[0] for s in (0, 1, 2)]
    P["LightGBM"] = {s: np.mean([g.predict(X[s]) for g in gs], 0) for s in ("val", "test")}
    print(f"{pos.upper()} GBM best: {best[1]}")

    # 5. blends of the MLP ensemble with the tree models (weights picked on val, 0.1 grid)
    nn_ = P["MLP re-tuned (5-seed avg)"]
    for name, parts in [("Blend MLP + RF", ["Random forest"]), ("Blend MLP + GBM", ["LightGBM"]),
                        ("Blend MLP + RF + GBM", ["Random forest", "LightGBM"])]:
        grid = [w for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=len(parts)) if sum(w) <= 1 + 1e-9]
        def mix(w, s):
            return (1 - sum(w)) * nn_[s] + sum(wi * P[p][s] for wi, p in zip(w, parts))
        w = min(grid, key=lambda w: np.abs(mix(w, "val") - y["val"]).mean())
        P[name] = {s: mix(w, s) for s in ("val", "test")}
        P[name]["w"] = f"MLP {1 - sum(w):.1f}, " + ", ".join(f"{p} {wi:.1f}" for p, wi in zip(parts, w))

    # 6. hybrid network: MLP gets the GBM's prediction as an extra input (out-of-fold on train, by season)
    seasons = d["train"]["info"].season.values
    oof = np.zeros(len(y["train"]))
    for ssn in np.unique(seasons):
        m = seasons == ssn
        oof[m] = gbm(X["train"][~m], y["train"][~m], None, None, obj, leaves, mcs, n=n)[0].predict(X["train"][m])
    full = gbm(X["train"], y["train"], None, None, obj, leaves, mcs, n=n)[0]
    gfeat = {"train": oof, "val": full.predict(X["val"]), "test": full.predict(X["test"])}
    mu, sd = oof.mean(), oof.std()
    dh = {s: {"X": torch.cat([d[s]["X"], torch.tensor((gfeat[s] - mu) / sd, dtype=torch.float32)[:, None]], 1),
              "y": d[s]["y"]} for s in ("train", "val", "test")}
    hp = mlp_preds(best_cfg, dh, SEEDS)
    P["Hybrid MLP (GBM output as input)"] = {s: hp[s].mean(0) for s in hp}

    # score everything
    for name, pr in P.items():
        for s in ("val", "test"):
            arr = pr[s]
            sc = pd.DataFrame([score(y[s], a, info[s]) for a in arr]).mean() if arr.ndim == 2 \
                else pd.Series(score(y[s], arr, info[s]))
            rows.append({"position": pos.upper(), "model": name, "split": s, **sc.round(4).to_dict(),
                         "note": pr.get("w", "")})
    np.savez(OUT / f"{pos}.npz", **{f"{k}|{s}": (v[s].mean(0) if v[s].ndim == 2 else v[s])
                                    for k, v in P.items() for s in ("val", "test")})
    torch.save({"mlp_cfg": best_cfg, "rf": rf_par, "gbm": (obj, leaves, mcs, n),
                "blend_w": {k: P[k]["w"] for k in P if k.startswith("Blend")}},
               OUT / f"{pos}_settings.pt")
    r = pd.DataFrame(rows)
    print(r[(r.position == pos.upper())].pivot(index="model", columns="split", values="MAE").round(3).to_string(), "\n")
    pd.DataFrame(rows).to_csv(RESULTS / f"benchmark_{'_'.join(POS)}.csv", index=False)
