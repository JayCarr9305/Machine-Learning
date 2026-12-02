"""Step 6. Build the final model for each position from the benchmark winner (results/bench_preds/{pos}_settings.pt).

For each position:
  1. Train the chosen components on 2018-2023 only and write honest 2024 (val) / 2025 (test) predictions.
  2. Refit the same components on 2018-2025 (fixed epoch / tree counts from step 1) for live use.
  3. Save results/models/final/{pos}.pkl and results/predictions/{pos}_predictions.csv (val, test, live).
predict(bundle, X) is what 11_weekly.py uses.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import importlib.util, subprocess, sys
if importlib.util.find_spec("lightgbm") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "lightgbm"])
import pickle, random
from importlib import import_module
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from paths import PREPARED, RESULTS, MODELS, PREDS, BENCH

SEEDS = [0, 1, 2, 3, 4]

# benchmark winner per position (lowest 2024 validation MAE): blend weights and the MLP's training loss
CHOICE = {
    "qb": {"weights": {"mlp": 0.1, "gbm": 0.9}, "mlp_loss": "l1"},
    "rb": {"weights": {"mlp": 0.3, "gbm": 0.7}, "mlp_loss": "l1"},
    "wr": {"weights": {"mlp": 0.5, "gbm": 0.5}, "mlp_loss": "l1"},
    "te": {"weights": {"mlp": 0.6, "gbm": 0.4}, "mlp_loss": "l1"},
    "dst": {"weights": {"mlp": 0.7, "gbm": 0.3}, "mlp_loss": "huber"},
}


def load_bundle(pos):
    with open(MODELS / "final" / f"{pos}.pkl", "rb") as f:
        return pickle.load(f)


def predict(bundle, X):
    X = np.asarray(X, dtype=np.float32)
    out = np.zeros(len(X))
    for comp, w in bundle["weights"].items():
        if comp == "mlp":
            MLP = import_module("3_train_mlp").MLP
            ps = []
            for sd in bundle["mlp_states"]:
                m = MLP(X.shape[1], bundle["mlp_cfg"]["layers"], bundle["mlp_cfg"]["dropout"])
                m.load_state_dict(sd); m.eval()
                with torch.no_grad():
                    ps.append(m(torch.from_numpy(X)).numpy())
            p = np.mean(ps, 0)
        elif comp == "gbm":
            import lightgbm as lgb
            p = np.mean([lgb.Booster(model_str=g).predict(X) for g in bundle["gbm"]], 0)
        elif comp == "rf":
            p = bundle["rf"].predict(X)
        out += w * p
    return out


def fit_mlp(cfg, X, y, epochs, seed, Xva=None, yva=None):
    """Train with early stopping on (Xva, yva) if given (returns best epoch), else for a fixed number of epochs."""
    MLP = import_module("3_train_mlp").MLP
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    m = MLP(X.shape[1], cfg["layers"], cfg["dropout"])
    opt = torch.optim.AdamW(m.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    loss_fn = {"mse": nn.MSELoss(), "l1": nn.L1Loss()}.get(cfg["loss"], nn.HuberLoss(delta=4.0))
    best, best_state, best_ep, wait = np.inf, None, 0, 0
    for ep in range(epochs):
        m.train()
        idx = torch.randperm(len(X))
        for i in range(0, len(idx), cfg["batch"]):
            b = idx[i:i + cfg["batch"]]
            opt.zero_grad(); loss_fn(m(X[b]), y[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad():
            mon = (m(Xva) - yva).abs().mean().item() if Xva is not None else (m(X) - y).abs().mean().item()
        sched.step(mon)
        if Xva is not None:
            if mon < best - 1e-4:
                best, best_state, best_ep, wait = mon, {k: v.clone() for k, v in m.state_dict().items()}, ep + 1, 0
            else:
                wait += 1
                if wait >= cfg["patience"]:
                    break
    if best_state is not None:
        m.load_state_dict(best_state)
    return m.state_dict(), best_ep


def fit(pos, d, splits, Xva=None, yva=None, fixed=None):
    """Fit all chosen components on the given splits. fixed = epoch/tree counts from the validation run."""
    import lightgbm as lgb
    from sklearn.ensemble import RandomForestRegressor
    st = torch.load(BENCH / f"{pos}_settings.pt", weights_only=False)
    X = torch.cat([d[s]["X"] for s in splits]); y = torch.cat([d[s]["y"] for s in splits])
    w = CHOICE[pos]["weights"]
    cfg = {**st["mlp_cfg"], "loss": CHOICE[pos]["mlp_loss"]}
    b = {"weights": w, "features": d["features"], "mlp_cfg": cfg, "trained_on": splits}
    scale = len(y) / len(d["train"]["y"])
    if "mlp" in w:
        states, eps = [], []
        for i, s in enumerate(SEEDS):
            if fixed is None:
                sd, ep = fit_mlp(cfg, X, y, cfg["epochs"], s, Xva, yva)
            else:
                sd, ep = fit_mlp(cfg, X, y, fixed["mlp_epochs"][i], s)
            states.append(sd); eps.append(ep)
        b["mlp_states"], b["mlp_epochs"] = states, eps
    if "gbm" in w:
        obj, leaves, mcs, n = st["gbm"]
        n = n if fixed is None else int(round(n * scale ** 0.5))
        b["gbm"] = [lgb.LGBMRegressor(objective=obj, learning_rate=0.03, num_leaves=leaves, min_child_samples=mcs,
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                                      n_estimators=n, random_state=s, verbose=-1).fit(X.numpy(), y.numpy())
                    .booster_.model_to_string() for s in (0, 1, 2)]       # saved as text: portable across versions
    if "rf" in w:
        leaf, mf = st["rf"]
        b["rf"] = RandomForestRegressor(300, min_samples_leaf=leaf, max_features=mf, n_jobs=-1, random_state=0) \
            .fit(X.numpy(), y.numpy())
    return b


def table(d, split, pred):
    t = d[split]["info"].rename(columns={"player_display_name": "player", "opponent_team": "opponent", "opp": "opponent"})
    t = t.drop(columns=["player_id", "game_id"], errors="ignore")
    t.insert(0, "split", split)
    t["actual_dk_pts"] = d[split]["y"].numpy().round(2)
    t["predicted_dk_pts"] = pred.round(2)
    t["error"] = (t.actual_dk_pts - t.predicted_dk_pts).round(2)
    return t


if __name__ == "__main__":
    (MODELS / "final").mkdir(parents=True, exist_ok=True)
    rows = []
    for pos in CHOICE:
        d = torch.load(PREPARED / f"{pos}.pt", weights_only=False)
        honest = fit(pos, d, ["train"], d["val"]["X"], d["val"]["y"])
        frames = []
        for s in ("val", "test"):
            p = predict(honest, d[s]["X"].numpy())
            frames.append(table(d, s, p))
            y = d[s]["y"].numpy(); e = y - p
            rows.append({"position": pos.upper(), "split": s, "model": " + ".join(f"{k} {v}" for k, v in CHOICE[pos]["weights"].items()),
                         "MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
                         "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()})
        prod = fit(pos, d, ["train", "val", "test"], fixed={"mlp_epochs": honest.get("mlp_epochs")})
        with open(MODELS / "final" / f"{pos}.pkl", "wb") as f:
            pickle.dump(prod, f)
        frames.append(table(d, "live", predict(prod, d["live"]["X"].numpy())))
        pd.concat(frames).sort_values(["season", "week", "predicted_dk_pts"], ascending=[True, True, False]) \
            .to_csv(PREDS / f"{pos}_predictions.csv", index=False)
        print(f"{pos.upper()} done: {CHOICE[pos]}  MLP epochs {honest.get('mlp_epochs')}")
    r = pd.DataFrame(rows).round(3)
    r.to_csv(RESULTS / "final_metrics.csv", index=False)
    print(r.to_string(index=False))
