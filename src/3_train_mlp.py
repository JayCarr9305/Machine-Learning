"""Step 3. The original neural network (MLP) for each position, plus the MLP and train() code later steps reuse.
Running it trains every position with the starting settings, then a 20-trial random search for QB, RB, TE and DST.
Writes results/models/{pos}_mlp.pt and models/summary.csv.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"   # Anaconda + PyTorch both ship OpenMP; avoids a kernel crash
from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from paths import PREPARED, MODELS, PREDS

POSITIONS = ["qb", "rb", "wr", "te", "dst"]
SEARCH = ["qb", "rb", "te", "dst"]
N_TRIALS = 20

(MODELS).mkdir(exist_ok=True)

START = {"layers": [128, 64], "dropout": 0.3, "lr": 3e-4, "weight_decay": 1e-4,
         "batch": 128, "loss": "huber", "epochs": 200, "patience": 15}


def start_cfg(pos):
    return {**START, "layers": [64, 32] if pos in ("qb", "dst") else START["layers"]}


class MLP(nn.Module):
    def __init__(self, n_in, layers, dropout):
        super().__init__()
        blocks, prev = [], n_in
        for h in layers:
            blocks += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        self.net = nn.Sequential(*blocks, nn.Linear(prev, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def metrics(y, p):
    y, p = y.numpy(), p.numpy()
    err = y - p
    return {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "R2": 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()}


def train(cfg, data, seed=0, verbose=False):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    Xtr, ytr = data["train"]["X"], data["train"]["y"]
    Xva, yva = data["val"]["X"], data["val"]["y"]
    model = MLP(Xtr.shape[1], cfg["layers"], cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5)
    loss_fn = {"mse": nn.MSELoss(), "l1": nn.L1Loss()}.get(cfg["loss"], nn.HuberLoss(delta=4.0))

    best, best_state, wait, hist = np.inf, None, 0, []
    for ep in range(cfg["epochs"]):
        model.train()
        idx = torch.randperm(len(Xtr))
        tl = 0
        for i in range(0, len(idx), cfg["batch"]):
            b = idx[i:i + cfg["batch"]]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[b]), ytr[b])
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
        model.eval()
        with torch.no_grad():
            val_mae = (model(Xva) - yva).abs().mean().item()
            train_mae = (model(Xtr) - ytr).abs().mean().item()
        sched.step(val_mae)
        hist.append((tl / len(Xtr), val_mae, train_mae))
        if verbose and ep % 10 == 0:
            print(f"epoch {ep:3d}  train loss {hist[-1][0]:.2f}  val MAE {val_mae:.3f}")
        if val_mae < best - 1e-4:
            best, best_state, wait = val_mae, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= cfg["patience"]:
                break
    model.load_state_dict(best_state)
    return model, best, hist


def sample_cfg():
    n = random.choice([1, 2, 3])
    width = random.choice([32, 64, 128, 256])
    return {"layers": [max(width // 2 ** i, 16) for i in range(n)],
            "dropout": random.uniform(0.1, 0.5),
            "lr": 10 ** random.uniform(-4, np.log10(3e-3)),
            "weight_decay": 10 ** random.uniform(-5, -3),
            "batch": random.choice([64, 128, 256]),
            "loss": random.choice(["mse", "huber"]),
            "epochs": 200, "patience": 15}


def run(pos, mode="single", n_trials=20, eval_test=False, plot=True):
    data = torch.load(PREPARED / f"{pos}.pt", weights_only=False)
    base = pd.read_csv(PREPARED / "baselines.csv")
    base = base[(base.position == pos.upper()) & (base.baseline == "season_avg")].set_index("split")
    print(f"\n=== {pos.upper()} ({mode}): {len(data['features'])} features, {len(data['train']['y']):,} training rows")
    print(f"Baseline (season avg) val MAE {base.loc['val', 'MAE']:.3f}  R2 {base.loc['val', 'R2']:.3f}")

    cfg = start_cfg(pos)
    if mode == "search":
        random.seed(42)
        rows = []
        for t in range(n_trials):
            c = sample_cfg()
            _, val_mae, _ = train(c, data, seed=t)
            rows.append({**c, "layers": str(c["layers"]), "val_MAE": round(val_mae, 3)})
            print(f"trial {t + 1:2d}/{n_trials}  val MAE {val_mae:.3f}  {c['layers']}  drop {c['dropout']:.2f}  "
                  f"lr {c['lr']:.1e}  wd {c['weight_decay']:.1e}  batch {c['batch']}  {c['loss']}")
        res = pd.DataFrame(rows).sort_values("val_MAE")
        res.to_csv(MODELS / f"{pos}_search.csv", index=False)
        best = res.iloc[0]
        cfg = {**START, "layers": eval(best["layers"]), "dropout": float(best["dropout"]), "lr": float(best["lr"]),
               "weight_decay": float(best["weight_decay"]), "batch": int(best["batch"]), "loss": best["loss"]}
        print(f"Best config: {cfg}")

    model, _, hist = train(cfg, data, verbose=(mode == "single"))
    model.eval()
    with torch.no_grad():
        val = metrics(data["val"]["y"], model(data["val"]["X"]))
    print(f"MLP val       MAE {val['MAE']:.3f}  RMSE {val['RMSE']:.3f}  R2 {val['R2']:.3f}")
    print(f"Baseline val  MAE {base.loc['val', 'MAE']:.3f}  RMSE {base.loc['val', 'RMSE']:.3f}  R2 {base.loc['val', 'R2']:.3f}")
    result = {"position": pos.upper(), "mode": mode, "base_MAE": base.loc["val", "MAE"], "base_R2": base.loc["val", "R2"],
              "MAE": round(val["MAE"], 3), "RMSE": round(val["RMSE"], 3), "R2": round(val["R2"], 3), "cfg": str(cfg)}
    if eval_test:
        with torch.no_grad():
            test = metrics(data["test"]["y"], model(data["test"]["X"]))
        print(f"MLP test      MAE {test['MAE']:.3f}  RMSE {test['RMSE']:.3f}  R2 {test['R2']:.3f}")
        result.update({f"test_{k}": round(v, 3) for k, v in test.items()})

    torch.save({"state_dict": model.state_dict(), "cfg": cfg, "features": data["features"]},
               MODELS / f"{pos}_mlp.pt")

    (PREDS).mkdir(exist_ok=True)
    frames = []
    for split in ["val", "live"] + (["test"] if eval_test else []):
        with torch.no_grad():
            pred = model(data[split]["X"]).numpy()
        df = data[split]["info"].rename(columns={"player_display_name": "player", "opponent_team": "opponent",
                                                  "opp": "opponent"})
        df = df.drop(columns=["player_id", "game_id"], errors="ignore")
        df.insert(0, "split", split)
        df["actual_dk_pts"] = data[split]["y"].numpy().round(2)
        df["predicted_dk_pts"] = pred.round(2)
        df["error"] = (df.actual_dk_pts - df.predicted_dk_pts).round(2)
        frames.append(df)
    out = pd.concat(frames).sort_values(["season", "week", "predicted_dk_pts"], ascending=[True, True, False])
    out.to_csv(PREDS / f"{pos}_predictions.csv", index=False)
    print(f"Saved predictions/{pos}_predictions.csv ({len(out):,} rows)")

    if plot:
        h = np.array(hist)
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        ax[0].plot(h[:, 0]); ax[0].set(title="Training loss", xlabel="Epoch", ylabel=cfg["loss"].upper())
        ax[1].plot(h[:, 1], label="MLP")
        ax[1].axhline(base.loc["val", "MAE"], color="gray", ls="--", label="Season-avg baseline")
        ax[1].set(title="Validation MAE (2024)", xlabel="Epoch", ylabel="MAE (DK points)"); ax[1].legend()
        fig.suptitle(f"{pos.upper()} MLP training"); fig.tight_layout(); plt.show()
    return result


if __name__ == "__main__":
    rows = [run(p, "single", plot=False) for p in POSITIONS]
    rows += [run(p, "search", N_TRIALS, plot=False) for p in SEARCH]
    summary = pd.DataFrame(rows)
    summary.to_csv(MODELS / "summary.csv", index=False)
    print(summary[["position", "mode", "base_MAE", "MAE", "base_R2", "R2"]].to_string(index=False))
