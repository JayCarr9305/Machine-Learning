"""Preliminary-results analysis of the ORIGINAL neural networks (results/models/{pos}_mlp.pt): train/val/test metrics, learning curves, results figures,
permutation feature importance. Retrains each model from its saved config (seed 0,
deterministic) to recover its learning curve. Writes results/ and results/figures/."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so src/ modules import
from importlib import import_module
from paths import PREPARED, RESULTS, MODELS, PREDS, FIGS
_tm = import_module("3_train_mlp")
train, metrics = _tm.train, _tm.metrics

POS = ["qb", "rb", "wr", "te", "dst"]
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
GREY, INK, INK2, GRID, SURF = "#9a9994", "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.titleweight": "bold", "figure.facecolor": SURF, "axes.facecolor": SURF})
FIG, RES = FIGS, RESULTS
FIG.mkdir(exist_ok=True); RES.mkdir(exist_ok=True)
base = pd.read_csv(PREPARED / "baselines.csv")
base = base[base.baseline == "season_avg"]

models, data, hists, rows = {}, {}, {}, []
for p in POS:
    d = torch.load(PREPARED / f"{p}.pt", weights_only=False)
    cfg = torch.load(MODELS / f"{p}_mlp.pt", weights_only=False)["cfg"]
    model, _, hist = train(cfg, d, seed=0)
    model.eval()
    models[p], data[p], hists[p] = model, d, np.array(hist)
    for s in ["train", "val", "test"]:
        with torch.no_grad():
            m = metrics(d[s]["y"], model(d[s]["X"]))
        b = base[(base.position == p.upper()) & (base.split == s)]
        rows.append({"position": p.upper(), "split": s, "n": len(d[s]["y"]),
                     "MAE": m["MAE"], "RMSE": m["RMSE"], "R2": m["R2"],
                     "base_MAE": b.MAE.iloc[0] if len(b) else np.nan, "base_R2": b.R2.iloc[0] if len(b) else np.nan})
    print(f"{p.upper()} done ({len(hist)} epochs)")

res = pd.DataFrame(rows).round(3)
res.to_csv(RES / "metrics.csv", index=False)
print("\n", res.to_string(index=False))

# Figure 1: learning curves
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5)); axes[1, 2].axis("off")
for ax, p in zip(axes.flat, POS):
    h = hists[p]; best = int(np.argmin(h[:, 1]))
    ax.plot(h[:, 2], color=CAT[0], lw=2, label="Training MAE")
    ax.plot(h[:, 1], color=CAT[1], lw=2, label="Validation MAE (2024)")
    ax.axhline(base[(base.position == p.upper()) & (base.split == "val")].MAE.iloc[0], color=GREY, ls="--", lw=1,
               label="Season-avg baseline (val)")
    ax.axvline(best, color=INK2, ls=":", lw=1)
    ax.annotate(f"best epoch {best}", (best, 0.02), xycoords=("data", "axes fraction"), xytext=(4, 0), textcoords="offset points", fontsize=9, color=INK2)
    ax.set(title=p.upper(), xlabel="Epoch", ylabel="MAE (DK points)"); ax.grid(color=GRID, lw=0.6)
axes[0, 0].legend(frameon=False, fontsize=9, loc="center right")
fig.suptitle("Learning curves: training vs validation MAE by position", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "fig1_learning_curves.png", dpi=150); plt.show()

# Figure 2: MLP vs baseline MAE on test
t = res[res.split == "test"]
x = np.arange(len(POS)); w = 0.38
fig, ax = plt.subplots(figsize=(8, 4.5))
b1 = ax.bar(x - w / 2, t.base_MAE, w, color=GREY, label="Season-average baseline")
b2 = ax.bar(x + w / 2, t.MAE, w, color=CAT[0], label="Neural network (MLP)")
for bars in (b1, b2):
    ax.bar_label(bars, fmt="%.2f", fontsize=9, color=INK2, padding=2)
ax.set_xticks(x, t.position); ax.set(ylabel="MAE (DK points)", title="Test-season (2025) MAE: neural network vs baseline")
ax.legend(frameon=False); ax.grid(axis="y", color=GRID, lw=0.6)
fig.tight_layout(); fig.savefig(FIG / "fig2_mae_vs_baseline.png", dpi=150); plt.show()

# Figure 3: predicted vs actual on test
fig, axes = plt.subplots(2, 3, figsize=(15, 9.5)); axes[1, 2].axis("off")
for ax, p in zip(axes.flat, POS):
    with torch.no_grad():
        pr = models[p](data[p]["test"]["X"]).numpy()
    y = data[p]["test"]["y"].numpy()
    lim = (min(y.min(), pr.min()) - 1, max(y.max(), pr.max()) + 1)
    ax.scatter(pr, y, s=6, alpha=0.35, color=CAT[0], lw=0)
    ax.plot(lim, lim, color=INK2, lw=1, ls="--")
    r2 = res[(res.position == p.upper()) & (res.split == "test")].R2.iloc[0]
    ax.set(title=f"{p.upper()} (R² = {r2:.2f})", xlabel="Predicted DK points", ylabel="Actual DK points", xlim=lim, ylim=lim)
    ax.grid(color=GRID, lw=0.6)
fig.suptitle("Predicted vs actual DraftKings points, 2025 test season\n(dashed line = perfect prediction)", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "fig3_pred_vs_actual.png", dpi=150); plt.show()

# Figure 4: mean error by actual-score range
bins = [-np.inf, 0.5, 5, 10, 15, 20, 30, np.inf]
labels = ["0", "0.5–5", "5–10", "10–15", "15–20", "20–30", "30+"]
fig, ax = plt.subplots(figsize=(9, 4.5))
err_rows = []
for p, c in zip(POS, CAT):
    with torch.no_grad():
        pr = models[p](data[p]["test"]["X"]).numpy()
    y = data[p]["test"]["y"].numpy()
    g = pd.DataFrame({"b": pd.cut(y, bins, labels=labels), "e": y - pr}).groupby("b", observed=False).e.agg(["mean", "size"])
    g = g[g["size"] >= 10]
    ax.plot(g.index.astype(str), g["mean"], marker="o", lw=2, color=c, label=p.upper())
    err_rows += [{"position": p.upper(), "actual_range": k, "mean_error": round(v["mean"], 2),
                  "n": int(v["size"])} for k, v in g.iterrows()]
ax.axhline(0, color=INK2, lw=1)
ax.set(xlabel="Actual DK points scored", ylabel="Mean error (actual − predicted)",
       title="Prediction bias by actual score range, 2025 test season")
ax.legend(frameon=False, ncol=5); ax.grid(axis="y", color=GRID, lw=0.6)
fig.tight_layout(); fig.savefig(FIG / "fig4_error_by_score.png", dpi=150); plt.show()
pd.DataFrame(err_rows).to_csv(RES / "error_by_score.csv", index=False)

# Figure 5: grouped permutation importance on validation set
# Related columns are shuffled together (last-3 + season avg + missing flag of a stat; roof + temp + wind;
# injury one-hots) so correlated inputs don't produce out-of-range combinations.
def group_of(f):
    if f.startswith("roof=") or f in ("temp", "wind"):
        return "weather / roof"
    if f.startswith("report_status="):
        return "injury status"
    if f.startswith("practice_status="):
        return "practice status"
    for suf in ("_l3_missing", "_l3", "_szn"):
        if f.endswith(suf):
            return f[: -len(suf)]
    return f

rng = np.random.default_rng(0)
fig, axes = plt.subplots(2, 3, figsize=(17, 9.5)); axes[1, 2].axis("off")
imp_rows = []
for ax, p in zip(axes.flat, POS):
    X, y = data[p]["val"]["X"], data[p]["val"]["y"]
    groups = {}
    for j, f in enumerate(data[p]["features"]):
        groups.setdefault(group_of(f), []).append(j)
    with torch.no_grad():
        base_mae = (models[p](X) - y).abs().mean().item()
        imp = []
        for g, cols in groups.items():
            inc = []
            for _ in range(5):
                Xp = X.clone(); perm = rng.permutation(len(X))
                Xp[:, cols] = X[perm][:, cols]
                inc.append((models[p](Xp) - y).abs().mean().item() - base_mae)
            imp.append((g, float(np.mean(inc))))
    top = sorted(imp, key=lambda z: z[1], reverse=True)[:10]
    imp_rows += [{"position": p.upper(), "feature_group": g, "mae_increase": round(v, 4)} for g, v in imp]
    ax.barh([g for g, _ in top][::-1], [v for _, v in top][::-1], color=CAT[0])
    ax.set(title=p.upper(), xlabel="Increase in val MAE when shuffled (DK pts)"); ax.tick_params(axis="y", labelsize=9)
    ax.grid(axis="x", color=GRID, lw=0.6)
fig.suptitle("Permutation feature importance: top 10 feature groups per position (2024 validation)", fontweight="bold")
fig.tight_layout(); fig.savefig(FIG / "fig5_feature_importance.png", dpi=150); plt.show()
pd.DataFrame(imp_rows).sort_values(["position", "mae_increase"], ascending=[True, False]).to_csv(RES / "feature_importance.csv", index=False)
print("\nSaved results/ and figures/")
