"""Backward feature elimination by feature group.

1. Rank feature groups by permutation importance on the TRAINING set (saved model).
2. Retrain keeping only the top-k groups for several k (3 seeds each), score on 2024 validation.
3. Keep the smallest k within TOL of the best validation MAE.
Writes results/feature_selection.csv, results/models/{pos}_features.json, results/models/{pos}_mlp_selected.pt,
results/figures/fig6_feature_selection.png. The 2025 test season is not touched.
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import json
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so src/ modules import
from importlib import import_module
from paths import PREPARED, RESULTS, MODELS, FIGS
_tm = import_module("3_train_mlp")
MLP, train = _tm.MLP, _tm.train

POS = ["qb", "rb", "wr", "te", "dst"]
KS = [3, 5, 8, 10, 15, 20]
SEEDS = [0, 1, 2]
TOL = 0.01          # DK points of val MAE we'll give up for a smaller model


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


def subset(data, cols):
    return {s: {"X": data[s]["X"][:, cols], "y": data[s]["y"]} for s in ("train", "val")}


def group_importance(model, X, y, groups, rng, repeats=3):
    with torch.no_grad():
        base = (model(X) - y).abs().mean().item()
        out = {}
        for g, cols in groups.items():
            inc = []
            for _ in range(repeats):
                Xp = X.clone()
                Xp[:, cols] = X[rng.permutation(len(X))][:, cols]
                inc.append((model(Xp) - y).abs().mean().item() - base)
            out[g] = float(np.mean(inc))
    return out


rows, chosen = [], {}
rng = np.random.default_rng(0)
for p in POS:
    data = torch.load(PREPARED / f"{p}.pt", weights_only=False)
    saved = torch.load(MODELS / f"{p}_mlp.pt", weights_only=False)
    cfg, feats = saved["cfg"], data["features"]
    model = MLP(len(feats), cfg["layers"], cfg["dropout"])
    model.load_state_dict(saved["state_dict"]); model.eval()

    groups = {}
    for j, f in enumerate(feats):
        groups.setdefault(group_of(f), []).append(j)
    Xtr, ytr = data["train"]["X"], data["train"]["y"]
    idx = rng.choice(len(Xtr), min(5000, len(Xtr)), replace=False)
    imp = group_importance(model, Xtr[idx], ytr[idx], groups, rng)
    ranked = sorted(imp, key=imp.get, reverse=True)
    print(f"\n=== {p.upper()}: {len(feats)} features in {len(groups)} groups")

    for k in [k for k in KS if k < len(groups)] + [len(groups)]:
        cols = sorted(j for g in ranked[:k] for j in groups[g])
        maes = [train(cfg, subset(data, cols), seed=s)[1] for s in SEEDS]
        rows.append({"position": p.upper(), "groups_kept": k, "features_kept": len(cols),
                     "val_MAE": round(float(np.mean(maes)), 4), "val_MAE_sd": round(float(np.std(maes)), 4)})
        print(f"top {k:2d} groups ({len(cols):2d} features)  val MAE {np.mean(maes):.3f} ± {np.std(maes):.3f}")

    r = pd.DataFrame([x for x in rows if x["position"] == p.upper()])
    best = r.val_MAE.min()
    k = int(r[r.val_MAE <= best + TOL].groups_kept.min())
    keep_groups = ranked[:k]
    cols = sorted(j for g in keep_groups for j in groups[g])
    final, val_mae, _ = train(cfg, subset(data, cols), seed=0)
    torch.save({"state_dict": final.state_dict(), "cfg": cfg, "features": [feats[j] for j in cols], "cols": cols},
               MODELS / f"{p}_mlp_selected.pt")
    chosen[p] = {"groups": keep_groups, "features": [feats[j] for j in cols], "cols": cols,
                 "importance": {g: round(imp[g], 4) for g in ranked}}
    json.dump(chosen[p], open(MODELS / f"{p}_features.json", "w"), indent=1)
    print(f"Selected top {k} groups ({len(cols)} of {len(feats)} features): {keep_groups}")

res = pd.DataFrame(rows)
(RESULTS).mkdir(exist_ok=True)
res.to_csv(RESULTS / "feature_selection.csv", index=False)

summary = []
for p in POS:
    r = res[res.position == p.upper()]
    full, k = r.iloc[-1], len(chosen[p]["groups"])
    sel = r[r.groups_kept == k].iloc[0]
    summary.append({"position": p.upper(), "features_all": int(full.features_kept), "features_kept": int(sel.features_kept),
                    "groups_kept": k, "val_MAE_all": full.val_MAE, "val_MAE_selected": sel.val_MAE,
                    "change": round(sel.val_MAE - full.val_MAE, 4)})
summary = pd.DataFrame(summary)
summary.to_csv(RESULTS / "feature_selection_summary.csv", index=False)
print("\n=== Summary (val MAE averaged over 3 seeds) ===")
print(summary.to_string(index=False))

CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
fig, axes = plt.subplots(2, 3, figsize=(15, 8.5)); axes[1, 2].axis("off")
for ax, p, c in zip(axes.flat, POS, CAT):
    r = res[res.position == p.upper()]
    ax.errorbar(r.features_kept, r.val_MAE, yerr=r.val_MAE_sd, color=c, marker="o", lw=2, capsize=3)
    sel = summary[summary.position == p.upper()].iloc[0]
    ax.scatter([sel.features_kept], [sel.val_MAE_selected], s=160, facecolors="none", edgecolors="#0b0b0b", lw=1.5,
               zorder=3, label="selected")
    ax.set(title=p.upper(), xlabel="Number of features kept", ylabel="Validation MAE (DK points)")
    ax.grid(color="#e4e3df", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
axes[0, 0].legend(frameon=False)
fig.suptitle("Feature elimination: validation MAE vs number of features kept (mean ± sd over 3 seeds)",
             fontweight="bold")
fig.tight_layout()
(FIGS).mkdir(exist_ok=True)
fig.savefig(FIGS / "fig6_feature_selection.png", dpi=150)
plt.show()
