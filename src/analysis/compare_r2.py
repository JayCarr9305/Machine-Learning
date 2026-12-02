"""R² between predicted and actual DK points: full-feature vs feature-selected models.
Reports R² (coefficient of determination) and r² (squared Pearson correlation) on
validation (2024) and test (2025). Writes results/r2_comparison.csv and results/figures/fig7_r2_selected.png."""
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
from paths import PREPARED, RESULTS, MODELS, FIGS
MLP = import_module("3_train_mlp").MLP

POS = ["qb", "rb", "wr", "te", "dst"]


def load(path, n_in):
    s = torch.load(path, weights_only=False)
    m = MLP(n_in, s["cfg"]["layers"], s["cfg"]["dropout"])
    m.load_state_dict(s["state_dict"]); m.eval()
    return m, s.get("cols")


rows, preds = [], {}
for p in POS:
    d = torch.load(PREPARED / f"{p}.pt", weights_only=False)
    sel_path = MODELS / f"{p}_mlp_selected.pt"
    cols = torch.load(sel_path, weights_only=False)["cols"]
    full, _ = load(MODELS / f"{p}_mlp.pt", len(d["features"]))
    sel, _ = load(sel_path, len(cols))
    for split in ["val", "test"]:
        X, y = d[split]["X"], d[split]["y"].numpy()
        with torch.no_grad():
            for name, m, Xin in [("all features", full, X), ("selected", sel, X[:, cols])]:
                pr = m(Xin).numpy()
                R2 = 1 - ((y - pr) ** 2).sum() / ((y - y.mean()) ** 2).sum()
                r2 = np.corrcoef(y, pr)[0, 1] ** 2
                rows.append({"position": p.upper(), "split": split, "model": name, "features": Xin.shape[1],
                             "R2": round(R2, 3), "r2_corr": round(r2, 3), "MAE": round(np.abs(y - pr).mean(), 3)})
                if split == "test" and name == "selected":
                    preds[p] = (pr, y, R2)

res = pd.DataFrame(rows)
res.to_csv(RESULTS / "r2_comparison.csv", index=False)
wide = res.pivot_table(index=["position", "split"], columns="model", values=["R2", "r2_corr", "MAE"]).round(3)
print(wide.reindex(["QB", "RB", "WR", "TE", "DST"], level=0).to_string())

fig, axes = plt.subplots(2, 3, figsize=(15, 9.5)); axes[1, 2].axis("off")
for ax, p in zip(axes.flat, POS):
    pr, y, R2 = preds[p]
    lim = (min(y.min(), pr.min()) - 1, max(y.max(), pr.max()) + 1)
    ax.scatter(pr, y, s=6, alpha=0.35, color="#2a78d6", lw=0)
    ax.plot(lim, lim, color="#52514e", lw=1, ls="--")
    ax.set(title=f"{p.upper()} (R² = {R2:.2f})", xlabel="Predicted DK points", ylabel="Actual DK points", xlim=lim, ylim=lim)
    ax.grid(color="#e4e3df", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
fig.suptitle("Feature-selected models: predicted vs actual DK points, 2025 test season\n(dashed line = perfect prediction)",
             fontweight="bold")
fig.tight_layout(); fig.savefig(FIGS / "fig7_r2_selected.png", dpi=150); plt.show()
