"""Step 7. Summary of the model benchmark (also draws fig11, error drop vs baseline): baseline vs original MLP vs tree models vs final MLP + LightGBM blend.
Reads results/benchmark_*.csv, benchmark_round2.csv, final_metrics.csv. Writes results/model_comparison.csv and
results/figures/fig8_model_comparison.png and fig11_error_reduction.png."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from paths import PREPARED, RESULTS, FIGS

POS = ["QB", "RB", "WR", "TE", "DST"]
r = pd.concat([pd.read_csv(RESULTS / f"benchmark_{p.lower()}.csv") for p in POS] +
              [pd.read_csv(RESULTS / "benchmark_round2.csv")])
r = r[r.split.isin(["val", "test"])].drop_duplicates(["position", "model", "split"], keep="last")
base = pd.read_csv(PREPARED / "baselines.csv")
base = base[base.baseline == "season_avg"].assign(model="Season-average baseline")
fin = pd.read_csv(RESULTS / "final_metrics.csv").assign(model="Final: MLP + LightGBM blend")
names = {"MLP current (1 seed)": "Original MLP", "Random forest": "Random forest", "LightGBM": "LightGBM",
         "Hybrid MLP (GBM output as input)": "Hybrid MLP (GBM output as input)",
         "MLP L1 loss (5-seed avg)": "MLP, L1 loss, 5 seeds"}
r = r[r.model.isin(names)].assign(model=lambda x: x.model.map(names))
cols = ["position", "model", "split", "MAE", "RMSE", "R2"]
t = pd.concat([base[cols], r[cols + ["rank_corr"]], fin[cols]], ignore_index=True)
order = ["Season-average baseline", "Original MLP", "Random forest", "LightGBM", "Hybrid MLP (GBM output as input)",
         "MLP, L1 loss, 5 seeds", "Final: MLP + LightGBM blend"]
t["model"] = pd.Categorical(t.model, order)
t = t.sort_values(["position", "split", "model"])
t.round(3).to_csv(RESULTS / "model_comparison.csv", index=False)
print(t[t.split == "test"].pivot(index="model", columns="position", values="MAE")[POS].round(3).to_string())

show = ["Season-average baseline", "Original MLP", "Random forest", "LightGBM", "Final: MLP + LightGBM blend"]
colors = ["#9a9994", "#eb6834", "#1baf7a", "#eda100", "#2a78d6"]
tt = t[(t.split == "test") & t.model.isin(show)]
fig, axes = plt.subplots(1, 5, figsize=(17, 4.2))
for ax, p in zip(axes, POS):
    s = tt[tt.position == p].set_index("model").reindex(show)
    bars = ax.bar(range(len(show)), s.MAE, color=colors)
    ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    lo = s.MAE.min()
    ax.set_ylim(lo * 0.9, s.MAE.max() * 1.03)
    ax.set_xticks([]); ax.set_title(p, fontweight="bold")
    ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e4e3df", lw=0.6)
axes[0].set_ylabel("2025 test MAE (DK points)")
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in colors], show, loc="lower center", ncol=5, frameon=False)
fig.suptitle("Model comparison on the 2025 test season (lower is better)", fontweight="bold")
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.savefig(FIGS / "fig8_model_comparison.png", dpi=150); plt.show()

# Figure 11: error drop vs the baseline for the neural net alone and the final blend (2025 test)
tt = t[t.split == "test"].pivot(index="model", columns="position", values="MAE")[POS]
bm, nm, mm = (tt.loc[k].values for k in ["Season-average baseline", "Original MLP", "Final: MLP + LightGBM blend"])
x, w = np.arange(len(POS)), 0.27
fig, ax = plt.subplots(figsize=(11, 5))
for off, v, c, lab in [(-w, bm, "#9a9994", "Season-average baseline"), (0, nm, "#eb6834", "Neural net only"),
                       (w, mm, "#2a78d6", "Model (neural net + LightGBM)")]:
    bars = ax.bar(x + off, v, w, color=c, label=lab)
    ax.bar_label(bars, fmt="%.2f", fontsize=9, color="#52514e", padding=3)
for i in range(len(POS)):
    ax.text(x[i], bm[i] + 0.75, f"NN −{(1 - nm[i] / bm[i]) * 100:.0f}%   Blend −{(1 - mm[i] / bm[i]) * 100:.0f}%",
            ha="center", fontsize=10.5, fontweight="bold", color="#1E6B3A")
ax.set_xticks(x, POS, fontsize=12); ax.set_ylabel("Mean absolute error (DK points)"); ax.set_ylim(0, max(bm) + 1.7)
ax.set_title("Prediction Error vs. Baseline (2025 Test Season)", fontsize=14)
ax.legend(frameon=False, loc="upper right"); ax.grid(axis="y", color="#e4e3df", lw=0.6); ax.set_axisbelow(True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(FIGS / "fig11_error_reduction.png", dpi=200); plt.show()
