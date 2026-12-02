"""Step 9. Walk-forward backtest with REAL DraftKings salaries (RotoGuru, 2018-2021; run 8_fetch_salaries.py first).

RotoGuru's DraftKings history stops at 2021, which our final models trained on, so each test season gets
models that never saw it:
  test 2020: train 2018, tune 2019        test 2021: train 2018-2019, tune 2020
Each fold refits the same MLP + LightGBM blend (settings from the benchmark), early-stops and picks the blend
weight on its tuning season, then builds one lineup per week (full Thu-Mon slate, $50K cap) from
  - model projections, - season-average baseline, - perfect hindsight.
Writes results/backtest_real.csv and results/figures/fig10_backtest_real.png.
"""
import os, re, unicodedata
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from importlib import import_module
from paths import DATA, PREPARED, RESULTS, FIGS, BENCH
opt = import_module("10_optimizer")
_fm = import_module("6_final_models")
fit_mlp, CHOICE = _fm.fit_mlp, _fm.CHOICE
MLP = import_module("3_train_mlp").MLP

FOLDS = {2020: ([2018], 2019), 2021: ([2018, 2019], 2020)}
POS = ["qb", "rb", "wr", "te", "dst"]
def norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'\-,]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def season_avg(pos):
    """Season-to-date average before each game (same definition as the baseline)."""
    d = pd.read_csv(DATA / f"{pos}_weeks.csv", low_memory=False)
    key = "team" if pos == "dst" else "player_id"
    d = d.sort_values([key, "season", "week"])
    d["base"] = d.groupby([key, "season"]).dk_points.transform(lambda s: s.shift(1).expanding().mean()) \
                 .fillna(d.groupby(key).dk_points.shift(1))
    return d


RG_TEAM = {"gnb": "GB", "kan": "KC", "lar": "LA", "lvr": "LV", "oak": "LV", "nor": "NO", "nwe": "NE", "sfo": "SF",
           "tam": "TB", "jac": "JAX", "was": "WAS"}


def fold_predictions(pos, train_yrs, tune_yr, test_yr):
    """Fit the blend on train_yrs, tune on tune_yr, predict test_yr. Uses the prepared feature tensors."""
    import lightgbm as lgb
    d = torch.load(PREPARED / f"{pos}.pt", weights_only=False)
    st = torch.load(BENCH / f"{pos}_settings.pt", weights_only=False)
    X, y = d["train"]["X"], d["train"]["y"]
    season = d["train"]["info"].season.values
    tr, va, te = np.isin(season, train_yrs), season == tune_yr, season == test_yr
    cfg = {**st["mlp_cfg"], "loss": CHOICE[pos]["mlp_loss"]}
    mlp = []
    for s in range(5):
        sd, _ = fit_mlp(cfg, X[tr], y[tr], cfg["epochs"], s, X[va], y[va])
        m = MLP(X.shape[1], cfg["layers"], cfg["dropout"]); m.load_state_dict(sd); m.eval()
        with torch.no_grad():
            mlp.append((m(X[va]).numpy(), m(X[te]).numpy()))
    p_mlp = [np.mean([a[i] for a in mlp], 0) for i in (0, 1)]
    obj, leaves, mcs, _ = st["gbm"]
    gs = []
    for s in range(3):
        g = lgb.LGBMRegressor(objective=obj, learning_rate=0.03, num_leaves=leaves, min_child_samples=mcs,
                              subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                              n_estimators=3000, random_state=s, verbose=-1)
        g.fit(X[tr].numpy(), y[tr].numpy(), eval_X=(X[va].numpy(),), eval_y=(y[va].numpy(),), eval_metric="l1",
              callbacks=[lgb.early_stopping(150, verbose=False)])
        gs.append((g.predict(X[va].numpy()), g.predict(X[te].numpy())))
    p_gbm = [np.mean([a[i] for a in gs], 0) for i in (0, 1)]
    yv = y[va].numpy()
    w = min(np.arange(0, 1.01, 0.1), key=lambda w: np.abs(w * p_mlp[0] + (1 - w) * p_gbm[0] - yv).mean())
    out = d["train"]["info"][te].reset_index(drop=True).copy()
    out["model"] = w * p_mlp[1] + (1 - w) * p_gbm[1]
    out["actual"] = y[te].numpy()
    return out, w


def salaries(year):
    s = pd.read_csv(DATA / "dk_salaries.csv")
    s = s[s.Year == year].copy()
    s["name_key"] = s.Name.str.split(", ").str[::-1].str.join(" ").map(norm)
    s["team"] = s.Team.str.lower().map(lambda t: RG_TEAM.get(t, t.upper()))
    s["salary"] = pd.to_numeric(s["DK salary"], errors="coerce")
    return s.dropna(subset=["salary"])


def slate(year, preds):
    import nflreadpy as nfl
    sch = nfl.load_schedules([year]).to_pandas()
    sch = sch[sch.game_type == "REG"]
    for c in ("home_team", "away_team"):
        sch[c] = sch[c].replace({"OAK": "LV"})
    games = dict(zip(sch.game_id, sch.away_team + "@" + sch.home_team))
    sal = salaries(year)
    psal = sal[sal.Pos != "Def"].set_index(["Week", "name_key", "team"]).salary
    dsal = sal[sal.Pos == "Def"].drop_duplicates(["Week", "team"]).set_index(["Week", "team"]).salary
    rows = []
    for pos in POS:
        p = preds[pos].copy()
        b = season_avg(pos)
        key = ["season", "week", "team"] if pos == "dst" else ["season", "week", "player_id"]
        p = p.merge(b[key + ["base"]].drop_duplicates(key), on=key, how="left")
        if pos == "dst":
            p["name"] = p.team + " DST"; p["opp"] = p["opp"]
            p["salary"] = [dsal.get((w, t)) for w, t in zip(p.week, p.team)]
        else:
            p["name"] = p.player_display_name; p["opp"] = p.opponent_team
            p["salary"] = [psal.get((w, norm(n), t)) for w, n, t in zip(p.week, p.name, p.team)]
        p["position"] = pos.upper()
        rows.append(p[["season", "week", "name", "position", "team", "opp", "game_id", "salary", "model", "base", "actual"]])
    p = pd.concat(rows, ignore_index=True)
    matched = p.salary.notna().mean()
    p = p.dropna(subset=["salary"])
    p["game"] = p.game_id.map(games)
    p["base"] = p.base.fillna(p.groupby("position").base.transform("median"))
    p["dk_id"] = p.name
    return p, matched


if __name__ == "__main__":
    res, weights = [], []
    for test_yr, (train_yrs, tune_yr) in FOLDS.items():
        preds = {}
        for pos in POS:
            preds[pos], w = fold_predictions(pos, train_yrs, tune_yr, test_yr)
            e = preds[pos].actual - preds[pos].model
            weights.append({"test_season": test_yr, "position": pos.upper(), "mlp_weight": round(w, 1),
                            "MAE": round(e.abs().mean(), 3)})
            print(f"{test_yr} {pos.upper()}: blend weight MLP {w:.1f}, MAE {e.abs().mean():.3f}")
        p, matched = slate(test_yr, preds)
        print(f"{test_yr}: {matched:.0%} of player-weeks matched to a DraftKings salary")
        for wk, g in p.groupby("week"):
            row = {"season": test_yr, "week": wk, "players": len(g)}
            for name, col, stack in [("model", "model", True), ("baseline", "base", True), ("hindsight", "actual", False)]:
                lus = opt.optimize(g.assign(projection=g[col]).reset_index(drop=True), stack=stack)
                row[name] = lus[0].actual.sum() if lus else np.nan
            res.append(row)
            print(f"  week {wk:2d}: model {row['model']:6.1f}  baseline {row['baseline']:6.1f}  "
                  f"hindsight {row['hindsight']:6.1f}")
    r = pd.DataFrame(res)
    r.to_csv(RESULTS / "backtest_real.csv", index=False)
    pd.DataFrame(weights).to_csv(RESULTS / "backtest_real_folds.csv", index=False)
    print("\nMean actual DK points per lineup (real DraftKings salaries):")
    print(r.groupby("season")[["model", "baseline", "hindsight"]].mean().round(1).to_string())
    print(f"Model beat baseline in {(r.model > r.baseline).sum()} of {len(r)} weeks; "
          f"average edge {(r.model - r.baseline).mean():.1f} points")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    x = np.arange(len(r))
    ax.plot(x, r.model, marker="o", lw=2, color="#2a78d6", label="Model projections")
    ax.plot(x, r.baseline, marker="o", lw=2, color="#9a9994", label="Season-average baseline")
    ax.plot(x, r.hindsight, ls="--", lw=1, color="#52514e", label="Perfect hindsight (ceiling)")
    ax.set_xticks(x[::2], [f"{s % 100}-{w}" for s, w in zip(r.season, r.week)][::2], fontsize=8)
    ax.set(xlabel="Season-week", ylabel="Actual DK points of lineup",
           title="Optimizer backtest with real DraftKings salaries (walk-forward, 2020-2021)")
    ax.legend(frameon=False); ax.grid(axis="y", color="#e4e3df", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "fig10_backtest_real.png", dpi=150); plt.show()
