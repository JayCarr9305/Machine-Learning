"""Optimizer test on the 2025 season (main Sunday slate, one lineup per week) with PROXY salaries.

No historical DraftKings salaries exist for 2025, so each player is priced from his season-to-date average within
his position. Because the proxy prices come from the baseline itself, this test favours the models; use
9_backtest_real.py (real 2020-21 salaries) for the honest comparison.
Compares the actual DK points of the lineup built from the final blend, the neural net alone, the season-average
baseline and perfect hindsight. Writes results/backtest_2025.csv, results/predictions_nn_only/ and
results/figures/fig9_backtest.png. Run 4_benchmark.py and 6_final_models.py first.
"""
import re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so src/ modules import
from importlib import import_module
from paths import DATA, RESULTS, PREDS, FIGS
opt = import_module("10_optimizer")

SEASON = 2025
RANGE = {"QB": (4800, 8400), "RB": (4000, 9000), "WR": (3000, 9000), "TE": (2500, 7500), "DST": (2300, 3800)}
RG_TEAM = {"gnb": "GB", "kan": "KC", "lar": "LA", "lvr": "LV", "nor": "NO", "nwe": "NE", "sfo": "SF", "tam": "TB",
           "jac": "JAX", "was": "WAS"}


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


def pool(pred_dir=None):
    import nflreadpy as nfl
    sch = nfl.load_schedules([SEASON]).to_pandas()
    sch = sch[sch.game_type == "REG"]
    t = pd.to_datetime(sch.gameday)
    main = sch[(t.dt.dayofweek == 6) & (sch.gametime < "20:00")]          # Sunday, before the night game
    games = dict(zip(main.game_id, main.away_team + "@" + main.home_team))
    rows = []
    for pos in ["qb", "rb", "wr", "te", "dst"]:
        pr = pd.read_csv((pred_dir or PREDS) / f"{pos}_predictions.csv")
        pr = pr[pr.split == "test"]
        d = season_avg(pos)
        d = d[d.season == SEASON]
        if pos == "dst":
            m = d[["week", "team", "opp", "game_id", "base"]].merge(
                pr.rename(columns={"opponent": "opp"})[["week", "team", "actual_dk_pts", "predicted_dk_pts"]],
                on=["week", "team"])
            m["name"] = m.team + " DST"
        else:
            m = d[["week", "player_id", "player_display_name", "team", "opponent_team", "game_id", "base"]] \
                .merge(pr[["week", "player", "team", "actual_dk_pts", "predicted_dk_pts"]]
                       .rename(columns={"player": "player_display_name"}),
                       on=["week", "player_display_name", "team"]).drop_duplicates(["week", "player_id"])
            m = m.rename(columns={"player_display_name": "name", "opponent_team": "opp"})
        m["position"] = pos.upper()
        rows.append(m)
    p = pd.concat(rows, ignore_index=True)
    p = p[p.game_id.isin(games)].copy()
    p["game"] = p.game_id.map(games)
    p["base"] = p.base.fillna(p.groupby("position").base.transform("median"))
    p["dk_id"] = p.name
    p = p.rename(columns={"actual_dk_pts": "actual", "predicted_dk_pts": "model"})
    return p


def add_salaries(p):
    """Proxy salary: position-specific DraftKings price range, filled by percentile of season-to-date average."""
    pct = p.groupby(["week", "position"]).base.rank(pct=True)
    lo = p.position.map(lambda x: RANGE[x][0]); hi = p.position.map(lambda x: RANGE[x][1])
    p["salary"] = (np.round((lo + (hi - lo) * pct ** 2) / 100) * 100).astype(int)
    return p


def nn_only_predictions():
    """Test-season predictions of the neural net alone (5-seed average of the original config, from 4_benchmark.py)."""
    import torch
    from paths import PREPARED, BENCH
    out = RESULTS / "predictions_nn_only"
    out.mkdir(exist_ok=True)
    for pos in ["qb", "rb", "wr", "te", "dst"]:
        d = torch.load(PREPARED / f"{pos}.pt", weights_only=False)
        t = d["test"]["info"].rename(columns={"player_display_name": "player", "opponent_team": "opponent", "opp": "opponent"})
        t["split"] = "test"
        t["actual_dk_pts"] = d["test"]["y"].numpy()
        t["predicted_dk_pts"] = np.load(BENCH / f"{pos}.npz")["MLP current (1 seed)|test"]
        t.to_csv(out / f"{pos}_predictions.csv", index=False)
    return out


if __name__ == "__main__":
    p = add_salaries(pool())
    nn = add_salaries(pool(nn_only_predictions()))
    res = []
    for wk, g in p.groupby("week"):
        row = {"week": wk, "players": len(g)}
        for name, frame, col, stack in [("model", g, "model", True), ("nn_only", nn[nn.week == wk], "model", True),
                                        ("baseline", g, "base", True), ("hindsight", g, "actual", False)]:
            lus = opt.optimize(frame.assign(projection=frame[col]).reset_index(drop=True), stack=stack)
            row[name] = lus[0].actual.sum() if lus else np.nan
        res.append(row)
        print(f"week {wk:2d}: blend {row['model']:6.1f}  NN only {row['nn_only']:6.1f}  baseline {row['baseline']:6.1f}")
    r = pd.DataFrame(res).round(2)
    r.to_csv(RESULTS / "backtest_2025.csv", index=False)
    print("\n2025 main slates (proxy salaries), mean actual DK points per lineup:")
    print(r[["model", "nn_only", "baseline", "hindsight"]].mean().round(1).to_string())

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.plot(r.week, r.model, marker="o", lw=2, color="#2a78d6", label=f"Model: neural net + LightGBM (avg {r.model.mean():.0f})")
    ax.plot(r.week, r.nn_only, marker="s", lw=2, color="#eb6834", label=f"Neural net only (avg {r.nn_only.mean():.0f})")
    ax.plot(r.week, r.baseline, marker="o", lw=2, color="#9a9994", label=f"Season-average baseline (avg {r.baseline.mean():.0f})")
    ax.plot(r.week, r.hindsight, ls="--", lw=1, color="#52514e", label=f"Perfect hindsight (avg {r.hindsight.mean():.0f})")
    ax.set(xlabel="2025 week", ylabel="Actual DK points of lineup", title="Optimizer Testing (2025)")
    ax.set_xticks(range(1, 19)); ax.set_ylim(40, 310)
    ax.legend(frameon=False, fontsize=9.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.16))
    ax.grid(axis="y", color="#e4e3df", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIGS / "fig9_backtest.png", dpi=150); plt.show()
