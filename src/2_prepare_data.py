"""Step 2. Pre-game features, preprocessing, time split, baselines.
Reads data/, writes data/prepared: {pos}.pt (tensors + feature names + row info per split) and baselines.csv.
"""
import importlib.util, subprocess, sys
for pkg in ("pandas", "numpy", "torch"):
    if importlib.util.find_spec(pkg) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

from pathlib import Path
import numpy as np
import pandas as pd
import torch
from paths import DATA, PREPARED

OUT = PREPARED
OUT.mkdir(exist_ok=True)

SPLITS = {"train": range(2018, 2024), "val": [2024], "test": [2025], "live": [2026]}
PLAYER_IDS = ["player_id", "player_display_name", "game_id", "season", "week", "position", "team", "opponent_team"]
DST_IDS = ["season", "week", "game_id", "team", "opp"]
PREGAME = ["spread", "total_line", "implied_total", "home", "rest", "temp", "wind", "opp_implied_total"]
CATS = {"report_status": ["Questionable", "Doubtful", "Out"],
        "practice_status": ["Full Participation in Practice", "Limited Participation in Practice",
                            "Did Not Participate In Practice"],
        "roof": ["outdoors", "dome", "closed", "open"]}
SHARES = ["target_share", "air_yards_share"]


def split_of(season):
    return next(k for k, v in SPLITS.items() if season in v)


def clean(d, key):
    d = d.sort_values([key, "season", "week"]).reset_index(drop=True)
    if "offense_pct" in d:
        up = d["upcoming"].fillna(False).astype(bool) if "upcoming" in d else False
        d = d[d.offense_pct.notna() | up].copy()                  # unmatched snap counts (keep games not yet played)
        d.loc[(d.offense_pct == 0) & (d.dk_points != 0), "offense_pct"] = np.nan
        d["report_status"] = d.report_status.replace("Note", np.nan)
        for c in [c for c in SHARES if c in d]:
            d[c] = d[c].clip(0, 1)
        train = d.season.isin(SPLITS["train"])
        for c in [c for c in d if c.startswith("ngs_")]:          # cap tracking outliers at train 1st/99th pct
            lo, hi = d.loc[train, c].quantile([0.01, 0.99])
            d[c] = d[c].clip(lo, hi)
        for c in ["passing_epa", "passing_cpoe", "rushing_epa", "receiving_epa"]:
            if c in d:
                d[c] = d[c].fillna(0)                              # no plays of that type
        d[[c for c in d if c.startswith("xfp_")]] = d[[c for c in d if c.startswith("xfp_")]].fillna(0)
    return d


def history_features(d, key, stats):
    """Rolling last-3 (_l3) and season-to-date (_szn) means of earlier games only, falling back to last season's average."""
    g = d.groupby([key, "season"])[stats]
    last3 = g.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).add_suffix("_l3")
    std = g.transform(lambda s: s.shift(1).expanding().mean()).add_suffix("_szn")
    prev = d.groupby([key, "season"])[stats].mean().reset_index()
    prev["season"] += 1
    prev = d[[key, "season"]].merge(prev, on=[key, "season"], how="left")[stats]
    for df in (last3, std):
        df.fillna(pd.DataFrame(prev.values, columns=df.columns, index=df.index), inplace=True)
    games = d.groupby([key, "season"]).cumcount().rename("games_prior")
    return pd.concat([last3, std, games], axis=1)


def pregame_features(d):
    f = d[[c for c in PREGAME if c in d]].copy()
    if "roof" in d:
        indoor = d.roof.isin(["dome", "closed"])
        f.loc[indoor, "temp"], f.loc[indoor, "wind"] = 72, 0
        train = d.season.isin(SPLITS["train"]) & ~indoor
        f["temp"] = f.temp.fillna(d.loc[train, "temp"].median())
        f["wind"] = f.wind.fillna(d.loc[train, "wind"].median())
    for c, levels in CATS.items():
        if c in d:
            for lv in levels:
                f[f"{c}={lv}"] = (d[c] == lv).astype(float)
    return f


def features(d, pos):
    """Unstandardized feature table. Rows flagged upcoming=True (games not played yet) get history features too."""
    key = "team" if pos == "dst" else "player_id"
    ids = DST_IDS if pos == "dst" else PLAYER_IDS
    d = clean(d, key)
    skip = set(ids) | set(PREGAME) | set(CATS) | {"upcoming"}
    stats = [c for c in d.select_dtypes("number") if c not in skip]   # includes dk_points itself
    X = pd.concat([history_features(d, key, stats), pregame_features(d)], axis=1)
    # NGS only covers high-volume players: flag missing history, then fill 0
    for c in [c for c in X if c.startswith("ngs_")]:
        X[c + "_missing"] = X[c].isna().astype(float)
    X["no_history"] = X.dk_points_szn.isna().astype(float)
    X = X.loc[:, ~X.columns.duplicated()]
    X = X.drop(columns=[c for c in X if c.endswith("_missing") and not c.endswith("_l3_missing")])
    return d, X


def build(pos):
    d, X = features(pd.read_csv(DATA / f"{pos}_weeks.csv", low_memory=False), pos)
    ids = DST_IDS if pos == "dst" else PLAYER_IDS
    split = d.season.map(split_of)

    # standardize with train statistics only; remaining gaps become 0 (= train mean)
    num = [c for c in X if not c.startswith(tuple(CATS)) and not c.endswith("_missing") and c not in ("home", "no_history")]
    mu, sd = X.loc[split == "train", num].mean(), X.loc[split == "train", num].std().replace(0, 1)
    X[num] = (X[num] - mu) / sd
    X = X.fillna(0)

    out = {"features": list(X.columns), "mean": mu.to_dict(), "std": sd.to_dict()}
    for s in SPLITS:
        m = (split == s).values
        out[s] = {"X": torch.tensor(X.values[m], dtype=torch.float32),
                  "y": torch.tensor(d.dk_points.values[m], dtype=torch.float32),
                  "info": d.loc[m, ids].reset_index(drop=True)}
    torch.save(out, OUT / f"{pos}.pt")
    return d, split


def score(y, p):
    err = y - p
    return {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "R2": 1 - (err ** 2).sum() / ((y - y.mean()) ** 2).sum()}


def baselines(pos, d, split):
    key = "team" if pos == "dst" else "player_id"
    train_mean = d.loc[split == "train", "dk_points"].mean()
    preds = {
        "last_game": d.groupby(key).dk_points.shift(1),
        "season_avg": d.groupby([key, "season"]).dk_points.transform(lambda s: s.shift(1).expanding().mean())
                       .fillna(d.groupby(key).dk_points.shift(1)),
    }
    rows = []
    for name, p in preds.items():
        p = p.fillna(train_mean)
        for s in ["val", "test"]:
            m = split == s
            rows.append({"position": pos.upper(), "baseline": name, "split": s, "n": int(m.sum()),
                         **{k: round(v, 3) for k, v in score(d.dk_points[m].values, p[m].values).items()}})
    return rows


if __name__ == "__main__":
    rows = []
    for pos in ["qb", "rb", "wr", "te", "dst"]:
        d, split = build(pos)
        rows += baselines(pos, d, split)
        info = torch.load(OUT / f"{pos}.pt", weights_only=False)
        print(f"{pos.upper():3}  features={len(info['features']):3}  " +
              "  ".join(f"{s}={len(info[s]['y']):,}" for s in SPLITS))
    b = pd.DataFrame(rows)
    b.to_csv(OUT / "baselines.csv", index=False)
    print("\nBaselines (test = 2025 season):")
    print(b[b.split == "test"].drop(columns="split").to_string(index=False))
