"""Step 11, every week: project every player on a DraftKings slate and build optimal lineups.

1. Download the slate's salary file from DraftKings (contest lobby > Export to CSV / "DKSalaries.csv")
   and save it in this folder.
2. Run this file (F5 in Spyder). Steps 1-6 must have been run once before. The season and week come from the game dates in the salary file.
Outputs: slates/{season}_wk{week}_projections.csv, slates/{season}_wk{week}_lineups.csv (DK upload format)
"""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import importlib.util, subprocess, sys
for pkg, mod in [("nflreadpy", "nflreadpy"), ("lightgbm", "lightgbm"), ("pyarrow", "pyarrow")]:
    if importlib.util.find_spec(mod) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])
import argparse, re, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from importlib import import_module
from paths import DATA, PREPARED, LIVE, SLATES
P = import_module("2_prepare_data")
_fm = import_module("6_final_models")
load_bundle, predict = _fm.load_bundle, _fm.predict
opt = import_module("10_optimizer")

SALARIES = "DKSalaries.csv"   # season and week are read from the game dates in this file
REFRESH = True          # re-download nflverse data (into data/live/) so the latest games feed the history features
N_LINEUPS = 5
STACK = True            # QB + at least one of his WR/TE
SKIP_STATUS = ("OUT", "IR", "D")   # DraftKings Status values left out of lineups (D = doubtful)
SKIP_IF_MISSED = 2      # leave out players who missed their team's last 2 games (injured, benched or backup)
INCLUDE = []            # names to allow anyway, e.g. ["Kyler Murray"] if you know he's back
EXCLUDE = []            # names to keep out of every lineup

DK_TEAM = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "OAK": "LV"}


def norm(name):
    s = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"[.'\-,]", "", s)
    s = re.sub(r"\b(jr|sr|ii|iii|iv|v)\b", "", s)
    return re.sub(r"\s+", " ", s).strip()


def read_slate(path):
    s = pd.read_csv(path)
    s = s.rename(columns={"Name": "name", "ID": "dk_id", "Position": "position", "Salary": "salary",
                          "TeamAbbrev": "team", "Game Info": "game_info"})
    s["team"] = s.team.replace(DK_TEAM)
    s["game"] = s.game_info.str.split(" ").str[0].replace(DK_TEAM, regex=True)
    s["date"] = pd.to_datetime(s.game_info.str.extract(r"(\d{2}/\d{2}/\d{4})")[0], format="%m/%d/%Y")
    s.loc[s.game_info.str.contains("Postponed|Final", na=False), "salary"] = 0
    s["dk_status"] = s["Status"].fillna("").astype(str).str.upper().str.strip() if "Status" in s else ""
    return s[["name", "dk_id", "position", "salary", "team", "game", "date", "dk_status"]]


def slate_week(slate):
    import nflreadpy as nfl
    d = slate.date.min()
    sch = nfl.load_schedules([d.year if d.month > 2 else d.year - 1]).to_pandas()
    sch["gameday"] = pd.to_datetime(sch.gameday)
    g = sch[(sch.gameday - d).abs() <= pd.Timedelta(days=3)]
    return int(g.season.iloc[0]), int(g.week.mode().iloc[0])


def game_context(season, week):
    C = import_module("1_collect_data")
    g = C.team_games()
    g = g[(g.season == season) & (g.week == week)].copy()
    g["opp_implied_total"] = g.total_line - g.implied_total
    return g.rename(columns={"opp": "opponent_team"})


def injuries(season, week):
    try:
        import nflreadpy as nfl
        inj = nfl.load_injuries([season]).to_pandas()
        inj = inj[(inj.week == week) & (inj.game_type == "REG")]
        inj = inj.drop_duplicates("gsis_id", keep="last")
        return inj.set_index("gsis_id")[["report_status", "practice_status"]]
    except Exception as e:
        print("No injury report available yet:", e)
        return pd.DataFrame(columns=["report_status", "practice_status"])


def project(slate, season, week):
    ctx = game_context(season, week)
    inj = injuries(season, week)
    src = LIVE if (LIVE / "qb_weeks.csv").exists() else DATA
    hist = {p: pd.read_csv(src / f"{p}_weeks.csv", low_memory=False) for p in ["qb", "rb", "wr", "te", "dst"]}
    allp = pd.concat([hist[p] for p in ["qb", "rb", "wr", "te"]]).sort_values(["season", "week"])
    allp["key"] = allp.player_display_name.map(norm)
    last = allp.drop_duplicates("key", keep="last").set_index("key")
    last_team = allp.drop_duplicates(["key", "team"], keep="last").set_index(["key", "team"])
    cur = allp[(allp.season == season) & (allp.week < week)]
    team_last2 = cur.groupby("team").week.apply(lambda w: sorted(w.unique())[-2:]).to_dict()
    played = set(zip(cur.player_id, cur.week))
    DK_STATUS = {"Q": "Questionable", "D": "Doubtful", "OUT": "Out", "IR": "Out"}
    out = []
    for p in ["qb", "rb", "wr", "te", "dst"]:
        s = slate[slate.position == p.upper()].copy()
        if s.empty:
            continue
        c = ctx.set_index("team")
        s = s[s.team.isin(c.index)]
        if p == "dst":
            up = pd.DataFrame({"season": season, "week": week, "game_id": c.loc[s.team, "game_id"].values,
                               "team": s.team.values, "opp": c.loc[s.team, "opponent_team"].values})
            for col in ["spread", "total_line", "implied_total", "opp_implied_total", "home"]:
                up[col] = c.loc[s.team, col].values
        else:
            keys = s.name.map(norm)
            pid = [last_team.player_id.get((k, t), last.player_id.get(k, f"new_{k}")) for k, t in zip(keys, s.team)]
            up = pd.DataFrame({"player_id": pid, "player_display_name": s.name.values, "season": season,
                               "week": week, "position": p.upper(), "team": s.team.values})
            for col in ["game_id", "opponent_team", "spread", "total_line", "implied_total", "home", "rest",
                        "roof", "temp", "wind"]:
                up[col] = c.loc[s.team, col].values
            up["report_status"] = [inj.report_status.get(i, DK_STATUS.get(st, np.nan)) for i, st in zip(pid, s.dk_status)]
            up["practice_status"] = [inj.practice_status.get(i, np.nan) for i in pid]
            unmatched = s.name[[str(i).startswith("new_") for i in pid]]
            if len(unmatched):
                print(f"{p.upper()}: {len(unmatched)} slate players with no NFL history (rookies/new names): "
                      f"{', '.join(unmatched.head(8))}{' ...' if len(unmatched) > 8 else ''}")
        up["upcoming"] = True
        h = hist[p]
        h = h[~((h.season == season) & (h.week >= week))]            # nothing from this week or later
        d, X = P.features(pd.concat([h.assign(upcoming=False), up], ignore_index=True), p)
        m = d.upcoming.astype(bool).values
        prep = torch.load(PREPARED / f"{p}.pt", weights_only=False)
        X = X.loc[m].reindex(columns=prep["features"])
        for col, mu in prep["mean"].items():
            X[col] = (X[col] - mu) / prep["std"][col]
        X = X.fillna(0)
        proj = predict(load_bundle(p), X.values.astype(np.float32))
        res = d.loc[m].reset_index(drop=True)
        res["projection"] = proj.round(2)
        name_col = "team" if p == "dst" else "player_display_name"
        res = res.rename(columns={name_col: "name"}) if p != "dst" else res.assign(name=s.set_index("team").loc[res.team, "name"].values)
        res = res.merge(s[["name", "team", "dk_id", "salary", "game", "dk_status"]], on=["name", "team"], how="left")
        if p != "dst":
            res["missed_last2"] = [sum((i, w) not in played for w in team_last2.get(t, []))
                                   for i, t in zip(res.player_id, res.team)]
            out_mask = res.report_status.isin(["Out"])
            res.loc[out_mask, "projection"] = 0.0
        res["position"] = p.upper()
        res["opp"] = res["opp"] if p == "dst" else res["opponent_team"]
        keep = ["name", "dk_id", "position", "team", "opp", "game", "salary", "projection", "dk_status",
                "missed_last2"]
        out.append(res.reindex(columns=keep))
    pr = pd.concat(out, ignore_index=True).sort_values("projection", ascending=False)
    pr["value"] = (pr.projection / (pr.salary / 1000)).round(2)
    return pr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--season", type=int)
    ap.add_argument("--week", type=int)
    ap.add_argument("--salaries", default=SALARIES)
    ap.add_argument("--lineups", type=int, default=N_LINEUPS)
    ap.add_argument("--no-refresh", action="store_true")
    a, _ = ap.parse_known_args()
    if REFRESH and not a.no_refresh:
        print("Refreshing nflverse data into data/live/ ...")
        import_module("1_collect_data").main(LIVE)
    if not (DATA / a.salaries).exists():
        print(f"{a.salaries} not found. In the DraftKings lobby open an NFL Classic contest, click 'Export to CSV' "
              f"(or 'Export Players List'), and save the file in {DATA} as {a.salaries}.")
        return
    slate = read_slate(DATA / a.salaries)
    if a.week is None:
        a.season, a.week = slate_week(slate)
    print(f"Slate: {a.season} week {a.week}, {slate.game.nunique()} games, {len(slate)} players")
    proj = project(slate, a.season, a.week)
    (SLATES).mkdir(exist_ok=True)
    tag = f"{a.season}_wk{a.week}"
    proj.to_csv(SLATES / f"{tag}_projections.csv", index=False)
    print(f"\nTop projections ({len(proj)} players):")
    print(proj.head(25).to_string(index=False))
    skip = (proj.dk_status.isin(SKIP_STATUS) | (proj.missed_last2.fillna(0) >= SKIP_IF_MISSED)) & ~proj.name.isin(INCLUDE)
    skip |= proj.name.isin(EXCLUDE)
    out = proj[skip & (proj.projection >= 8)]
    if len(out):
        print("\nLeft out of lineups (status OUT/IR/D, or missed the team's last 2 games). "
              "Add a name to INCLUDE to allow it:")
        print(out[["name", "position", "team", "salary", "projection", "dk_status", "missed_last2"]].head(15)
              .to_string(index=False))
    lineups = opt.optimize(proj[~skip], n_lineups=a.lineups, stack=STACK, min_unique=3)
    for i, lu in enumerate(lineups, 1):
        opt.show(lu, f"Lineup {i}")
    opt.to_dk_upload(lineups, SLATES / f"{tag}_lineups.csv")
    pd.concat([lu.assign(lineup=i) for i, lu in enumerate(lineups, 1)]).to_csv(
        SLATES / f"{tag}_lineups_detail.csv", index=False)
    print(f"Saved results/slates/{tag}_projections.csv and results/slates/{tag}_lineups.csv (upload this one to DraftKings)")


if __name__ == "__main__":
    main()
