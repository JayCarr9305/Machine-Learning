"""Step 1. Collect NFL player-week data for DraftKings lineup modeling.

pip install nflreadpy pandas pyarrow requests
python src/1_collect_data.py        # writes data/
"""
import sys, re
import numpy as np
import pandas as pd
import nflreadpy as nfl
from paths import DATA

SEASONS = list(range(2018, 2027))
POS = ["QB", "RB", "WR", "TE"]

# columns kept for modeling (everything else is dropped)
PLAYER_KEEP = [
    "player_id", "player_display_name", "game_id", "season", "week", "position", "team", "opponent_team",
    "dk_points",
    "attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered",
    "passing_air_yards", "passing_epa", "passing_cpoe",
    "carries", "rushing_yards", "rushing_tds", "rushing_epa",
    "targets", "receptions", "receiving_yards", "receiving_tds", "receiving_air_yards",
    "receiving_yards_after_catch", "receiving_epa",
    "target_share", "air_yards_share", "wopr", "fumbles_lost_total", "offense_pct",
    "ngs_pass_avg_time_to_throw", "ngs_pass_avg_intended_air_yards", "ngs_pass_aggressiveness",
    "ngs_pass_completion_percentage_above_expectation",
    "ngs_rush_efficiency", "ngs_rush_percent_attempts_gte_eight_defenders", "ngs_rush_rush_yards_over_expected_per_att",
    "ngs_rece_avg_cushion", "ngs_rece_avg_separation", "ngs_rece_avg_yac_above_expectation",
    "ngs_rece_percent_share_of_intended_air_yards",
    "xfp_total_fantasy_points_exp", "xfp_pass_fantasy_points_exp", "xfp_rush_fantasy_points_exp",
    "xfp_rec_fantasy_points_exp", "xfp_receptions_exp",
    "report_status", "practice_status",
    "spread", "total_line", "implied_total", "home", "rest", "roof", "temp", "wind",
]
COMMON = ["player_id", "player_display_name", "game_id", "season", "week", "position", "team", "opponent_team",
          "dk_points", "offense_pct", "fumbles_lost_total", "xfp_total_fantasy_points_exp",
          "report_status", "practice_status", "spread", "total_line", "implied_total", "home", "rest", "roof", "temp", "wind"]
PASS = ["attempts", "completions", "passing_yards", "passing_tds", "passing_interceptions", "sacks_suffered",
        "passing_air_yards", "passing_epa", "passing_cpoe"]
RUSH = ["carries", "rushing_yards", "rushing_tds", "rushing_epa"]
REC = ["targets", "receptions", "receiving_yards", "receiving_tds", "receiving_air_yards",
       "receiving_yards_after_catch", "receiving_epa", "target_share", "air_yards_share", "wopr"]
NGS_PASS = [c for c in PLAYER_KEEP if c.startswith("ngs_pass")]
NGS_RUSH = [c for c in PLAYER_KEEP if c.startswith("ngs_rush")]
NGS_REC = [c for c in PLAYER_KEEP if c.startswith("ngs_rece")]
POS_COLS = {
    "QB": COMMON + PASS + RUSH + NGS_PASS + ["xfp_pass_fantasy_points_exp", "xfp_rush_fantasy_points_exp"],
    "RB": COMMON + RUSH + REC + NGS_RUSH + ["xfp_rush_fantasy_points_exp", "xfp_rec_fantasy_points_exp", "xfp_receptions_exp"],
    "WR": COMMON + REC + NGS_REC + ["xfp_rec_fantasy_points_exp", "xfp_receptions_exp"],
    "TE": COMMON + REC + NGS_REC + ["xfp_rec_fantasy_points_exp", "xfp_receptions_exp"],
}
DST_KEEP = [
    "season", "week", "game_id", "team", "opp", "dk_points",
    "def_sacks", "def_qb_hits", "def_interceptions", "def_fumbles_forced", "fumble_recovery_opp",
    "def_tds", "def_safeties", "def_punt_blocks", "def_fg_blocks", "pts_against",
    "spread", "total_line", "implied_total", "opp_implied_total", "home",
]


def pd_(df):
    return df.to_pandas()


def dk_points(d):
    f = lambda c: d[c].fillna(0)
    fum = f("sack_fumbles_lost") + f("rushing_fumbles_lost") + f("receiving_fumbles_lost")
    two = f("passing_2pt_conversions") + f("rushing_2pt_conversions") + f("receiving_2pt_conversions")
    return (0.04 * f("passing_yards") + 4 * f("passing_tds") - f("passing_interceptions")
            + 3 * (f("passing_yards") >= 300)
            + 0.1 * f("rushing_yards") + 6 * f("rushing_tds") + 3 * (f("rushing_yards") >= 100)
            + f("receptions") + 0.1 * f("receiving_yards") + 6 * f("receiving_tds")
            + 3 * (f("receiving_yards") >= 100)
            + 6 * (f("special_teams_tds") + f("fumble_recovery_tds")) + 2 * two - fum)


def team_games():
    s = pd_(nfl.load_schedules(SEASONS))
    s = s[s.game_type == "REG"]
    for c in ["home_team", "away_team"]:
        s[c] = s[c].replace({"OAK": "LV"})  # Raiders listed as OAK in 2018-19 schedules, LV in stats
    keep = ["game_id", "season", "week", "gameday", "roof", "surface", "temp", "wind", "div_game"]
    home = s[keep].assign(team=s.home_team, opp=s.away_team, home=1, rest=s.home_rest,
                          spread=-s.spread_line, total_line=s.total_line,
                          pts_for=s.home_score, pts_against=s.away_score)
    away = s[keep].assign(team=s.away_team, opp=s.home_team, home=0, rest=s.away_rest,
                          spread=s.spread_line, total_line=s.total_line,
                          pts_for=s.away_score, pts_against=s.home_score)
    g = pd.concat([home, away], ignore_index=True)
    g["implied_total"] = g.total_line / 2 - g.spread / 2  # spread < 0 means team favored
    return g


def player_weeks(games):
    ps = pd_(nfl.load_player_stats(SEASONS))
    ps = ps[(ps.season_type == "REG") & ps.position.isin(POS)]
    ps = ps.drop(columns=[c for c in ps.columns if re.match(r"(def_|fg_|pat_|pt_|gwfg_|fumble_recovery_yards)", c)])
    ps["dk_points"] = dk_points(ps)

    # snap share (PFR ids -> gsis ids)
    ids = pd_(nfl.load_players())[["gsis_id", "pfr_id"]].dropna()
    sn = pd_(nfl.load_snap_counts(SEASONS))
    sn = sn[sn.game_type == "REG"].merge(ids, left_on="pfr_player_id", right_on="pfr_id")
    ps = ps.merge(sn[["game_id", "gsis_id", "offense_snaps", "offense_pct"]],
                  left_on=["game_id", "player_id"], right_on=["game_id", "gsis_id"], how="left").drop(columns="gsis_id")

    # Next Gen Stats (2016+), week 0 = season totals
    for st in ["passing", "rushing", "receiving"]:
        ng = pd_(nfl.load_nextgen_stats(seasons=SEASONS, stat_type=st))
        ng = ng[(ng.season_type == "REG") & (ng.week > 0)]
        drop = ["season_type", "player_display_name", "player_position", "team_abbr", "player_first_name",
                "player_last_name", "player_jersey_number", "player_short_name"]
        ng = ng.drop(columns=drop).rename(columns=lambda c: c if c in ("season", "week", "player_gsis_id") else f"ngs_{st[:4]}_{c}")
        ps = ps.merge(ng, left_on=["season", "week", "player_id"], right_on=["season", "week", "player_gsis_id"],
                      how="left").drop(columns="player_gsis_id")

    # expected fantasy points (opportunity model)
    fo = pd_(nfl.load_ff_opportunity(seasons=SEASONS))
    fo = fo[["game_id", "player_id"] + [c for c in fo.columns if c.endswith("_exp")]]
    ps = ps.merge(fo.rename(columns=lambda c: c if c in ("game_id", "player_id") else f"xfp_{c}"),
                  on=["game_id", "player_id"], how="left")

    # injury report status going into the game
    inj = pd_(nfl.load_injuries(SEASONS))
    inj = inj[inj.game_type == "REG"][["season", "week", "gsis_id", "report_status", "practice_status"]]
    inj = inj.drop_duplicates(["season", "week", "gsis_id"], keep="last")
    ps = ps.merge(inj, left_on=["season", "week", "player_id"], right_on=["season", "week", "gsis_id"],
                  how="left").drop(columns="gsis_id")

    # game context + Vegas lines
    ps = ps.merge(games.drop(columns=["season", "week"]), on=["game_id", "team"], how="left")
    return ps.sort_values(["season", "week", "team", "player_id"])


def dst_weeks(games):
    t = pd_(nfl.load_team_stats(SEASONS))
    t = t[t.season_type == "REG"].drop(columns="game_id", errors="ignore")
    t = t.merge(games, on=["season", "week", "team"], how="left")
    pa = t.pts_against
    pa_pts = np.select([pa == 0, pa <= 6, pa <= 13, pa <= 20, pa <= 27, pa <= 34], [10, 7, 4, 1, 0, -1], -4)
    f = lambda c: t[c].fillna(0)
    t["dk_points"] = (f("def_sacks") + 2 * f("def_interceptions") + 2 * f("fumble_recovery_opp")
                      + 6 * (f("def_tds") + f("special_teams_tds")) + 2 * f("def_safeties")
                      + 2 * (f("def_punt_blocks") + f("def_fg_blocks")) + pa_pts)
    keep = ["season", "week", "game_id", "team", "opp", "home", "spread", "total_line", "implied_total",
            "pts_against", "dk_points"] + [c for c in t.columns if c.startswith("def_")] + ["fumble_recovery_opp"]
    return t[keep].sort_values(["season", "week", "team"])


def main(out_dir=None):
    from pathlib import Path
    out = Path(out_dir or DATA)
    out.mkdir(exist_ok=True)
    g = team_games()
    pw = player_weeks(g)
    pw["practice_status"] = pw.practice_status.str.strip().replace("", np.nan)
    for pos, cols in POS_COLS.items():
        pw.loc[pw.position == pos, cols].to_csv(out / f"{pos.lower()}_weeks.csv", index=False)
    dst = dst_weeks(g)
    dst["opp_implied_total"] = dst.total_line - dst.implied_total
    dst = dst[DST_KEEP]
    dst.to_csv(out / "dst_weeks.csv", index=False)
    print("dst_weeks", dst.shape)


if __name__ == "__main__":
    main()
