"""Step 10. DraftKings NFL Classic lineup optimizer, an integer program. 11_weekly.py uses it; it is not run on its own.

Roster: QB, RB, RB, WR, WR, WR, TE, FLEX (RB/WR/TE), DST; salary cap $50,000; players from at least 2 games.
Solver: SciPy milp (HiGHS), included with Anaconda.
Input: a projections table with columns name, dk_id, position, team, opp, game, salary, projection.
optimize() returns a list of lineups (DataFrames); to_dk_upload() writes the CSV DraftKings accepts for bulk entry.
"""
import numpy as np
import pandas as pd
from scipy.optimize import milp, LinearConstraint, Bounds

SLOTS = ["QB", "RB", "RB", "WR", "WR", "WR", "TE", "FLEX", "DST"]
CAP = 50_000


def optimize(pool, n_lineups=1, min_unique=3, max_exposure=1.0, stack=True, bring_back=False,
             max_per_team=4, locks=(), excludes=(), min_salary=0):
    """pool: one row per player. stack=True forces the QB to be paired with at least one of his WR/TEs.
    bring_back=True also requires one player from the QB's opponent. min_unique: players that must differ
    between any two lineups. max_exposure: max share of lineups a player can appear in."""
    pool = pool[~pool.name.isin(excludes) & pool.projection.notna() & (pool.salary > 0)].reset_index(drop=True)
    n = len(pool)
    games = list(pool.game.unique())
    m = len(games) if len(games) > 1 else 0
    pos, team, opp, game = (pool[c].values for c in ("position", "team", "opp", "game"))
    rows, lo, hi = [], [], []

    def add(coef_x, l, h, coef_g=None):
        r = np.zeros(n + m)
        r[:n] = coef_x
        if coef_g is not None:
            r[n:] = coef_g
        rows.append(r); lo.append(l); hi.append(h)

    add(pool.salary.values, min_salary, CAP)
    add(np.ones(n), 9, 9)
    for p, (l, h) in {"QB": (1, 1), "DST": (1, 1), "RB": (2, 3), "WR": (3, 4), "TE": (1, 2)}.items():
        add((pos == p).astype(float), l, h)
    add(np.isin(pos, ["RB", "WR", "TE"]).astype(float), 7, 7)
    for t in np.unique(team):
        add(((team == t) & (pos != "DST")).astype(float), 0, max_per_team)
    if m:                                                    # DK rule: players from at least 2 games
        for k, gm in enumerate(games):
            cg = np.zeros(m); cg[k] = 1
            add(-(game == gm).astype(float), -np.inf, 0, cg)
        add(np.zeros(n), 2, np.inf, np.ones(m))
    for i in np.where(pos == "DST")[0]:                      # no offensive player facing his own DST pick
        opp_off = (team == opp[i]) & (pos != "DST")
        if opp_off.any():
            c = opp_off.astype(float); c[i] = opp_off.sum()
            add(c, -np.inf, opp_off.sum())
    if stack:
        for i in np.where(pos == "QB")[0]:
            c = ((team == team[i]) & np.isin(pos, ["WR", "TE"])).astype(float); c[i] = -1
            add(c, 0, np.inf)
            if bring_back:
                c = ((team == opp[i]) & np.isin(pos, ["RB", "WR", "TE"])).astype(float); c[i] = -1
                add(c, 0, np.inf)
    ub = np.ones(n + m); lb = np.zeros(n + m)
    lb[:n][pool.name.isin(locks).values] = 1
    cost = np.concatenate([-pool.projection.values.astype(float), np.zeros(m)])
    lineups, used, count = [], [], np.zeros(n)
    for _ in range(n_lineups):
        A, L, H = list(rows), list(lo), list(hi)
        for prev in used:                                    # diversity between lineups
            r = np.zeros(n + m); r[prev] = 1
            A.append(r); L.append(-np.inf); H.append(9 - min_unique)
        if n_lineups > 1 and max_exposure < 1:
            ub[:n][count >= max(1, int(max_exposure * n_lineups))] = 0
        res = milp(cost, constraints=LinearConstraint(np.array(A), L, H), integrality=np.ones(n + m),
                   bounds=Bounds(lb, ub))
        if res.status != 0:
            break
        pick = np.where(res.x[:n] > 0.5)[0]
        used.append(pick); count[pick] += 1
        lineups.append(assign_slots(pool.loc[pick]))
    return lineups


def assign_slots(lu):
    """Order a 9-player lineup into DK slots; FLEX = the extra RB/WR/TE."""
    lu = lu.sort_values("salary", ascending=False)
    rows, taken = [], set()
    for slot in SLOTS:
        ok = ("RB", "WR", "TE") if slot == "FLEX" else (slot,)
        cand = lu[lu.position.isin(ok) & ~lu.index.isin(taken)]
        if slot != "FLEX":
            cand = cand.sort_values("salary", ascending=False)
        else:
            cand = cand.sort_values("salary")       # cheapest leftover goes to FLEX
        i = cand.index[0]
        taken.add(i)
        rows.append({"slot": slot, **lu.loc[i].to_dict()})
    return pd.DataFrame(rows)


def to_dk_upload(lineups, path):
    """CSV with header QB,RB,RB,WR,WR,WR,TE,FLEX,DST and DraftKings player IDs, ready for bulk upload."""
    pd.DataFrame([lu.dk_id.astype(str).tolist() for lu in lineups], columns=SLOTS).to_csv(path, index=False)


def show(lu, title=""):
    cols = ["slot", "name", "team", "opp", "salary", "projection"] + (["actual"] if "actual" in lu else [])
    t = lu[cols].copy()
    print(title)
    print(t.to_string(index=False))
    tot = f"Salary ${lu.salary.sum():,}   Projected {lu.projection.sum():.1f}"
    if "actual" in lu:
        tot += f"   Actual {lu.actual.sum():.1f}"
    print(tot, "\n")
