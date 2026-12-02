# Predicting NFL Fantasy Points with Machine Learning

**Josh Carr** · Machine Learning · Rensselaer Polytechnic Institute

![Pipeline](results/figures/pipeline_flowchart_slide.png)

## Description and objective

In DraftKings daily fantasy football, you pick 9 NFL players (QB, 2 RB, 3 WR, TE, FLEX, DST) under a $50,000 salary cap. Each player scores points from his real stats that week. This project has three goals:

1. **Predict** each player's DraftKings points for the week using only information known before kickoff.
2. **Beat the baseline**, a player's season-to-date average, at every position.
3. **Build lineups:** turn the predictions into the best legal 9-player lineup under the cap with an integer-programming optimizer.

The approach follows Papageorgiou, Sarlis & Tjortjis (2024), *An innovative method for accurate NBA player performance forecasting and line-up optimization in daily fantasy sports*, International Journal of Data Science and Analytics, adapted from the NBA to the NFL.

## Datasets

| Data | Source | File(s) |
|---|---|---|
| Player and team game stats, snap counts, Next Gen Stats, expected fantasy points, injury reports, schedules and Vegas lines (2018–2026) | [nflverse](https://github.com/nflverse) via the `nflreadpy` package | `data/{qb,rb,wr,te,dst}_weeks.csv` (52,869 player and team games), built by `src/1_collect_data.py` |
| Historical DraftKings salaries, 2018–2021 | [RotoGuru](http://rotoguru1.com/cgi-bin/fyday.pl?game=dk) | `data/dk_salaries.csv`, built by `src/8_fetch_salaries.py` |
| A live DraftKings slate (2026 Week 12, Sunday main slate) | DraftKings contest lobby → Export to CSV | `data/DKSalaries.csv` |

All data is public, and every file is small enough to be included. `data/prepared/` holds the model-ready tensors made by step 2.

**Season split:** train 2018–2023 · validation (tuning) 2024 · test 2025 (used only for final scoring) · live 2026.

## Model and method overview

- **Features (69 QB / 70 RB / 63 WR / 63 TE / 29 DST).** These are last-3-game and season-to-date averages of every stat: usage, efficiency, snap share, target share, Next Gen Stats and expected fantasy points. They are combined with pre-game context: spread, over/under, implied team total, home/away, rest, weather, roof, and injury and practice status. Every rolling feature is shifted so it uses only games **before** kickoff, so nothing leaks from the game being predicted. Features are standardized with training-set statistics.
- **One model per position.** Each is a weighted blend of:
  - a **PyTorch neural network** (MLP with ReLU and dropout, AdamW, early stopping, averaged over 5 random seeds), and
  - **LightGBM** gradient-boosted trees (L1 objective, about 200–400 shallow trees, averaged over 3 seeds).

  | Position | Hidden layers | MLP / LightGBM weight |
  |---|---|---|
  | QB | 32 → 16 → 16 | 0.1 / 0.9 |
  | RB | 256 | 0.3 / 0.7 |
  | WR | 32 | 0.5 / 0.5 |
  | TE | 256 | 0.6 / 0.4 |
  | DST | 128 → 64 → 32 | 0.7 / 0.3 |

  The blend was picked by benchmarking the original MLP, a wider MLP search, a random forest, LightGBM, a hybrid MLP fed out-of-fold LightGBM predictions, and blends. Every choice was made on 2024 validation only.
- **Lineup optimizer.** This is a mixed-integer program solved with SciPy `milp` (HiGHS). It maximizes projected points subject to:
  - the $50K cap and DraftKings roster rules (FLEX = a 3rd RB, 4th WR or 2nd TE),
  - players from at least 2 games and at most 4 players from one team,
  - no offensive player facing your own DST,
  - an optional QB + WR/TE stack.

  It can produce several lineups, each differing from the others by at least 3 players. Before optimizing, players marked OUT, IR or doubtful, and players who missed their team's last 2 games, are removed.

A more detailed diagram is in `results/figures/pipeline_flowchart.png`.

## Repository structure

```
data/                     raw position CSVs, DraftKings salaries, prepared/ tensors
notebooks/
  results_overview.ipynb  walk-through of the results with the saved models
src/
  paths.py                shared folder paths
  1_collect_data.py       download nflverse data -> data/
  2_prepare_data.py       features, season split, scaling, baselines -> data/prepared/
  3_train_mlp.py          original neural network + random search (and the MLP/train code reused later)
  4_benchmark.py          MLP search, random forest, LightGBM, blends, hybrid (~45 min)
  5_blend_tuning.py       L1-loss MLP and MLP + LightGBM blends
  6_final_models.py       train the winning blends, refit on 2018-2025 -> results/models/final/
  7_model_comparison.py   comparison table, figures 8 and 11
  8_fetch_salaries.py     historical DraftKings salaries (RotoGuru, 2018-2021)
  9_backtest_real.py      walk-forward lineup backtest with real salaries, figure 10
  10_optimizer.py         the lineup optimizer (imported by 11 and 9)
  11_weekly.py            weekly run: DKSalaries.csv -> projections + lineups
  analysis/               earlier and supporting analyses (figures 1-7, 9)
results/
  models/                 original MLPs (*_mlp.pt) and final blends (final/*.pkl)
  predictions/            per-player predictions, 2024 val / 2025 test / 2026 live
  figures/                all figures
  slates/                 Week 12 projections and lineups
  *.csv                   metrics, benchmark and backtest tables
```

## How to run

Python 3.10+.

```bash
pip install -r requirements.txt
```

**Quick start (about 30 seconds, uses the trained models in the repo).** This builds lineups for the included Week 12 slate:

```bash
python src/11_weekly.py
```

It pulls the latest nflverse data into `data/live/`, projects every player in `data/DKSalaries.csv`, and writes `results/slates/<season>_wk<week>_projections.csv` and `..._lineups.csv` (DraftKings upload format). For a new week, replace `data/DKSalaries.csv` with a fresh export from the DraftKings lobby. Add `--no-refresh` to skip the download.

**Full reproduction.** Run the steps in order from the repo root. Each step reads the previous step's outputs, all of which are already in the repo, so any step can also be run on its own.

| Step | Command | Time |
|---|---|---|
| 1 | `python src/1_collect_data.py` | ~1–3 min |
| 2 | `python src/2_prepare_data.py` | ~1 min |
| 3 | `python src/3_train_mlp.py` | ~15 min |
| 4 | `python src/4_benchmark.py` | ~45 min |
| 5 | `python src/5_blend_tuning.py` | ~10 min |
| 6 | `python src/6_final_models.py` | ~3 min |
| 7 | `python src/7_model_comparison.py` | seconds |
| 8 | `python src/8_fetch_salaries.py` | ~1 min (needs access to rotoguru1.com) |
| 9 | `python src/9_backtest_real.py` | ~1 min |
| 11 | `python src/11_weekly.py` | ~30 s |

Optional analyses:

| Script | What it makes | Time |
|---|---|---|
| `src/analysis/evaluate_mlp.py` | original-MLP metrics and figures 1–5 | ~20 s |
| `src/analysis/feature_selection.py` | figure 6 | ~30 min |
| `src/analysis/compare_r2.py` | figure 7 | seconds |
| `src/analysis/backtest_proxy.py` | figure 9 | ~15 s |

**Random seeds.** MLPs use seeds 0–4 (`torch`, `numpy` and `random` are all seeded inside `train()`). LightGBM and the random forest use `random_state` 0–2. The random hyperparameter search is seeded per position. Re-running reproduces the saved results, apart from small CPU/GPU floating-point differences.

## Results

**Prediction error on the 2025 test season.** This season was never used for training or tuning. MAE is the average miss in DraftKings points; the baseline is a player's season-to-date average.

| Position | Baseline MAE | Neural net only | **Final blend** | Error cut (blend) | R² baseline → blend |
|---|---|---|---|---|---|
| QB | 7.27 | 6.59 | **6.44** | −11% | 0.05 → 0.29 |
| RB | 4.70 | 4.45 | **4.36** | −7% | 0.34 → 0.41 |
| WR | 4.72 | 4.26 | **4.16** | −12% | 0.23 → 0.35 |
| TE | 3.75 | 3.41 | **3.37** | −10% | 0.24 → 0.30 |
| DST | 4.66 | 4.11 | **4.10** | −12% | −0.19 → 0.07 |

![Error vs baseline](results/figures/fig11_error_reduction.png)

**Lineup backtest with real DraftKings salaries.** This is walk-forward: the 2020 test uses models trained on 2018 and tuned on 2019, and the 2021 test uses models trained on 2018–19 and tuned on 2020. One lineup is built per week.

| Season | Model lineup | Baseline lineup | Perfect hindsight |
|---|---|---|---|
| 2020 | 121.7 | 128.2 | 292.3 |
| 2021 | 132.2 | 123.1 | 280.1 |

The model's lineups beat the baseline's in **22 of 35 weeks**, by about +1.5 points a week on average (+5.5 when averaging 10 lineups a week). The week-to-week spread is about 29 points, so with only 35 weeks this edge is not statistically significant.

![Real-salary backtest](results/figures/fig10_backtest_real.png)

## Key findings

- **The model beats the baseline at every position**, cutting error by 7–12% on unseen 2025 data.
- **Blending beats any single model.** The neural net plus LightGBM outperformed the neural net, random forest and LightGBM on their own at every position.
- **Recent usage matters most.** Snap share and recent opportunity were the strongest inputs for every skill position; Vegas lines mattered most for defenses.
- **DraftKings prices are already sharp.** Projections add information beyond salary at every position, but better projections translate into only a few extra points per lineup with real salaries.
- **Limitations:**
  - Defenses and touchdown-heavy players remain hard to predict.
  - The L1-trained models predict slightly conservatively.
  - Real salary history is only available through 2021.
- **Next steps:** use salary and ownership as features, and test on more seasons of real salaries.

## References

1. Papageorgiou, G., Sarlis, V., & Tjortjis, C. (2024). An innovative method for accurate NBA player performance forecasting and line-up optimization in daily fantasy sports. *International Journal of Data Science and Analytics*. https://doi.org/10.1007/s41060-024-00523-y. The project's model: ML forecasts of fantasy points fed into a salary-capped lineup optimizer, for the NBA.
2. Papageorgiou, G., Sarlis, V., & Tjortjis, C. (2024). Evaluating the effectiveness of machine learning models for performance forecasting in basketball: A comparative study. *Knowledge and Information Systems*. https://doi.org/10.1007/s10115-024-02092-9. The same authors' comparison of many ML models for player forecasting; it supports benchmarking several models before picking one.
3. Hunter, D. S., Vielma, J. P., & Zaman, T. (2016). Picking winners in daily fantasy sports using integer programming. *arXiv:1604.01455*. https://arxiv.org/abs/1604.01455. Integer-programming lineup construction for DraftKings, including stacking and lineup-diversity constraints like those in `10_optimizer.py`.
4. Haugh, M. B., & Singal, R. (2021). How to play fantasy sports strategically (and win). *Management Science, 67*(1), 72–92. https://doi.org/10.1287/mnsc.2019.3528. A DFS strategy framework that models opponents and the contest payout structure; relevant to the gap between good projections and winning lineups.
5. Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems 35 (Datasets and Benchmarks Track)*. https://arxiv.org/abs/2207.08815. Explains why gradient-boosted trees match or beat neural networks on tabular data, which motivated blending the MLP with LightGBM.
6. Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30*. https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html. The gradient-boosting library used in the final models.


NOTE: Claude assisted in creation of code and formatting key results into interpretable tables and figures. All key ideas, findings, and direction was my own, Claude was used for organization and coding purposes.
