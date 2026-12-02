"""Folder layout shared by every script (paths are relative to the repo root, so scripts run from anywhere)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"                 # raw position CSVs, DraftKings salary files
PREPARED = DATA / "prepared"         # model-ready tensors from 2_prepare_data.py
LIVE = DATA / "live"                 # fresh nflverse pull made by 11_weekly.py (not tracked in git)
RESULTS = ROOT / "results"           # metrics and backtest CSVs
MODELS = RESULTS / "models"          # original MLPs (models/*_mlp.pt) and final blends (models/final/*.pkl)
PREDS = RESULTS / "predictions"      # per-player predictions for 2024 val, 2025 test, 2026 live
FIGS = RESULTS / "figures"
BENCH = RESULTS / "bench_preds"      # benchmark predictions and chosen settings per position
SLATES = RESULTS / "slates"          # weekly projections and lineups

for _d in (DATA, PREPARED, RESULTS, MODELS, PREDS, FIGS, BENCH, SLATES):
    _d.mkdir(parents=True, exist_ok=True)
