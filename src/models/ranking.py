"""Event-level ranking models for race finishing order and qualifying (pole).

Why this module exists
----------------------
The original models were independent per-driver binary classifiers
(``is_winner``/``is_pole``) trained on ~20 rows per event with one positive.
A walk-forward backtest over 111 Grands Prix (2022 to 2026 R19) showed they
were *worse than trivial baselines*: the winner classifier picked the winner
54% of the time versus 58% for "the driver starting on pole".

This module instead:

* trains one ``XGBRanker`` (pairwise objective) per task, grouped by event,
  so every driver's finishing order is a training signal rather than only the
  winner;
* uses field-relative, current-weekend evidence (qualifying gap to pole, gap to
  teammate, grid) and recency-weighted form (EWM) instead of career totals and
  one-hot driver/constructor IDs (which memorise past eras: "Red Bull 2023");
* converts ranker scores to probabilities with a softmax whose temperature is
  fitted on out-of-sample backtest predictions, then simulates
  Plackett-Luce finishing orders for podium probabilities.

All "form" features are lagged (``shift(1)``) so an event never sees its own
result. Field-relative features only use information available at the
prediction cutoff (post-qualifying for the race model, the practice cutoff for
pole models).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from src.data.normalize import parse_lap_time_seconds

EVENT_KEYS = ["season", "round"]
LABEL_CAP = 20  # relevance = max(0, 21 - position)

RACE_RANK_FEATURES = [
    # current weekend, field-relative (post-qualifying)
    "grid_clean", "pitlane_start", "grid_minus_quali", "qualifying_position", "q_gap_pct",
    "q_gap_to_teammate_pct", "team_q_gap_pct", "fp_best_time_gap_pct", "fp_gap_rank",
    # recency-weighted form (lagged)
    "drv_form_ewm", "team_form_ewm", "team_last_gp", "team_qpace_ewm", "drv_qpace_ewm",
    "drv_form_ewm_rank", "team_form_ewm_rank", "team_qpace_ewm_rank", "drv_qpace_ewm_rank",
    "driver_season_prev_points_share", "constructor_season_prev_points_share",
    "driver_season_prev_avg_finish", "constructor_season_prev_avg_finish",
    # reliability and circuit context (lagged)
    "driver_dnf_rate_recent5", "constructor_dnf_rate_recent5",
    "circuit_pole_to_win_rate_prev", "circuit_grid_positions_gained_prev", "driver_circuit_prev_avg_finish",
    "field_size",
]
POLE_RANK_FEATURES = [
    "fp_best_time_gap_pct", "fp_gap_rank", "fp_best_position", "fp_mean_time_gap_pct",
    "team_qpace_ewm", "drv_qpace_ewm", "team_qpace_ewm_rank", "drv_qpace_ewm_rank",
    "driver_quali_gap_recent3_pct", "constructor_quali_gap_recent3_pct", "driver_teammate_quali_delta_prev_pct",
    "team_form_ewm", "team_form_ewm_rank", "drv_form_ewm",
    "driver_season_prev_points_share", "constructor_season_prev_points_share",
    "constructor_circuit_quali_gap_prev_avg_pct", "field_size",
]
POLE_PRE_FP_RANK_FEATURES = [c for c in POLE_RANK_FEATURES if not c.startswith("fp_")]

# Columns needed from history rows to compute lagged EWM form at inference.
HISTORY_COLUMNS = ["season", "round", "date", "driver_id", "constructor_id", "position_order", "points", "best_qualifying_time_seconds"]


def _num(frame: pd.DataFrame, column: str) -> pd.Series:
    return pd.to_numeric(frame[column], errors="coerce") if column in frame else pd.Series(np.nan, index=frame.index)


def _chronological(frame: pd.DataFrame) -> pd.DataFrame:
    order = frame.assign(_date=pd.to_datetime(frame.get("date"), errors="coerce"))
    return order.sort_values(["_date", "season", "round"], na_position="last", kind="mergesort")


def _lagged_ewm(values: pd.Series, halflife: float) -> pd.Series:
    return values.shift(1).ewm(halflife=halflife, min_periods=1).mean()


def add_ranking_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the ranking features to a driver-event table (history and/or target event rows)."""
    f = frame.copy()
    for column in ("season", "round"):
        f[column] = pd.to_numeric(f[column], errors="coerce")
    g = f.groupby(EVENT_KEYS)

    # ---- current weekend, relative to the field ----
    q = _num(f, "best_qualifying_time_seconds")
    f["q_gap_pct"] = (q / q.groupby([f["season"], f["round"]]).transform("min") - 1.0) * 100.0
    f.loc[f["q_gap_pct"] > 7.0, "q_gap_pct"] = np.nan  # wet / disrupted sessions are not pace
    raw_grid = _num(f, "grid")
    f["grid_clean"] = raw_grid.where(raw_grid > 0).fillna(g["driver_id"].transform("size") + 1)
    f["pitlane_start"] = raw_grid.eq(0).astype(float)
    f["grid_minus_quali"] = f["grid_clean"] - _num(f, "qualifying_position")
    team = f.groupby(EVENT_KEYS + ["constructor_id"])
    f["team_q_gap_pct"] = team["q_gap_pct"].transform("min")
    f["q_gap_to_teammate_pct"] = f["q_gap_pct"] - f["team_q_gap_pct"]
    f["fp_gap_rank"] = g["fp_best_time_gap_pct"].rank(method="min") if "fp_best_time_gap_pct" in f else np.nan

    # ---- recency-weighted, lagged form ----
    f["_pos"] = _num(f, "position_order")
    f["_pts"] = _num(f, "points")
    ordered = _chronological(f)
    f["drv_form_ewm"] = ordered.groupby("driver_id", sort=False)["_pos"].transform(lambda s: _lagged_ewm(s, 4)).reindex(f.index)
    f["drv_qpace_ewm"] = ordered.groupby("driver_id", sort=False)["q_gap_pct"].transform(lambda s: _lagged_ewm(s, 4)).reindex(f.index)

    team_event = f.groupby(EVENT_KEYS + ["constructor_id"], as_index=False, dropna=False).agg(
        _tpos=("_pos", "mean"), _tq=("team_q_gap_pct", "first"), date=("date", "first") if "date" in f else ("season", "first"),
    )
    team_event = _chronological(team_event)
    by_team = team_event.groupby("constructor_id", sort=False)
    team_event["team_form_ewm"] = by_team["_tpos"].transform(lambda s: _lagged_ewm(s, 3))
    team_event["team_last_gp"] = by_team["_tpos"].shift(1)
    team_event["team_qpace_ewm"] = by_team["_tq"].transform(lambda s: _lagged_ewm(s, 3))
    f = f.drop(columns=["team_form_ewm", "team_last_gp", "team_qpace_ewm"], errors="ignore").merge(
        team_event[EVENT_KEYS + ["constructor_id", "team_form_ewm", "team_last_gp", "team_qpace_ewm"]],
        on=EVENT_KEYS + ["constructor_id"], how="left",
    )
    f.index = frame.index

    # ---- within-event relative versions ----
    g = f.groupby(EVENT_KEYS)
    for column in ("drv_form_ewm", "team_form_ewm", "team_qpace_ewm", "drv_qpace_ewm"):
        f[f"{column}_rank"] = g[column].rank(method="min")
    for column in ("driver_season_prev_points", "constructor_season_prev_points"):
        values = _num(f, column)
        best = values.groupby([f["season"], f["round"]]).transform("max").replace(0, np.nan)
        f[f"{column}_share"] = values / best
    f["field_size"] = g["driver_id"].transform("size")
    return f.drop(columns=["_pos", "_pts"])


def history_from_results(race_results: pd.DataFrame, qualifying: pd.DataFrame | None) -> pd.DataFrame:
    """Minimal history rows (finishing order + best qualifying time) for inference-time form."""
    if race_results is None or race_results.empty:
        return pd.DataFrame(columns=HISTORY_COLUMNS)
    races = race_results.reindex(columns=["season", "round", "date", "driver_id", "constructor_id", "position_order", "points"]).copy()
    for column in ("season", "round", "position_order", "points"):
        races[column] = pd.to_numeric(races[column], errors="coerce")
    races = races.dropna(subset=["season", "round", "driver_id", "position_order"])
    if qualifying is not None and not qualifying.empty:
        q = qualifying.reindex(columns=["season", "round", "driver_id", "q1", "q2", "q3"]).copy()
        q["season"] = pd.to_numeric(q["season"], errors="coerce")
        q["round"] = pd.to_numeric(q["round"], errors="coerce")
        q["best_qualifying_time_seconds"] = q[["q1", "q2", "q3"]].apply(lambda col: col.map(parse_lap_time_seconds)).min(axis=1, skipna=True)
        races = races.merge(q[["season", "round", "driver_id", "best_qualifying_time_seconds"]].drop_duplicates(["season", "round", "driver_id"]),
                            on=["season", "round", "driver_id"], how="left")
    else:
        races["best_qualifying_time_seconds"] = np.nan
    return races


def event_features_with_history(event_frame: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Compute ranking features for target-event rows, using only earlier history rows."""
    event = event_frame.copy()
    season = pd.to_numeric(event["season"], errors="coerce").iloc[0]
    round_number = pd.to_numeric(event["round"], errors="coerce").iloc[0]
    hist = history.copy() if history is not None else pd.DataFrame(columns=HISTORY_COLUMNS)
    if not hist.empty:
        hs = pd.to_numeric(hist["season"], errors="coerce")
        hr = pd.to_numeric(hist["round"], errors="coerce")
        hist = hist[(hs < season) | ((hs == season) & (hr < round_number))]
    event["_is_target"] = True
    if "date" not in event or event["date"].isna().all():
        last = pd.to_datetime(hist.get("date"), errors="coerce").max() if not hist.empty else pd.NaT
        event["date"] = (last + pd.Timedelta(days=1)) if pd.notna(last) else pd.NaT
    # Lagged form must not see the target event's own result.
    for column in ("position_order", "points"):
        event[column] = np.nan
    combined = pd.concat([hist.assign(_is_target=False), event], ignore_index=True, sort=False)
    features = add_ranking_features(combined)
    target = features[features["_is_target"].eq(True)].drop(columns=["_is_target"])
    target.index = event_frame.index
    return target


@dataclass
class EventRanker:
    """An ensemble of XGBoost pairwise rankers plus a fitted softmax temperature."""

    features: list[str]
    models: list[Any] = field(default_factory=list)
    temperature: float = 1.0

    def score(self, frame: pd.DataFrame) -> np.ndarray:
        X = frame.reindex(columns=self.features).apply(pd.to_numeric, errors="coerce")
        total = np.zeros(len(X))
        for model in self.models:
            total += np.asarray(model.predict(X), dtype=float)
        return total / max(len(self.models), 1)

    def probabilities(self, frame: pd.DataFrame) -> np.ndarray:
        """P(rank 1) within one event via softmax(score / temperature)."""
        return softmax(self.score(frame), self.temperature)


def softmax(scores: np.ndarray, temperature: float) -> np.ndarray:
    z = np.asarray(scores, dtype=float) / max(float(temperature), 1e-6)
    z = z - np.nanmax(z)
    e = np.exp(np.nan_to_num(z, nan=-50.0))
    return e / e.sum()


def _labels(frame: pd.DataFrame, position_column: str) -> pd.Series:
    position = pd.to_numeric(frame[position_column], errors="coerce")
    return (LABEL_CAP + 1 - position).clip(lower=0)


def fit_event_ranker(
    frame: pd.DataFrame,
    features: list[str],
    position_column: str,
    seeds: Iterable[int] = (0, 1, 2),
    params: dict[str, Any] | None = None,
) -> EventRanker:
    from xgboost import XGBRanker

    data = frame.copy()
    data["_label"] = _labels(data, position_column)
    data = data.dropna(subset=["_label"]).sort_values(EVENT_KEYS, kind="mergesort")
    groups = data.groupby(EVENT_KEYS, sort=False).size().to_numpy()
    X = data.reindex(columns=features).apply(pd.to_numeric, errors="coerce")
    settings = dict(objective="rank:pairwise", n_estimators=300, max_depth=3, learning_rate=0.05,
                    subsample=0.8, colsample_bytree=0.8, min_child_weight=5, tree_method="hist", n_jobs=-1)
    settings.update(params or {})
    ranker = EventRanker(features=list(features))
    for seed in seeds:
        model = XGBRanker(random_state=int(seed), **settings)
        model.fit(X, data["_label"], group=groups)
        ranker.models.append(model)
    return ranker


def _season_blocks(frame: pd.DataFrame, first_season: int, block_size: int) -> list[tuple[int, list[int]]]:
    events = frame[EVENT_KEYS].drop_duplicates().sort_values(EVENT_KEYS)
    events = events[events["season"] >= first_season]
    blocks = []
    for season, group in events.groupby("season"):
        rounds = group["round"].astype(int).tolist()
        for start in range(0, len(rounds), block_size):
            blocks.append((int(season), rounds[start:start + block_size]))
    return blocks


def walk_forward_scores(
    frame: pd.DataFrame,
    features: list[str],
    position_column: str,
    first_season: int = 2022,
    block_size: int = 6,
    seeds: Iterable[int] = (0,),
) -> pd.Series:
    """Out-of-sample scores: for each block of rounds, train only on earlier events."""
    key = pd.to_numeric(frame["season"]) * 100 + pd.to_numeric(frame["round"])
    parts = []
    for season, rounds in _season_blocks(frame, first_season, block_size):
        start, end = season * 100 + min(rounds), season * 100 + max(rounds)
        train, test = frame[key < start], frame[(key >= start) & (key <= end)]
        if train.empty or test.empty:
            continue
        model = fit_event_ranker(train, features, position_column, seeds=seeds)
        parts.append(pd.Series(model.score(test), index=test.index))
    return pd.concat(parts) if parts else pd.Series(dtype=float)


def fit_temperature(frame: pd.DataFrame, scores: pd.Series, target_column: str) -> float:
    """Choose the softmax temperature that maximises the backtest log-likelihood of the actual winner."""
    data = frame.loc[scores.index, EVENT_KEYS + [target_column]].assign(_s=scores.to_numpy())
    events = [g for _, g in data.groupby(EVENT_KEYS) if pd.to_numeric(g[target_column], errors="coerce").eq(1).any()]
    if not events:
        return 1.0
    best_t, best_ll = 1.0, -np.inf
    for t in np.exp(np.linspace(np.log(0.05), np.log(10.0), 80)):
        ll = 0.0
        for g in events:
            p = softmax(g["_s"].to_numpy(), t)
            ll += np.log(max(p[pd.to_numeric(g[target_column], errors="coerce").eq(1).to_numpy()].sum(), 1e-9))
        if ll > best_ll:
            best_t, best_ll = float(t), ll
    return best_t


def backtest_report(frame: pd.DataFrame, scores: pd.Series, kind: str, baseline: pd.Series | None = None) -> dict[str, Any]:
    """Event-level metrics for out-of-sample scores (and an optional baseline score)."""
    from scipy.stats import spearmanr

    def _evaluate(score: pd.Series) -> dict[str, Any]:
        data = frame.loc[score.index].assign(_s=score.to_numpy())
        top1, top3, rho = [], [], []
        target = "is_winner" if kind == "race" else "is_pole"
        truth = "position_order" if kind == "race" else "qualifying_position"
        per_season: dict[int, list[float]] = {}
        for (season, _), g in data.groupby(EVENT_KEYS):
            y = pd.to_numeric(g[target], errors="coerce")
            if y.eq(1).any():
                hit = float(y.loc[g["_s"].idxmax()] == 1)
                top1.append(hit)
                per_season.setdefault(int(season), []).append(hit)
            if kind == "race":
                podium = pd.to_numeric(g["is_podium"], errors="coerce")
                if podium.eq(1).any():
                    top3.append(float(podium.loc[g.nlargest(3, "_s").index].sum() / 3.0))
            order = pd.to_numeric(g[truth], errors="coerce")
            ok = order.notna()
            if ok.sum() > 5:
                rho.append(spearmanr(-g.loc[ok, "_s"], order[ok]).correlation)
        out = {
            ("winner_top_pick_accuracy" if kind == "race" else "pole_top_pick_accuracy"): float(np.mean(top1)) if top1 else None,
            "order_spearman": float(np.nanmean(rho)) if rho else None,
            "events": len(top1),
            "by_season_top_pick": {str(k): round(float(np.mean(v)), 3) for k, v in sorted(per_season.items())},
        }
        if kind == "race":
            out["podium_top3_overlap"] = float(np.mean(top3)) if top3 else None
        return out

    report = {"model": _evaluate(scores)}
    if baseline is not None:
        report["baseline"] = _evaluate(baseline.loc[scores.index])
    return report


def plackett_luce_top_k(strengths: np.ndarray, k: int = 3, simulations: int = 4000, seed: int = 0,
                        dnf_probability: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo P(finish 1st) and P(finish top-k) under a Plackett-Luce model (Gumbel trick)."""
    rng = np.random.default_rng(seed)
    log_w = np.log(np.clip(np.asarray(strengths, dtype=float), 1e-12, None))
    n = len(log_w)
    noise = rng.gumbel(size=(simulations, n))
    keys = log_w[None, :] + noise
    if dnf_probability is not None:
        # A retirement drops the car behind every finisher (order among
        # retirements is kept), so win/top-k probabilities still sum to 1/k.
        dnf = rng.random((simulations, n)) < np.clip(np.asarray(dnf_probability, dtype=float), 0.0, 0.95)[None, :]
        keys = np.where(dnf, keys - 1e6, keys)
    order = np.argsort(-keys, axis=1)
    ranks = np.empty_like(order)
    rows = np.arange(simulations)[:, None]
    ranks[rows, order] = np.arange(n)[None, :]
    win = (ranks == 0).mean(axis=0)
    top_k = (ranks < min(k, n)).mean(axis=0)
    return win, top_k
