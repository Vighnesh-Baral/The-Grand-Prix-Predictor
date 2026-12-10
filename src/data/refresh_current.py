"""One-command refresh of the *current* season, then (optionally) retrain.

Usage (from the project root, with the venv active):

    python -m src.data.refresh_current            # update data only
    python -m src.data.refresh_current --retrain  # update data, then retrain models
    python -m src.data.refresh_current --check    # only report how stale local data is

What it does:
1. Jolpica: re-downloads only the live season(s) (cached historical seasons are
   untouched, so it stays well inside Jolpica's hourly rate limit).
2. OpenF1: syncs the live season newest-session-first and rebuilds the
   session-lap / weather tables.
3. Prints a freshness report: the last race in the calendar that has already
   happened versus the last race present in race_results.csv.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime, timezone

import pandas as pd

from src.config import FIRST_SEASON, PROCESSED_DIR

LOGGER = logging.getLogger("f1_refresh_current")


def freshness_report(now: datetime | None = None) -> dict[str, object]:
    """Compare the calendar against downloaded results without any network call."""
    now = now or datetime.now(timezone.utc)
    report: dict[str, object] = {"checked_at": now.isoformat()}
    try:
        races = pd.read_csv(PROCESSED_DIR / "races.csv")
        results = pd.read_csv(PROCESSED_DIR / "race_results.csv", usecols=["season", "round"])
    except (OSError, ValueError) as exc:
        report["error"] = f"Local tables missing or unreadable: {exc}"
        return report
    races["date"] = pd.to_datetime(races["date"], errors="coerce", utc=True)
    # A race counts as "should have results" one day after its date.
    finished = races[races["date"] + pd.Timedelta(days=1) <= now]
    if finished.empty:
        report["status"] = "no completed races in the calendar"
        return report
    last = finished.sort_values("date").iloc[-1]
    have = results.drop_duplicates()
    have_keys = set(zip(have["season"].astype(int), have["round"].astype(int)))
    missing = finished[[(int(s), int(r)) not in have_keys for s, r in zip(finished["season"], finished["round"])]]
    missing = missing[missing["season"] >= now.year - 1]
    report.update({
        "last_completed_race": f"{int(last['season'])} R{int(last['round'])} {last.get('race_name', '')}",
        "missing_completed_races": [
            f"{int(r.season)} R{int(r.round)} {r.race_name}" for r in missing.itertuples()
        ],
        "status": "up to date" if missing.empty else "STALE",
    })
    try:
        laps = pd.read_csv(PROCESSED_DIR / "session_laps.csv", usecols=["season", "round"])
        laps_cur = laps[laps["season"] == now.year]
        report["lap_data_rounds_current_season"] = int(laps_cur["round"].nunique())
    except (OSError, ValueError):
        report["lap_data_rounds_current_season"] = 0
    return report


def refresh(seasons: list[int], openf1: bool = True, include_practice: bool = True) -> dict[str, object]:
    from src.data.build_dataset import build_dataset

    summary: dict[str, object] = {}
    start, end = min(seasons), max(seasons)
    LOGGER.info("Refreshing Jolpica data for %s-%s", start, end)
    # Live seasons expire from the cache automatically (see JolpicaClient), so
    # refresh=False is correct here and avoids re-downloading every page.
    tables = build_dataset(start, end, include_practice=include_practice, refresh=False)
    summary["jolpica_rows"] = {k: int(len(v)) for k, v in tables.items()}

    if openf1 and end >= 2023:
        from src.data.openf1_sync import OpenF1Sync

        LOGGER.info("Syncing OpenF1 sessions for %s-%s (newest first)", max(start, 2023), end)
        summary["openf1"] = OpenF1Sync().sync(max(start, 2023), end)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    now = datetime.now(timezone.utc)
    parser.add_argument("--season", type=int, action="append", help="Season(s) to refresh. Default: the current season (plus last season in Jan/Feb).")
    parser.add_argument("--no-openf1", action="store_true", help="Skip the OpenF1 lap/weather sync.")
    parser.add_argument("--no-practice", action="store_true", help="Skip Jolpica alpha practice classifications.")
    parser.add_argument("--retrain", action="store_true", help="Retrain all models after refreshing.")
    parser.add_argument("--check", action="store_true", help="Only print the freshness report.")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

    if args.check:
        print(json.dumps(freshness_report(), indent=2))
        return
    seasons = args.season or ([now.year - 1, now.year] if now.month <= 2 else [now.year])
    seasons = [s for s in seasons if s >= FIRST_SEASON]
    summary = refresh(seasons, openf1=not args.no_openf1, include_practice=not args.no_practice)
    summary["freshness"] = freshness_report()
    print(json.dumps(summary, indent=2, default=str))
    if args.retrain:
        from src.models.train_models import train_all_models

        LOGGER.info("Retraining models on refreshed data")
        metrics = train_all_models()
        print(json.dumps(metrics.get("backtest_summary", {}), indent=2, default=str))


if __name__ == "__main__":
    main()
