"""2026 winners/podiums, standings wins and flags: guards for the position_order and nationality fixes."""
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.data.nationality import constructor_flag, driver_flag, nationality_lookup
from src.data.normalize import normalize_race_results
from src.historical.gp_history import build_gp_history

PROCESSED = "data/processed"


def _results():
    return pd.read_csv(f"{PROCESSED}/race_results.csv", low_memory=False)


def test_jolpica_record_without_positionorder_keeps_classification():
    record = {"race": {"season": "2026", "round": "1"}, "Driver": {"driverId": "russell"},
              "Constructor": {"constructorId": "mercedes"}, "position": "1", "points": "25"}
    assert normalize_race_results([record]).loc[0, "position_order"] == 1


def test_positionorder_still_preferred_when_present():
    record = {"race": {"season": "2019", "round": "1"}, "Driver": {"driverId": "x"}, "Constructor": {"constructorId": "y"},
              "position": "3", "positionOrder": "3"}
    assert normalize_race_results([record]).loc[0, "position_order"] == 3


def test_every_classified_race_has_one_winner_and_a_full_podium():
    rr = _results()
    order = pd.to_numeric(rr["position_order"], errors="coerce")
    for (season, rnd), idx in rr.groupby(["season", "round"]).groups.items():
        positions = order.loc[idx]
        assert (positions == 1).sum() == 1, f"{season} R{rnd} winner"
        assert positions.between(1, 3).sum() == 3, f"{season} R{rnd} podium"


def test_gp_history_shows_2026_winners_from_official_classification():
    races = pd.read_csv(f"{PROCESSED}/races.csv")
    rr = _results()
    rows_2026 = races[races["season"] == 2026]
    assert len(rows_2026) > 0
    for event in rows_2026.itertuples():
        hist = build_gp_history(races, rr, None, event.circuit_id, first_season=2026, race_name=event.race_name)
        row = hist[hist["season"] == 2026].iloc[0]
        official = rr[(rr["season"] == 2026) & (rr["round"] == event.round) & (pd.to_numeric(rr["position"]) == 1)]
        assert row["winner"] == official.iloc[0]["driver_name"]
        assert len(row["podium"].split(" · ")) == 3 and row["result_status"] == "Classified"


def test_gp_history_falls_back_to_position_when_positionorder_missing():
    races = pd.DataFrame([{"season": 2030, "round": 1, "race_name": "Test GP", "circuit_id": "c", "date": "2030-01-01"}])
    rr = pd.DataFrame([{"season": 2030, "round": 1, "driver_name": n, "position": p, "position_order": None}
                       for p, n in [(1, "A"), (2, "B"), (3, "C")]])
    row = build_gp_history(races, rr, None, "c", first_season=2030).iloc[0]
    assert row["winner"] == "A" and row["podium"] == "A · B · C"


def test_unraced_future_event_is_pending_not_blank():
    races = pd.DataFrame([{"season": 2099, "round": 1, "race_name": "Future GP", "circuit_id": "f", "date": "2099-01-01"}])
    rr = pd.DataFrame([{"season": 2026, "round": 1, "driver_name": "A", "position": 1, "position_order": 1}])
    row = build_gp_history(races, rr, None, "f", first_season=2099).iloc[0]
    assert row["winner"] == "Not available" and row["result_status"] == "Pending"


def test_standings_wins_sum_to_completed_races():
    client = TestClient(app)
    rr = _results()
    completed = rr[rr["season"] == 2026][["round"]].drop_duplicates().shape[0]
    body = client.get("/api/standings?season=2026").json()
    assert sum(d["wins"] for d in body["drivers"]) == completed
    assert sum(c["wins"] for c in body["constructors"]) == completed
    assert len(body["drivers"]) == rr[rr["season"] == 2026]["driver_id"].nunique()   # no 20-driver cap


def test_every_driver_and_constructor_in_results_has_a_flag():
    rr = _results()
    missing = [r.driver_name for r in rr.drop_duplicates("driver_id").itertuples() if not driver_flag(r.driver_id, r.driver_name)]
    missing += [r.constructor_name for r in rr.drop_duplicates("constructor_id").itertuples() if not constructor_flag(r.constructor_id, r.constructor_name)]
    assert missing == []


@pytest.mark.parametrize("name,iso", [("Nico Hülkenberg", "de"), ("Nico Hulkenberg", "de"), ("Kimi Antonelli", "it")])
def test_name_variants_resolve_to_the_same_flag(name, iso):
    assert driver_flag("driver_opaque_provider_id", name) == iso


def test_unknown_driver_gets_no_flag_rather_than_a_guess():
    assert driver_flag("nobody", "Robert Shwartzman") is None
    assert nationality_lookup()["sources"]["api_drivers"] > 0
