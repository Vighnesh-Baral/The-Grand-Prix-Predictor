"""Central driver/constructor nationality lookup used for every flag in the UI.

Priority:
1. ``nationality`` fields returned by the Jolpica-F1 API (cached under ``data/cache/jolpica``).
2. ``MANUAL_*`` reference tables for IDs/names the cache does not cover (2018-2025 drivers who left
   before the cached seasons, and FP1-only reserve drivers that appear in practice tables).
Anything not in either source gets no flag: nationalities are never inferred from names or teams.

Lookups are by canonical ID first, then by an accent- and case-insensitive name key, because
practice tables use provider-specific IDs (``driver_xxxx``) for the same people.
"""
from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
JOLPICA_CACHE = ROOT / "data" / "cache" / "jolpica"
PROCESSED = ROOT / "data" / "processed"

# Ergast/Jolpica demonyms -> ISO 3166-1 alpha-2 (lowercase, as used by the flag images).
DEMONYM_ISO = {
    "American": "us", "Argentine": "ar", "Argentinian": "ar", "Australian": "au", "Austrian": "at",
    "Belgian": "be", "Brazilian": "br", "British": "gb", "Bulgarian": "bg", "Canadian": "ca",
    "Chinese": "cn", "Danish": "dk", "Dutch": "nl", "Estonian": "ee", "Finnish": "fi", "French": "fr",
    "German": "de", "Indian": "in", "Indonesian": "id", "Irish": "ie", "Israeli": "il", "Italian": "it",
    "Japanese": "jp", "Malaysian": "my", "Mexican": "mx", "Monegasque": "mc", "New Zealander": "nz",
    "Polish": "pl", "Portuguese": "pt", "Russian": "ru", "Spanish": "es", "Swedish": "se", "Swiss": "ch",
    "Thai": "th",
}

# Drivers in the 2018-2025 race/qualifying tables that the cached API responses do not cover.
MANUAL_DRIVERS = {
    "aitken": "British", "brendon_hartley": "New Zealander", "de_vries": "Dutch", "doohan": "Australian",
    "ericsson": "Swedish", "giovinazzi": "Italian", "grosjean": "French", "kevin_magnussen": "Danish",
    "kubica": "Polish", "kvyat": "Russian", "latifi": "Canadian", "mazepin": "Russian",
    "mick_schumacher": "German", "pietro_fittipaldi": "Brazilian", "raikkonen": "Finnish",
    "ricciardo": "Australian", "sargeant": "American", "sirotkin": "Russian", "vandoorne": "Belgian",
    "vettel": "German", "zhou": "Chinese",
}
# FP1-only drivers, keyed by name (practice tables have no shared driver ID).  Drivers whose
# racing nationality is ambiguous are deliberately left out.
MANUAL_DRIVER_NAMES = {
    "Alex Palou": "Spanish", "Alexander Dunne": "Irish", "Antonio Fuoco": "Italian", "Artem Markelov": "Russian",
    "Arthur Leclerc": "Monegasque", "Ayumu Iwasa": "Japanese", "Callum Ilott": "British", "Colton Herta": "American",
    "Dino Beganovic": "Swedish", "Felipe Drugovich": "Brazilian", "Frederik Vesti": "Danish", "Gabriele Mini": "Italian",
    "Jak Crawford": "American", "Jake Dennis": "British", "Juri Vips": "Estonian", "Leonardo Fornaroli": "Italian",
    "Luke Browning": "British", "Naoki Yamamoto": "Japanese", "Nikola Tsolov": "Bulgarian", "Patricio O'Ward": "Mexican",
    "Paul Aron": "Estonian", "Roy Nissany": "Israeli", "Sean Gelael": "Indonesian", "Theo Pourchaire": "French",
    "Victor Martins": "French", "Zak O'Sullivan": "British", "Freddie Slater": "British", "Cian Shields": "British",
}
# Same person, different spelling in a source.
DRIVER_NAME_ALIASES = {"Kimi Antonelli": "antonelli", "Nico Hulkenberg": "hulkenberg", "Sergio Perez": "perez",
                       "Nyck De Vries": "de_vries"}
MANUAL_CONSTRUCTORS = {
    "alfa": "Swiss", "alphatauri": "Italian", "force_india": "Indian", "racing_point": "British",
    "renault": "French", "sauber": "Swiss", "toro_rosso": "Italian",
}
CONSTRUCTOR_NAME_ALIASES = {
    "Red Bull Racing": "red_bull", "Racing Bulls": "rb", "RB": "rb", "Visa Cash App RB": "rb",
    "Kick Sauber": "sauber", "Stake F1 Team Kick Sauber": "sauber", "Alfa Romeo Racing": "alfa", "Alpine": "alpine",
}


def name_key(value: Any) -> str:
    """'Nico Hülkenberg' and 'NICO HULKENBERG' -> 'nicohulkenberg'."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = unicodedata.normalize("NFKD", str(value)).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-z0-9]", "", text.lower())


def _iso(nationality: str | None) -> str | None:
    return DEMONYM_ISO.get(str(nationality).strip()) if nationality else None


def _from_cache() -> tuple[dict[str, str], dict[str, str]]:
    drivers: dict[str, str] = {}
    constructors: dict[str, str] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("driverId") and node.get("nationality"):
                drivers[str(node["driverId"])] = str(node["nationality"])
            if node.get("constructorId") and node.get("nationality"):
                constructors[str(node["constructorId"])] = str(node["nationality"])
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in sorted(JOLPICA_CACHE.glob("*.json")) if JOLPICA_CACHE.exists() else []:
        try:
            walk(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            continue
    return drivers, constructors


def _read(name: str, columns: list[str]) -> pd.DataFrame:
    path = PROCESSED / name
    if not path.exists():
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path, low_memory=False)
    return frame.reindex(columns=columns)


@lru_cache(maxsize=1)
def nationality_lookup() -> dict[str, Any]:
    api_drivers, api_constructors = _from_cache()
    driver_nat = {**MANUAL_DRIVERS, **api_drivers}             # API wins over the manual table
    constructor_nat = {**MANUAL_CONSTRUCTORS, **api_constructors}

    drivers = {k: _iso(v) for k, v in driver_nat.items() if _iso(v)}
    constructors = {k: _iso(v) for k, v in constructor_nat.items() if _iso(v)}

    driver_names: dict[str, str] = {}
    constructor_names: dict[str, str] = {}
    for table in ("race_results.csv", "qualifying_results.csv", "sprint_results.csv"):
        frame = _read(table, ["driver_id", "driver_name", "constructor_id", "constructor_name"])
        for row in frame.dropna(subset=["driver_id", "driver_name"]).drop_duplicates(["driver_id", "driver_name"]).itertuples():
            if row.driver_id in drivers:
                driver_names.setdefault(name_key(row.driver_name), drivers[row.driver_id])
        for row in frame.dropna(subset=["constructor_id", "constructor_name"]).drop_duplicates(["constructor_id", "constructor_name"]).itertuples():
            if row.constructor_id in constructors:
                constructor_names.setdefault(name_key(row.constructor_name), constructors[row.constructor_id])
    for name, driver_id in DRIVER_NAME_ALIASES.items():
        if driver_id in drivers:
            driver_names.setdefault(name_key(name), drivers[driver_id])
    for name, nationality in MANUAL_DRIVER_NAMES.items():
        if _iso(nationality):
            driver_names.setdefault(name_key(name), _iso(nationality))
    for name, constructor_id in CONSTRUCTOR_NAME_ALIASES.items():
        if constructor_id in constructors:
            constructor_names.setdefault(name_key(name), constructors[constructor_id])

    return {
        "drivers": dict(sorted(drivers.items())), "driver_names": dict(sorted(driver_names.items())),
        "constructors": dict(sorted(constructors.items())), "constructor_names": dict(sorted(constructor_names.items())),
        "sources": {"api": "Jolpica-F1 nationality fields (local cache)", "api_drivers": len(api_drivers),
                    "api_constructors": len(api_constructors),
                    "manual": "Reference table in src/data/nationality.py for IDs the cache does not cover"},
    }


def driver_flag(driver_id: Any = None, driver_name: Any = None) -> str | None:
    lookup = nationality_lookup()
    return lookup["drivers"].get(str(driver_id)) or lookup["driver_names"].get(name_key(driver_name))


def constructor_flag(constructor_id: Any = None, constructor_name: Any = None) -> str | None:
    lookup = nationality_lookup()
    return lookup["constructors"].get(str(constructor_id)) or lookup["constructor_names"].get(name_key(constructor_name))
