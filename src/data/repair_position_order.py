"""Fill missing ``position_order`` from the official ``position`` in race/sprint result tables.

Root cause: the Jolpica-F1 API (used for 2026 and for all sprints) returns ``position`` but no
``positionOrder``; only the bulk Ergast archive behind 2018-2025 race rows carries ``positionOrder``.
Across all 3,458 rows where both exist the two values are identical, so this is a copy of the
official classification, not an inference.  Downstream code (winners, podiums, standings wins,
current-season form features) reads ``position_order`` and silently dropped rows without it.

Only empty ``position_order`` cells are written; every other byte of each CSV is preserved.
Idempotent: ``python -m src.data.repair_position_order``.
"""
from __future__ import annotations

import csv
import io
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TABLES = [ROOT / "data" / folder / f"{name}.csv"
          for folder in ("processed", "raw") for name in ("race_results", "sprint_results")]


def repair(path: Path) -> int:
    if not path.exists():
        return 0
    raw = path.read_bytes()
    newline = "\r\n" if b"\r\n" in raw else "\n"
    text = raw.decode("utf-8-sig") if raw.startswith(b"\xef\xbb\xbf") else raw.decode("utf-8")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    if not rows:
        return 0
    header = rows[0]
    if "position_order" not in header or "position" not in header:
        return 0
    i_order, i_pos = header.index("position_order"), header.index("position")
    changed = 0
    for row in rows[1:]:
        if len(row) <= max(i_order, i_pos) or row[i_order].strip():
            continue
        try:
            value = int(float(row[i_pos]))
        except ValueError:
            continue
        row[i_order] = f"{value}.0"           # matches the existing float-formatted column
        changed += 1
    if changed:
        out = io.StringIO(newline="")
        csv.writer(out, lineterminator=newline).writerows(rows)
        data = out.getvalue().encode("utf-8")
        if raw.startswith(b"\xef\xbb\xbf"):
            data = b"\xef\xbb\xbf" + data
        tmp = path.with_suffix(".csv.tmp")
        tmp.write_bytes(data)
        tmp.replace(path)
    return changed


def main() -> None:
    for path in TABLES:
        print(f"{path.relative_to(ROOT)}: filled {repair(path)} position_order value(s)")


if __name__ == "__main__":
    main()
