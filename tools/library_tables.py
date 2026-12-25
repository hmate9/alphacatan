#!/usr/bin/env python3
"""Turns a self-play library into queryable tables.

  .venv/bin/python tools/library_tables.py [--library runs/library]
  .venv/bin/python tools/library_tables.py --sql "select seat, avg(won) from seats group by 1 order by 1"

1. `catan_agent library-export` replays every new or grown games_NNNNN.jsonl
   into CSV tables (exact replays of the saved actions);
2. each CSV becomes Parquet under <library>/parquet/<table>/ (the CSV is removed);
3. <library>/library.duckdb gets views over them: games, seats, turns, events.

Columns are documented in src/library_export.cpp. Seats are numbered in turn
order (seat 0 places first and moves first). Resources: 0 wood, 1 brick,
2 sheep, 3 wheat, 4 ore; development cards: 0 knight, 1 victory point,
2 road building, 3 year of plenty, 4 monopoly; ports: -1 none, 0-4 the 2:1
for that resource, 5 the generic 3:1.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
TABLES = ["games", "seats", "turns", "events"]


def build(library: Path, binary: Path) -> None:
    result = subprocess.run([str(binary), "library-export", "--library", str(library)], text=True)
    if result.returncode not in (0, 2):
        sys.exit("library-export failed")
    csv_dir, pq_dir = library / "tables", library / "parquet"
    con = duckdb.connect()
    converted = 0
    for table in TABLES:
        (pq_dir / table).mkdir(parents=True, exist_ok=True)
        for csv in sorted(csv_dir.glob(f"{table}_*.csv")):
            out = pq_dir / table / (csv.stem + ".parquet")
            con.execute(f"COPY (SELECT * FROM read_csv('{csv}', header=true, sample_size=-1)) TO '{out}' (FORMAT parquet, COMPRESSION zstd)")
            csv.unlink()
            converted += 1
    con.close()
    db = duckdb.connect(str(library / "library.duckdb"))
    for table in TABLES:
        if any((pq_dir / table).glob("*.parquet")):
            db.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet('{(pq_dir / table).resolve()}/*.parquet', union_by_name=true)")
    games = db.execute("SELECT count(*) FROM games").fetchone()[0] if any((pq_dir / "games").glob("*.parquet")) else 0
    db.close()
    print(f"converted {converted} table file(s); {library / 'library.duckdb'} covers {games} games")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--library", type=Path, default=ROOT / "runs/library")
    parser.add_argument("--binary", type=Path, default=ROOT / "build-az/catan_agent",
                        help="any catan_agent build (one without LibTorch works too)")
    parser.add_argument("--sql", help="run a query against the library instead of building it")
    args = parser.parse_args()
    if args.sql:
        db = duckdb.connect(str(args.library / "library.duckdb"), read_only=True)
        print(db.execute(args.sql).df().to_string(index=False))
        return 0
    build(args.library, args.binary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
