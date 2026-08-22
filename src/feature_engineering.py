"""
feature_engineering.py
======================
Step 3 runner -- build the modeling feature table and store it in the
database.

Computes all features from ``src/features.py`` on the clean tables and writes
them to the ``modeling_features`` table (idempotently -- the table is
replaced on each run). Also prints a summary of the five required feature
families so the output doubles as a step log.

Run with::

    python src/feature_engineering.py       # any Python with pandas
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import FEATURE_GROUPS, build_features  # noqa: E402
from kronos_utils import DB_PATH, _connect  # noqa: E402


def main() -> None:
    df = build_features()
    print(f"Built {len(df)} rows, {df.index.min().date()} -> {df.index.max().date()}")
    print("\nFeature families:")
    for group, cols in FEATURE_GROUPS.items():
        print(f"  {group:<20} {', '.join(cols)}")

    out = df.reset_index()
    with _connect() as con:
        con.execute("DROP TABLE IF EXISTS modeling_features")
        out.to_sql("modeling_features", con, index=False)
    print(f"\nStored {len(out)} rows -> table 'modeling_features' in {DB_PATH}")

    n_complete = df.dropna(subset=[c for cols in FEATURE_GROUPS.values() for c in cols]).shape[0]
    print(f"Complete feature rows (no NaN): {n_complete}")


if __name__ == "__main__":
    main()
