#!/usr/bin/env python3
"""
One-off migration: stop the 30-day TTL from deleting unfinished incidents.

The old code created a TTL index on `createdAt` (index `createdAt_1`,
expireAfterSeconds=2592000), so MongoDB deleted every incident after 30 days,
including Open / Escalated / InProgress ones. Retention now uses TTL indexes
on `resolvedAt` and `closedAt` (created by database._create_indexes), which
only expire finished incidents.

This script drops the old TTL index and ensures the new ones exist. It is a
dry run unless --apply is given. Coordinate with the backend team first: the
incidents collection is shared.

Usage:
  python3 scripts/migrate_incident_ttl.py            # show what would change
  python3 scripts/migrate_incident_ttl.py --apply    # make the change
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import database  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="drop the old TTL index (default: dry run)")
    args = ap.parse_args()

    col = database._get_db()[database.INCIDENTS_COLLECTION]
    old = [
        ix for ix in col.list_indexes()
        if dict(ix["key"]) == {"createdAt": 1} and "expireAfterSeconds" in ix
    ]
    if not old:
        print("No createdAt TTL index found — nothing to drop.")
    for ix in old:
        days = ix["expireAfterSeconds"] / 86400
        print(f"Found TTL index {ix['name']!r} on createdAt ({days:.0f} days) — deletes incidents in ANY state.")
        if args.apply:
            col.drop_index(ix["name"])
            print(f"Dropped {ix['name']!r}.")
    if args.apply:
        database._create_indexes(database._get_db())
        print("Ensured resolvedAt / closedAt retention TTL indexes.")
    else:
        print("Dry run. Re-run with --apply to make the change.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
