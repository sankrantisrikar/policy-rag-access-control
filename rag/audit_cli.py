"""Print audit log rows. Usage: python -m rag.audit_cli [--user U] [--doc DOC_ID] [--limit N]"""
from __future__ import annotations

import argparse
import json

from .config import Settings
from .store import Store


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=Settings().db_path)
    parser.add_argument("--user")
    parser.add_argument("--doc", help="only rows where this doc id was retrieved")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    for row in Store(args.db).audit_rows(user=args.user, doc_id=args.doc, limit=args.limit):
        print(json.dumps(row))


if __name__ == "__main__":
    main()
