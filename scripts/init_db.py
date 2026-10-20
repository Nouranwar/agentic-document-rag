import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.configdb import settings
from src.database.connection import Database
from src.database.migrate import apply_migrations


def main() -> int:
    try:
        with Database(settings.require_database_url()) as db:
            applied = apply_migrations(db)
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"Applied migrations: {', '.join(applied) if applied else 'none (already up to date)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())