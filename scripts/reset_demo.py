"""Start every demo clean: clears the mock OMS (orders, tasks, insights, call logs).

  python -m scripts.reset_demo           # asks first; keeps a backup copy of the database
  python -m scripts.reset_demo --yes     # no question (for scripts)

Safe while the voice server is running: tables are emptied in place, not the file deleted.
"""
import shutil
import sys
from datetime import datetime

from app import config
from app.oms import OMS


def main():
    db = config.OMS_DB_PATH
    if "--yes" not in sys.argv:
        if input(f"Clear all orders, tasks, insights and call logs in {db.name}? [y/N] ").strip().lower() != "y":
            print("Nothing changed.")
            return
    if db.exists():
        backup = db.with_name(f"oms.backup-{datetime.now():%Y%m%d-%H%M%S}.sqlite3")
        shutil.copy2(db, backup)
        print(f"Backup: {backup.name}")
    removed = OMS(db).reset()
    print("Cleared:", ", ".join(f"{k} {v}" for k, v in removed.items()))


if __name__ == "__main__":
    main()
