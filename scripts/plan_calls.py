"""Print and save today's call queue: who to call, in what order, and why.

Usage:  python -m scripts.plan_calls   (writes call_queue.csv)
"""
import csv

from app import config
from app.data import audit, get_store
from app.recommend import call_queue


def main():
    store = get_store()
    q = call_queue(store)
    with open(config.ROOT / "call_queue.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["retailer_id", "name", "action", "priority", "window", "language", "reason"])
        w.writeheader()
        for row in q:
            w.writerow({k: row.get(k, "") for k in w.fieldnames})
    calls = [x for x in q if x["action"] == "CALL_TODAY"]
    later = [x for x in q if x["action"] == "LATER_THIS_WEEK"]
    skipped = [x for x in q if x["action"] == "SKIP"]
    print(f"Today = {config.TODAY}. Call today: {len(calls)} (capacity {config.CALLS_PER_DAY}); "
          f"later this week: {len(later)}; skipped: {len(skipped)}.\n")
    for x in calls[:10]:
        print(f"{x['retailer_id']}  {x['name']:<26} {x['language']:<9} {x['window']}  prio={x['priority']:>6}  {x['reason']}")
    print("\nSkipped:", ", ".join(f"{x['retailer_id']} ({x['reason']})" for x in skipped))
    print("\nData audit:")
    for f in audit(store):
        print(" -", f)


if __name__ == "__main__":
    main()
