"""orders_test.py - Phase 4, step 4.1: test the three order functions in plain Python.

    python phase4/orders_test.py            # all checks, prints timings
    python phase4/orders_test.py --show     # also print each result dict

Runs on a THROWAWAY copy (a temp folder), so the real orders.db is never changed.
No LLM, no voice - costs nothing.
"""

import json
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "phase1"), str(HERE.parent / "phase3")]

from orders import OrderStore, normalize_order_number   # noqa: E402
from seed_orders import seed                            # noqa: E402

SHOW = "--show" in sys.argv
passed = failed = 0
timings: list[float] = []


def check(name: str, call, expect: dict):
    """Run call(), then compare the listed keys (a value may be a function -> must be True)."""
    global passed, failed
    t = time.perf_counter()
    result = call()
    timings.append((time.perf_counter() - t) * 1000)
    bad = [k for k, want in expect.items()
           if not (want(result.get(k)) if callable(want) else result.get(k) == want)]
    if bad:
        failed += 1
        print(f"❌ {name}\n     wrong: {bad}\n     got: {json.dumps(result, ensure_ascii=False)}")
    else:
        passed += 1
        print(f"✅ {name}")
    if SHOW:
        print("     " + json.dumps(result, ensure_ascii=False))
    return result


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    today = date.today()
    scratch = HERE.parent / ".tmp"                    # D: - the C: drive is nearly full
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        db = Path(tmp) / "orders.db"
        seed(db, today)
        store = OrderStore(db, today=today)

        print("— order number clean-up —")
        for raw, want in [("41283095", "41283095"), ("41 28-30 95", "41283095"),
                          ("४१२८३०९५", "41283095"), (41283095, "41283095"),
                          ("4128309", None), ("412830951", None), ("", None), (None, None)]:
            got, why = normalize_order_number(raw)
            ok = got == want
            print(f"{'✅' if ok else '❌'} {raw!r:14} -> {got!r}{'' if got else f'  ({why})'}")
            globals()["passed" if ok else "failed"] += 1

        print("— check_order_status —")
        check("shipped order: status, items, expected date, not late",
              lambda: store.check_order_status("41283095"),
              {"ok": True, "status": "shipped", "can_cancel": False, "is_late": False,
               "items": lambda v: v and v[0]["product"].startswith("cotton kurta"),
               "expected_delivery": lambda v: v and "," in v})          # "Sunday, 13 December"
        check("late order is flagged",
              lambda: store.check_order_status("15589730"), {"status": "shipped", "is_late": True})
        check("delivered order has no 'expected/late' fields",
              lambda: store.check_order_status("38861520"),
              {"status": "delivered", "delivered_on": lambda v: bool(v),
               "is_late": None, "expected_delivery": None})
        check("return in progress shows the pickup note",
              lambda: store.check_order_status("57093318"),
              {"status": "return_in_progress", "note": lambda v: v and "pickup" in v})
        check("Hindi digits work", lambda: store.check_order_status("५२७१०४६८"),
              {"ok": True, "status": "placed", "can_cancel": True})
        check("unknown number -> not_found",
              lambda: store.check_order_status("12345678"), {"ok": False, "error": "not_found"})
        check("7 digits -> invalid_order_number (says how many)",
              lambda: store.check_order_status("4128309"),
              {"ok": False, "error": "invalid_order_number", "message": lambda v: "7 digits" in v})

        print("— cancel_order —")
        check("shipped order can't be cancelled",
              lambda: store.cancel_order("41283095", "0101", "changed my mind"),
              {"ok": False, "error": "cannot_cancel", "status": "shipped"})
        check("delivered order can't be cancelled",
              lambda: store.cancel_order("38861520", "0104"), {"ok": False, "error": "cannot_cancel"})
        check("packed + card -> cancelled, refund to card",
              lambda: store.cancel_order("63019274", "0102", "ordered wrong size"),
              {"ok": True, "status": "cancelled",
               "refund": lambda v: isinstance(v, dict) and v["amount_rupees"] == 2499 and v["to"] == "card"})
        check("placed + COD -> cancelled, no refund needed",
              lambda: store.cancel_order("52710468", "0101", None),
              {"ok": True, "refund": lambda v: isinstance(v, str) and "cash on delivery" in v})
        check("second cancel -> already_cancelled",
              lambda: store.cancel_order("52710468", "0101"), {"ok": False, "error": "already_cancelled"})
        check("status now really says cancelled",
              lambda: store.check_order_status("63019274"),
              {"status": "cancelled", "can_cancel": False, "cancelled_on": lambda v: bool(v)})
        check("cancel unknown number -> not_found",
              lambda: store.cancel_order("99999999", "0101"), {"ok": False, "error": "not_found"})

        print("— create_support_ticket —")
        first = check("damaged item -> new 6-digit ticket",
                      lambda: store.create_support_ticket("77310584", "damaged",
                                                          "lamp arrived with a cracked base"),
                      {"ok": True, "already_existed": False,
                       "ticket_number": lambda v: v and len(v) == 6 and v.isdigit()})
        check("same issue again -> SAME ticket, not a new one",
              lambda: store.create_support_ticket("77310584", "damaged", "calling again"),
              {"ok": True, "already_existed": True, "ticket_number": first.get("ticket_number")})
        check("different issue on same order -> new ticket",
              lambda: store.create_support_ticket("77310584", "missing item", "bulb missing"),
              {"ok": True, "already_existed": False, "issue_type": "missing_item",
               "ticket_number": lambda v: v and v != first.get("ticket_number")})
        check("made-up issue type -> invalid_issue_type",
              lambda: store.create_support_ticket("77310584", "angry", "x"),
              {"ok": False, "error": "invalid_issue_type"})
        check("ticket for unknown order -> not_found",
              lambda: store.create_support_ticket("12345678", "other", "x"),
              {"ok": False, "error": "not_found"})

        print("— missing database —")
        try:
            OrderStore(Path(tmp) / "nope.db").check_order_status("41283095")
            print("❌ missing DB should raise"); failed_inc()
        except FileNotFoundError as e:
            print(f"✅ missing DB raises a clear error: {e}")
            globals()["passed"] += 1

    timings.sort()
    print(f"\n{passed} passed, {failed} failed | per call: median {timings[len(timings)//2]:.1f} ms, "
          f"slowest {timings[-1]:.1f} ms ({len(timings)} calls)")
    sys.exit(1 if failed else 0)


def failed_inc():
    globals()["failed"] += 1


if __name__ == "__main__":
    main()
