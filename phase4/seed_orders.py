"""seed_orders.py - Phase 4, step 4.1: (re)build a business's demo order database.

    python phase4/seed_orders.py                    # default business
    python phase4/seed_orders.py --business saffron_lane

It DELETES the old orders.db and writes fresh demo orders, so cancellations and
tickets made during test calls are wiped. Dates are relative to TODAY ("shipped
yesterday, arriving in 2 days"), so re-run it whenever the demo data looks stale.

All names, phone numbers and orders are invented. Prices follow the store's own
documents: free delivery from Rs 999 (else Rs 79), Rs 49 COD fee.
"""

import argparse
import sqlite3
import sys
from contextlib import closing
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "phase1"), str(HERE.parent / "phase3")]

from orders import SCHEMA, order_db_path   # noqa: E402

FREE_DELIVERY_FROM, DELIVERY_FEE, COD_FEE = 999, 79, 49

CUSTOMERS = [  # (id, name, phone) - invented; phones use a fake 90000 range
    (1, "Shashank Rao", "+919000000101"),
    (2, "Priya Nair", "+919000000102"),
    (3, "Arjun Singh", "+919000000103"),
    (4, "Meera Iyer", "+919000000104"),
    (5, "Rahul Gupta", "+919000000105"),
    (6, "Ananya Das", "+919000000106"),
    (7, "Vikram Joshi", "+919000000107"),
    (8, "Kavya Reddy", "+919000000108"),
    (9, "Rohan Bora", "+919000000109"),
    (10, "Neha Kapoor", "+919000000110"),
    (11, "Imran Qureshi", "+919000000111"),
]

# Day offsets from today: -3 = three days ago, +2 = in two days, None = not applicable.
# (order, customer, status, payment, city, placed, expected, shipped, delivered, cancelled,
#  note, items[(product, size, qty, price)])
ORDERS = [
    # The caller's own order from the docs example: on the way.
    ("41283095", 1, "shipped", "upi", "Mumbai", -3, +2, -1, None, None, None,
     [("cotton kurta, indigo", "M", 1, 1299)]),
    # Placed today, cash on delivery - can still be cancelled.
    ("52710468", 1, "placed", "cod", "Pune", 0, +4, None, None, None, None,
     [("king size cotton bedsheet set, 108 x 108 inches", None, 1, 1849)]),
    # Packed - can still be cancelled (prepaid, so it needs a refund).
    ("63019274", 2, "packed", "card", "Bengaluru", -1, +2, None, None, None, None,
     [("canvas sneakers, white", "UK 7", 1, 2499)]),
    ("70452816", 3, "out_for_delivery", "upi", "Delhi", -3, 0, -2, None, None, None,
     [("linen shirt, sky blue", "L", 2, 1199)]),
    # Delivered 2 days ago - inside the 15-day return window, earrings are NOT returnable.
    ("38861520", 4, "delivered", "card", "Chennai", -6, -2, -4, -2, None, None,
     [("silk dupatta, maroon", None, 1, 899), ("gold-plated jhumka earrings", None, 1, 699)]),
    # Delivered 20 days ago - outside the return window.
    ("29174603", 5, "delivered", "netbanking", "Kolkata", -25, -20, -23, -20, None, None,
     [("cotton saree, mustard", None, 1, 1599)]),
    ("84520937", 6, "cancelled", "upi", "Hyderabad", -5, None, None, None, -5,
     "cancelled by customer; refund of Rs 1,099 sent to UPI",
     [("block-print cushion covers, set of 4", None, 1, 1099)]),
    ("57093318", 7, "return_in_progress", "card", "Jaipur", -12, -7, -10, -7, None,
     "return pickup scheduled for {+1}; refund after the item reaches the warehouse",
     [("denim jacket", "XL", 1, 2299)]),
    ("46628105", 8, "refunded", "wallet", "Ahmedabad", -18, -13, -16, -13, None,
     "returned; Rs 1,298 refunded to the Saffron Lane wallet on {-4}",
     [("kids' cotton pyjama set", "6-7Y", 2, 649)]),
    # Remote area (Guwahati) - longer delivery time.
    ("91736042", 9, "shipped", "upi", "Guwahati", -4, +4, -2, None, None, None,
     [("woollen shawl, grey", None, 1, 1499)]),
    # LATE: expected two days ago, still in transit.
    ("15589730", 10, "shipped", "card", "Lucknow", -7, -2, -5, None, None, None,
     [("running shoes, black", "UK 6", 1, 2999)]),
    # Delivered yesterday, COD, under Rs 999 - good for "item arrived damaged".
    ("77310584", 11, "delivered", "cod", "Mumbai", -5, -1, -3, -1, None, None,
     [("ceramic table lamp", None, 1, 899)]),
]


def _day(today: date, offset):
    return None if offset is None else (today + timedelta(days=offset)).isoformat()


def _fill_dates(text, today: date):
    """'pickup on {+1}' -> 'pickup on Saturday, 12 December'."""
    if not text:
        return text
    from orders import spoken_date
    import re
    return re.sub(r"\{([+-]\d+)\}", lambda m: spoken_date(_day(today, int(m.group(1)))), text)


def seed(db_path: Path, today: date | None = None) -> int:
    """Wipe and rebuild db_path with the demo data. Returns the number of orders."""
    today = today or date.today()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        db_path.unlink()
    now = datetime.now().isoformat(timespec="seconds")
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.executescript(SCHEMA)
        conn.executemany("INSERT INTO customers VALUES (?, ?, ?)", CUSTOMERS)
        for (number, cust, status, pay, city, placed, expected, shipped, delivered,
             cancelled, note, items) in ORDERS:
            subtotal = sum(qty * price for _, _, qty, price in items)
            total = (subtotal + (0 if subtotal >= FREE_DELIVERY_FROM else DELIVERY_FEE)
                     + (COD_FEE if pay == "cod" else 0))
            conn.execute(
                "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (number, cust, _day(today, placed), status, pay, total, city,
                 _day(today, expected), _day(today, shipped), _day(today, delivered),
                 _day(today, cancelled), _fill_dates(note, today), now))
            conn.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)",
                             [(number, *item) for item in items])
    return len(ORDERS)


def main():
    from business import load_business
    parser = argparse.ArgumentParser(description="(Re)build the demo order database")
    parser.add_argument("--business", help="business id (default: DEFAULT_BUSINESS)")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    business = load_business(args.business)
    path = order_db_path(business)
    existed = path.exists()
    n = seed(path)
    print(f"🗄️  {business.name}: {'rebuilt' if existed else 'created'} {path.relative_to(HERE.parent)} "
          f"with {n} orders ({path.stat().st_size // 1024} KB)")
    with closing(sqlite3.connect(path)) as conn:
        for number, status, city, total, name in conn.execute(
                "SELECT o.order_number, o.status, o.delivery_city, o.total, c.name FROM orders o "
                "JOIN customers c ON c.id = o.customer_id ORDER BY o.placed_on DESC"):
            print(f"   {number}  {status:19s} {city:10s} Rs {total:>5,}  {name}")


if __name__ == "__main__":
    main()
