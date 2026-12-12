"""orders.py - Phase 4, step 4.1: the order "backend" the agent's tools will call.

A real store has an order system (Shopify, a custom DB, an ERP...). We fake one with
SQLite - a whole database in ONE file, built into Python, no server to run. Each
business gets its own file:

    businesses/saffron_lane/data/orders.db     (built by seed_orders.py, not committed)

The three functions below are what Gemini will be allowed to call (step 4.2):

    check_order_status(order_number)
    cancel_order(order_number, phone_last4, reason)
    create_support_ticket(order_number, issue_type, description)
    request_callback(phone_number, reason, summary, order_number)      (Phase 6)

Design rules, because an LLM is the one calling them:
  * They NEVER raise for a caller mistake - they return {"ok": False, "error": ...,
    "message": ...} so the LLM can say something sensible ("that number has 7
    digits, can you repeat it?").
  * Business rules live HERE, not in the prompt. "Only cancel before shipping" is
    enforced by the UPDATE itself - even if the LLM is tricked or confused, a shipped
    order cannot be cancelled.
  * Results are small, JSON-friendly dicts with dates already spelled out
    ("Sunday, 13 December") - the LLM just reads them out.
  * A fresh sqlite connection per call: the functions will run in a worker thread
    (asyncio.to_thread) and sqlite connections shouldn't be shared across threads.

Phase 6 - who may do what:
  * LOOKING UP an order needs only its number - the result has no address, phone or
    name, so a stranger who guesses a number learns little.
  * CANCELLING changes the order, so it also needs the LAST 4 DIGITS of the phone
    number on the order, checked here against the customers table. Banks and couriers
    do the same on the phone. Wrong digits 3 times in one call -> locked for that call
    (tools.py counts them), so nobody can just try 0000, 0001, 0002...
  * A CALLBACK (hand-off to a person) is saved in the callbacks table for the support
    team - the "human handoff" of a voice agent that can't transfer calls.
"""

import random
import re
import sqlite3
from contextlib import closing
from datetime import date, datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id     INTEGER PRIMARY KEY,
    name   TEXT NOT NULL,
    phone  TEXT NOT NULL UNIQUE           -- Phase 5/6: match the caller ID
);
CREATE TABLE IF NOT EXISTS orders (
    order_number      TEXT PRIMARY KEY CHECK (length(order_number) = 8),
    customer_id       INTEGER NOT NULL REFERENCES customers(id),
    placed_on         TEXT NOT NULL,      -- ISO dates: 2026-12-11
    status            TEXT NOT NULL CHECK (status IN ('placed', 'packed', 'shipped',
                          'out_for_delivery', 'delivered', 'cancelled',
                          'return_in_progress', 'refunded')),
    payment_method    TEXT NOT NULL CHECK (payment_method IN
                          ('upi', 'card', 'netbanking', 'wallet', 'cod')),
    total             INTEGER NOT NULL,   -- whole rupees, incl. delivery/COD fees
    delivery_city     TEXT NOT NULL,
    expected_delivery TEXT,
    shipped_on        TEXT,
    delivered_on      TEXT,
    cancelled_on      TEXT,
    note              TEXT,               -- extra detail, e.g. return pickup date
    updated_at        TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS order_items (
    order_number  TEXT NOT NULL REFERENCES orders(order_number),
    product       TEXT NOT NULL,
    size          TEXT,
    qty           INTEGER NOT NULL DEFAULT 1,
    price         INTEGER NOT NULL        -- per item, rupees
);
CREATE TABLE IF NOT EXISTS tickets (
    ticket_number TEXT PRIMARY KEY,       -- 6 digits
    order_number  TEXT NOT NULL REFERENCES orders(order_number),
    issue_type    TEXT NOT NULL,
    description   TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'open',
    created_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS callbacks (     -- Phase 6: "a person will call you back"
    id            INTEGER PRIMARY KEY,
    phone         TEXT NOT NULL,          -- +91XXXXXXXXXX, the number to call back
    order_number  TEXT REFERENCES orders(order_number),   -- NULL = not about one order
    reason        TEXT NOT NULL,
    summary       TEXT NOT NULL,          -- what the person calling back needs to know
    status        TEXT NOT NULL DEFAULT 'pending',
    created_at    TEXT NOT NULL
);
"""

# What each status means, in words the LLM can pass on.
STATUS_MEANING = {
    "placed": "order received, not packed yet",
    "packed": "packed at the warehouse, waiting for the courier",
    "shipped": "on the way with the courier",
    "out_for_delivery": "with the delivery person, arriving today",
    "delivered": "delivered",
    "cancelled": "cancelled",
    "return_in_progress": "return requested, pickup arranged",
    "refunded": "returned and refunded",
}
# 4.4: after a damage ticket she still said "report it in the app with photos" (the
# knowledge base's self-service route) - the ticket IS the report.
TICKET_NEXT_STEP = ("the support team will contact the customer about this ticket; "
                    "they do NOT need to report the same problem again in the app")
CANCELLABLE = ("placed", "packed")                 # the rule: only before shipping
IN_TRANSIT = ("placed", "packed", "shipped", "out_for_delivery")

PAYMENT_NAMES = {"upi": "UPI", "card": "card", "netbanking": "net banking",
                 "wallet": "Saffron Lane wallet", "cod": "cash on delivery"}

ISSUE_TYPES = ("damaged", "wrong_item", "missing_item", "not_received",
               "refund_delay", "other")
CALLBACK_REASONS = ("asked_for_person", "still_unhappy", "cannot_help_on_call", "other")
# Support hours are 9 AM - 9 PM (knowledge/about_and_support.md).
CALLBACK_WHEN = ("a member of the support team will call them back within 2 hours if it's "
                 "between 9 AM and 9 PM, otherwise the next morning after 9 AM")

_DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def spoken_date(iso: str | None) -> str | None:
    """'2026-12-13' -> 'Sunday, 13 December' (callers want the weekday, not the year)."""
    if not iso:
        return None
    d = date.fromisoformat(iso)
    return f"{d:%A}, {d.day} {d:%B}"


def normalize_order_number(raw) -> tuple[str | None, str | None]:
    """'41 28-30 95', '४१२८३०९५', 41283095 -> ('41283095', None); bad -> (None, why)."""
    digits = re.sub(r"[^0-9]", "", str(raw or "").translate(_DEVANAGARI_DIGITS))
    if len(digits) == 8:
        return digits, None
    if not digits:
        return None, "no digits were given; order numbers have 8 digits"
    return None, f"got {len(digits)} digits ({digits}); order numbers have exactly 8 digits"


def normalize_phone(raw) -> tuple[str | None, str | None]:
    """An Indian mobile number: '98765 43210', '+91 98765-43210', '098765...' ->
    ('+919876543210', None); anything else -> (None, why)."""
    digits = re.sub(r"[^0-9]", "", str(raw or "").translate(_DEVANAGARI_DIGITS))
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    elif len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) != 10:
        return None, (f"got {len(digits)} digits; a mobile number has 10 digits - ask for it again"
                      if digits else "no number was given - ask for their 10-digit mobile number")
    if digits[0] not in "6789":
        return None, "Indian mobile numbers start with 6, 7, 8 or 9 - ask them to say it again"
    return "+91" + digits, None


def normalize_last4(raw) -> str | None:
    digits = re.sub(r"[^0-9]", "", str(raw or "").translate(_DEVANAGARI_DIGITS))
    return digits if len(digits) == 4 else None


def _err(error: str, message: str, **extra) -> dict:
    return {"ok": False, "error": error, "message": message, **extra}


class OrderStore:
    """One business's order database. Cheap to create - it only remembers the path."""

    def __init__(self, db_path: Path, today=None):
        self.db_path = Path(db_path)
        self._today = today              # tests can pin "today"; None = the real date
        self._schema_ok = False

    # ---- helpers -------------------------------------------------------------------
    def today(self) -> date:
        return self._today() if callable(self._today) else (self._today or date.today())

    def _connect(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"{self.db_path} not found - run: python phase4/seed_orders.py")
        conn = sqlite3.connect(self.db_path, timeout=5)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        if not self._schema_ok:          # a DB seeded before Phase 6 gets the new table
            conn.executescript(SCHEMA)   # (all "IF NOT EXISTS": safe to repeat)
            self._schema_ok = True
        return conn

    def _order(self, conn, number: str):
        return conn.execute(
            "SELECT o.*, c.name AS customer_name FROM orders o "
            "JOIN customers c ON c.id = o.customer_id WHERE o.order_number = ?",
            (number,)).fetchone()

    @staticmethod
    def _not_found(number: str) -> dict:
        return _err("not_found", f"no order {number} - ask the caller to check the number "
                                 f"(it's in the order email / SMS, or My Orders in the app)",
                    order_number=number)

    # ---- tool 1 ----------------------------------------------------------------------
    def check_order_status(self, order_number) -> dict:
        number, why = normalize_order_number(order_number)
        if not number:
            return _err("invalid_order_number", why)
        with closing(self._connect()) as conn:
            o = self._order(conn, number)
            if o is None:
                return self._not_found(number)
            items = conn.execute("SELECT product, size, qty, price FROM order_items "
                                 "WHERE order_number = ?", (number,)).fetchall()

        today = self.today()
        expected = o["expected_delivery"]
        late = (o["status"] in IN_TRANSIT and expected is not None
                and date.fromisoformat(expected) < today)
        result = {
            "ok": True,
            "order_number": number,
            "status": o["status"],
            "status_meaning": STATUS_MEANING[o["status"]],
            "items": [{"product": i["product"], "size": i["size"], "qty": i["qty"],
                       "price_rupees": i["price"]} for i in items],
            "total_rupees": o["total"],
            "payment": PAYMENT_NAMES[o["payment_method"]],
            "delivery_city": o["delivery_city"],
            "placed_on": spoken_date(o["placed_on"]),
            "can_cancel": o["status"] in CANCELLABLE,
            "today": spoken_date(today.isoformat()),
        }
        # Only the dates that matter for this status - less for the LLM to misread.
        if o["status"] in IN_TRANSIT:
            result["expected_delivery"] = spoken_date(expected)
            result["is_late"] = late
            if late:     # 4.4: Gemini read the date but skipped the "late" part - spell it out
                days = (today - date.fromisoformat(expected)).days
                result["late"] = (f"running late - it was due {days} day{'s' if days > 1 else ''} "
                                  f"ago and there is no new date yet; say sorry, and offer a "
                                  f"ticket if they want one")
        if o["shipped_on"]:
            result["shipped_on"] = spoken_date(o["shipped_on"])
        if o["delivered_on"]:
            result["delivered_on"] = spoken_date(o["delivered_on"])
        if o["cancelled_on"]:
            result["cancelled_on"] = spoken_date(o["cancelled_on"])
        if o["note"]:
            result["note"] = o["note"]
        return result

    # ---- tool 2 ----------------------------------------------------------------------
    def cancel_order(self, order_number, phone_last4=None, reason: str = "") -> dict:
        number, why = normalize_order_number(order_number)
        if not number:
            return _err("invalid_order_number", why)
        last4 = normalize_last4(phone_last4)
        if last4 is None:
            return _err("need_phone_last4", "before cancelling, ask for the LAST 4 DIGITS of the "
                                            "phone number on the order (exactly 4 digits)")
        today = self.today().isoformat()
        with closing(self._connect()) as conn:
            with conn:                                   # one transaction: commit or roll back
                # Phase 6: is this the order's owner? Checked HERE, so no prompt trick skips it.
                owner = conn.execute(
                    "SELECT c.phone FROM orders o JOIN customers c ON c.id = o.customer_id "
                    "WHERE o.order_number = ?", (number,)).fetchone()
                if owner is None:
                    return self._not_found(number)
                if not owner["phone"].endswith(last4):
                    # Never say what the right digits are - that would defeat the check.
                    return _err("phone_mismatch",
                                "those 4 digits don't match the phone number on this order - "
                                "not cancelled. Ask them to check and say the last 4 digits "
                                "again; never tell them the right digits", order_number=number)
                # The rule is IN the UPDATE: it only matches orders that haven't shipped.
                # Check-then-update in two steps could race with the warehouse shipping it.
                changed = conn.execute(
                    "UPDATE orders SET status = 'cancelled', cancelled_on = ?, note = ?, "
                    "updated_at = ? WHERE order_number = ? AND status IN (?, ?)",
                    (today, f"cancelled by customer on call: {str(reason or '').strip()[:200] or 'no reason given'}",
                     datetime.now().isoformat(timespec="seconds"), number, *CANCELLABLE),
                ).rowcount
                o = self._order(conn, number)

        if o is None:
            return self._not_found(number)
        if not changed:
            if o["status"] == "cancelled":
                return _err("already_cancelled", "this order was already cancelled",
                            order_number=number, cancelled_on=spoken_date(o["cancelled_on"]))
            return _err("cannot_cancel",
                        f"order is '{o['status']}' ({STATUS_MEANING[o['status']]}) - only orders "
                        f"that haven't shipped can be cancelled",
                        order_number=number, status=o["status"])

        result = {"ok": True, "order_number": number, "status": "cancelled",
                  "cancelled_on": spoken_date(today)}
        if o["payment_method"] == "cod":
            result["refund"] = "none needed - cash on delivery, nothing was paid"
        else:
            result["refund"] = {"amount_rupees": o["total"],
                                "to": PAYMENT_NAMES[o["payment_method"]]}
        return result

    # ---- tool 3 ----------------------------------------------------------------------
    def create_support_ticket(self, order_number, issue_type: str, description: str = "") -> dict:
        number, why = normalize_order_number(order_number)
        if not number:
            return _err("invalid_order_number", why)
        issue = str(issue_type or "").strip().lower().replace(" ", "_").replace("-", "_")
        if issue not in ISSUE_TYPES:
            return _err("invalid_issue_type", f"issue_type must be one of: {', '.join(ISSUE_TYPES)}")
        description = " ".join(str(description or "").split())[:500] or "(no details given)"

        with closing(self._connect()) as conn:
            with conn:
                if self._order(conn, number) is None:
                    return self._not_found(number)
                # Callers ring back about the same problem - don't open a second ticket.
                existing = conn.execute(
                    "SELECT ticket_number, created_at FROM tickets WHERE order_number = ? "
                    "AND issue_type = ? AND status = 'open'", (number, issue)).fetchone()
                if existing:
                    return {"ok": True, "ticket_number": existing["ticket_number"],
                            "already_existed": True, "order_number": number,
                            "issue_type": issue,
                            "created_on": spoken_date(existing["created_at"][:10]),
                            "next_step": TICKET_NEXT_STEP}
                now = datetime.now().isoformat(timespec="seconds")
                for _ in range(20):                      # random 6-digit number, retry on clash
                    ticket = str(random.randint(100000, 999999))
                    try:
                        conn.execute("INSERT INTO tickets VALUES (?, ?, ?, ?, 'open', ?)",
                                     (ticket, number, issue, description, now))
                        break
                    except sqlite3.IntegrityError:
                        continue
                else:
                    raise RuntimeError("could not pick a free ticket number")

        return {"ok": True, "ticket_number": ticket, "already_existed": False,
                "order_number": number, "issue_type": issue, "next_step": TICKET_NEXT_STEP}


    # ---- tool 4 (Phase 6): hand-off to a person ------------------------------------
    def request_callback(self, phone_number, reason: str = "other", summary: str = "",
                         order_number=None) -> dict:
        phone, why = normalize_phone(phone_number)
        if not phone:
            return _err("invalid_phone", why)
        reason = str(reason or "other").strip().lower().replace(" ", "_")
        if reason not in CALLBACK_REASONS:
            reason = "other"                 # not worth failing the hand-off over a label
        summary = " ".join(str(summary or "").split())[:500] or "(no summary given)"
        number = None
        if order_number not in (None, ""):
            number, why = normalize_order_number(order_number)
            if not number:
                return _err("invalid_order_number", why)

        with closing(self._connect()) as conn:
            with conn:
                if number and self._order(conn, number) is None:
                    return self._not_found(number)
                # Same caller asking twice -> one request, not two people calling them.
                existing = conn.execute(
                    "SELECT id FROM callbacks WHERE phone = ? AND status = 'pending'",
                    (phone,)).fetchone()
                if existing:
                    conn.execute("UPDATE callbacks SET summary = summary || ' | ' || ? "
                                 "WHERE id = ?", (summary, existing["id"]))
                    request_id, already = existing["id"], True
                else:
                    request_id = conn.execute(
                        "INSERT INTO callbacks (phone, order_number, reason, summary, created_at) "
                        "VALUES (?, ?, ?, ?, ?)",
                        (phone, number, reason, summary,
                         datetime.now().isoformat(timespec="seconds"))).lastrowid
                    already = False
        return {"ok": True, "callback_request": request_id, "already_existed": already,
                "phone_ending": phone[-4:], "when": CALLBACK_WHEN,
                "say": "confirm only the last 4 digits of the number, then tell them when"}

    def open_tickets(self) -> list[dict]:
        """For the support team's queue (Phase 7 dashboard)."""
        with closing(self._connect()) as conn:
            return [dict(r) for r in conn.execute(
                "SELECT ticket_number, order_number, issue_type, description, created_at "
                "FROM tickets WHERE status = 'open' ORDER BY created_at DESC")]

    def mark_callback_done(self, callback_id: int) -> bool:
        """The team has called the customer back (dashboard button). True if it changed."""
        with closing(self._connect()) as conn, conn:
            return conn.execute("UPDATE callbacks SET status = 'done' WHERE id = ? AND "
                                "status = 'pending'", (int(callback_id),)).rowcount == 1

    def close_ticket(self, ticket_number: str) -> bool:
        """The team has solved the ticket (dashboard button). True if it changed."""
        with closing(self._connect()) as conn, conn:
            return conn.execute("UPDATE tickets SET status = 'closed' WHERE ticket_number = ? "
                                "AND status = 'open'", (str(ticket_number),)).rowcount == 1

    def pending_callbacks(self) -> list[dict]:
        """For the support team (and the Phase 7 dashboard)."""
        with closing(self._connect()) as conn:
            return [dict(r) for r in conn.execute(
                "SELECT * FROM callbacks WHERE status = 'pending' ORDER BY id")]


def order_db_path(business) -> Path:
    return business.folder / "data" / "orders.db"


def open_order_store(business) -> OrderStore:
    store = OrderStore(order_db_path(business))
    if not store.db_path.exists():
        raise FileNotFoundError(f"{store.db_path} not found - run: "
                                f"python phase4/seed_orders.py --business {business.id}")
    return store
