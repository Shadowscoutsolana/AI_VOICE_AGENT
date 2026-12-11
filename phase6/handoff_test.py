"""handoff_test.py - Phase 6: test the identity check, the callback hand-off and the call
limits in plain Python. No LLM, no voice - costs nothing.

    python phase6/handoff_test.py

Runs on a THROWAWAY copy of the order database (a temp folder under .tmp).
"""

import asyncio
import sqlite3
import sys
import tempfile
from contextlib import closing
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / d) for d in ("phase1", "phase2", "phase3", "phase4", "phase5")]
sys.stdout.reconfigure(encoding="utf-8")

from orders import OrderStore, normalize_last4, normalize_phone  # noqa: E402
from seed_orders import seed  # noqa: E402
from tools import MAX_WRONG_DIGITS, TOOLS, cancel_problem_in, run_tool  # noqa: E402
from turn_end import expected_digits, number_complete  # noqa: E402
from voice import speak_numbers  # noqa: E402

passed = failed = 0


def check(name: str, ok) -> None:
    global passed, failed
    print(("✅ " if ok else "❌ ") + name)
    passed, failed = passed + bool(ok), failed + (not ok)


def fresh_store() -> OrderStore:
    (ROOT / ".tmp").mkdir(exist_ok=True)
    path = Path(tempfile.mkdtemp(dir=ROOT / ".tmp")) / "orders.db"
    today = date(2026, 12, 12)
    seed(path, today)
    return OrderStore(path, today=lambda: today)


ASK = ("Just to confirm, you want me to cancel the order for the steel water bottle? If yes, "
       "please tell me the last four digits of the phone number on the order.")
ORDER_EN = ["order"]

print("— phone numbers —")
check("'98765 43210' -> +919876543210", normalize_phone("98765 43210") == ("+919876543210", None))
check("'+91 98765-43210' -> +919876543210", normalize_phone("+91 98765-43210")[0] == "+919876543210")
check("'098765 43210' (leading 0) -> +919876543210", normalize_phone("09876543210")[0] == "+919876543210")
check("Devanagari digits work", normalize_phone("९८७६५४३२१०")[0] == "+919876543210")
check("9 digits -> asks again", normalize_phone("987654321")[0] is None
      and "9 digits" in normalize_phone("987654321")[1])
check("starts with 5 -> not a mobile", normalize_phone("5876543210")[0] is None)
check("last4 '0 1 0 1' -> '0101'", normalize_last4("0 1 0 1") == "0101")
check("last4 '101' -> None", normalize_last4("101") is None)

print("— cancelling needs the last 4 digits of the order's phone —")
store = fresh_store()
r = store.cancel_order("52710468", None)
check("no digits -> need_phone_last4", r.get("error") == "need_phone_last4")
r = store.cancel_order("52710468", "0102")
check("wrong digits -> phone_mismatch", r.get("error") == "phone_mismatch")
check("... the right digits are never in the message", "0101" not in str(r))
check("... and the order is NOT cancelled", store.check_order_status("52710468")["status"] == "placed")
r = store.cancel_order("52710468", "0101", "changed my mind")
check("right digits -> cancelled", r.get("ok") and r.get("status") == "cancelled")
r = store.cancel_order("41283095", "0101")
check("right digits, but shipped -> still cannot_cancel", r.get("error") == "cannot_cancel")
check("unknown order -> not_found (before any digit check)",
      store.cancel_order("99999999", "0000").get("error") == "not_found")
spec = next(t for t in TOOLS if t.name == "cancel_order")
check("the tool spec requires phone_last4", "phone_last4" in spec.parameters["required"])

print("— the cancel guard looks at the last two replies —")
msgs = [{"role": "assistant", "content": ASK}, {"role": "user", "content": "Yes. 0 1 0 1."}]
check("asked + 'yes 0101' -> ok", cancel_problem_in(msgs) is None)
msgs = [{"role": "assistant", "content": ASK}, {"role": "user", "content": "Yes, 0102."},
        {"role": "assistant", "content": "Sorry, those digits don't match. Could you check them "
                                         "and tell me the last four digits again?"},
        {"role": "user", "content": "Oh sorry, 0101."}]
check("wrong digits, asked again (no 'cancel' word) -> still ok", cancel_problem_in(msgs) is None)
msgs = [{"role": "assistant", "content": ASK}, {"role": "user", "content": "No, keep it."}]
check("asked + 'no' -> refused", cancel_problem_in(msgs) is not None)
msgs = [{"role": "assistant", "content": ASK}]
check("asked, no answer yet -> refused", cancel_problem_in(msgs) is not None)
msgs = [{"role": "assistant", "content": ASK}, {"role": "user", "content": "Yes 0101"},
        {"role": "assistant", "content": "Done."}, {"role": "user", "content": "Thanks"},
        {"role": "assistant", "content": "Anything else?"}, {"role": "user", "content": "Yes"},
        {"role": "assistant", "content": "Sure, what?"}, {"role": "user", "content": "Hmm"},
        {"role": "assistant", "content": "Take your time."}, {"role": "user", "content": "0101"}]
check("asked 5 replies ago -> refused (too old)", cancel_problem_in(msgs) is not None)
msgs = [{"role": "assistant", "content": "Hello! How can I help?"},
        {"role": "user", "content": "Cancel 52710468, last digits 0101"}]
check("never asked -> refused", cancel_problem_in(msgs) is not None)

print("— replays of the live Exotel call (2026-12-12) —")
A, U = "assistant", "user"
COMBINED = ("Just to confirm, you want me to cancel the order for the king size cotton bedsheet set? "
            "If yes, please tell me the last four digits of the phone number on the order.")
STORE = "[STORE INFO]\nOrders can't be cancelled once shipped. Customers do not need to keep...\n\nCaller said: "
live = [(A, COMBINED), (U, "Will you please repeat?"),
        (A, "Sure. If you'd like to cancel the order for the bedsheet set, please tell me the last "
            "four digits of the phone number on the order."), (U, STORE + "1234.")]
check("store documents in the caller's message are NOT read as a 'no'",
      cancel_problem_in([{"role": r, "content": c} for r, c in live]) is None)
live += [(A, "Those digits didn't match. Would you like me to look up something else?"),
         (U, "Can I again repeat the last four digit of mine?"),
         (A, "Sure, go ahead and tell me the last four digits again."), (U, STORE + "Zero 101.")]
check("'please repeat' + wrong digits + 'again' (4 replies back) -> still confirmed",
      cancel_problem_in([{"role": r, "content": c} for r, c in live]) is None)

print("— callback: only a number the caller really said —")
from tools import spoken_digits  # noqa: E402
check("spoken digits: '98765 four three two 1 0' -> 9876543210",
      spoken_digits("98765 four three two 1 0") == "9876543210")
check("spoken digits: 'double nine' -> 99", spoken_digits("double nine") == "99")
store = fresh_store()
said = [{"role": "assistant", "content": "Could you tell me your mobile number?"},
        {"role": "user", "content": STORE + "I want to talk to a person."}]
args = {"phone_number": "9876543210", "reason": "asked_for_person", "summary": "x"}
r = run_tool(store, "request_callback", args, said, {})
check("invented number (live bug: the description's example) -> number_not_given",
      r.get("error") == "number_not_given" and not store.pending_callbacks())
said2 = said + [{"role": "user", "content": STORE + "It's nine eight seven six five, 43210."}]
check("number the caller said (words + digits) -> saved",
      run_tool(store, "request_callback", args, said2, {}).get("ok"))
store = fresh_store()
r = run_tool(store, "request_callback", {**args, "phone_number": "calling_number"}, said,
             {"caller_number": "+919811122233"})
check("'calling_number' on a phone call -> the caller ID", r.get("ok") and r["phone_ending"] == "2233")
r = run_tool(store, "request_callback", {**args, "phone_number": "calling_number"}, said, {})
check("'calling_number' on a browser call (no caller ID) -> asks for the number",
      r.get("error") == "number_not_given")

print(f"— {MAX_WRONG_DIGITS} wrong tries lock cancelling for the call —")
store = fresh_store()
call: dict = {}
ok_msgs = [{"role": "assistant", "content": ASK}, {"role": "user", "content": "yes"}]
results = [run_tool(store, "cancel_order", {"order_number": "52710468", "phone_last4": d},
                    ok_msgs, call) for d in ("1111", "2222", "3333")]
check("tries 1-2 -> phone_mismatch", [r["error"] for r in results[:2]] == ["phone_mismatch"] * 2)
check("try 3 -> verification_locked", results[2]["error"] == "verification_locked")
r = run_tool(store, "cancel_order", {"order_number": "52710468", "phone_last4": "0101"}, ok_msgs, call)
check("then even the RIGHT digits are refused on this call", r["error"] == "verification_locked")
check("... the order is still placed", store.check_order_status("52710468")["status"] == "placed")
r = run_tool(store, "cancel_order", {"order_number": "52710468", "phone_last4": "0101"}, ok_msgs, {})
check("a NEW call starts fresh -> cancelled", r.get("ok"))
r = run_tool(store, "check_order_status", {"order_number": "41283095"}, ok_msgs, call)
check("lookups still work on the locked call", r.get("ok"))

print("— callback: the hand-off to a person —")
store = fresh_store()
r = run_tool(store, "request_callback", {"phone_number": "98765 43210", "reason": "asked_for_person",
             "summary": "Wants to talk to a person about a late order.",
             "order_number": "15589730"}, [{"role": "user", "content": "It's 98765 43210"}], {})
check(f"saved -> ok, ends {r.get('phone_ending')}", r.get("ok") and r["phone_ending"] == "3210"
      and not r["already_existed"] and "9 AM" in r["when"])
r2 = store.request_callback("+919876543210", "still_unhappy", "Called again.")
check("same number again -> same request, not a second one",
      r2.get("already_existed") and r2["callback_request"] == r["callback_request"])
pending = store.pending_callbacks()
check("one pending callback, both summaries kept", len(pending) == 1
      and "Called again." in pending[0]["summary"] and pending[0]["order_number"] == "15589730")
check("bad number -> invalid_phone", store.request_callback("12345", "other", "x").get("error") == "invalid_phone")
check("unknown order -> not_found", store.request_callback("9876500000", "other", "x",
                                                         "12312312").get("error") == "not_found")
check("odd reason label -> saved as 'other'",
      store.request_callback("9876511111", "angry!!", "x").get("ok")
      and store.pending_callbacks()[-1]["reason"] == "other")
# A database seeded before Phase 6 has no callbacks table - it must get one.
old = fresh_store()
with closing(sqlite3.connect(old.db_path)) as conn:
    conn.execute("DROP TABLE callbacks")
check("old database gets the callbacks table on first use",
      OrderStore(old.db_path).request_callback("9876543210", "other", "x").get("ok"))

print("— turn end: how many digits make the whole number —")
check("'last four digits' -> 4", expected_digits(ASK, "yes 0101", ORDER_EN) == 4)
check("'mobile number' -> 10", expected_digits("Can I have your mobile number?", "", ORDER_EN) == 10)
check("'order number' -> 8", expected_digits("What's your order number?", "", ORDER_EN) == 8)
check("8 digits of a mobile number is NOT the end",
      not number_complete("What's your mobile number?", "98765 432", ORDER_EN))
check("10 digits of a mobile number IS the end",
      number_complete("What's your mobile number?", "98765 43210", ORDER_EN))
check("4 digits after 'last four digits' IS the end", number_complete(ASK, "Yes, 0 1 0 1", ORDER_EN))
check("Hindi: 'मोबाइल नंबर' -> 10", expected_digits("क्या आप अपना मोबाइल नंबर बता सकते हैं?", "",
                                                    ["ऑर्डर", "order"]) == 10)

print("— speech: the end of a phone number, digit by digit —")
check("'ending 3210' -> 'ending 3 2 1 0'", speak_numbers("the number ending 3210.") == "the number ending 3 2 1 0.")
check("'last four digits 0101'", "0 1 0 1" in speak_numbers("The last four digits 0101, right?"))
check("money untouched", speak_numbers("₹1,298") == "₹1,298")
check("Hindi 'अंत में 3210' -> digit by digit", "अंत में 3 2 1 0" in speak_numbers("नंबर अंत में 3210 है।", "hi"))
from name_guard import remove_name  # noqa: E402
check("name before a Hindi full stop is removed ('ज़रूर, Shashank।')",
      remove_name("ज़रूर, Shashank। क्या आप नंबर देंगे?", ["shashank"]) == "ज़रूर। क्या आप नंबर देंगे?")

print("— call limits (phone_server) —")
import phone_server  # noqa: E402  (after the cheap tests: it loads Pipecat)
from pipecat.frames.frames import EndWorkerFrame, OutputAudioRawFrame  # noqa: E402


class FakeWorker:
    def __init__(self):
        self.queued = []

    async def queue_frames(self, frames):
        self.queued.extend(frames)


w = FakeWorker()
asyncio.run(phone_server.end_at_time_limit(w, b"\0\0" * 100, 0.05))
check("time limit -> goodbye audio, then end of call",
      [type(f) for f in w.queued] == [OutputAudioRawFrame, EndWorkerFrame])
phone_server.SPEND_LIMIT_RUPEES, phone_server._spent_rupees = 15, 14.99
check("under the spend limit -> calls allowed", not phone_server.over_spend_limit())
phone_server._spent_rupees = 15.0
check("spend limit reached -> new calls refused", phone_server.over_spend_limit())
phone_server.SPEND_LIMIT_RUPEES = 0
check("SPEND_LIMIT_RUPEES=0 -> no limit", not phone_server.over_spend_limit())

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
