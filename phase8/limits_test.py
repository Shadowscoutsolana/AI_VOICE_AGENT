"""limits_test.py - Phase 8.1: the per-visitor call limit, offline.   python phase8/limits_test.py"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from limits import VisitorLimit, visitor_ip, wait_text  # noqa: E402

passed = failed = 0


def check(name, ok, detail=""):
    global passed, failed
    passed += ok
    failed += not ok
    print(f"{'✅' if ok else '❌'} {name}{'' if ok else '  -> ' + str(detail)}")


now = [1000.0]
limit = VisitorLimit(max_calls=3, window_s=600, clock=lambda: now[0])

check("calls 1-3 allowed", [limit.check("1.2.3.4") for _ in range(3)] == [0, 0, 0])
wait = limit.check("1.2.3.4")
check("call 4 refused, wait = 10 min", wait == 600, wait)
check("another visitor is not affected", limit.check("5.6.7.8") == 0)
now[0] += 300
check("5 min later: still refused (5 min left)", limit.check("1.2.3.4") == 300)
now[0] += 301
check("window over: allowed again", limit.check("1.2.3.4") == 0)
check("refused attempts are NOT counted as calls", len(limit._calls["1.2.3.4"]) == 1,
      list(limit._calls["1.2.3.4"]))

off = VisitorLimit(max_calls=0, window_s=600)
check("VISITOR_MAX_CALLS=0 switches it off", all(off.check("x") == 0 for _ in range(50)))
check("unknown visitor is never blocked", all(limit.check("") == 0 for _ in range(10)))

check("IP: Cloudflare header wins", visitor_ip({"cf-connecting-ip": "49.36.1.2"}, "127.0.0.1")
      == "49.36.1.2")
check("IP: no tunnel -> the socket address", visitor_ip({}, "192.168.1.5") == "192.168.1.5")
check("wait text", (wait_text(30), wait_text(61), wait_text(600)) == ("1 minute", "1 minute", "10 minutes"))

big = VisitorLimit(max_calls=1, window_s=10, clock=lambda: now[0])
for i in range(10_001):
    big.check(f"v{i}")
now[0] += 11
big.check("late")
check("memory: idle visitors are forgotten", len(big._calls) < 10, len(big._calls))

print(f"\n{passed} passed, {failed} failed")
sys.exit(1 if failed else 0)
