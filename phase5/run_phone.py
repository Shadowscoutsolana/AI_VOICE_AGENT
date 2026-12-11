"""run_phone.py - Phase 5.2: put Sneha online with ONE command.

    python phase5/run_phone.py              # public link: call Sneha from any browser (free)

Browser calls (the free path, chosen 2026-12-12): the link opens web/call.html; the call
runs over WebRTC to the same agent. Works on a phone's browser too (the link is https,
which browsers require for the microphone). A random ?key= is added so only people you
give the link to can call (every call spends API credits).

What it does:
  1. 🌐 Tunnel: our server is on this laptop, callers are on the internet. Cloudflare's
     free "quick tunnel" (tools/cloudflared.exe, no account needed) gives us a public
     https://<random>.trycloudflare.com address that forwards to localhost:8765.
     The address is new every run - nothing to configure.
  2. ☎  Starts the phone server (phone_server.py) and prints the call link.

Ctrl+C stops the server and the tunnel.
"""

import argparse
import os
import re
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CLOUDFLARED = ROOT / "tools" / "cloudflared.exe"
load_dotenv(ROOT / ".env")


def start_tunnel(port: int) -> tuple[subprocess.Popen, str]:
    """Start the quick tunnel; return (process, public https address)."""
    if not CLOUDFLARED.exists():
        sys.exit(f"❌ {CLOUDFLARED} missing - download cloudflared-windows-amd64.exe from "
                 "github.com/cloudflare/cloudflared/releases into tools/")
    proc = subprocess.Popen([str(CLOUDFLARED), "tunnel", "--no-autoupdate", "--url",
                             f"http://127.0.0.1:{port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    deadline = time.time() + 40
    for line in proc.stdout:                        # cloudflared prints the address in its log
        found = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", line)
        if found:
            # keep draining its log in the background, or cloudflared blocks on a full pipe
            threading.Thread(target=lambda: [None for _ in proc.stdout], daemon=True).start()
            return proc, found.group(0)
        if time.time() > deadline:
            break
    proc.kill()
    sys.exit("❌ the tunnel didn't start (no trycloudflare.com address in 40 s)")


def wait_until_reachable(url: str, seconds: float = 90) -> bool:
    """The server needs ~10 s to load; a new tunnel address takes a few seconds to work."""
    deadline = time.time() + seconds
    while time.time() < deadline:
        try:
            if httpx.get(f"{url}/health", timeout=5).status_code == 200:
                return True
        except httpx.HTTPError:
            pass
        time.sleep(1)
    return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--language", default="en")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    # The link is public: without the key nobody can start a call (read by phone_server)
    os.environ.setdefault("DEMO_KEY", secrets.token_urlsafe(8))

    sys.path.insert(0, str(ROOT / "phase5"))
    import phone_server                              # loads the agent code (a few seconds)

    tunnel, public_url = start_tunnel(phone_server.PORT)
    print(f"🌐 tunnel: {public_url} -> localhost:{phone_server.PORT}", flush=True)
    print(f"\n📞 CALL SNEHA (any browser, also on your phone):\n   "
          f"{public_url}/?key={os.environ['DEMO_KEY']}\n   (the link works in ~10 s, once the "
          f"server has loaded; a new link every run)\n", flush=True)
    try:
        phone_server.main()                          # runs until Ctrl+C
    finally:
        tunnel.terminate()
        print("🌐 tunnel closed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
