"""run_phone.py - Phase 5.2: put Sneha online with ONE command.

    python phase5/run_phone.py                   # public link: call Sneha from any browser (free)
    python phase5/run_phone.py --exotel-call-me  # + Exotel (India) calls YOUR mobile

Browser calls (the free path, chosen 2026-12-12): the link opens web/call.html; the call
runs over WebRTC to the same agent. Works on a phone's browser too (the link is https,
which browsers require for the microphone). A random ?key= is added so only people you
give the link to can call (every call spends API credits).

What it does:
  1. 🌐 Tunnel: our server is on this laptop, callers are on the internet. Cloudflare's
     free "quick tunnel" (tools/cloudflared.exe, no account needed) gives us a public
     https://<random>.trycloudflare.com address that forwards to localhost:8765.
     The address is new every run - nothing to configure.
  2. ☎  Starts the phone server (phone_server.py) and prints the links: the call link,
     your dashboard link, and the Exotel address.
  3. 📲 --exotel-call-me: Exotel, an Indian provider (Indian numbers, no international
     charges), calls your mobile. Exotel doesn't ask our server what to do - the call
     flow you built in Exotel's App Bazaar does: a "Voicebot" step holding our address
     wss://<random>.trycloudflare.com/exotel?key=..., then a "Hangup" step. As the
     address is new every run, you paste it into the Voicebot step and press Enter;
     then Exotel's API calls MY_PHONE_NUMBER and connects you to that flow.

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


EXOTEL_KEYS = ("EXOTEL_API_KEY", "EXOTEL_API_TOKEN", "EXOTEL_ACCOUNT_SID", "EXOTEL_CALLER_ID",
               "EXOTEL_APP_ID", "MY_PHONE_NUMBER")


def exotel_call_me(public_url: str, voicebot_url: str) -> None:
    """Exotel 'Connect Number to Call Flow' API: it calls From (you), shows CallerId (your
    ExoPhone), and when you answer runs the flow (app) - whose Voicebot step streams the
    call to us. developer.exotel.com/docs/voice-v1/api-reference/connect-to-flow"""
    env = {k: os.environ[k].strip() for k in EXOTEL_KEYS}
    host = os.getenv("EXOTEL_SUBDOMAIN", "api.exotel.com").strip() or "api.exotel.com"
    if not wait_until_reachable(public_url):
        print("❌ the server isn't reachable through the tunnel - not calling", flush=True)
        return
    print(f"\n👉 In Exotel: App Bazaar -> edit your flow -> Voicebot step -> URL =\n   {voicebot_url}"
          f"\n   Save the flow, then press Enter here to get the call...", flush=True)
    input()
    sid = env["EXOTEL_ACCOUNT_SID"]
    r = httpx.post(
        f"https://{host}/v1/Accounts/{sid}/Calls/connect.json",
        auth=(env["EXOTEL_API_KEY"], env["EXOTEL_API_TOKEN"]),
        data={"From": env["MY_PHONE_NUMBER"], "CallerId": env["EXOTEL_CALLER_ID"],
              "Url": f"http://my.exotel.com/{sid}/exoml/start_voice/{env['EXOTEL_APP_ID']}",
              "CallType": "trans"},
        timeout=20)
    if r.status_code in (200, 201):
        print("📲 Exotel is calling your mobile now. Answer it!", flush=True)
    else:
        try:
            info = r.json().get("RestException", {})
        except ValueError:
            info = {}
        print(f"❌ Exotel refused the call: {r.status_code} "
              f"{info.get('Message') or r.text[:300]}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--exotel-call-me", action="store_true", help="Exotel calls MY_PHONE_NUMBER")
    p.add_argument("--language", default="en")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    if args.exotel_call_me:
        missing = [k for k in EXOTEL_KEYS if not os.getenv(k, "").strip()]
        if missing:
            sys.exit(f"❌ fill in {', '.join(missing)} in .env")
    # The link is public: without the key nobody can start a call (read by phone_server)
    if not os.getenv("DEMO_KEY", "").strip():   # unset OR empty ("DEMO_KEY=" from .env.example)
        os.environ["DEMO_KEY"] = secrets.token_urlsafe(8)
    # Phase 7: the dashboard shows everyone's calls - its own key, never handed out
    if not os.getenv("ADMIN_KEY", "").strip():   # unset OR empty ("ADMIN_KEY=" from .env.example)
        os.environ["ADMIN_KEY"] = secrets.token_urlsafe(12)

    sys.path.insert(0, str(ROOT / "phase5"))
    import phone_server                              # loads the agent code (a few seconds)

    tunnel, public_url = start_tunnel(phone_server.PORT)
    print(f"🌐 tunnel: {public_url} -> localhost:{phone_server.PORT}", flush=True)
    print(f"\n📞 CALL SNEHA (any browser, also on your phone):\n   "
          f"{public_url}/?key={os.environ['DEMO_KEY']}\n   (the link works in ~10 s, once the "
          f"server has loaded; a new link every run)\n", flush=True)
    print(f"📊 DASHBOARD (only for you - don't share this link):\n   "
          f"{public_url}/dashboard?key={os.environ['ADMIN_KEY']}\n", flush=True)
    wss = public_url.replace("https://", "wss://", 1)
    print(f"☎  EXOTEL (Indian number): paste this into the Voicebot step of your call flow:\n   "
          f"{wss}/exotel?key={os.environ['DEMO_KEY']}&language={args.language}\n", flush=True)
    if args.exotel_call_me:
        voicebot = f"{wss}/exotel?key={os.environ['DEMO_KEY']}&language={args.language}"
        threading.Thread(target=exotel_call_me, args=(public_url, voicebot), daemon=True).start()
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
