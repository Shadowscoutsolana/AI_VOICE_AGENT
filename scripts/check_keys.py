"""
check_keys.py - Phase 0, Step 3

Verifies that each API key in .env works, WITHOUT printing the keys.
Each check makes one free, read-only request:
  - LLM       : look up the configured model for LLM_PROVIDER (gemini or anthropic)
  - Deepgram  : list our projects
  - Voice     : TTS_PROVIDER=sarvam -> empty request (rejected, 0 credits)
                TTS_PROVIDER=cartesia -> list available voices

Run from the project root:
    python scripts/check_keys.py
"""

import os
import sys

import anthropic
import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors

# Read .env from the project root and put its values into os.environ.
load_dotenv()

TIMEOUT = 10  # seconds - don't hang forever if a service is down


def mask(key: str) -> str:
    """Show only the last 4 characters so we can tell keys apart without leaking them."""
    return f"...{key[-4:]}" if len(key) > 8 else "(too short?)"


def check_anthropic() -> tuple[bool, str]:
    key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    model = os.getenv("CLAUDE_MODEL", "claude-opus-5-5").strip()
    if not key:
        return False, "ANTHROPIC_API_KEY is empty in .env"

    client = anthropic.Anthropic(api_key=key, timeout=TIMEOUT, max_retries=0)
    try:
        info = client.models.retrieve(model)
        return True, f"key {mask(key)} OK, model '{info.id}' available"
    # Most specific errors first, so each problem gets a clear message.
    except anthropic.AuthenticationError:
        return False, f"key {mask(key)} rejected (401) - check you copied it fully"
    except anthropic.PermissionDeniedError:
        return False, "key valid but lacks permission (403) - check billing/workspace"
    except anthropic.NotFoundError:
        return False, f"key OK, but model '{model}' not found - check CLAUDE_MODEL"
    except anthropic.APIConnectionError:
        return False, "could not reach api.anthropic.com - check internet/firewall"
    except anthropic.APIStatusError as e:
        return False, f"unexpected HTTP {e.status_code}"


def check_gemini() -> tuple[bool, str]:
    key = os.getenv("GEMINI_API_KEY", "").strip()
    model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
    if not key:
        return False, "GEMINI_API_KEY is empty in .env"

    client = genai.Client(api_key=key)
    try:
        # A model can be LISTED but still blocked for generation (e.g. retired for new
        # users), so we do a real, tiny generation instead of just looking the model up.
        r = client.models.generate_content(model=model, contents="Reply with OK")
        return True, f"key {mask(key)} OK, model '{model}' generated: {(r.text or '').strip()!r}"
    except genai_errors.ClientError as e:  # 4xx = problem on our side
        if e.code == 404:
            # Model names change over time - show which "flash" models this key can use.
            try:
                flash = [m.name.removeprefix("models/") for m in client.models.list()
                         if "flash" in (m.name or "")][:8]
            except genai_errors.APIError:
                flash = []
            return False, f"key OK, but model '{model}' not found. Try one of: {flash}"
        if e.code in (400, 401, 403):
            return False, f"key {mask(key)} rejected ({e.code}) - check you copied it fully"
        return False, f"unexpected HTTP {e.code}"
    except genai_errors.ServerError as e:  # 5xx = Google's side
        return False, f"Gemini server error {e.code} - try again shortly"
    except httpx.HTTPError as e:
        return False, f"could not reach Gemini: {type(e).__name__}"


def check_llm() -> tuple[bool, str]:
    """Check only the provider we're actually using."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider == "gemini":
        return check_gemini()
    if provider == "anthropic":
        return check_anthropic()
    return False, f"unknown LLM_PROVIDER '{provider}' (use 'gemini' or 'anthropic')"


def check_http(name: str, env_var: str, url: str, headers_for) -> tuple[bool, str]:
    """Shared logic for Deepgram & Cartesia: one GET request, interpret the status code."""
    key = os.getenv(env_var, "").strip()
    if not key:
        return False, f"{env_var} is empty in .env"
    try:
        r = httpx.get(url, headers=headers_for(key), timeout=TIMEOUT)
    except httpx.HTTPError as e:
        return False, f"could not reach {name}: {type(e).__name__}"

    if r.status_code == 200:
        return True, f"key {mask(key)} OK"
    if r.status_code in (401, 403):
        return False, f"key {mask(key)} rejected ({r.status_code})"
    return False, f"unexpected HTTP {r.status_code}: {r.text[:120]}"


def check_deepgram() -> tuple[bool, str]:
    return check_http(
        "Deepgram",
        "DEEPGRAM_API_KEY",
        "https://api.deepgram.com/v1/projects",
        lambda k: {"Authorization": f"Token {k}"},
    )


def check_cartesia() -> tuple[bool, str]:
    return check_http(
        "Cartesia",
        "CARTESIA_API_KEY",
        "https://api.cartesia.ai/voices",
        lambda k: {"X-API-Key": k, "Cartesia-Version": "2025-04-16"},
    )


def check_sarvam() -> tuple[bool, str]:
    """Costs NOTHING: we send an EMPTY text-to-speech request on purpose.
    Valid key -> Sarvam rejects the empty body (400/422) without speaking anything.
    Wrong key -> 401/403. (Sarvam bills per character spoken; zero characters = free.)"""
    key = os.getenv("SARVAM_API_KEY", "").strip()
    if not key:
        return False, "SARVAM_API_KEY is empty in .env"
    try:
        r = httpx.post("https://api.sarvam.ai/text-to-speech",
                       headers={"api-subscription-key": key}, json={}, timeout=TIMEOUT)
    except httpx.HTTPError as e:
        return False, f"could not reach Sarvam: {type(e).__name__}"
    if r.status_code in (400, 422):
        return True, f"key {mask(key)} OK (empty test request, no credits used)"
    if r.status_code in (401, 403):
        return False, f"key {mask(key)} rejected ({r.status_code}) - check you copied it fully"
    return False, f"unexpected HTTP {r.status_code}: {r.text[:120]}"


def main() -> int:
    # Only check the voice provider we actually use (TTS_PROVIDER in .env).
    tts = os.getenv("TTS_PROVIDER", "sarvam").strip().lower()
    checks = {
        f"LLM: {os.getenv('LLM_PROVIDER', 'gemini'):<10}": check_llm,
        "Deepgram  (STT)": check_deepgram,
        f"{tts.capitalize():<9} (TTS)": check_sarvam if tts == "sarvam" else check_cartesia,
    }
    all_ok = True
    for name, fn in checks.items():
        ok, msg = fn()
        all_ok &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {msg}")

    print("\nAll keys working - ready for Phase 1!" if all_ok else "\nFix the FAIL lines above, then re-run.")
    return 0 if all_ok else 1  # exit code 1 lets scripts/CI detect failure


if __name__ == "__main__":
    sys.exit(main())
