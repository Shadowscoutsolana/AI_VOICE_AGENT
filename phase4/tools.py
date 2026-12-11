"""tools.py - Phase 4, step 4.2: the tools the LLM may call, described ONCE.

Function calling, in short: along with the conversation we send the LLM a list of
tools - a name, a description, and the parameters as a JSON schema. The LLM doesn't
run anything. When it decides a tool is needed, it replies with a FUNCTION CALL
instead of text:   check_order_status(order_number="41283095")
Our code runs the real function (orders.py), sends the result back, and the LLM then
answers the caller using that result. So a tool reply costs TWO LLM round trips.

The descriptions below are part of the prompt: they're how the LLM decides WHEN to
call a tool and how to fill the arguments, so they're written as carefully as the
system prompt. The specs are provider-neutral; to_gemini() converts them now, and
step 4.3 converts them for Pipecat.
"""

from dataclasses import dataclass

from orders import CALLBACK_REASONS, ISSUE_TYPES, OrderStore

ORDER_NUMBER = {
    "type": "string",
    "description": "The 8-digit order number as digits only, e.g. '41283095'. Convert "
                   "spoken numbers ('four one two eight...', 'forty one twenty eight...', "
                   "Hindi 'चार एक दो...') to digits.",
}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict          # JSON schema of the arguments


TOOLS = [
    ToolSpec(
        name="check_order_status",
        description="Look up one order: its status, items, total, payment method and "
                    "delivery dates, and whether it can still be cancelled. Use when the "
                    "caller asks where an order is, when it arrives, what's in it, or wants "
                    "to cancel it. Only call once you have all 8 digits.",
        parameters={"type": "object", "properties": {"order_number": ORDER_NUMBER},
                    "required": ["order_number"]},
    ),
    ToolSpec(
        name="cancel_order",
        description="Cancel an order that hasn't shipped yet. Call ONLY after the caller "
                    "clearly said yes when you asked them to confirm the cancellation AND "
                    "told you the last 4 digits of the phone number on the order. Orders "
                    "that already shipped are refused.",
        parameters={"type": "object", "properties": {
            "order_number": ORDER_NUMBER,
            "phone_last4": {"type": "string",
                            "description": "The last 4 digits of the phone number on the "
                                           "order, as the caller said them, digits only, "
                                           "e.g. '0101'."},
            "reason": {"type": "string",
                       "description": "Why the caller is cancelling, in a few words, if they said."},
        }, "required": ["order_number", "phone_last4"]},
    ),
    ToolSpec(
        name="create_support_ticket",
        description="Open a support ticket so the team fixes a problem with an order: "
                    "damaged item, wrong item, missing item, order not received, or a late "
                    "refund. Call once you know the order number and what's wrong. Returns "
                    "the ticket number to tell the caller. Calling again for the same "
                    "problem returns the same ticket.",
        parameters={"type": "object", "properties": {
            "order_number": ORDER_NUMBER,
            "issue_type": {"type": "string", "enum": list(ISSUE_TYPES)},
            "description": {"type": "string",
                            "description": "What's wrong, in the caller's words, one sentence "
                                           "in English."},
        }, "required": ["order_number", "issue_type", "description"]},
    ),
    ToolSpec(
        name="request_callback",
        description="Hand the caller over to a person: saves a request for the support "
                    "team to call them back. Use when the caller asks for a human / "
                    "manager, is still unhappy after you tried to help, or needs something "
                    "you can't do on this call. Call once you have their 10-digit mobile "
                    "number.",
        parameters={"type": "object", "properties": {
            "phone_number": {"type": "string",
                             "description": "The 10-digit mobile number EXACTLY as the caller "
                                            "said it in this call, digits only. If they want "
                                            "the call back on the number they are calling "
                                            "from ('this number'), write 'calling_number'. "
                                            "Never guess or invent a number."},
            "reason": {"type": "string", "enum": list(CALLBACK_REASONS)},
            "summary": {"type": "string",
                        "description": "One or two sentences in English for the person who "
                                       "calls back: who it is, what they want, what you "
                                       "already did."},
            "order_number": {**ORDER_NUMBER, "description": "The order it's about, if any. "
                             + ORDER_NUMBER["description"]},
        }, "required": ["phone_number", "reason", "summary"]},
    ),
]


# --- 4.4 safety guard: no cancelling without a "yes" ------------------------------------
# The prompt tells Gemini to ask "just to confirm, cancel the ...?" and to cancel only
# after a yes. A prompt is a request, not a guarantee - so the CODE checks it too:
#   1. Sneha's last reply asked about cancelling (a cancel word + a question mark), and
#   2. the caller's answer to it isn't a "no" ("Actually no, wait, I'll keep it").
# If not, cancel_order is NOT run; Gemini gets an error telling it to ask first.
CANCEL_WORDS = ("cancel", "कैंसल", "कैन्सल", "रद्द")
YES_WORDS = frozenset("yes yeah yep yup sure ok okay haan han ji please".split()
                      + ["हाँ", "हां", "जी", "ठीक"])
NO_WORDS = frozenset("no nope not don't dont wait stop keep nahi nahin mat".split()
                     + ["नहीं", "नही", "मत", "रुको", "रुकिए", "रहने"])


def _words(text: str) -> list[str]:
    import re
    return re.findall(r"[^\s.,!?।;:\"()\[\]]+", text.lower())


def asked_to_cancel(agent_said: str) -> bool:
    low = agent_said.lower()
    return "?" in agent_said and any(w in low for w in CANCEL_WORDS)


def cancel_problem(agent_said: str, caller_said: str) -> str | None:
    """None = the caller confirmed the cancellation. Otherwise: why we won't cancel."""
    if not asked_to_cancel(agent_said):
        return ("not cancelled: you haven't asked the caller to confirm yet. Ask them first "
                "(name the item), and call cancel_order only after they say yes")
    words = _words(caller_said)
    said_no = any(w in NO_WORDS for w in words)
    said_yes = any(w in YES_WORDS for w in words)
    if words and (words[0] in NO_WORDS or (said_no and not said_yes)):
        return ("not cancelled: the caller did not say yes. Do not cancel - ask what they'd "
                "like to do")
    return None


KNOWLEDGE_MARK = "Caller said: "     # retriever.with_knowledge: "[STORE INFO ...]\n\nCaller said: ..."


def last_said(messages, role: str) -> str:
    """Newest non-empty text from 'user' or 'assistant' in a list of chat messages
    (Pipecat's context or our own). Tool-call messages have no text and are skipped.
    Phase 6 live call: a tool gets the copy of the context SENT TO GEMINI, where the
    caller's last message starts with the store's documents - only the caller's own
    words count (the documents' "not" / "keep" looked like the caller saying no)."""
    for msg in reversed(messages):
        if not isinstance(msg, dict) or msg.get("role") != role:
            continue
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        content = str(content)
        if role == "user" and KNOWLEDGE_MARK in content:
            content = content.rsplit(KNOWLEDGE_MARK, 1)[1]
        if content.strip():
            return content
    return ""


def _texts(messages) -> list[tuple[str, str]]:
    """(role, text) of the non-empty user/assistant messages, oldest first."""
    out = []
    for msg in messages:
        if isinstance(msg, dict) and msg.get("role") in ("user", "assistant"):
            text = last_said([msg], msg["role"])
            if text.strip():
                out.append((msg["role"], text))
    return out


def cancel_problem_in(messages, look_back: int = 4) -> str | None:
    """Phase 6: the cancel guard over the last few replies, not just the last one.
    The flow is now "cancel the kurta? If yes, tell me the last 4 digits..." - and if the
    digits were wrong, or the caller says "please repeat", she asks again without the word
    cancel (live call: 2 replies were not enough). So: one of her last `look_back` replies
    asked to confirm the cancellation, the caller has answered since, and none of those
    answers was a "no". (The code also checks the phone digits, so this can be generous.)"""
    said = _texts(messages)
    caller_since: list[str] = []
    seen = 0
    for role, text in reversed(said):
        if role == "user":
            caller_since.append(text)
            continue
        seen += 1
        if asked_to_cancel(text):
            if not caller_since:
                break                                  # asked, but no answer yet
            for answer in caller_since:
                problem = cancel_problem(text, answer)
                if problem:
                    return problem
            return None
        if seen >= look_back:
            break
    return cancel_problem("", "")                      # "you haven't asked ... yet"


_DIGIT_WORDS = {w: str(i) for i, ws in enumerate([
    "zero oh o शून्य ज़ीरो जीरो", "one एक ek", "two दो do", "three तीन teen", "four चार char chaar",
    "five पाँच पांच paanch panch", "six छह छः chhe", "seven सात saat", "eight आठ aath",
    "nine नौ nau"]) for w in ws.split()}


def spoken_digits(text: str) -> str:
    """Every digit the caller said, in order: '98765 four three 2 1 0' -> '9876543210',
    'double nine' -> '99'. Used to check a number really came from the caller."""
    out, repeat = [], 1
    for tok in _words(text.translate(str.maketrans("०१२३४५६७८९", "0123456789"))):
        if tok in ("double", "डबल"):
            repeat = 2
            continue
        if tok in ("triple", "ट्रिपल"):
            repeat = 3
            continue
        digits = _DIGIT_WORDS.get(tok) or "".join(ch for ch in tok if ch.isdigit())
        if digits:
            out.append(digits[0] * repeat + digits[1:])
        repeat = 1
    return "".join(out)


def callback_number_problem(args: dict, messages, call_state: dict) -> str | None:
    """Phase 6 live call: Gemini asked for a callback with 9876543210 - a number the caller
    never said (it was the example in the tool description). The number must be the
    caller ID ('calling_number', phone calls only) or digits the caller actually said."""
    raw = str(args.get("phone_number", "")).strip()
    if raw.lower().replace(" ", "_") in ("calling_number", "caller_id", "this_number"):
        if not call_state.get("caller_number"):
            return ("this call has no caller ID (it's an internet call) - ask the caller to say "
                    "their 10-digit mobile number")
        args["phone_number"] = call_state["caller_number"]
        return None
    digits = "".join(ch for ch in raw if ch.isdigit())[-10:]
    if messages is None or not digits:
        return None
    said = "".join(spoken_digits(last_said([m], "user")) for m in messages
                   if isinstance(m, dict) and m.get("role") == "user")
    if digits in said:
        return None
    if call_state.get("caller_number", "").endswith(digits):
        return None
    return ("the caller has not said this number - never make one up. Ask for their 10-digit "
            "mobile number (or, if they want the call on the number they're calling from, use "
            "'calling_number')")


MAX_WRONG_DIGITS = 3        # wrong "last 4 digits" per call before cancelling is locked
LOCKED = {"ok": False, "error": "verification_locked",
          "message": "too many wrong phone digits on this call - cancelling is locked for this "
                     "call. Don't ask for the digits again: the caller can cancel it themselves "
                     "in the app (My Orders), or you can offer a callback from the team"}


def run_tool(store: OrderStore, name: str, args: dict, messages=None,
             call_state: dict | None = None) -> dict:
    """Run one tool call from the LLM. Never raises for bad LLM input - returns an error
    dict instead, so the LLM can recover ("sorry, let me try that again").
    messages = the conversation so far: needed for the cancel guard. A real call always
    passes it; None (unit tests of the store) skips the guard.
    call_state = a dict that lives as long as the call (Phase 6: counts wrong digits)."""
    state = call_state if call_state is not None else {}
    if name == "cancel_order":
        if state.get("wrong_digits", 0) >= MAX_WRONG_DIGITS:
            return dict(LOCKED)
        if messages is not None:
            problem = cancel_problem_in(messages)
            if problem:
                return {"ok": False, "error": "not_confirmed", "message": problem}
    if name == "request_callback":
        args = dict(args)
        problem = callback_number_problem(args, messages, state)
        if problem:
            return {"ok": False, "error": "number_not_given", "message": problem}
    func = {"check_order_status": store.check_order_status,
            "cancel_order": store.cancel_order,
            "create_support_ticket": store.create_support_ticket,
            "request_callback": store.request_callback}.get(name)
    if func is None:
        return {"ok": False, "error": "unknown_tool", "message": f"there is no tool '{name}'"}
    try:
        result = func(**args)
    except TypeError as e:                       # wrong / missing argument names
        return {"ok": False, "error": "bad_arguments", "message": str(e)}
    if result.get("error") == "phone_mismatch":
        state["wrong_digits"] = state.get("wrong_digits", 0) + 1
        if state["wrong_digits"] >= MAX_WRONG_DIGITS:
            return dict(LOCKED)
    return result


def to_gemini(tools: list[ToolSpec] = TOOLS):
    """Our specs -> one Gemini Tool holding all the function declarations."""
    from google.genai import types
    return types.Tool(function_declarations=[
        types.FunctionDeclaration(name=t.name, description=t.description,
                                  parameters_json_schema=t.parameters)
        for t in tools])


def short_result(result: dict) -> str:
    """One-line summary for logs: 'ok, status=shipped' / 'ok, ticket 123456' / 'error=not_found'."""
    if not result.get("ok"):
        return f"error={result.get('error')}"
    if "ticket_number" in result:
        return f"ok, ticket {result['ticket_number']}"
    if "callback_request" in result:
        return f"ok, callback #{result['callback_request']} to …{result['phone_ending']}"
    return f"ok, status={result['status']}" if "status" in result else "ok"
