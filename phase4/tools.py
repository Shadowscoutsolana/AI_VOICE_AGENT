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

from orders import ISSUE_TYPES, OrderStore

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
                    "clearly said yes when you asked them to confirm the cancellation. "
                    "Orders that already shipped are refused.",
        parameters={"type": "object", "properties": {
            "order_number": ORDER_NUMBER,
            "reason": {"type": "string",
                       "description": "Why the caller is cancelling, in a few words, if they said."},
        }, "required": ["order_number"]},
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
]


def run_tool(store: OrderStore, name: str, args: dict) -> dict:
    """Run one tool call from the LLM. Never raises for bad LLM input - returns an error
    dict instead, so the LLM can recover ("sorry, let me try that again")."""
    func = {"check_order_status": store.check_order_status,
            "cancel_order": store.cancel_order,
            "create_support_ticket": store.create_support_ticket}.get(name)
    if func is None:
        return {"ok": False, "error": "unknown_tool", "message": f"there is no tool '{name}'"}
    try:
        return func(**args)
    except TypeError as e:                       # wrong / missing argument names
        return {"ok": False, "error": "bad_arguments", "message": str(e)}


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
    return f"ok, status={result['status']}" if "status" in result else "ok"
