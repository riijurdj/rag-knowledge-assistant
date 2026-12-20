import json

import httpx

from agent_tools import TOOL_ERROR_PREFIX, is_tool_error, run_tool, tool_definitions
from conversation_memory import ConversationMemory
from rag_pipeline_e2e import OLLAMA_BASE_URL

# Native Ollama tool-calling loop, ported from Day 01
# (Agent Practice/03_agent_loop.py) - same request shape, same
# tool_calls/tool-result message format, same bounded-steps structure.
# qwen2.5:7b-instruct is the project's confirmed tool-calling model
# (Day 03 Block 0: llama3.2:3b could not reliably sequence tool calls).
OLLAMA_CHAT_URL = f"{OLLAMA_BASE_URL}/api/chat"
MODEL = "qwen2.5:7b-instruct"

# Day 05 Block 3: how many conversation messages (system prompt excluded)
# the LLM sees per request. ConversationMemory trims by whole turns, so
# this is a target, not a hard cap - see ConversationMemory.messages().
HISTORY_WINDOW = 12


class OllamaUnavailableError(Exception):
    """ask_ollama() could not get a usable response from Ollama:
    unreachable, timed out, or an HTTP error status. Carries a short,
    human-readable message - never a raw traceback - for run_hr_agent()
    to return directly as a controlled failure response."""


class ToolCallFormatError(Exception):
    """One tool_call entry in Ollama's response was not shaped the way
    this agent expects (missing/wrong-typed function name or
    arguments). Raised by _parse_tool_call() so a malformed entry can
    be reported and skipped instead of crashing the agent loop."""


SYSTEM_PROMPT = """
You are an HR assistant for one authenticated employee.

Rules:
1. Use search_policies for questions about company policy (leave rules,
   travel reimbursement, IT security, work-from-home, etc.).
2. Use get_leave_balance to look up the authenticated user's OWN leave
   balance. It takes no arguments - you are not asked for, and cannot
   supply, an employee ID.
3. Never guess, estimate, or invent a numerical value (leave days,
   policy limits, dates). Only state a number that a tool actually
   returned.
4. If the available tools do not provide the information needed to
   answer, say so plainly instead of answering anyway.
5. If a question requires both policy information and the user's own
   balance (e.g. "how many more days can I take?"), call both tools
   before answering.
6. You can only ever access the authenticated user's own leave balance.
   There is no tool, and no argument, for any other employee's data -
   never claim to have retrieved another employee's balance.
"""


def ask_ollama(messages: list[dict]) -> dict:
    """Call Ollama's /api/chat once. Raises OllamaUnavailableError (not a
    raw httpx exception) on a connection error, a timeout, or an HTTP
    error status - a single attempt, no retries, so a failure here is
    always bounded by the same 60s timeout rather than looping."""

    payload = {
        "model": MODEL,
        "messages": messages,
        "tools": tool_definitions(),
        "stream": False,
        # temperature=0: deterministic tool orchestration (Day 01 convention).
        "options": {"temperature": 0},
    }

    try:
        response = httpx.post(OLLAMA_CHAT_URL, json=payload, timeout=60.0)
        response.raise_for_status()
    except httpx.TransportError as e:
        # Covers both connection errors (Ollama not running/reachable)
        # and timeouts (httpx.TimeoutException subclasses this) - same
        # classification rag_pipeline_e2e.call_with_retries() uses.
        raise OllamaUnavailableError(
            f"Could not reach Ollama at {OLLAMA_BASE_URL}. "
            "Make sure Ollama is running, then try again."
        ) from e
    except httpx.HTTPStatusError as e:
        raise OllamaUnavailableError(
            f"Ollama returned an error (HTTP {e.response.status_code})."
        ) from e

    return response.json()["message"]


def _parse_tool_call(tool_call: object) -> tuple[str, dict]:
    """Extract (function_name, arguments) from one Ollama tool_call
    entry, raising ToolCallFormatError with a readable message for any
    unexpected shape - never a bare KeyError/TypeError. Tolerates
    arguments arriving as a JSON-encoded string (seen from some Ollama/
    model combinations) by decoding it, rather than only accepting a
    dict outright."""

    if not isinstance(tool_call, dict):
        raise ToolCallFormatError(f"tool_call is not an object: {tool_call!r}")

    function = tool_call.get("function")
    if not isinstance(function, dict):
        raise ToolCallFormatError(f"tool_call has no 'function' object: {tool_call!r}")

    name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ToolCallFormatError(f"tool_call has no valid function name: {tool_call!r}")

    arguments = function.get("arguments", {})

    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError as e:
            raise ToolCallFormatError(
                f"tool_call '{name}' arguments string is not valid JSON: {arguments!r}"
            ) from e

    if not isinstance(arguments, dict):
        raise ToolCallFormatError(
            f"tool_call '{name}' has non-dict arguments "
            f"({type(arguments).__name__}): {arguments!r}"
        )

    return name, arguments


def _tool_call_id(tool_call: object) -> dict:
    """{"tool_call_id": ...} when Ollama supplied an id for this call,
    else {}. Ollama's native format links a result to its call by
    position and tool_name; an id is stored too only when present."""

    if isinstance(tool_call, dict) and tool_call.get("id"):
        return {"tool_call_id": tool_call["id"]}

    return {}


def run_hr_agent(
    question: str,
    employee_id: str,
    max_steps: int = 5,
    memory: ConversationMemory | None = None,
    history_window: int = HISTORY_WINDOW,
) -> str:
    """Answer an HR question for one authenticated employee.

    employee_id is trusted backend input (who is actually logged in),
    never something the model supplies or can change. It is injected
    into get_leave_balance via run_tool()'s trusted_args - the model
    only ever sees get_leave_balance as a no-argument tool. Prompt
    instructions (SYSTEM_PROMPT) describe the intended behavior, but
    are not what enforces this: a model could ignore rule 6 entirely
    and the identity boundary would still hold, because there is no
    field in get_leave_balance's schema an employee ID could flow
    through even if the model tried.

    memory (optional, Day 05 Block 3): pass the same ConversationMemory
    to consecutive calls to give the agent a conversation. Each call adds
    the new question once, then every message of the turn (assistant
    tool_calls, tool results, final answer) is stored in it. Each LLM
    request gets SYSTEM_PROMPT + memory.messages(history_window). Without
    memory a throwaway one is used, so behavior matches the old
    single-question agent. History never carries identity: employee_id
    still only comes from this parameter, and a memory is bound to the
    first employee_id it is used with - reusing it for a different
    employee raises ValueError rather than leaking their tool results.
    """

    if memory is None:
        memory = ConversationMemory(owner_id=employee_id)
    elif memory.owner_id is None:
        memory.owner_id = employee_id
    elif memory.owner_id != employee_id:
        raise ValueError(
            "This ConversationMemory belongs to a different employee; "
            "create a separate memory per employee."
        )

    # add("system") replaces, so this is the current prompt every call and
    # the system prompt is never part of the trimmed history.
    memory.add("system", SYSTEM_PROMPT)
    memory.add("user", question)

    def finish(text: str) -> str:
        # Every exit stores the reply it returns, so the history always
        # ends a turn with an assistant message.
        memory.add("assistant", text)
        return text

    # Tracks only the MOST RECENT round of tool calls, recomputed fresh
    # each step (Day 01/Day 03 Block 0 convention) - a later successful
    # call clears an earlier recoverable error, but an unresolved error
    # on the final round still fails closed.
    last_round_had_error = False

    for step in range(1, max_steps + 1):
        print(f"\n========== HR AGENT STEP {step} ==========")

        try:
            assistant_message = ask_ollama(memory.messages(history_window))
        except OllamaUnavailableError as e:
            # Controlled failure response, not a raw httpx exception
            # reaching run_hr_agent()'s caller. No retry: this is the
            # agent's own LLM call, already bounded by ask_ollama()'s
            # single 60s attempt, not something to retry indefinitely.
            print(f"Ollama call failed: {e}")
            return finish(f"I couldn't reach the language model to continue: {e}")

        tool_calls = assistant_message.get("tool_calls", [])

        if not tool_calls:
            if last_round_had_error:
                return finish(
                    "I couldn't complete this because one or more tools "
                    "returned an error."
                )

            return finish(assistant_message.get("content", ""))

        # Stored together with its results below in the same step, so a
        # tool_calls message is never in history without its results.
        memory.add(
            "assistant",
            assistant_message.get("content", ""),
            tool_calls=tool_calls,
        )

        last_round_had_error = False

        for tool_call in tool_calls:
            try:
                function_name, arguments = _parse_tool_call(tool_call)
            except ToolCallFormatError as e:
                # A malformed entry in Ollama's own response - reported
                # and skipped, never a crash. "unknown" stands in for a
                # tool_name we could not reliably extract.
                print(f"Malformed tool call skipped: {e}")
                last_round_had_error = True
                memory.add(
                    "tool",
                    f"{TOOL_ERROR_PREFIX}malformed tool call - {e}",
                    tool_name="unknown",
                    **_tool_call_id(tool_call),
                )
                continue

            print(f"Tool requested: {function_name}")
            print(f"Arguments (from model): {arguments}")

            # employee_id is always offered as trusted_args; run_tool only
            # injects it into a tool whose function actually declares an
            # employee_id parameter (get_leave_balance) - see run_tool's
            # docstring in agent_tools.py.
            result = run_tool(
                function_name,
                arguments,
                trusted_args={"employee_id": employee_id},
            )

            print(f"Tool result: {result}")

            if is_tool_error(result):
                last_round_had_error = True

            memory.add(
                "tool",
                result,
                tool_name=function_name,
                **_tool_call_id(tool_call),
            )

    return finish(f"I couldn't finish this in {max_steps} steps.")
