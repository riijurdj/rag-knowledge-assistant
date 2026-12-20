# ============================================================
# PURPOSE
# ============================================================
# HR agent v2 (Day 07): the same HR agent as hr_agent.py, drawn as a
# LangGraph graph instead of a hand-written `while` loop.
#
#   START -> agent --(tool calls?)--> tools -> agent -> ... -> END
#                  \--(no tool calls)---------------------> END
#
# hr_agent.py is NOT changed; it stays the hand-rolled version.
#
# Day 08: conversation memory through a LangGraph checkpointer (InMemorySaver).
#   - The graph state (all messages) is saved after every step, per thread_id.
#   - chat() sends ONLY the new question; LangGraph restores the rest.
#   - What is STORED (full history) and what the model SEES (a window of it,
#     see _window) are separate: windowing never deletes a checkpoint.
#   - thread_id is a conversation label, NOT a credential. Who may use a
#     thread is decided by _claim_thread() in the backend, before the graph runs.
#
# Where things live:
#   - business logic: agent_tools.py (search_policies, hr_db leave lookup,
#     error handling, the "error: " prefix). The two @tool functions below are
#     thin wrappers that call it through agent_tools.run_tool(), so nothing
#     is duplicated and the same validation and error strings apply.
#   - identity: HRState.employee_id, filled by backend code in chat().
#
# Model: ChatGroq (same choice as Agent Practice/06_langchain_tools.py: the
# local 7B model is not used on this machine).
#
# Run (needs the RAG venv for agent_tools and a GROQ_API_KEY in .env):
#   .venv/bin/python -c "import sys; sys.path.insert(0, 'src'); import hr_agent_graph; print(hr_agent_graph.chat('How many annual leave days do I have left?', 'E001'))"

import logging
import re
import threading
import uuid
from pathlib import Path
from typing import Annotated

import groq
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, trim_messages
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.errors import GraphRecursionError
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode, tools_condition

from agent_tools import run_tool
from hr_agent import SYSTEM_PROMPT

load_dotenv(Path(__file__).parent.parent / ".env")

MODEL = "openai/gpt-oss-20b"

# Same model-call budget as hr_agent.run_hr_agent(max_steps=5): at most 5.
# LangGraph's recursion_limit counts SUPERSTEPS (one node run each), not model
# calls, and START is not counted. The path is agent, tools, agent, tools, ...
# Measured with a scripted model (not derived from the docs): a limit of 2N
# lets the Nth model call run AND finish with a final answer, and stops a
# never-ending tool cycle after exactly N model calls (limits 2N - 1 and
# 2N + 1 respectively cut the Nth answer off, or allow an N+1th call).
MAX_MODEL_CALLS = 5
RECURSION_LIMIT = 2 * MAX_MODEL_CALLS

# Existing convention (hr_db seed data): "E" plus three digits, e.g. E001.
EMPLOYEE_ID_PATTERN = re.compile(r"E[0-9]{3}")

# How many of the newest stored messages the model is shown. Same size as the
# hand-rolled agent's HISTORY_WINDOW. A full turn with the maximum 5 model
# calls is 10 messages (human, then 4 x ai+tool, then the final ai), so the
# newest turn always fits. Counted in messages, not tokens: the model's
# context window (131k tokens) is far larger than 12 short messages.
HISTORY_WINDOW = 12

# thread_id is chosen by backend code; this only limits its shape.
THREAD_ID_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}")

# Library-style logging: no handlers are configured here. Only event names,
# status codes and exception TYPE names are logged: never messages, tool
# arguments, tool results, API keys or raw exception text.
logger = logging.getLogger(__name__)


class ThreadAccessError(PermissionError):
    """The employee tried to use a conversation that belongs to someone else."""


# ============================================================
# State
# ============================================================

class HRState(MessagesState):
    # messages comes from MessagesState (history, appended to by each node).
    # employee_id is set once by chat() from backend code. No node ever
    # writes it, so nothing the model says can change it.
    employee_id: str


# ============================================================
# Tools: thin wrappers around agent_tools.py
# ============================================================

@tool
def search_policies(question: str) -> str:
    """Answer a question about company policies (leave, travel reimbursement,
    IT security, work-from-home, etc.) using the indexed policy documents.
    Returns the answer, its evidence strength, and the source filenames."""
    return run_tool("search_policies", {"question": question})


@tool
def get_leave_balance(employee_id: Annotated[str, InjectedState("employee_id")]) -> str:
    """Look up the authenticated employee's own leave balances.
    Takes no arguments: the employee is identified by the backend.
    Returns a list of {leave_type, entitled, used, remaining}."""
    # InjectedState: ToolNode fills employee_id from graph state at run time,
    # and the argument is removed from the schema the model sees. Whatever
    # the model puts in a tool call for this name is overwritten.
    return run_tool("get_leave_balance", {}, trusted_args={"employee_id": employee_id})


TOOLS = [search_policies, get_leave_balance]


# ============================================================
# Message windowing: what the model sees (the stored history is untouched)
# ============================================================

def _complete_tool_rounds(messages: list) -> list:
    """Keep only well-formed tool rounds. An AI message with tool calls is
    kept only if every call has its ToolMessage right after it; otherwise it
    is dropped together with its partial results. A ToolMessage with no AI
    message in front of it is dropped. This repairs a thread whose last run
    was cut off (recursion limit) between the model's tool call and the
    tool's answer: the provider rejects that shape."""

    kept = []
    i = 0

    while i < len(messages):
        message = messages[i]

        if isinstance(message, AIMessage) and message.tool_calls:
            j = i + 1

            while j < len(messages) and isinstance(messages[j], ToolMessage):
                j += 1

            answered = {m.tool_call_id for m in messages[i + 1:j]}

            if {call["id"] for call in message.tool_calls} <= answered:
                kept.extend(messages[i:j])

            i = j
            continue

        if not isinstance(message, ToolMessage):
            kept.append(message)

        i += 1

    return kept


def _window(messages: list) -> list:
    """The newest messages the model is allowed to see: at most
    HISTORY_WINDOW, starting on a human message (so no ToolMessage is ever
    left without its AI message) with complete tool rounds only. The system
    prompt is added separately in the agent node. If the newest turn alone
    is longer than the window, that whole turn is kept instead of an empty
    list."""

    messages = _complete_tool_rounds(messages)

    trimmed = trim_messages(
        messages,
        max_tokens=HISTORY_WINDOW,
        token_counter=len,          # count messages
        strategy="last",
        start_on="human",
        allow_partial=False,
    )

    if not trimmed:
        human_positions = [i for i, m in enumerate(messages) if m.type == "human"]
        return messages[human_positions[-1]:] if human_positions else messages

    return trimmed


# ============================================================
# Graph
# ============================================================

def build_graph(llm_with_tools=None, checkpointer=None):
    """Compile the HR agent graph. llm_with_tools is injectable for offline
    tests; by default it is the Groq model with both tools bound. Each graph
    gets its own InMemorySaver unless one is passed in (RAM only: the
    history is lost when the process ends; persistence is Day 10)."""

    if llm_with_tools is None:
        llm_with_tools = ChatGroq(model=MODEL, temperature=0).bind_tools(TOOLS)

    def agent(state: HRState) -> dict:
        # The system prompt is prepended here on every call and is not
        # stored in the state, so history never contains or overrides it.
        # The model sees only a window of the stored history.
        messages = [SystemMessage(SYSTEM_PROMPT)] + _window(state["messages"])
        return {"messages": [llm_with_tools.invoke(messages)]}

    builder = StateGraph(HRState)

    builder.add_node("agent", agent)
    # handle_tool_errors=True (default): a failing tool becomes a ToolMessage
    # with the error text instead of crashing the run.
    builder.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: END})
    builder.add_edge("tools", "agent")

    return builder.compile(checkpointer=checkpointer or InMemorySaver())


_graph = None

# Which employee owns which thread. In-process stand-in for a real
# conversations table (thread_id, employee_id) in the backend database.
_thread_owners: dict[str, str] = {}
_thread_owners_lock = threading.Lock()


def _clean_employee_id(employee_id: object) -> str:
    """Strip, upper-case and check the identity the application supplied.
    Raises ValueError for anything that is not a well-formed ID (None,
    empty, whitespace-only, wrong type or shape). Format only: this does
    not check that the employee exists, and it never echoes the input."""

    if isinstance(employee_id, str):
        cleaned = employee_id.strip().upper()

        if EMPLOYEE_ID_PATTERN.fullmatch(cleaned):
            return cleaned

    logger.warning("rejected malformed employee_id")
    raise ValueError("employee_id must look like E001 (letter E followed by three digits)")


def _clean_thread_id(thread_id: object) -> str:
    if isinstance(thread_id, str) and THREAD_ID_PATTERN.fullmatch(thread_id):
        return thread_id

    logger.warning("rejected malformed thread_id")
    raise ValueError("thread_id must be 1-64 characters: letters, digits, '_' or '-'")


def _claim_thread(thread_id: str, employee_id: str) -> None:
    """Ownership check, run BEFORE the graph. The first employee to use a
    thread becomes its owner; anyone else is refused. thread_id alone
    authorises nothing: knowing or guessing it does not give access."""

    with _thread_owners_lock:
        owner = _thread_owners.setdefault(thread_id, employee_id)

    if owner != employee_id:
        logger.warning("thread access denied")
        raise ThreadAccessError("this conversation belongs to another employee")


def _owned_config(employee_id: object, thread_id: object) -> dict:
    employee_id = _clean_employee_id(employee_id)
    thread_id = _clean_thread_id(thread_id)

    with _thread_owners_lock:
        owner = _thread_owners.get(thread_id)

    if owner is not None and owner != employee_id:
        logger.warning("thread access denied")
        raise ThreadAccessError("this conversation belongs to another employee")

    return {"configurable": {"thread_id": thread_id}}


def get_thread_state(employee_id: str, thread_id: str):
    """The saved state of one conversation (.values, .next), for its owner
    only. Returns None if the graph has not run yet. Ownership is checked
    here too: graph.get_state() itself does no access control."""

    config = _owned_config(employee_id, thread_id)
    return None if _graph is None else _graph.get_state(config)


def get_thread_history(employee_id: str, thread_id: str) -> list:
    """Every saved checkpoint of one conversation, newest first, owner only."""

    config = _owned_config(employee_id, thread_id)
    return [] if _graph is None else list(_graph.get_state_history(config))


def _begin(employee_id: object, thread_id: object) -> tuple[str, str, bool, dict]:
    """Shared start of chat() and chat_stream(): validate the identity and
    thread id, enforce thread ownership, build the LangGraph config. Raises
    ValueError / ThreadAccessError BEFORE any graph code runs."""

    employee_id = _clean_employee_id(employee_id)
    one_off = thread_id is None
    thread_id = uuid.uuid4().hex if one_off else _clean_thread_id(thread_id)
    _claim_thread(thread_id, employee_id)

    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}
    return employee_id, thread_id, one_off, config


def _end(thread_id: str, one_off: bool) -> None:
    """Shared cleanup: a one-off thread leaves nothing behind."""

    if one_off:
        with _thread_owners_lock:
            _thread_owners.pop(thread_id, None)

        if _graph is not None:
            _graph.checkpointer.delete_thread(thread_id)


def _error_message(e: Exception) -> str:
    """Log a run failure (event names, status codes, type names only) and
    return the short user-facing message. Never a traceback or raw text."""

    if isinstance(e, GraphRecursionError):
        logger.warning("recursion limit reached (limit=%d)", RECURSION_LIMIT)
        return (
            f"I couldn't finish this in {MAX_MODEL_CALLS} steps. "
            "Please try a simpler question."
        )

    if isinstance(e, groq.APIConnectionError):
        # Covers connection failures and timeouts (APITimeoutError subclasses it).
        logger.warning("model provider connection failed (%s)", type(e).__name__)
        return "I couldn't reach the language model to continue. Please check your connection and try again."

    if isinstance(e, groq.APIStatusError):
        logger.warning("model provider returned HTTP %s", e.status_code)
        return f"The language model returned an error (HTTP {e.status_code}). Please try again."

    # Type name only: no traceback, no raw message that could carry details.
    logger.error("unexpected error while answering (%s)", type(e).__name__)
    return f"Something went wrong while answering ({type(e).__name__})."


def chat(question: str, employee_id: str, thread_id: str | None = None) -> str:
    """Answer one HR question for the authenticated employee.

    employee_id is trusted backend input (who is logged in). It is
    validated here (a malformed one raises ValueError before anything runs:
    that is a backend bug, not a user error), then goes into the graph state
    and nowhere else. It is written into the state on EVERY call, so the
    identity in use is always the one authenticated for this request, never
    a value restored from a checkpoint.

    thread_id picks the conversation: the same thread_id continues it (only
    the new question is sent; LangGraph restores the history), a different
    one starts a fresh one. A thread belongs to the first employee who uses
    it; another employee gets ThreadAccessError before the graph runs. With
    thread_id=None the call is one-off: a private thread that is deleted
    afterwards, so nothing is remembered (the pre-Day-08 behaviour).

    Once both IDs are valid and owned, always returns a string; runtime
    errors become short messages, never stack traces."""

    global _graph

    employee_id, thread_id, one_off, config = _begin(employee_id, thread_id)

    try:
        if _graph is None:
            _graph = build_graph()

        result = _graph.invoke(
            {"messages": [HumanMessage(question)], "employee_id": employee_id},
            config=config,
        )
        return result["messages"][-1].content

    except Exception as e:
        return _error_message(e)

    finally:
        _end(thread_id, one_off)


# ============================================================
# Streaming (Day 08): progress events while the graph runs
# ============================================================
#
# graph.stream(..., stream_mode="updates") yields one chunk per finished node:
#     {"agent": {"messages": [AIMessage]}}   the model answered or asked for tools
#     {"tools": {"messages": [ToolMessage, ...]}}   the tools it asked for ran
# (verified against this graph; a node that returns nothing would give None).
#
# chat_stream() turns those chunks into SMALL user-facing events. The raw
# chunks are never forwarded: they hold tool arguments, tool results (leave
# balances) and the saved employee_id.
#
#   {"type": "started"}
#   {"type": "tool_call",   "tools": ["get_leave_balance"]}      tool NAMES only
#   {"type": "tool_result", "tool": "get_leave_balance", "ok": True}   no content
#   {"type": "final",       "content": "You have 14 days left."}
#   {"type": "error",       "message": "..."}                    same text chat() returns
#
# A run can have no tool round at all (started, final) or several.

def _events_from_update(update: dict) -> list[dict]:
    """User-facing events for one stream chunk. Unknown nodes and empty
    updates produce nothing."""

    events = []

    for node, content in update.items():
        messages = (content or {}).get("messages", [])

        if node == "agent":
            for message in messages:
                if message.tool_calls:
                    events.append({"type": "tool_call", "tools": [c["name"] for c in message.tool_calls]})
                else:
                    # tools_condition ends the run on an AI message without
                    # tool calls, so this is the final answer.
                    events.append({"type": "final", "content": message.content})

        elif node == "tools":
            for message in messages:
                ok = message.status != "error" and not str(message.content).startswith("error: ")
                events.append({"type": "tool_result", "tool": message.name, "ok": ok})

    return events


def chat_stream(question: str, employee_id: str, thread_id: str | None = None):
    """Like chat(), but returns an iterator of progress events (see above)
    instead of one string. Same graph, same checkpointer, same thread
    handling: only the new question is sent and the stored history is
    restored by LangGraph.

    Validation and the thread ownership check run when chat_stream() is
    CALLED, so ValueError / ThreadAccessError are raised immediately, before
    the graph starts and before the first event. After that the iterator
    never raises: failures arrive as one final {"type": "error"} event.
    If the consumer stops early the run stops; what was already saved
    stays in the thread, and the windowing repairs a cut-off tool round."""

    employee_id, thread_id, one_off, config = _begin(employee_id, thread_id)
    return _stream_events(question, employee_id, thread_id, one_off, config)


def _stream_events(question: str, employee_id: str, thread_id: str, one_off: bool, config: dict):
    global _graph

    answered = False

    try:
        if _graph is None:
            _graph = build_graph()

        yield {"type": "started"}

        for update in _graph.stream(
            {"messages": [HumanMessage(question)], "employee_id": employee_id},
            config=config,
            stream_mode="updates",
        ):
            # Developer diagnostics: node names only, never content.
            logger.debug("stream update from node(s): %s", list(update))

            for event in _events_from_update(update):
                answered = answered or event["type"] == "final"
                yield event

        if not answered:
            logger.error("stream ended without a final answer")
            yield {"type": "error", "message": "Something went wrong while answering (no answer was produced)."}

    except Exception as e:
        yield {"type": "error", "message": _error_message(e)}

    finally:
        _end(thread_id, one_off)


def print_chat_stream(question: str, employee_id: str, thread_id: str | None = None) -> None:
    """Developer view: print one line per event, then nothing else. Uses the
    same events a client would get, so it shows no arguments or results."""

    labels = {
        "started": lambda e: "[AGENT] Processing user request",
        "tool_call": lambda e: f"[AGENT] Calling {', '.join(e['tools'])}",
        "tool_result": lambda e: f"[TOOLS] {e['tool']} {'completed' if e['ok'] else 'FAILED'}",
        "final": lambda e: f"[FINAL] {e['content']}",
        "error": lambda e: f"[ERROR] {e['message']}",
    }

    for event in chat_stream(question, employee_id, thread_id):
        print(labels[event["type"]](event))
