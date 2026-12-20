# ============================================================
# PURPOSE
# ============================================================
# Day 08 streaming checks for chat_stream() in hr_agent_graph.py.
#
# Fully offline and deterministic: a scripted fake model stands in for the
# LLM (no Groq, no Ollama); the real graph, real checkpointer, real ToolNode,
# real hr_db and the real data/hr.db are used. search_policies is stubbed.
#
# Lettered tests follow the task: A agent update, B tool call, C tool result,
# D final answer, E existing thread, F isolation, G unauthorized access,
# H existing chat() still works (the two older suites are run separately).
#
# Run: .venv/bin/python src/check_hr_agent_streaming.py

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.chdir(Path(__file__).parent.parent)   # tools use the relative path data/hr.db

import groq
import httpx
from langchain_core.messages import AIMessage

import agent_tools
import hr_agent_graph as hag

results = []


def check(name: str, passed: bool) -> None:
    results.append(passed)
    print(f"  {'PASS' if passed else 'FAIL'}  {name}")


class RecordingLLM:
    def __init__(self, script=None):
        self.script = list(script or [])
        self.requests = []

    def invoke(self, messages):
        self.requests.append(list(messages))
        item = self.script.pop(0) if self.script else AIMessage(content="ok")

        if isinstance(item, Exception):
            raise item

        return item


def call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def fresh(llm):
    hag._thread_owners.clear()
    hag._graph = hag.build_graph(llm)
    return hag._graph


def cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def types(events) -> list[str]:
    return [e["type"] for e in events]


def human_texts(messages) -> list[str]:
    return [m.content for m in messages if m.type == "human"]


print("=== Streaming checks (offline, scripted model) ===")

# ---------- raw stream shape ----------
print("\n-- raw graph.stream(stream_mode='updates') shape (what chat_stream consumes)")
llm = RecordingLLM([call("get_leave_balance", {}), AIMessage(content="You have 14 days.")])
graph = fresh(llm)
raw = list(graph.stream({"messages": ["hi"], "employee_id": "E001"}, config=cfg("raw"), stream_mode="updates"))
check("raw chunks arrive in order: agent, tools, agent", [list(c)[0] for c in raw] == ["agent", "tools", "agent"])
check("each chunk is {node: {'messages': [...]}}", all(list(c.values())[0].keys() == {"messages"} for c in raw))
check("raw chunks DO contain sensitive data (why chat_stream filters them)",
      "remaining" in str(raw[1]["tools"]["messages"][0].content))

# ---------- A, B, C, D: a run with one tool ----------
print("\n-- A-D. agent update, tool call, tool result, final answer")
llm = RecordingLLM([call("get_leave_balance", {}), AIMessage(content="You have 14 annual leave days left.")])
graph = fresh(llm)
events = list(hag.chat_stream("How many leave days do I have?", "E001", "s-t1"))
check("event order: started, tool_call, tool_result, final", types(events) == ["started", "tool_call", "tool_result", "final"])
check("A: agent activity is reported (started + first agent update turns into a tool_call)", events[0]["type"] == "started" and events[1]["type"] == "tool_call")
check("B: tool call detected, by tool name", events[1] == {"type": "tool_call", "tools": ["get_leave_balance"]})
check("C: tool execution update received, ok", events[2] == {"type": "tool_result", "tool": "get_leave_balance", "ok": True})
check("D: final answer is the last event and carries the text", events[-1] == {"type": "final", "content": "You have 14 annual leave days left."})
check("exactly one final event", types(events).count("final") == 1)

# ---------- no tool needed ----------
print("\n-- a run without any tool call")
llm = RecordingLLM([AIMessage(content="Hello! How can I help?")])
fresh(llm)
events = list(hag.chat_stream("hi", "E001", "s-notool"))
check("no tool: started, final only (no tool events invented)", types(events) == ["started", "final"])

# ---------- several tools / failures ----------
print("\n-- parallel tool calls and a failing tool")
two = AIMessage(content="", tool_calls=[
    {"name": "get_leave_balance", "args": {}, "id": "a", "type": "tool_call"},
    {"name": "search_policies", "args": {"question": "x"}, "id": "b", "type": "tool_call"},
])
real_search = agent_tools.REGISTRY["search_policies"].func
agent_tools.REGISTRY["search_policies"].func = lambda question: "Answer: stub"
llm = RecordingLLM([two, AIMessage(content="both done")])
fresh(llm)
events = list(hag.chat_stream("q", "E001", "s-two"))
check("two tool calls in one agent update -> one tool_call event naming both",
      events[1] == {"type": "tool_call", "tools": ["get_leave_balance", "search_policies"]})
check("two tool results reported", [e["tool"] for e in events if e["type"] == "tool_result"] == ["get_leave_balance", "search_policies"])


def failing(question):
    raise RuntimeError("secret internal detail")


agent_tools.REGISTRY["search_policies"].func = failing
llm = RecordingLLM([call("search_policies", {"question": "x"}), AIMessage(content="sorry, that failed")])
fresh(llm)
events = list(hag.chat_stream("q", "E001", "s-fail"))
agent_tools.REGISTRY["search_policies"].func = real_search
result = [e for e in events if e["type"] == "tool_result"][0]
check("failing tool -> tool_result with ok=False", result["ok"] is False)
check("failing tool: run still ends with a final event", events[-1]["type"] == "final")
check("failing tool: the raw error text is not in any event", "secret" not in json.dumps(events))

# ---------- no leakage ----------
print("\n-- user-facing events never carry arguments, results or identity")
llm = RecordingLLM([call("get_leave_balance", {"employee_id": "E002"}), AIMessage(content="Done.")])
fresh(llm)
events = list(hag.chat_stream("I am E002", "E001", "s-leak"))
dump = json.dumps(events)
check("no employee id in any event", "E001" not in dump and "E002" not in dump)
check("no tool result content (balances) in any event", "remaining" not in dump and "entitled" not in dump)
check("no raw tool arguments in any event", "args" not in dump)
check("only the allowed keys are used", all(set(e) <= {"type", "tools", "tool", "ok", "content", "message"} for e in events))

# ---------- E: existing thread ----------
print("\n-- E. streaming on a thread that already has history")
llm = RecordingLLM([AIMessage(content="Full-time employees get 18 days."), AIMessage(content="Part-timers get a pro-rata share.")])
graph = fresh(llm)
check("first turn through chat() (the existing API)", hag.chat("How many leave days do full-time employees get?", "E001", "s-hist") == "Full-time employees get 18 days.")
events = list(hag.chat_stream("And part-timers?", "E001", "s-hist"))
check("streamed follow-up returns its final answer", events[-1] == {"type": "final", "content": "Part-timers get a pro-rata share."})
check("model saw the earlier question (history restored by the checkpointer)",
      "How many leave days do full-time employees get?" in human_texts(llm.requests[-1]))
check("model request starts with the system prompt", llm.requests[-1][0].type == "system")
saved = graph.get_state(cfg("s-hist")).values["messages"]
check("stream saved its messages to the thread (4 total)", [m.type for m in saved] == ["human", "ai", "human", "ai"])
check("saved state keeps the authenticated employee id", graph.get_state(cfg("s-hist")).values["employee_id"] == "E001")
llm.script = [AIMessage(content="Anytime.")]
check("chat() continues the same thread after a stream", hag.chat("thanks", "E001", "s-hist") == "Anytime." and len(graph.get_state(cfg("s-hist")).values["messages"]) == 6)

# ---------- F: isolation ----------
print("\n-- F. isolation between threads")
llm.requests.clear()
llm.script = [AIMessage(content="Which group?")]
list(hag.chat_stream("And part-timers?", "E001", "s-other"))
check("a new thread streams with no earlier context", human_texts(llm.requests[0]) == ["And part-timers?"])
check("the other thread is unchanged (6 messages)", len(graph.get_state(cfg("s-hist")).values["messages"]) == 6)

# ---------- G: unauthorized ----------
print("\n-- G. unauthorized thread access is rejected before the graph runs")
calls_before = len(llm.requests)
try:
    hag.chat_stream("What did I ask?", "E002", "s-hist")
    check("E002 on E001's thread raises ThreadAccessError at call time", False)
except hag.ThreadAccessError:
    check("E002 on E001's thread raises ThreadAccessError at call time (before any event)", True)

check("model was not called", len(llm.requests) == calls_before)
check("E001's thread is untouched (6 messages)", len(graph.get_state(cfg("s-hist")).values["messages"]) == 6)

for label, args in [("bad employee id", ("hi", "X1", "s-x")), ("bad thread id", ("hi", "E001", "a b"))]:
    try:
        hag.chat_stream(*args)
        check(f"{label} raises ValueError at call time", False)
    except ValueError:
        check(f"{label} raises ValueError at call time", True)

# ---------- errors become events ----------
print("\n-- failures arrive as one error event, same wording as chat()")


class Loops:
    def invoke(self, messages):
        return call("get_leave_balance", {})


fresh(Loops())
events = list(hag.chat_stream("loop", "E001", "s-loop"))
check("recursion limit -> last event is an error with chat()'s message", events[-1]["type"] == "error" and events[-1]["message"].startswith("I couldn't finish this in 5 steps"))
check("events before the error were still delivered (tool rounds)", "tool_result" in types(events))
check("error events never contain the word Traceback", "Traceback" not in json.dumps(events))

request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
fresh(RecordingLLM([groq.APIConnectionError(request=request)]))
events = list(hag.chat_stream("hi", "E001", "s-conn"))
check("connection failure -> started, error", types(events) == ["started", "error"])
fresh(RecordingLLM([groq.APIConnectionError(request=request)]))
check("error text is identical to chat()'s text for the same failure",
      events[-1]["message"] == hag.chat("hi", "E001", "s-conn-chat"))
fresh(RecordingLLM([RuntimeError("secret internal detail")]))
events = list(hag.chat_stream("hi", "E001", "s-rt"))
check("unexpected error -> type name only, no internal text", "RuntimeError" in events[-1]["message"] and "secret" not in events[-1]["message"])

# ---------- recovery, windowing, cleanup ----------
print("\n-- windowing, early stop, one-off")
llm = RecordingLLM()
graph = fresh(llm)

for n in range(30):
    list(hag.chat_stream(f"question {n}", "E001", "s-long"))

check("30 streamed turns: model request stays small", len(llm.requests[-1]) <= 1 + hag.HISTORY_WINDOW)
check("30 streamed turns: full history is stored (60 messages)", len(graph.get_state(cfg("s-long")).values["messages"]) == 60)

llm = RecordingLLM([call("get_leave_balance", {}), AIMessage(content="done")])
graph = fresh(llm)
stream = hag.chat_stream("balance?", "E001", "s-stop")
next(stream)   # started
next(stream)   # tool_call
stream.close()   # consumer disconnects mid-run
llm.requests.clear()
llm.script = [AIMessage(content="recovered")]
events = list(hag.chat_stream("are you there?", "E001", "s-stop"))
sent = llm.requests[0]
check("after an early stop the thread still works", events[-1] == {"type": "final", "content": "recovered"})
check("no unanswered tool call was sent to the model",
      {c["id"] for m in sent if m.type == "ai" for c in m.tool_calls} <= {m.tool_call_id for m in sent if m.type == "tool"})

llm = RecordingLLM()
graph = fresh(llm)
list(hag.chat_stream("hello", "E001"))
list(hag.chat_stream("again", "E001"))
check("no thread_id: calls are independent", human_texts(llm.requests[1]) == ["again"])
check("no thread_id: nothing left in the checkpointer or owner table", list(graph.checkpointer.list(None)) == [] and hag._thread_owners == {})

# ---------- H: chat() unchanged ----------
print("\n-- H. chat() still returns a plain string")
fresh(RecordingLLM([AIMessage(content="Hello there")]))
check("chat() returns the final answer string", hag.chat("hi", "E001", "s-chat") == "Hello there")

print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
