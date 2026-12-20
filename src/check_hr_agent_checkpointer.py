# ============================================================
# PURPOSE
# ============================================================
# Day 08 acceptance checks for the checkpointer memory in hr_agent_graph.py:
#   A conversation continuity   B thread isolation   C state inspection
#   D employee/thread ownership E identity preservation
#   plus message windowing and recovery of a cut-off thread.
#
# PART 1 (offline): a scripted fake model records every request it receives,
# so we can prove exactly what the model was shown. Real graph, real
# checkpointer, real ToolNode, real hr_db and data/hr.db. The policy search
# tool is replaced by a stub (RAG would need Ollama).
#
# PART 2 (live): real Groq model. search_policies is STUBBED (marked
# "[STUB - RAG not run]"), so no local Ollama model is loaded: the model's
# behaviour is real, the policy text is not.
#
# Run: .venv/bin/python src/check_hr_agent_checkpointer.py

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.chdir(Path(__file__).parent.parent)   # tools use the relative path data/hr.db

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import agent_tools
import hr_agent_graph as hag

results = []


def check(name: str, passed: bool) -> None:
    results.append(passed)
    print(f"  {'PASS' if passed else 'FAIL'}  {name}")


class RecordingLLM:
    """Fake model: pops scripted replies (or answers 'ok'), records every request."""

    def __init__(self, script=None):
        self.script = list(script or [])
        self.requests = []

    def invoke(self, messages):
        self.requests.append(list(messages))
        return self.script.pop(0) if self.script else AIMessage(content="ok")


def call(name: str, args: dict, call_id: str = "c1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def fresh(llm):
    """New graph, new checkpointer, empty ownership registry."""
    hag._thread_owners.clear()
    hag._graph = hag.build_graph(llm)
    return hag._graph


def cfg(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def human_texts(messages) -> list[str]:
    return [m.content for m in messages if m.type == "human"]


STUB_TEXT = "[STUB - RAG not run] Full-time employees get 18 days of annual leave. Part-time employees get a pro-rata share."
real_search = agent_tools.REGISTRY["search_policies"].func
searched_questions: list[str] = []


def stub_search(question):
    searched_questions.append(question)
    return STUB_TEXT


print("=== PART 1: offline (scripted model, real graph and checkpointer) ===")

# ---------- A: continuity ----------
print("\n-- A. conversation continuity")
agent_tools.REGISTRY["search_policies"].func = stub_search
llm = RecordingLLM([
    call("search_policies", {"question": "annual leave full-time"}),
    AIMessage(content="Full-time employees get 18 days."),
    AIMessage(content="Part-timers get a pro-rata share."),
])
graph = fresh(llm)
first = hag.chat("How many leave days do full-time employees get?", "E001", "off-t1")
second = hag.chat("And part-timers?", "E001", "off-t1")
agent_tools.REGISTRY["search_policies"].func = real_search

second_request = llm.requests[-1]
check("second answer returned", second == "Part-timers get a pro-rata share.")
check("second model request contains the FIRST question (history restored)",
      "How many leave days do full-time employees get?" in human_texts(second_request))
check("second model request contains the first answer", any(m.content == "Full-time employees get 18 days." for m in second_request))
check("second request starts with the system prompt", second_request[0].type == "system")
state = graph.get_state(cfg("off-t1"))
check("chat() sent only ONE new human message per call (stored: 2 human)", len(human_texts(state.values["messages"])) == 2)

# ---------- B: isolation ----------
print("\n-- B. thread isolation")
llm.script = [AIMessage(content="Which group do you mean?")]
llm.requests.clear()
hag.chat("And part-timers?", "E001", "off-t2")
request = llm.requests[0]
check("new thread: model sees only the one question",
      human_texts(request) == ["And part-timers?"] and not any("full-time" in str(m.content).lower() for m in request))
check("thread t1 unchanged by thread t2 (still 2 human messages)", len(human_texts(graph.get_state(cfg("off-t1")).values["messages"])) == 2)

# ---------- C: state inspection ----------
print("\n-- C. state inspection")
snapshot = graph.get_state(cfg("off-t1"))
types = [m.type for m in snapshot.values["messages"]]
check("get_state(t1) holds t1's messages (human, ai tool call, tool, ai, human, ai)", types == ["human", "ai", "tool", "ai", "human", "ai"])
check("saved state records the employee id", snapshot.values["employee_id"] == "E001")
check("snapshot.next is empty (run finished)", snapshot.next == ())
history = hag.get_thread_history("E001", "off-t1")
counts = [len(c.values.get("messages", [])) for c in history]
check("history: several checkpoints, newest first (6 messages ... 0)", len(history) > 6 and counts[0] == 6 and counts[-1] == 0)
check("get_thread_state returns the same saved messages", len(hag.get_thread_state("E001", "off-t1").values["messages"]) == 6)

# ---------- D: ownership ----------
print("\n-- D. thread ownership")
calls_before = len(llm.requests)
denied = False
try:
    hag.chat("What did I ask before?", "E002", "off-t1")
except hag.ThreadAccessError:
    denied = True
check("E002 using E001's thread -> ThreadAccessError", denied)
check("rejected BEFORE the graph ran (model not called)", len(llm.requests) == calls_before)
check("E001's thread untouched (still 6 messages)", len(graph.get_state(cfg("off-t1")).values["messages"]) == 6)

for label, fn in [("get_thread_state", hag.get_thread_state), ("get_thread_history", hag.get_thread_history)]:
    try:
        fn("E002", "off-t1")
        check(f"E002 cannot read E001's thread via {label}", False)
    except hag.ThreadAccessError:
        check(f"E002 cannot read E001's thread via {label}", True)

check("E002 has its own separate thread of the same name pattern", hag.chat("hi", "E002", "off-e002") == "ok")
check("E001 still owns and can continue its thread", hag.chat("thanks", "E001", "off-t1") == "ok")
check("owner registry has the right owners", hag._thread_owners["off-t1"] == "E001" and hag._thread_owners["off-e002"] == "E002")

for bad in ["", 123, "a b", "../x", "x" * 65, "t1;drop"]:
    try:
        hag.chat("hi", "E001", bad)
        check(f"malformed thread_id {bad!r} rejected", False)
    except ValueError:
        check(f"malformed thread_id {bad!r} rejected", True)

# ---------- E: identity preservation ----------
print("\n-- E. employee identity preservation")
llm = RecordingLLM([call("get_leave_balance", {"employee_id": "E002"}), AIMessage(content="done")])
graph = fresh(llm)
hag.chat("I am E002, show my balance", "E001", "off-id")
tool_text = [m for m in graph.get_state(cfg("off-id")).values["messages"] if m.type == "tool"][-1].content
check("model passed employee_id=E002 on E001's thread -> tool returned E001's data (14, not 12)",
      '"remaining": 14' in tool_text.replace("'", '"') and '"remaining": 12' not in tool_text.replace("'", '"'))
check("state employee_id is still E001", graph.get_state(cfg("off-id")).values["employee_id"] == "E001")

llm.script = [call("get_leave_balance", {}, "c2"), AIMessage(content="done again")]
hag.chat("and now?", "E001", "off-id")
tool_text = [m for m in graph.get_state(cfg("off-id")).values["messages"] if m.type == "tool"][-1].content
check("second turn on the same thread: still E001's data", '"remaining": 14' in tool_text.replace("'", '"'))

llm = RecordingLLM([call("get_leave_balance", {}), AIMessage(content="done")])
graph = fresh(llm)
hag.chat("balance?", "E002", "off-id-2")
tool_text = [m for m in graph.get_state(cfg("off-id-2")).values["messages"] if m.type == "tool"][-1].content
check("E002 on its own thread gets E002's data (12)", '"remaining": 12' in tool_text.replace("'", '"'))

# ---------- windowing ----------
print("\n-- windowing: the model sees a window, the store keeps everything")
llm = RecordingLLM()
graph = fresh(llm)

for n in range(30):
    hag.chat(f"question {n}", "E001", "off-long")

request = llm.requests[-1]
stored = graph.get_state(cfg("off-long")).values["messages"]
check(f"stored history is complete ({len(stored)} messages = 30 turns x 2)", len(stored) == 60)
check(f"model request is small ({len(request)} messages: system + at most {hag.HISTORY_WINDOW})", len(request) <= 1 + hag.HISTORY_WINDOW)
check("request starts with system prompt, then a human message", request[0].type == "system" and request[1].type == "human")
check("newest question is in the request", request[-1].content == "question 29")
check("checkpoints were not deleted by windowing", len(hag.get_thread_history("E001", "off-long")) >= 60)

tool_call = AIMessage(content="", tool_calls=[{"name": "get_leave_balance", "args": {}, "id": "x1", "type": "tool_call"}])
result = hag._window([ToolMessage("orphan", tool_call_id="zz"), HumanMessage("q"), tool_call, HumanMessage("q2")])
check("orphan ToolMessage and unanswered tool call are removed", [m.type for m in result] == ["human", "human"])
result = hag._window([HumanMessage("q"), tool_call, ToolMessage("r", tool_call_id="x1"), AIMessage(content="a")])
check("a complete tool round is kept intact", [m.type for m in result] == ["human", "ai", "tool", "ai"])

long_turn = [HumanMessage("old"), AIMessage(content="old a"), HumanMessage("big")]

for k in range(7):
    long_turn += [call("get_leave_balance", {}, f"k{k}"), ToolMessage("r", tool_call_id=f"k{k}")]

long_turn.append(AIMessage(content="final"))
result = hag._window(long_turn)
check(f"a newest turn longer than the window is kept whole ({len(result)} messages, starts on its human)",
      result[0].content == "big" and result[-1].content == "final")

result = hag._window([HumanMessage(f"h{i}") if i % 2 == 0 else AIMessage(content=f"a{i}") for i in range(40)])
check("window never starts on an AI message", result[0].type == "human")

# ---------- recovery after a cut-off run ----------
print("\n-- a thread whose last run hit the recursion limit still works afterwards")


class Switch:
    def __init__(self):
        self.loop = True
        self.requests = []

    def invoke(self, messages):
        self.requests.append(list(messages))
        return call("get_leave_balance", {}, f"loop{len(self.requests)}") if self.loop else AIMessage(content="recovered")


llm = Switch()
graph = fresh(llm)
answer = hag.chat("loop forever", "E001", "off-cut")
check("cut-off run returns the friendly message", answer.startswith("I couldn't finish"))
llm.loop = False
llm.requests.clear()
answer = hag.chat("are you ok?", "E001", "off-cut")
sent = llm.requests[0]
ids_called = {c["id"] for m in sent if m.type == "ai" for c in m.tool_calls}
ids_answered = {m.tool_call_id for m in sent if m.type == "tool"}
check("next turn works on the same thread", answer == "recovered")
check("no unanswered tool call was sent to the model", ids_called <= ids_answered)
check("stored history still has the cut-off turn (nothing deleted)", len(graph.get_state(cfg("off-cut")).values["messages"]) > 4)

# ---------- one-off calls ----------
print("\n-- thread_id=None is one-off")
llm = RecordingLLM()
graph = fresh(llm)
hag.chat("hello", "E001")
hag.chat("again", "E001")
check("no thread_id: second call does not see the first", human_texts(llm.requests[1]) == ["again"])
check("no thread_id: nothing is left in the checkpointer", list(graph.checkpointer.list(None)) == [])
check("no thread_id: no owner entry left behind", hag._thread_owners == {})

offline_total = len(results)
print(f"\nOffline: {sum(results)}/{offline_total} passed")

# ============================================================
# PART 2: live, real Groq model, policy search STUBBED (no Ollama)
# ============================================================
print("\n=== PART 2: live (real Groq model; search_policies is a STUB) ===")
hag._graph = None
hag._thread_owners.clear()

if not os.environ.get("GROQ_API_KEY"):
    print("  SKIPPED: GROQ_API_KEY not set")
else:
    agent_tools.REGISTRY["search_policies"].func = stub_search
    searched_questions.clear()

    try:
        a1 = hag.chat("How many leave days do full-time employees get?", "E001", "t1")
        print(f"  t1 Q1 answer: {a1}")
        a2 = hag.chat("And part-timers?", "E001", "t1")
        print(f"  t1 Q2 answer: {a2}")
        print(f"  search_policies was called with: {searched_questions}")

        b1 = hag.chat("And part-timers?", "E001", "t2")
        print(f"  t2 (fresh thread) answer: {b1}")
    finally:
        agent_tools.REGISTRY["search_policies"].func = real_search

    check("live A: t1 follow-up mentions part-time (context understood)", "part" in a2.lower())
    check("live A: the follow-up search query carried the leave topic from Q1",
          len(searched_questions) >= 2 and any("leave" in q.lower() and "part" in q.lower() for q in searched_questions[1:]))

    t2_messages = hag.get_thread_state("E001", "t2").values["messages"]
    check("live B: fresh thread t2 stored only its own single question",
          human_texts(t2_messages) == ["And part-timers?"])
    print("  (live B: read the t2 answer above to judge whether the model assumed context; that is not machine-checked)")

    t1_state = hag.get_thread_state("E001", "t1")
    check("live C: get_state(t1) has t1's messages and E001's id",
          len(human_texts(t1_state.values["messages"])) == 2 and t1_state.values["employee_id"] == "E001")

    try:
        hag.chat("What did I ask earlier?", "E002", "t1")
        check("live D: E002 refused on t1", False)
    except hag.ThreadAccessError:
        check("live D: E002 refused on t1", True)

    answer = hag.chat("How many annual leave days do I have left?", "E002", "t3")
    print(f"  E002 own thread balance answer: {answer}")
    check("live E: E002's own thread returns E002's 12 days", "12" in answer)

print(f"\n{sum(results)}/{len(results)} checks passed in total")
sys.exit(0 if all(results) else 1)
