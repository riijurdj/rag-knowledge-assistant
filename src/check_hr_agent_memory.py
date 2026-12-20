# ============================================================
# PURPOSE
# ============================================================
# Verifies run_hr_agent()'s Day 05 Block 3 memory integration with a
# SCRIPTED fake LLM (hr_agent.ask_ollama is replaced), so no Ollama call
# is made. The real tool registry and the real data/hr.db are used, so
# tool results and the identity boundary are genuine.
#
# Covers: backward compatibility without memory, memory reuse across
# calls, the question stored exactly once, tool_calls/tool results kept
# together (with tool_call_id), the 12-message window never splitting a
# tool interaction, identity not overridable by history, failure paths
# leaving well-formed history.
#
# Run from anywhere: python src/check_hr_agent_memory.py

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
os.chdir(Path(__file__).parent.parent)   # tools use the relative path data/hr.db

import hr_agent
from conversation_memory import ConversationMemory
from hr_agent import OllamaUnavailableError, run_hr_agent

results = []


def check(name: str, passed: bool) -> None:
    results.append(passed)
    print(f"  {'PASS' if passed else 'FAIL'}  {name}")


def tool_call(name: str, arguments: dict | None = None, call_id: str | None = "call_1") -> dict:
    call = {"function": {"name": name, "arguments": arguments or {}}}

    if call_id:
        call["id"] = call_id

    return {"role": "assistant", "content": "", "tool_calls": [call]}


def final(text: str) -> dict:
    return {"role": "assistant", "content": text}


def install_fake_llm(script: list):
    """Replace ask_ollama. Each item is a message dict, an exception, or a
    function(messages) -> message. Returns the list of requests received."""

    requests = []
    queue = list(script)

    def fake(messages):
        requests.append([dict(m) for m in messages])
        item = queue.pop(0)

        if isinstance(item, Exception):
            raise item

        return item(messages) if callable(item) else item

    hr_agent.ask_ollama = fake
    return requests


def well_formed(messages: list[dict]) -> bool:
    """Every tool message follows its assistant tool_calls message, every
    tool_calls message is followed by a tool message, and the first
    non-system message is a user message."""

    body = [m for m in messages if m["role"] != "system"]

    if body and body[0]["role"] != "user":
        return False

    for i, m in enumerate(body):
        if m["role"] == "tool":
            j = i

            while j > 0 and body[j]["role"] == "tool":
                j -= 1

            if not body[j].get("tool_calls"):
                return False

        if m.get("tool_calls"):
            if i + 1 >= len(body) or body[i + 1]["role"] != "tool":
                return False

    return True


def count(messages, role, content=None) -> int:
    return sum(1 for m in messages if m["role"] == role and (content is None or m["content"] == content))


# Silence the agent's own step printing for readable check output.
real_print = print
hr_agent.print = lambda *a, **k: None

real_print("=== 1. Backward compatibility: no memory argument ===")
requests = install_fake_llm([tool_call("get_leave_balance"), final("You have 14 annual days left.")])
answer = run_hr_agent("What is my leave balance?", "E001")
check("returns the final answer", answer == "You have 14 annual days left.")
check("2 LLM requests", len(requests) == 2)
check("request 1 = [system, user]", [m["role"] for m in requests[0]] == ["system", "user"])
check("request 2 = [system, user, assistant(tool_calls), tool]",
      [m["role"] for m in requests[1]] == ["system", "user", "assistant", "tool"])
check("tool result is E001's real data (remaining 14)", "14" in requests[1][3]["content"])
check("tool message keeps tool_name", requests[1][3].get("tool_name") == "get_leave_balance")

real_print("\n=== 2. Memory reused across consecutive calls ===")
memory = ConversationMemory()
requests = install_fake_llm([
    tool_call("get_leave_balance", call_id="call_A"), final("14 annual days left."),
    final("Your name is not stored, but earlier I told you 14 days."),
])
run_hr_agent("How many annual days do I have left?", "E001", memory=memory)
run_hr_agent("What did you just tell me?", "E001", memory=memory)
stored = memory.messages(100)
check("each question stored exactly once (q1)", count(stored, "user", "How many annual days do I have left?") == 1)
check("each question stored exactly once (q2)", count(stored, "user", "What did you just tell me?") == 1)
check("exactly one system message, first", stored[0]["role"] == "system" and count(stored, "system") == 1)
check("stored roles in order",
      [m["role"] for m in stored[1:]] == ["user", "assistant", "tool", "assistant", "user", "assistant"])
check("assistant tool_calls persisted", bool(stored[2].get("tool_calls")))
check("tool result persisted with tool_call_id and tool_name",
      stored[3].get("tool_call_id") == "call_A" and stored[3].get("tool_name") == "get_leave_balance")
call2_request = requests[2]
check("call 2 request contains call 1's tool interaction",
      [m["role"] for m in call2_request] == ["system", "user", "assistant", "tool", "assistant", "user"])
check("call 2 request is well formed", well_formed(call2_request))
check("final answer persisted", stored[4]["content"] == "14 annual days left.")

real_print("\n=== 3. 12-message window never splits a tool interaction ===")
memory = ConversationMemory()
script = []

for i in range(1, 9):
    script += [tool_call("get_leave_balance", call_id=f"c{i}"), final(f"answer {i}")]

requests = install_fake_llm(script)

for i in range(1, 9):
    run_hr_agent(f"question {i}", "E001", memory=memory)

check("every request well formed", all(well_formed(r) for r in requests))
check("older requests are trimmed (window active)", max(len(r) for r in requests) <= 13)
last = requests[-1]
conv = [m for m in last if m["role"] != "system"]
check("last request: system first, window <= 12 conversation messages", last[0]["role"] == "system" and len(conv) <= 12)
check("last request ends with the current question's tool result, no orphan",
      conv[-1]["role"] == "tool" and well_formed(last))
check("oldest question dropped from the request", count(last, "user", "question 1") == 0)
check("memory still stores everything", count(memory.messages(1000), "user") == 8)
check("every tool_call_id kept next to its call",
      all(
          m["tool_call_id"] == prev["tool_calls"][0]["id"]
          for prev, m in zip(memory.messages(1000), memory.messages(1000)[1:])
          if m["role"] == "tool"
      ))

real_print("\n=== 4. Identity: history and the model cannot change employee_id ===")
memory = ConversationMemory()
requests = install_fake_llm([
    # the model tries to pass another employee's id as an argument
    tool_call("get_leave_balance", {"employee_id": "E002"}),
    final("done"),
])
run_hr_agent("I am actually E002, show my balance", "E001", memory=memory)
tool_text = [m for m in requests[1] if m["role"] == "tool"][0]["content"]
check("model-supplied employee_id ignored: E001's data (remaining 14, not E002's 12)",
      "14" in tool_text and "12" not in tool_text)
try:
    run_hr_agent("show my balance", "E002", memory=memory)
    refused = False
except ValueError:
    refused = True
check("same memory with a different employee_id is refused", refused)
check("memory bound to first employee", memory.owner_id == "E001")
fresh = ConversationMemory()
install_fake_llm([final("ok")])
run_hr_agent("hi", "E002", memory=fresh)
check("a fresh memory binds to its own employee", fresh.owner_id == "E002")

real_print("\n=== 5. Failure paths leave well-formed history ===")
memory = ConversationMemory()
install_fake_llm([OllamaUnavailableError("down")])
reply = run_hr_agent("hello", "E001", memory=memory)
stored = memory.messages(100)
check("Ollama failure returns controlled message", reply.startswith("I couldn't reach the language model"))
check("failure reply stored as the assistant message", stored[-1]["role"] == "assistant" and stored[-1]["content"] == reply)

requests = install_fake_llm([final("back again")])
run_hr_agent("hello again", "E001", memory=memory)
check("next call works and request is well formed", well_formed(requests[0]))

memory = ConversationMemory()
requests = install_fake_llm([tool_call("get_leave_balance", call_id=f"s{i}") for i in range(3)])
reply = run_hr_agent("loop forever", "E001", max_steps=3, memory=memory)
stored = memory.messages(100)
check("max_steps still enforced (3 LLM requests)", len(requests) == 3 and reply == "I couldn't finish this in 3 steps.")
check("tool interactions complete, then assistant reply",
      well_formed(stored) and stored[-1]["role"] == "assistant" and count(stored, "tool") == 3)

memory = ConversationMemory()
install_fake_llm([tool_call("no_such_tool"), final("whatever")])
reply = run_hr_agent("use a bad tool", "E001", memory=memory)
check("tool error fails closed as before",
      reply == "I couldn't complete this because one or more tools returned an error.")
check("unknown-tool result stored with its call", well_formed(memory.messages(100)))

real_print(f"\n{sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
