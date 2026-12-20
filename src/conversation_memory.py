# Copy of ConversationMemory from Agent Practice/05_memory.py (Day 5 Block 1),
# so src/ does not import from the practice folder. Windowing logic is
# identical; the only addition is the optional owner_id, used by
# run_hr_agent() to keep one employee's history away from another.
# SummaryMemory and FactStore are deliberately NOT included.


class ConversationMemory:
    """Stores a chat and returns a trimmed window of it.

    Messages use the usual chat shape: {"role": ..., "content": ...}.
    An assistant message that calls tools also carries "tool_calls", and
    each tool result is a {"role": "tool", ...} message that follows it.

    Trimming works on TURNS, not single messages. A turn starts at a user
    message and runs up to (not including) the next user message, so it
    holds the user message, any assistant tool_calls message, the tool
    results, and the final assistant reply. Dropping or keeping a turn as
    a whole means a window can never start in the middle of a tool call
    and leave a tool result without its assistant tool_calls message.
    """

    def __init__(self, owner_id: str | None = None):
        self._system = None   # the system prompt, kept apart from the history
        self._history = []    # everything else, oldest first
        # Which authenticated user this history belongs to. run_hr_agent()
        # binds it on first use and refuses a different employee_id, so one
        # employee's tool results can never reach another employee's prompt.
        self.owner_id = owner_id

    def add(self, role: str, content: str, **extra) -> None:
        # extra carries optional fields such as tool_calls or tool_call_id
        message = {"role": role, "content": content, **extra}

        if role == "system":
            self._system = message
        else:
            self._history.append(message)

    def _turns(self) -> list[list[dict]]:
        turns = []

        for message in self._history:
            if message["role"] == "user" or not turns:
                turns.append([])
            turns[-1].append(message)

        return turns

    def messages(self, max_messages: int) -> list[dict]:
        # max_messages limits the conversation messages only. The system
        # prompt is always returned on top and is not counted against it.
        kept = []
        count = 0

        for turn in reversed(self._turns()):
            # The newest turn is always kept, even if it is bigger than
            # max_messages: splitting it would break a tool-call pair.
            if kept and count + len(turn) > max_messages:
                break

            kept.insert(0, turn)
            count += len(turn)

        window = [message for turn in kept for message in turn]

        if self._system:
            window.insert(0, self._system)

        return window
