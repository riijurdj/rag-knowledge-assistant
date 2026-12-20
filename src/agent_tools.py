import inspect
from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel, ValidationError

import hr_db
import rag_service
from rag_pipeline_e2e import NoDocumentsError, PipelineError


# Day 04 Block 3 review fix (#2, RAG error recognition): one shared
# prefix every tool-failure string uses, so run_hr_agent()'s failure
# detection sees the SAME signal whether the failure came from
# run_tool()'s own validation/execution catches or from a tool
# function's own internal error handling (e.g. search_policies()
# below). A refusal answer (no relevant evidence found) is a legitimate
# answer, not a failure, and deliberately does NOT use this prefix.
TOOL_ERROR_PREFIX = "error: "


def is_tool_error(result: str) -> bool:
    return result.startswith(TOOL_ERROR_PREFIX)


class SearchPoliciesArgs(BaseModel):
    question: str


def search_policies(question: str) -> str:
    """Answer a policy question using the existing grounded RAG pipeline
    (rag_service.ask(), Option A: reuse the answer-tool, not raw retrieval).

    Returns a compact tool-result string: the answer, its evidence
    strength, and deduplicated source filenames - never raw snippets or
    chunk-level detail. Errors from the pipeline (no documents indexed,
    Ollama unreachable, retries exhausted) are reported with the shared
    TOOL_ERROR_PREFIX, so the agent loop recognizes them as failures,
    not as ordinary answers - but a genuine refusal (the pipeline ran
    fine and found no supporting evidence) is NOT an error and keeps
    its own, unprefixed phrasing.
    """

    try:
        result = rag_service.ask(question)
    except NoDocumentsError as e:
        return f"{TOOL_ERROR_PREFIX}no policy documents are indexed yet - {e}"
    except PipelineError as e:
        return f"{TOOL_ERROR_PREFIX}policy search is unavailable right now - {e}"
    except Exception as e:
        # Not a known pipeline failure mode - surfaced rather than
        # hidden, since silently swallowing an unexpected error here
        # would hide a real programming error from whoever is
        # debugging the agent's behavior. The exception's own message
        # is already a short, human-readable sentence in every known
        # pipeline error type (see rag_pipeline_e2e.py); this branch
        # only adds the type name on top, not a traceback.
        return f"{TOOL_ERROR_PREFIX}search_policies failed unexpectedly ({type(e).__name__}) - {e}"

    answer = result.answer.strip()

    if not answer:
        return "No answer was returned for this question."

    sources = sorted({item.source for item in result.sources})
    sources_text = ", ".join(sources) if sources else "none"

    if result.refused:
        return (
            f"No relevant policy information found. Model response: {answer}\n"
            f"Evidence strength: {result.evidence_strength}\n"
            f"Sources checked: {sources_text}"
        )

    return (
        f"Answer: {answer}\n"
        f"Evidence strength: {result.evidence_strength}\n"
        f"Sources: {sources_text}"
    )


class GetLeaveBalanceArgs(BaseModel):
    # Deliberately empty (Day 04 Block 3): employee_id must NOT be
    # model-facing. It is never read from the model's arguments - the
    # caller (hr_agent.py) injects the employee_id that was supplied to
    # run_hr_agent() via run_tool()'s trusted_args, below. The model
    # cannot see, set, or override it through this schema.
    pass


# =========================================
# Tool registry
# =========================================
# Mirrors the Day 01 pattern (Agent Practice/03_agent_loop.py): one
# Pydantic args model + one Python function per tool, with Ollama's
# tool-definition JSON generated from the args model's own schema
# rather than hand-written twice.

@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    func: Callable[..., object]
    writes: bool


REGISTRY: dict[str, Tool] = {}


def register(tool: Tool) -> None:
    REGISTRY[tool.name] = tool


def tool_definitions() -> list[dict]:
    """Ollama-compatible tool definitions for every registered tool."""

    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.args_model.model_json_schema(),
            },
        }
        for tool in REGISTRY.values()
    ]


def run_tool(name: str, raw_args: dict, trusted_args: dict | None = None) -> str:
    """Validate raw_args against the tool's model-facing schema, then run it.

    trusted_args carries values the BACKEND knows (e.g. the authenticated
    employee_id), never values the model supplied. They are injected only
    into the keyword parameters the tool's function actually declares
    (via inspect.signature) - so passing trusted_args={"employee_id": ...}
    on every call is safe: it reaches get_leave_balance (which has an
    employee_id parameter) and is silently ignored for a tool like
    search_policies (which has no such parameter), with no per-tool
    special-casing needed here. raw_args can never supply employee_id for
    get_leave_balance, because GetLeaveBalanceArgs has no such field to
    validate it into in the first place.
    """

    tool = REGISTRY.get(name)

    if tool is None:
        return f"{TOOL_ERROR_PREFIX}unknown tool '{name}'"

    try:
        validated_args = tool.args_model.model_validate(raw_args)

        call_args = validated_args.model_dump()

        if trusted_args:
            accepted_params = inspect.signature(tool.func).parameters
            for key, value in trusted_args.items():
                if key in accepted_params:
                    call_args[key] = value

        result = tool.func(**call_args)

        return str(result)

    except ValidationError as error:
        return f"{TOOL_ERROR_PREFIX}invalid arguments - {error}"

    except Exception as error:
        return f"{TOOL_ERROR_PREFIX}tool execution failed - {error}"


register(
    Tool(
        name="search_policies",
        description=(
            "Answer a question about company policies (leave, travel "
            "reimbursement, IT security, work-from-home, etc.) using the "
            "indexed policy documents. Returns the answer, its evidence "
            "strength, and the source filenames - not raw document text."
        ),
        args_model=SearchPoliciesArgs,
        func=search_policies,
        writes=False,
    )
)

register(
    Tool(
        name="get_leave_balance",
        description=(
            "Look up the authenticated employee's own leave balances. "
            "Takes no arguments - the employee is identified by the "
            "backend, never by the model. Returns a list of "
            "{leave_type, entitled, used, remaining} from the HR database."
        ),
        args_model=GetLeaveBalanceArgs,
        func=hr_db.get_leave_balance,
        writes=False,
    )
)
