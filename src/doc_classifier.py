import logging
from typing import Literal

from pydantic import BaseModel

from rag_pipeline_e2e import (
    GENERATION_MODEL,
    call_with_retries,
    http_client,
)


logger = logging.getLogger(__name__)


class DocClassification(BaseModel):
    department: Literal[
        "HR",
        "IT",
        "Finance",
        "Legal",
        "unknown",
    ]

    doc_type: Literal[
        "policy",
        "faq",
        "guide",
        "unknown",
    ]


def classify_document(text: str) -> DocClassification:
    """
    Classify a document into a department and document type.

    Uses the first 2000 characters to keep classification lightweight.

    If classification fails, returns unknown/unknown rather than
    blocking document ingestion.
    """

    if not text or not text.strip():
        return DocClassification(
            department="unknown",
            doc_type="unknown",
        )

    document_text = text[:2000]

    prompt = f"""
You are a document classification system for a company.

Classify the document using its actual subject matter,
not merely the presence of common business words.

DEPARTMENT DEFINITIONS:

HR:
Employee policies, leave, benefits, onboarding,
workplace rules and employee-related information.

Finance:
Travel reimbursement, expenses, payroll, accounting,
expense codes and financial procedures.

IT:
Information security, software, infrastructure,
technology and access management.

Legal:
Legal obligations, contracts, compliance and
codes of conduct.

DOCUMENT TYPE DEFINITIONS:

policy:
Formal rules, requirements, restrictions or guidelines.

faq:
Questions and answers addressing common queries.

guide:
Instructions, procedures or step-by-step explanations.

policy:
Formal rules, requirements, restrictions or guidelines
that employees must follow.

faq:
Questions and answers addressing common queries.

guide:
Instructions explaining how to perform a task,
use a system, follow a process or understand a procedure.

CLASSIFICATION EXAMPLES:

Example 1:
Document: Employee annual leave entitlement policy.
Department: HR
Document type: policy

Example 2:
Document: Domestic travel reimbursement and meal allowances.
Department: Finance
Document type: policy

Example 3:
Document: Common payroll questions and answers.
Department: Finance
Document type: faq

Example 4:
Document: IT security and password management requirements.
Department: IT
Document type: policy

Example 5:
Document: Employee code of conduct and compliance obligations.
Department: Legal
Document type: policy

Example 6:
Document: Instructions for using company expense codes.
Department: Finance
Document type: guide

Example 7:
Document: New employee onboarding instructions.
Department: HR
Document type: guide

Example 8:
Document: Reference guide explaining company expense codes
and how employees should use them.
Department: Finance
Document type: guide

RULES:
- Classify according to the primary purpose of the document.
- Do not automatically classify every employee-related document as HR.
- Financial procedures belong to Finance.
- If the department or document type cannot be determined,
  return unknown for that field.
- Return only structured JSON matching the supplied schema.

DOCUMENT TO CLASSIFY:

{document_text}
"""

    def make_request():
        response = http_client.post(
            "/api/chat",
            json={
                "model": GENERATION_MODEL,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt,
                    }
                ],
                "stream": False,
                "format": DocClassification.model_json_schema(),
                "options": {
                    "temperature": 0,
                },
            },
        )

        response.raise_for_status()

        return response.json()["message"]["content"]

    try:
        model_output = call_with_retries(
            make_request,
            "Document classification",
        )

        return DocClassification.model_validate_json(model_output)

    except Exception:
        logger.exception("Document classification failed")

        return DocClassification(
            department="unknown",
            doc_type="unknown",
        )