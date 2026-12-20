# AI Product Patterns and Human-in-the-Loop Design

## 1. Purpose

This document defines how to select the right AI product pattern for a business problem, when traditional software is a better choice, and where human approval is required.

The objective is not to use AI everywhere. It is to select the simplest reliable solution that solves the business problem.

---

## 2. Four Core AI Product Patterns

### 2.1 Summarisation

**Input:** Long text  
**Output:** Shorter representation containing important information.

Typical use cases:
- Meeting notes
- Long support-ticket conversations
- Contract overviews
- Long email threads

**Main risk:** Important details may be omitted during summarisation.

**Mitigation:** Preserve critical information, use structured summaries, and allow users to inspect the original content.

### 2.2 Classification

**Input:** Text or document  
**Output:** One label from a predefined set.

Typical use cases:
- Support-ticket routing
- Document categorisation
- Urgency detection
- Sentiment classification

**Main risk:** Incorrect classification can send information to the wrong team or workflow.

**Mitigation:** Use confidence thresholds, an `unknown` category, and human review for uncertain cases.

### 2.3 Extraction

**Input:** Unstructured text  
**Output:** Structured fields.

Typical use cases:
- Invoice field extraction
- Contract dates and parties
- Resume information
- Purchase order details

**Main risk:** The model may invent values or assign information to the wrong field.

**Mitigation:** Validate output against a schema, check required fields, and verify important values against the source.

### 2.4 Generation

**Input:** Instructions and relevant context  
**Output:** Newly generated text.

Typical use cases:
- RAG-based policy answers
- Employee email drafts
- Customer support replies
- Document drafting

**Main risk:** Hallucination, unsupported claims, or inappropriate tone.

**Mitigation:** Ground generation in trusted context, provide sources, and require approval for consequential responses.

---

## 3. Mapping Business Problems to the Right Pattern

| Business problem | Recommended approach | Reason |
|---|---|---|
| Contract review | Extraction + summarisation | Extract parties, dates and obligations; summarise important clauses. |
| Support-ticket routing | Classification | Assign tickets to predefined teams. |
| Meeting notes | Summarisation | Convert long discussions into concise notes. |
| Policy Q&A | RAG + generation | Retrieve trusted policy content and generate a grounded answer. |
| Employee leave balance | Traditional DB lookup | Requires an exact, authoritative personal value. |
| Expense approval above $500 | Rules engine / conditional logic | A fixed business rule does not need an LLM. |
| Find travel policy | Keyword/title search | Conventional search is sufficient. |
| Extract invoice totals | Extraction | Convert invoice content into structured fields and validate totals. |
| Draft employee reply | Generation + human approval | AI can draft, but a person reviews before sending. |
| Flag duplicate policies | Hash/metadata first; embeddings for near-duplicates | Exact duplicates can be detected without AI; semantic similarity may need embeddings. |

---

## 4. When NOT to Use AI

AI is not automatically the best solution.

### 4.1 Exact Lookup

Use a database or authoritative API when the answer must be exact.

**HR example:** An employee asks for their remaining leave balance. Query the HR system rather than asking an LLM to calculate or guess it.

### 4.2 Fixed Business Rules

Use ordinary conditional logic or a rules engine for deterministic rules.

**HR example:** Expenses above $500 require manager approval.

### 4.3 Simple Keyword Search

Use conventional search when matching titles or keywords is sufficient.

**HR example:** An employee searches for a document titled "Travel Policy."

### 4.4 Fully Explainable or Auditable Decisions

Avoid relying on an LLM as the decision-maker when every decision must be fully explainable and auditable.

**HR example:** Legal eligibility or consequential employment decisions should follow approved policies and accountable human processes.

### 4.5 Low Volume

If the volume is small and a human can complete the task more cheaply, automation may not be worthwhile.

**HR example:** A few unusual employee requests each month may be easier to handle manually.

### 4.6 No Grounding or Evaluation Data

Do not deploy a model-driven workflow when there is no trustworthy source material or practical way to evaluate its output.

**HR example:** An HR chatbot should not answer policy questions using undocumented assumptions about company rules.

---

## 5. Human-in-the-Loop (HITL) Decision Matrix

The level of human involvement should depend on both the impact of an incorrect result and the model's confidence.

| Impact | Model confidence | Recommended action | HR example |
|---|---|---|---|
| Low | High | Automate | Automatically tag a routine HR FAQ. |
| Low | Low | Suggest; human accepts or corrects | Suggest whether an uploaded document is an FAQ or guide. |
| High | High | Human approval before action | Review a compensation-related answer before sharing it. |
| High | Low | Abstain and escalate | Escalate an uncertain termination or legal-policy question to HR. |

### Current Bot's Approval Policy

The current bot provides suggested answers with supporting sources.

A human must verify answers involving:
- Money and compensation
- Legal matters
- Termination or other consequential employment topics

The bot should not independently execute consequential actions based only on model confidence.

---

## 6. Structured Outputs and Validation

When a workflow requires structured data, do not depend on free-form text and regular expressions to extract the result.

Use structured output with a defined schema.

For the current Ollama implementation:
- Use `/api/chat`.
- Supply the JSON schema through the `format` parameter.
- Set temperature to `0` for predictable classification.
- Validate the returned JSON using Pydantic.

Example classification fields:

- `department`: `HR`, `IT`, `Finance`, `Legal`, or `unknown`
- `doc_type`: `policy`, `faq`, `guide`, or `unknown`

Pydantic validation is still necessary because schema-constrained model output can contain unexpected or unsuitable values.

---

## 7. Document Classifier Design Decisions

The classifier will categorise uploaded documents using two fields:

**Department**
- HR
- IT
- Finance
- Legal
- unknown

**Document type**
- policy
- faq
- guide
- unknown

### Metadata Precedence

Use this precedence order:

1. User-provided metadata
2. Classifier-generated metadata
3. `unknown`

Explicit user choices must never be overwritten by model predictions.

### Classification Input

Use approximately the first 2,000 characters of document text.

This keeps classification lightweight while providing the model with the title and initial document context.

### Failure Behaviour

If Ollama fails or returns invalid output:
- Log the classification failure.
- Assign `unknown` to both fields.
- Continue the upload workflow.
- Do not fail document ingestion solely because classification failed.

---

## 8. Evaluation

Evaluate the classifier against the nine existing corpus documents.

Use `data/doc_metadata.json` as the expected metadata for evaluation.

Measure:

- Department accuracy
- Document-type accuracy

Report the result as correct predictions out of nine documents.

Do not change expected labels just to improve the score. Record the actual results and use them to decide whether the classifier needs improvement.

Potential improvements if accuracy is low:
- Add few-shot examples.
- Increase the amount of document text supplied.
- Add human confirmation for uncertain predictions.

---

## 9. Key Design Principle

The right solution is not always an LLM.

Use traditional software for deterministic operations, AI for language-heavy tasks, and human approval when the impact of an incorrect result is high.