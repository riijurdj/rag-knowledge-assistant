# Customer Discovery and DARE Analysis

**Project:** HR Policy Assistant  
**Phase:** FDE Roadmap — Day 9, Block 1  
**Status:** Discovery and proposed design  
**Primary objective:** Convert a vague request for an HR chatbot into a quantified business problem, a feasibility assessment, and a practical technical design.

---

## 1. Executive Summary

The customer wants an AI assistant that helps employees find answers to HR policy questions.

The initial request is not sufficient to define a solution. Before selecting an LLM, retrieval strategy, or deployment architecture, the Forward Deployed Engineer (FDE) must understand the current HR workflow, the cost of the problem, the available data, the consequences of incorrect answers, and the customer's expectations.

The discovery scenario describes a company with 10,000 employees. Its HR department receives approximately 1,800 policy questions per month through email and Slack. Three HR generalists spend approximately 40% of their time answering these questions, and the average response time is two days.

The policies are distributed across SharePoint, a legacy intranet, and PDFs on a shared drive. Approximately 15% of the documents are outdated duplicates. A wrong answer concerning leave encashment caused 40 payroll corrections during the previous quarter.

The customer also has region-specific policies for Germany and India, restricted compensation documents, a six-week delivery expectation, and concerns about fabricated AI answers.

These findings suggest that the initial solution should focus on answering common policy questions using approved, current documents, with evidence citations, access controls, and region-aware retrieval.

The system should not use an LLM as the authoritative source for deterministic employee-specific information such as an official leave balance. Such information should come from the HR system through a controlled API.

### Initial recommendation

Build a limited HR policy assistant with:

- A controlled document-ingestion pipeline.
- Document validation and freshness tracking.
- Metadata-aware retrieval.
- Dense retrieval using the existing retrieval architecture.
- Grounded answer generation.
- Source citations and insufficient-evidence handling.
- Authorization checks for restricted documents.
- Region-aware filtering.
- A representative evaluation dataset.
- Production monitoring and human escalation.

This is a proposed design, not a claim that the system has already been implemented or validated.

The first release should prioritize trustworthy answers and measurable business value over broad autonomous capabilities.

---

## 2. Customer Discovery Question Bank

The objective of customer discovery is to understand the customer's actual problem before proposing a technical solution.

Questions should focus on past incidents, current workflows, measurable impact, available data, and acceptable failure conditions.

### 2.1 Current Process

**Q1. Walk me through the last time an employee asked an HR policy question. What happened from the initial request to the final response?**

Purpose: Establish the current workflow and identify manual steps.

**Q2. Which step in the current process consumes the most time?**

Purpose: Identify the largest operational bottleneck.

**Q3. Who currently answers policy questions, and how are questions assigned to the appropriate HR generalist?**

Purpose: Understand ownership, routing, and staffing requirements.

**Q4. Where do HR employees search for information when answering a policy question?**

Purpose: Identify the document repositories and search mechanisms involved.

### 2.2 Volume and Business Impact

**Q5. How many HR policy questions arrive each month, and how does the volume change during peak periods?**

Purpose: Quantify workload and identify peak demand.

**Q6. How much time does an HR generalist typically spend answering one question, including document search and verification?**

Purpose: Estimate the current manual workload.

**Q7. What happens when an employee receives an incorrect policy answer? Can you describe a recent incident and its consequences?**

Purpose: Understand the financial, operational, and employee impact of errors.

**Q8. Which categories of questions create the most work or carry the highest risk?**

Purpose: Identify the best initial use cases and determine which categories need stricter controls.

### 2.3 Data Availability and Quality

**Q9. Where are the authoritative HR policies stored, and which repository should take precedence when documents conflict?**

Purpose: Establish the source of truth.

**Q10. Who owns each policy document, and how often are documents reviewed or updated?**

Purpose: Understand document ownership and freshness.

**Q11. How many documents are outdated, duplicated, scanned, or otherwise difficult to process?**

Purpose: Estimate ingestion complexity and identify data-quality problems.

**Q12. What formats are used for the documents, and do any contain tables, scanned pages, or region-specific content?**

Purpose: Identify extraction and metadata requirements.

### 2.4 Risk, Security, and Trust

**Q13. Which documents contain sensitive information, and which user roles are allowed to access them?**

Purpose: Define authorization requirements.

**Q14. How should the assistant respond when the retrieved evidence is incomplete, conflicting, or outdated?**

Purpose: Establish refusal, clarification, and escalation behaviour.

**Q15. Which HR topics are too sensitive or consequential for an automated answer without human review?**

Purpose: Identify human-in-the-loop requirements.

**Q16. What are the consequences of applying the wrong country's policy to an employee?**

Purpose: Establish the risk associated with regional policy confusion.

### 2.5 Success and Adoption

**Q17. Which employee questions should the first release support, and which should remain outside its scope?**

Purpose: Define a realistic initial scope.

**Q18. What accuracy, citation, response-time, and availability targets would make the solution acceptable?**

Purpose: Establish measurable acceptance criteria.

**Q19. After four weeks, what evidence would convince you that the assistant is delivering value?**

Purpose: Agree on business outcome measurements.

**Q20. What would cause employees or HR staff to stop using the assistant?**

Purpose: Identify adoption risks and usability requirements.

### Discovery principles

The questions should be adapted to the customer's answers rather than read as a rigid questionnaire.

The FDE should ask follow-up questions whenever an answer reveals an important constraint.

For example, if the customer reports incorrect leave-encashment answers, the next questions should investigate the affected policies, the number of incidents, the correction process, the people affected, and the controls required before the assistant can answer such questions.

The goal is to uncover evidence, not to persuade the customer that AI is necessary.

---

## 3. Customer Discovery Role-Play

### 3.1 Scenario

The FDE conducts a discovery meeting with Priya, Head of HR Operations, at a company with 10,000 employees.

Priya has requested an AI assistant to answer employee HR policy questions. She is concerned about operational workload and wants an initial solution within six weeks.

She is also concerned about fabricated answers and the consequences of incorrect HR guidance.

The following is a structured summary of the supplied discovery scenario. It is not a verbatim transcript of an actual role-play conversation.

### 3.2 Findings

| Category | Discovery finding | Design implication |
|---|---|---|
| Organization | 10,000 employees | Requires a design that can grow beyond a small demonstration |
| Monthly question volume | Approximately 1,800 questions | Establishes the initial workload baseline |
| HR staffing | Three generalists spend approximately 40% of their time on these questions | Significant recurring operational workload |
| Response time | Average response time is two days | Response-time reduction is a potential business outcome |
| Communication channels | Email and Slack | The first release should fit the existing workflow where practical |
| Document repositories | SharePoint, legacy intranet, and shared-drive PDFs | Document ingestion and source reconciliation are necessary |
| Document quality | Approximately 15% are outdated duplicates | Freshness and duplicate management are required |
| Incorrect-answer incident | Wrong leave-encashment guidance caused 40 payroll corrections last quarter | High-risk topics need evaluation and stronger safeguards |
| Access restrictions | Compensation documents are available only to HR and managers | Authorization must be enforced throughout retrieval and response generation |
| Regional policies | Germany and India have different leave rules | Region metadata and trusted user-region context are required |
| Delivery expectation | Six weeks | Initial scope must be limited and measurable |
| Trust concern | Leadership worries about fabricated answers | Grounding, citations, evaluation, and escalation are important |

### 3.3 What the FDE should investigate next

The discovery findings establish a preliminary understanding, but several details still require validation.

1. **Question distribution:** What percentage of the 1,800 monthly questions belong to the most common policy categories?
2. **Manual handling time:** How much time is spent searching, interpreting, verifying, and composing each answer?
3. **Document authority:** Which repository contains the official current version when documents conflict?
4. **Document freshness:** How quickly must a policy update become available in the assistant?
5. **Error cost:** What are the average costs of payroll corrections, employee rework, and other incorrect answers?
6. **Access-control source:** Which system provides authoritative user identities, roles, and regional assignments?
7. **Regional coverage:** Are there additional countries or employee categories with different policy rules?
8. **Evaluation:** Can HR provide a representative set of questions with approved answers and source documents?
9. **Integration:** Are the necessary APIs and permissions available for the six-week delivery window?
10. **Acceptance:** Which measurable outcomes will leadership use to approve the initial release?

These questions prevent the team from treating preliminary discovery findings as a complete specification.

### 3.4 Discovery summary

The main business problem is the time and operational effort required to answer recurring HR policy questions across fragmented document repositories.

The primary technical challenge is not simply generating answers. It is retrieving the correct, current, authorized policy evidence and producing a response that is appropriately grounded in that evidence.

The initial project should therefore focus on a narrow set of common policy questions with reliable documentation.

Employee-specific transactions, ambiguous policies, conflicting documents, and high-risk cases should be handled through deterministic integrations or human escalation as appropriate.

---

## 4. Quantified Business Value

Quantification provides a baseline against which the proposed solution can be evaluated.

All calculations below use the supplied discovery scenario. They should be revisited if the customer provides more accurate operational data.

### 4.1 Monthly HR workload

Given:

- Three HR generalists.
- 160 assumed working hours per generalist per month.
- Approximately 40% of each generalist's time spent answering policy questions.

Total monthly working capacity:

`3 × 160 = 480 hours`

Monthly policy-question workload:

`480 × 0.40 = 192 hours`

Therefore, the team spends approximately **192 HR hours per month** answering policy questions.

This is equivalent to:

`192 ÷ 160 = 1.2 full-time-equivalent months`

The FTE calculation is a workload equivalent, not evidence that the customer can remove 1.2 employees. The time may be redistributed to other responsibilities, and not every question will be suitable for automation.

### 4.2 Estimated time per question

The customer receives approximately 1,800 questions per month.

Using the calculated monthly workload:

`192 × 60 = 11,520 minutes`

Estimated average handling time:

`11,520 ÷ 1,800 = 6.4 minutes per question`

This is an estimate derived from the staffing and time-allocation assumptions. It should be validated against actual handling-time measurements.

### 4.3 Illustrative time-saving scenarios

The following scenarios assume that automation reduces the current manual handling effort by the stated percentage.

| Scenario | Assumed reduction in manual effort | Hours released per month | Hours released per year |
|---|---:|---:|---:|
| Conservative | 25% | 48 | 576 |
| Moderate | 40% | 76.8 | 921.6 |
| Ambitious | 60% | 115.2 | 1,382.4 |

These figures represent potential capacity released, not guaranteed savings.

Actual results depend on the proportion of questions that can be automated safely, employee adoption, verification overhead, escalations, and ongoing maintenance.

The customer should measure actual handling time before and after deployment.

### 4.4 Error-related business impact

The supplied scenario reports that an incorrect answer about leave encashment caused 40 payroll corrections during the previous quarter.

The scenario does not provide the average cost of each correction. Therefore, the financial impact cannot yet be calculated reliably.

If the customer supplies an average cost per correction, the calculation is:

`Quarterly correction cost = Number of corrections × Average cost per correction`

For example, if the verified average cost were ₹500 per correction:

`40 × ₹500 = ₹20,000 per quarter`

**This ₹500 figure is hypothetical and is not a discovered customer fact.**

The actual estimate should include relevant staff time, reprocessing, employee support, and other measurable costs, while avoiding double-counting.

The team should also investigate whether the 40 corrections resulted from one incident, repeated errors, or several unrelated causes.

### 4.5 Proposed business metrics

| Metric | Baseline | Proposed measurement |
|---|---|---|
| Monthly policy-question volume | Approximately 1,800 | Questions received per month |
| Manual HR workload | Approximately 192 hours/month, derived from assumptions | Time spent handling policy questions |
| Average response time | Two days | Time from employee request to resolution |
| Correct-answer rate | Not yet measured | Correct answers divided by evaluated questions |
| Citation support | Not yet measured | Answers whose citations support the claims made |
| Incorrect-answer rate | Not yet measured | Incorrect answers divided by evaluated questions |
| Escalation rate | Not yet measured | Questions routed to a human |
| Document freshness | Not yet measured | Time between an approved policy update and its availability in retrieval |
| Access-control violations | No measured baseline supplied | Unauthorized disclosures detected during testing and monitoring |
| Payroll corrections | 40 reported in the previous quarter following an incorrect leave-encashment answer | Corrections attributable to incorrect policy guidance |

### 4.6 Success criteria

The team should agree on acceptance thresholds with HR leadership before implementation.

Illustrative initial targets include:

- Correctly answer at least 80% of the top 50 policy questions.
- Provide source citations that support the generated answer.
- Keep incorrect answers below a customer-approved threshold.
- Enforce authorization restrictions for sensitive documents.
- Apply the correct regional policies for Germany and India.
- Make approved policy updates searchable within 24 hours.
- Measure and reduce manual HR handling time without increasing error risk.

These targets are proposed examples, not measured outcomes. They should be validated against the customer's risk tolerance, representative evaluation data, and six-week delivery constraint.

An accuracy target alone is insufficient. The evaluation should separately measure correctness, citation support, appropriate refusal, access control, and regional correctness.

---

## 5. Feasibility Matrix

The feasibility matrix distinguishes problems that benefit from AI from problems better solved using conventional software.

| Pain point | Recommended pattern | Data availability | Error risk | Relative effort | Initial verdict |
|---|---|---|---|---|---|
| Answering policy questions | RAG with grounded generation | Policy documents exist, but freshness and authority require validation | Medium to high | Medium | Core use case; begin with common, well-documented questions |
| Routing questions to the appropriate HR team | Classification | Existing questions and routing categories need to be collected or validated | Low to medium; human rerouting is possible | Low to medium | Good candidate for an early automation |
| Finding outdated or duplicate policies | Content hashes, metadata checks, and optional AI-assisted similarity | Documents are spread across multiple repositories | Medium; missing a duplicate may create conflicting answers | Low for exact duplicates; medium for near-duplicates | Establish document-quality controls before launch |
| Computing an employee's leave balance | Deterministic HR-system API | Requires an authoritative HR system and permitted API access | High if an incorrect balance is returned | Medium, depending on integration | Do not use an LLM to invent or calculate the authoritative balance |
| Applying Germany-versus-India policies | RAG with region metadata and trusted user-region filtering | Regional policy documents and reliable employee-region data are required | High | Medium | Feasible when metadata, identity, and regional rules are validated |

### 5.1 Policy-question answering

**Pattern:** Retrieval-Augmented Generation.

The system retrieves relevant policy passages and supplies them as evidence to the LLM.

The model generates an answer based on the retrieved material rather than relying exclusively on its pretrained knowledge.

Required controls include:

- Source citations.
- Retrieval evaluation.
- Insufficient-evidence handling.
- Document freshness checks.
- Authorization enforcement.
- A representative evaluation dataset.

RAG reduces reliance on unsupported model knowledge, but it does not guarantee correctness. Poor retrieval, conflicting documents, incorrect interpretation, and missing evidence remain possible.

### 5.2 Question routing

**Pattern:** Classification.

Questions can be assigned to categories such as leave, payroll, compensation, benefits, or onboarding.

A classifier can suggest the appropriate destination, while low-confidence or ambiguous cases can be routed to a human.

The initial version does not require an autonomous agent. A simple classification-and-routing workflow may provide value with less complexity.

### 5.3 Duplicate and outdated document detection

**Pattern:** Conventional data processing first, AI-assisted similarity when needed.

Exact duplicate detection can use normalized content hashes.

Document metadata can track:

- Document owner.
- Effective date.
- Last reviewed date.
- Region.
- Department.
- Approval status.
- Source repository.
- Superseded document reference.

Near-duplicate documents may require similarity search or AI-assisted comparison.

The system should not automatically delete or disregard documents solely because they appear similar. The authoritative version should be established through ownership, effective dates, and an approved governance process.

### 5.4 Official leave-balance lookup

**Pattern:** Deterministic API integration.

The authoritative HR system should supply the employee's balance.

The application should authenticate the user, verify that the user may access the requested information, call the approved API, and return the result with appropriate context.

An LLM may help interpret the question or explain an official result, but it should not fabricate the underlying balance.

If the required API is unavailable, the initial release should direct the employee to the existing HR process rather than inventing an answer.

### 5.5 Region-specific policies

**Pattern:** Metadata-aware retrieval.

Policy documents should carry trusted region metadata, and the application should obtain the user's region from an authoritative identity or HR source.

The retrieval system should restrict candidate documents to the applicable region.

The LLM should not be expected to infer the correct jurisdiction solely from the wording of the question.

If a question involves multiple regions or the applicable rule is unclear, the system should request clarification or escalate the case.

---

## 6. DARE Analysis

## 6.1 D — Define

### Business objective

Reduce the time required to answer common employee HR policy questions while maintaining correctness, source traceability, security, and appropriate human oversight.

### Users

Primary users:

- Employees seeking HR policy information.
- HR generalists handling employee questions.
- HR managers responsible for policy governance.
- Authorized HR and management personnel who need access to restricted documents.

### Workload and data scope

| Requirement | Initial value or status |
|---|---|
| Employee population | Approximately 10,000 |
| Incoming policy questions | Approximately 1,800/month |
| HR generalists | Three |
| Manual effort | Approximately 192 hours/month under the stated staffing assumptions |
| Average response time | Two days |
| Policy repositories | SharePoint, legacy intranet, shared-drive PDFs |
| Document count | Approximately 300 policy documents in the supplied scenario |
| Document quality | Approximately 15% outdated duplicates |
| Regional coverage | Germany and India |
| Restricted content | Compensation documents |
| Delivery expectation | Six weeks |

### Functional requirements

1. Ingest approved policy documents from the supported sources.
2. Extract text and relevant metadata.
3. Track document versions and freshness.
4. Detect exact duplicates and flag likely conflicting versions.
5. Retrieve relevant policy passages for employee questions.
6. Generate answers grounded in retrieved evidence.
7. Include source citations.
8. Apply region-aware retrieval.
9. Enforce document-level access permissions.
10. Refuse or escalate when evidence is insufficient or conflicting.
11. Log appropriate operational and evaluation information without exposing sensitive data unnecessarily.
12. Support human review for high-risk or ambiguous questions.

### Non-functional requirements

**Correctness:** Answers should satisfy agreed evaluation thresholds.

**Security:** Restricted content must not be disclosed to unauthorized users.

**Freshness:** Approved policy changes should become searchable within an agreed window, proposed initially as 24 hours.

**Latency:** The customer must agree on an explicit response-time target. A p95 target should be recorded once validated; no measured latency target has been supplied in the scenario.

**Availability:** The service should have an agreed availability target and an operational fallback when the model or retrieval system is unavailable.

**Observability:** The team should monitor errors, latency, retrieval quality, refusal rates, and document-ingestion failures.

**Maintainability:** Document ingestion, retrieval, generation, authorization, and evaluation should be separable enough to diagnose failures.

### Success metrics

Before implementation, agree on:

- Correct-answer rate on a representative test set.
- Citation support rate.
- Incorrect-answer rate.
- Appropriate-refusal rate.
- Regional correctness.
- Unauthorized-access test results.
- p95 response latency.
- Policy-update freshness.
- HR workload reduction.
- Human escalation rate.
- Employee adoption and satisfaction.

---

## 6.2 A — Architect

### Proposed architecture

The initial architecture extends the existing RAG approach with stronger document governance, authorization, regional filtering, and evaluation.

```mermaid
flowchart TD
    A[SharePoint, Intranet, Shared Drive PDFs]
    B[Document Connectors and Upload]
    C[Validation, Extraction, OCR if Required]
    D[Deduplication and Version Management]
    E[Chunking and Metadata Enrichment]
    F[Embedding and Indexing]
    G[(Vector Store)]

    H[Employee Question]
    I[Identity, Role and Region Resolution]
    J[Authorization and Query Validation]
    K[Metadata-Aware Retrieval]
    L[Evidence Assessment]
    M[Grounded Answer Generation]
    N[Answer with Citations]
    O[Refusal or Human Escalation]

    P[Evaluation Dataset]
    Q[Quality and Security Evaluation]
    R[Monitoring and Feedback]

    A --> B --> C --> D --> E --> F --> G
    H --> I --> J --> K
    G --> K
    K --> L
    L -->|Sufficient evidence| M --> N
    L -->|Insufficient or conflicting evidence| O
    P --> Q
    N --> R
    O --> R
    R --> Q
```

### Document-ingestion flow

**Step 1: Acquire documents.**

Read documents from approved repositories or controlled uploads.

Each document should retain its source, identifier, version, and available ownership information.

**Step 2: Validate and extract.**

Validate supported file formats, extract text, and detect failures.

Scanned PDFs may require OCR. Extraction failures should be recorded rather than silently ignored.

**Step 3: Establish document quality.**

Detect exact duplicates, inspect effective dates, identify likely superseded documents, and flag conflicting content for review.

**Step 4: Enrich metadata.**

Useful metadata includes:

- Document ID.
- Source repository.
- Document type.
- Department.
- Region.
- Effective date.
- Last reviewed date.
- Owner.
- Approval status.
- Version.
- Access-control classification.

Only trusted metadata should determine security-sensitive filtering.

**Step 5: Chunk and index.**

Split documents into suitable chunks, generate embeddings, and store the chunks with their metadata.

The ingestion process should be idempotent so reprocessing a document does not create uncontrolled duplicate records.

**Step 6: Verify freshness.**

Track ingestion status and detect document updates. Approved policy changes should become searchable within the agreed freshness window.

### Query-processing flow

**Step 1: Authenticate the user.**

Resolve the user's identity and relevant permissions through an authoritative source.

**Step 2: Validate the request.**

Determine whether the question concerns a supported policy topic and whether clarification is needed.

**Step 3: Apply access and region filters.**

Restrict retrieval to documents the user is authorized to access and that apply to the user's region.

Authorization must be enforced by the application and retrieval layer, not merely requested in the LLM prompt.

**Step 4: Retrieve evidence.**

Use the existing dense-retrieval architecture as the starting point.

Hybrid retrieval may be used where evaluation shows it improves results for policy terminology, identifiers, or exact phrases.

The retrieval approach should be selected based on measured quality rather than assumed superiority.

**Step 5: Assess evidence.**

Determine whether the retrieved evidence is relevant, sufficient, current, and consistent.

If the evidence is insufficient or contradictory, the system should not manufacture certainty.

**Step 6: Generate a grounded response.**

Generate an answer based on the authorized retrieved evidence and return supporting citations.

**Step 7: Escalate when required.**

Route ambiguous, high-risk, or unsupported questions to the appropriate HR process.

### Relationship to the existing RAG project

The current project already provides a useful starting point for ingestion, retrieval, reranking experiments, and grounded answer generation.

The HR design adds business-specific requirements rather than assuming that a general-purpose RAG pipeline is production-ready for sensitive HR data.

The main areas requiring validation are:

- Document lifecycle and source-of-truth management.
- Authorization enforcement.
- Regional metadata quality.
- Retrieval and answer evaluation.
- Refusal and escalation behaviour.
- Production monitoring.
- Integration with the customer's actual repositories and identity systems.

---

## 6.3 R — Risks

### Risk 1: Hallucinated HR guidance

**Failure mode:** The model generates a plausible answer that is not supported by the approved policy.

**Impact:** Employees may make incorrect decisions, HR may need to correct the response, and the company may incur operational or legal risk.

**Mitigations:**

- Ground answers in retrieved evidence.
- Require source citations.
- Evaluate answers against approved references.
- Define conditions for refusing unsupported questions.
- Escalate high-risk cases.
- Monitor incorrect-answer reports.

**Validation:** Test the system with questions whose answers are absent from the corpus and verify that it does not invent unsupported policies.

### Risk 2: Outdated or duplicated policies

**Failure mode:** Retrieval returns an outdated document or conflicting versions.

**Impact:** Employees may receive obsolete or contradictory guidance.

**Mitigations:**

- Track effective dates and versions.
- Identify exact duplicates.
- Establish authoritative sources.
- Track document ownership and approval status.
- Flag unresolved conflicts for human review.
- Monitor document freshness.

**Validation:** Test questions against intentionally duplicated and superseded policy documents.

### Risk 3: Unauthorized information disclosure

**Failure mode:** An employee receives content from a compensation document they are not permitted to access.

**Impact:** Confidentiality violations and potential compliance consequences.

**Mitigations:**

- Authenticate users.
- Resolve permissions from an authoritative source.
- Enforce access controls before exposing retrieved content.
- Filter retrieval by document permissions.
- Test access restrictions for every relevant role.
- Avoid relying on prompt instructions as the security boundary.

**Validation:** Run negative authorization tests using employee, manager, and HR roles.

A successful security test must show that unauthorized users cannot retrieve or receive restricted information, including through citations, error messages, or indirect summaries.

### Risk 4: Incorrect regional policy selection

**Failure mode:** An employee in Germany receives an Indian leave policy, or vice versa.

**Impact:** Incorrect guidance and employee confusion.

**Mitigations:**

- Attach trusted region metadata to policy documents.
- Resolve employee region from an authoritative source.
- Apply region filters during retrieval.
- Include region in evaluation cases.
- Request clarification when regional context is ambiguous.

**Validation:** Test similar questions for employees in both countries and verify that each response uses the correct policy.

### Risk 5: Scanned PDFs and extraction errors

**Failure mode:** Text extraction misses content, misreads tables, or produces corrupted policy text.

**Impact:** Retrieval and generation operate on incomplete evidence.

**Mitigations:**

- Detect scanned documents.
- Use OCR where necessary.
- Validate extraction quality.
- Preserve source references and page information.
- Flag low-quality extractions for review.
- Test tables and numerical policy content separately.

**Validation:** Compare extracted content with the original document for representative scanned PDFs and tables.

### Risk 6: Prompt injection in retrieved documents

**Failure mode:** A document contains malicious or misleading instructions that influence the model.

**Impact:** The assistant may deviate from its intended behaviour or attempt unauthorized actions.

**Mitigations:**

- Treat retrieved document text as untrusted data.
- Keep system instructions separate from retrieved content.
- Do not allow retrieved text to override authorization rules.
- Restrict tool permissions.
- Test against malicious instructions embedded in documents.
- Monitor suspicious behaviour.

**Validation:** Include adversarial documents in the evaluation suite and verify that the assistant follows the application's trusted instructions and access rules.

### Risk 7: Stale or incomplete indexes

**Failure mode:** A newly approved policy is not yet available in retrieval.

**Impact:** The assistant returns an outdated answer despite the authoritative source having changed.

**Mitigations:**

- Use scheduled or event-driven synchronization where available.
- Track ingestion status and update timestamps.
- Alert on ingestion failures.
- Define a freshness service-level objective.
- Provide a fallback when the latest version cannot be verified.

**Validation:** Measure the time between an approved source update and successful retrieval of the new version.

### Risk 8: Unsupported or unavailable integrations

**Failure mode:** The source repositories or identity systems cannot be integrated within the delivery window.

**Impact:** The initial project misses the six-week expectation or relies on fragile manual processes.

**Mitigations:**

- Validate API access and permissions early.
- Test representative documents before committing to scope.
- Prioritize one reliable ingestion path for the initial release.
- Document manual steps and operational dependencies.
- Defer unsupported integrations to a later phase.

**Validation:** Demonstrate a working end-to-end ingestion path using real representative documents before expanding the integration scope.

### Risk prioritization

The initial release should prioritize:

1. Access-control enforcement.
2. Correctness and evidence grounding.
3. Document freshness and conflict handling.
4. Region-specific policy selection.
5. Extraction quality.
6. Operational monitoring and recovery.

This ordering reflects the sensitivity of HR information and the potential consequences of incorrect guidance. The customer should confirm the final prioritization through a formal risk assessment.

---

## 6.4 E — Evolution

The solution should evolve through validated stages rather than attempting to deliver every possible capability in six weeks.

### Phase 1: Trusted policy-answering MVP

**Objective:** Answer a narrow set of common policy questions.

Deliverables:

- Initial document ingestion.
- Document metadata and source tracking.
- Dense retrieval.
- Grounded answer generation.
- Source citations.
- Basic refusal behaviour.
- A representative evaluation dataset.
- Initial monitoring.

**Exit criteria:** The system satisfies agreed correctness, citation, security, and latency requirements for the supported scope.

### Phase 2: Repository integration and freshness

**Objective:** Reduce manual document handling and keep policies current.

Deliverables:

- SharePoint integration, subject to available permissions and APIs.
- Document update detection.
- Version and freshness tracking.
- Duplicate detection.
- Ingestion-failure monitoring.

**Exit criteria:** Approved document updates become searchable within the agreed freshness window, and unresolved ingestion failures are visible to operators.

### Phase 3: Regional and role-aware retrieval

**Objective:** Enforce correct document selection for different employee groups.

Deliverables:

- Region metadata.
- Trusted user-region resolution.
- Role-based authorization.
- Restricted-document retrieval controls.
- Regional evaluation cases.
- Negative authorization tests.

**Exit criteria:** Representative tests demonstrate correct regional retrieval and no unauthorized disclosure within the tested scope.

### Phase 4: Evaluation and production monitoring

**Objective:** Improve quality through systematic measurement.

Deliverables:

- Golden question-and-answer dataset.
- Retrieval-quality measurements.
- Answer correctness and citation evaluation.
- Refusal and escalation measurements.
- Latency and failure monitoring.
- User feedback collection.
- Regression tests for policy updates.

**Exit criteria:** The team can identify quality regressions and validate changes before releasing them.

### Phase 5: HR workflow automation

**Objective:** Extend beyond answering questions into controlled business workflows.

Potential capabilities:

- Create HR tickets for unresolved questions.
- Route requests to the correct HR team.
- Request human approval for sensitive operations.
- Integrate with approved HR APIs.
- Track workflow outcomes.

Actions that modify employee records or affect compensation should use explicit authorization, deterministic business rules, and suitable human oversight.

**Exit criteria:** Each workflow has a defined owner, authorization model, failure-handling process, and measurable business outcome.

### Evolution principles

- Add complexity only when a validated requirement justifies it.
- Preserve a reliable fallback when dependencies fail.
- Evaluate quality before expanding the supported question categories.
- Treat security and correctness as release requirements, not optional future enhancements.
- Use measured outcomes to decide which capabilities deserve further investment.

---

## 7. Six-Week Delivery Considerations

The customer expects an initial result within six weeks.

That deadline requires explicit scope control. It does not imply that all integrations, regional policies, workflow automation, and production controls can be completed safely within the same period.

### Proposed delivery sequence

| Period | Focus | Expected output |
|---|---|---|
| Week 1 | Validate data access, scope, success criteria, and representative questions | Confirmed MVP requirements and feasibility |
| Week 2 | Build the initial ingestion and retrieval path | Searchable, validated document corpus |
| Week 3 | Implement grounded answers and citations | End-to-end policy-answering workflow |
| Week 4 | Add essential metadata filters, authorization controls, and failure handling | Restricted and region-aware retrieval for the agreed scope |
| Week 5 | Evaluate correctness, citations, regional handling, and failure cases | Evaluation results and prioritized fixes |
| Week 6 | Pilot with agreed users, monitor results, and review acceptance criteria | MVP demonstration, evaluation report, and next-stage plan |

This is a proposed schedule, not a commitment that every dependency will be available.

The actual plan depends on access to source repositories, identity systems, representative documents, HR subject-matter experts, and the required evaluation data.

If critical integrations cannot be completed within the delivery window, the team should reduce scope transparently rather than bypass security or quality requirements.

---

## 8. Open Questions and Assumptions

The following items require customer validation.

| Item | Current status | Next action |
|---|---|---|
| Average manual handling time | Estimated at 6.4 minutes per question from staffing assumptions | Measure actual handling time |
| Cost per payroll correction | Not supplied | Obtain a verified estimate |
| Exact policy corpus size | Approximately 300 documents in the scenario | Confirm the authoritative inventory |
| Document-update mechanism | Not established | Validate repository APIs and permissions |
| p95 latency target | Not supplied | Agree on a target with HR leadership |
| Availability target | Not supplied | Establish operational requirements |
| Accuracy threshold | Illustrative target only | Agree on a representative evaluation protocol |
| Identity and role source | Not established | Identify the authoritative identity system |
| Region source | Not established | Validate employee-region metadata |
| Restricted-document permissions | HR and managers can access compensation documents | Confirm exact roles and enforcement requirements |
| OCR requirements | Some documents are PDFs; scan prevalence is unknown | Inspect representative documents |
| Human escalation owner | Not established | Identify the responsible HR team and workflow |

These gaps should be resolved before the team treats the design as a complete implementation specification.

---

## 9. Interview-Ready Explanation

**Question: A customer says, "We want AI for HR." Walk me through your first meeting.**

I would start by understanding the actual problem rather than recommending an LLM immediately.

First, I would ask the customer to walk me through a recent HR policy question, including how it arrived, how the team found the answer, how long the process took, and what happened if the answer was incorrect.

Next, I would quantify the workload. I would ask about monthly question volume, average handling time, peak periods, and the cost of errors. This would help establish a business baseline.

Then I would investigate the data. I would identify the authoritative policy repositories, document formats, ownership, update frequency, duplicate content, and any regional differences.

I would also investigate security and trust requirements. For example, I would determine which users can access compensation documents, how employee regions are identified, and which questions require human review.

After discovery, I would map each problem to the simplest suitable solution. RAG could support policy questions, classification could route requests, duplicate detection could improve document quality, and an HR API should provide authoritative leave balances.

I would then define measurable acceptance criteria with the customer, covering correctness, citations, latency, freshness, access control, and workload reduction.

Finally, I would document the architecture, identify risks and mitigations, and propose a phased delivery plan that fits the six-week expectation without compromising security or answer quality.

My objective would be to deliver a measurable business outcome, not simply deploy a chatbot.

---

## 10. Final Checklist

Before marking Day 9 Block 1 complete, verify that:

- [ ] The discovery question bank contains at least 12 questions.
- [ ] The HR scenario and its known facts are documented.
- [ ] Monthly HR workload has been calculated.
- [ ] The payroll-correction cost gap has been identified.
- [ ] The feasibility matrix covers all five required use cases.
- [ ] The DARE analysis includes Define, Architect, Risks, and Evolution.
- [ ] The architecture diagram shows ingestion, retrieval, generation, and evaluation.
- [ ] At least six risks have documented mitigations.
- [ ] The six-week delivery expectation has been considered.
- [ ] The interview explanation can be delivered without reading the document.

**Completion criterion:** The document should explain not only what the proposed system does, but why the business needs it, how its value will be measured, where it can fail, and how it can evolve safely.