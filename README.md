# AI Powered Banking Support & Fraud Triage Assistant

An end-to-end AI-powered banking customer support and fraud triage application built with **Streamlit**, **Groq LLMs** (`openai/gpt-oss-120b` and `openai/gpt-oss-20b`), and **FAISS** Retrieval-Augmented Generation (RAG). The system automates first-line ticket classification, risk scoring, policy grounding, and agent action recommendations through predictable, schema-enforced JSON outputs.

**Live Application:** [Banking Support & Fraud Triage Assistant](https://aipoweredbankingsupport-paxtr8zarzvwr7ysy5nga4.streamlit.app/)

---

## Project Objective

Banking support operations handle high volumes of customer inquiries ranging from routine KYC and loan eligibility questions to time-critical unauthorized transaction and UPI dispute alerts. Manual triage introduces bottlenecks, inconsistent escalation decisions, and policy lookup delays.

The primary objectives of this project are to:
1. **Automate Support Ticket Triage:** Accurately classify customer intent, sentiment, and fraud/operational risk (`High`, `Medium`, `Low`) in real time.
2. **Ground Responses in Bank Policy:** Eliminate LLM hallucinations on regulatory and operational rules by retrieving verified internal SOPs and Q&A records prior to reasoning.
3. **Standardize Downstream Integration:** Enforce strict, predictable JSON outputs so triage signals can directly drive CRM routing, alerting workflows, and agent dashboards.
4. **Ensure Production Security & Usability:** Provide a clean, high-contrast operational interface while keeping API credentials strictly isolated from client-side UI and version control.

---

## Technical Approach & Architecture

The application combines dense semantic retrieval with low-latency structured LLM inference in a self-contained Streamlit pipeline:

### 1. Knowledge Indexing & Dense Retrieval (FAISS + SentenceTransformers)
- Banking SOPs, KYC guidelines, loan eligibility criteria, UPI refund timelines, and fraud escalation protocols are segmented into structured text chunks with metadata (`doc_id`, `category`, `policy_ref`, and `source`).
- Dense vector embeddings are generated via `SentenceTransformers` and indexed in **FAISS** (`rag_index/banking_rag.index` paired with `rag_index/rag_chunks.json`).
- At query time, the incoming customer message is embedded and matched against the FAISS index to retrieve the top-$k$ most relevant policy chunks along with cosine/inner-product similarity scores.

### 2. Structured Triage Reasoning (Groq LLM Engine)
- Retrieved policy chunks and the customer query are passed to `GroqBankingTriage` (`groq_triage.py`), which invokes Groq's inference API (`openai/gpt-oss-120b` or `openai/gpt-oss-20b`) with low temperature (`0.1`) and JSON output constraints.
- The model synthesizes the policy context to produce a deterministic JSON payload containing:
  - `intent`: Categorized banking domain (e.g., `KYC_update_issue`, `unauthorized_transaction`, `loan_eligibility`, `upi_dispute`).
  - `risk_level`: Severity assessment (`High`, `Medium`, `Low`) prioritizing financial loss, account lockouts, and fraud indicators.
  - `sentiment`: Customer emotional state (`Frustrated`, `Urgent`, `Neutral`, `Inquisitive`).
  - `routing_reason`: Concise justification explaining why the ticket received its risk level and queue assignment.
  - `grounded_summary`: Policy-backed explanation directly referencing retrieved SOP clauses.
  - `policy_references`: Explicit list of cited policy IDs.
  - `recommended_actions`: Step-by-step resolution checklist for the support or fraud analyst.

### 3. Caching & Multi-Environment Execution
- `@st.cache_resource` loads the FAISS index and `SentenceTransformer` embedding model once per server session, keeping subsequent triage requests fast.
- Credential resolution checks `st.secrets["GROQ_API_KEY"]` first (for Streamlit Community Cloud) and falls back to `os.environ["GROQ_API_KEY"]` (for local development), ensuring zero credential exposure in the UI or Git history.

---

## Key Features

- **Signal & Risk KPI Cards:** Displays predicted intent, color-coded risk level badges, and customer sentiment at a glance.
- **Policy-Grounded Guidance & Action Checklist:** Side-by-side panels presenting the SOP-grounded summary, cited policy references, and concrete agent next steps.
- **Evidence Transparency Table:** Shows rank, document ID, category, policy reference, similarity score, and expandable raw chunk text for full auditability.
- **Session Triage Log & CSV Export:** Tracks every triaged ticket during the session and allows one-click CSV download for reporting or quality review.
- **Built-in Sample Scenarios:** Includes realistic KYC, unauthorized transaction, personal loan CIBIL, and failed UPI debit queries for rapid testing.

---

## Tech Stack

- **Frontend & Hosting:** Streamlit, Streamlit Community Cloud
- **LLM Inference:** Groq Python SDK (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`)
- **Vector Search & Embeddings:** FAISS (`faiss-cpu`), SentenceTransformers, PyTorch
- **Data Manipulation:** Python, Pandas, NumPy

---

## Repository Structure

```text
AI_powered_banking_support/
├── streamlit_app.py                        # Custom-styled Streamlit dashboard, caching, and session log
├── groq_triage.py                          # FAISS semantic retriever + Groq structured JSON triage engine
├── requirements.txt                        # Python dependencies for local and cloud environments
├── .gitignore                              # Excludes secrets, virtual environments, and cache files
├── models/
│   ├── intent_category_clf.joblib/         # Intent classification model artifacts
│   ├── risk_level_clf.joblib/              # Fraud / operational risk scoring model artifacts
│   └── external_sentiment_6class.joblib/   # Sentence embedding model artifacts
└── rag_index/
    ├── banking_rag.index                   # Pre-built FAISS vector index
    └── rag_chunks.json                     # Chunked banking policy and Q&A knowledge base with metadata
