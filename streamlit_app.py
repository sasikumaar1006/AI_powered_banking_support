from datetime import datetime
import os
from pathlib import Path
import pandas as pd
import streamlit as st
from groq_triage import GroqBankingTriage

APP_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="Banking Support & Fraud Triage",
    page_icon="🏦",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background-color: #f4f7fb;
      }

      /* Full-width dark blue title banner with off-white typography */
      .title-banner {
        background-color: #0d3b66;
        padding: 1.35rem 1.5rem;
        border-radius: 10px;
        text-align: center;
        margin-bottom: 1.5rem;
        box-shadow: 0 3px 8px rgba(13, 59, 102, 0.16);
      }
      .main-title {
        color: #f4f7fb;
        font-size: 2.05rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: 0.01em;
      }
      .sub-caption {
        color: #dce6f2;
        font-size: 0.98rem;
        margin-top: 0.35rem;
        margin-bottom: 0;
      }

      /* Sidebar styling */
      section[data-testid="stSidebar"] {
        background-color: #eaf0f8;
        border-right: 1px solid #d0dcea;
      }
      .sidebar-header-box {
        background-color: #0d3b66;
        color: #f4f7fb;
        padding: 0.65rem 0.9rem;
        border-radius: 8px;
        font-size: 1.05rem;
        font-weight: 700;
        text-align: center;
        letter-spacing: 0.03em;
        margin-bottom: 1rem;
      }
      .sidebar-section-label {
        color: #0d3b66;
        font-size: 0.82rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-top: 0.85rem;
        margin-bottom: 0.35rem;
        border-bottom: 1px solid #c5d4e6;
        padding-bottom: 0.2rem;
      }
      section[data-testid="stSidebar"] label p {
        color: #0d3b66 !important;
        font-weight: 600 !important;
        font-size: 0.92rem !important;
      }
      section[data-testid="stSidebar"] .stMarkdown p {
        color: #1f354d;
        font-size: 0.88rem;
        line-height: 1.45;
      }

      /* Bold main input labels (Customer Query & Sample Query) */
      div[data-testid="stTextArea"] label p,
      div[data-testid="stSelectbox"] label p {
        color: #0d3b66 !important;
        font-weight: 700 !important;
        font-size: 1.02rem !important;
      }

      /* Slightly larger text inside Customer Support Query textarea & Quick Sample Queries box */
      div[data-testid="stTextArea"] textarea {
        font-size: 1.06rem !important;
        line-height: 1.5 !important;
        color: #102a43 !important;
      }
      div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        font-size: 1.04rem !important;
        color: #102a43 !important;
      }

      /* Section headers & cards */
      .section-header {
        background-color: #0d3b66;
        color: #f4f7fb;
        padding: 0.45rem 0.85rem;
        border-radius: 6px;
        font-weight: 600;
        font-size: 1.02rem;
        margin-top: 1rem;
        margin-bottom: 0.65rem;
      }
      .kpi-card {
        background-color: #ffffff;
        border-left: 5px solid #0d3b66;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(13, 59, 102, 0.08);
      }
      .kpi-label {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #5c6f82;
        font-weight: 600;
      }
      .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0d3b66;
        margin-top: 0.15rem;
      }
      .panel-box {
        background-color: #ffffff;
        border: 1px solid #dce5f0;
        border-radius: 8px;
        padding: 1rem 1.15rem;
        box-shadow: 0 1px 2px rgba(13, 59, 102, 0.05);
      }
      thead tr th {
        background-color: #0d3b66 !important;
        color: #f4f7fb !important;
        font-weight: 700 !important;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="title-banner">
      <div class="main-title">Banking Support &amp; Fraud Triage Assistant</div>
      <div class="sub-caption">Structured NLP Routing &amp; Policy-Grounded FAISS Retrieval</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def has_groq_key() -> bool:
  try:
    if "GROQ_API_KEY" in st.secrets and str(st.secrets["GROQ_API_KEY"]).strip():
      os.environ["GROQ_API_KEY"] = str(st.secrets["GROQ_API_KEY"]).strip()
      return True
  except Exception:
    pass
  return bool(os.environ.get("GROQ_API_KEY", "").strip())


if "triage_history" not in st.session_state:
  st.session_state.triage_history = []

if "query_input" not in st.session_state:
  st.session_state.query_input = ""


def sync_sample_to_query() -> None:
  if st.session_state.sample_picker:
    st.session_state.query_input = st.session_state.sample_picker


with st.sidebar:
  st.markdown(
      '<div class="sidebar-header-box">TRIAGE CONFIGURATION</div>',
      unsafe_allow_html=True,
  )

  st.markdown(
      '<div class="sidebar-section-label">1. Directory &amp; Credentials</div>',
      unsafe_allow_html=True,
  )
  project_dir = st.text_input(
      "Project / RAG Directory",
      value=os.environ.get("BANKING_DRIVE_DIR", str(APP_DIR)),
  )

  if has_groq_key():
    st.success("Groq API Key configured in environment/secrets.")
  else:
    st.warning(
        "Groq API Key not detected. Set GROQ_API_KEY in Streamlit Secrets or"
        " environment variables."
    )

  st.markdown(
      '<div class="sidebar-section-label">2. Model &amp; Retrieval</div>',
      unsafe_allow_html=True,
  )
  model_name = st.selectbox(
      "Groq LLM Model",
      options=["openai/gpt-oss-120b", "openai/gpt-oss-20b"],
      index=0,
  )
  top_k = st.slider(
      "Retrieved Policy Chunks (top_k)", min_value=1, max_value=6, value=3
  )

  st.markdown(
      '<div class="sidebar-section-label">3. Index Health</div>',
      unsafe_allow_html=True,
  )
  rag_path = Path(project_dir) / "rag_index"
  if (rag_path / "banking_rag.index").exists() and (
      rag_path / "rag_chunks.json"
  ).exists():
    st.success("FAISS index & chunks verified.")
  else:
    st.error(f"Missing FAISS files in: {rag_path}")


@st.cache_resource(show_spinner="Loading FAISS index & SentenceTransformer...")
def get_triage_engine(base_dir_str: str, model: str) -> GroqBankingTriage:
  return GroqBankingTriage(base_dir=Path(base_dir_str), model=model)


def risk_badge_color(risk: str) -> str:
  r = risk.strip().lower()
  if r == "high":
    return "#b42318"
  if r == "medium":
    return "#b54708"
  return "#067647"


sample_queries = [
    "My Aadhaar KYC update has been pending for 5 days and my account is restricted.",
    "I noticed an unauthorized transaction of ₹15,000 on my account. What should I do?",
    "What is the minimum CIBIL score required for a personal loan?",
    "My UPI payment failed and amount was debited. When will I get a refund?",
]

# One-by-one vertical layout: Customer Support Query first, Quick Sample Queries second
query_text = st.text_area(
    "**Customer Support Query**",
    key="query_input",
    height=95,
    placeholder="Enter a customer banking or fraud triage query...",
)

st.selectbox(
    "**Quick Sample Queries**",
    options=[""] + sample_queries,
    key="sample_picker",
    on_change=sync_sample_to_query,
)

run_clicked = st.button(
    "Run Triage Analysis", type="primary", use_container_width=True
)

if run_clicked:
  if not query_text.strip():
    st.warning("Please enter a customer query before running triage.")
    st.stop()
  if not has_groq_key():
    st.error(
        "GROQ_API_KEY is missing. Configure it in Streamlit Secrets or your"
        " environment variables."
    )
    st.stop()

  try:
    engine = get_triage_engine(project_dir, model_name)
    with st.spinner("Retrieving banking policies & running structured triage..."):
      result = engine.triage(query_text.strip(), top_k=top_k)
  except Exception as exc:
    st.error(f"Triage execution failed: {exc}")
    st.stop()

  st.session_state.triage_history.insert(
      0,
      {
          "Timestamp": datetime.now().strftime("%H:%M:%S"),
          "Query": query_text.strip(),
          "Intent": result.get("intent", ""),
          "Risk Level": result.get("risk_level", ""),
          "Sentiment": result.get("sentiment", ""),
          "Policy Refs": ", ".join(result.get("policy_references", [])),
      },
  )

  st.markdown(
      '<div class="section-header">Triage Classification Signals</div>',
      unsafe_allow_html=True,
  )
  k1, k2, k3 = st.columns(3)
  with k1:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Predicted Intent</div>
          <div class="kpi-value">{result.get("intent", "N/A")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
  with k2:
    risk_val = result.get("risk_level", "N/A")
    r_color = risk_badge_color(risk_val)
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color: {r_color};">
          <div class="kpi-label">Risk Level</div>
          <div class="kpi-value" style="color: {r_color};">{risk_val}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
  with k3:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Customer Sentiment</div>
          <div class="kpi-value">{result.get("sentiment", "N/A")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

  st.markdown("")
  st.info(f"**Routing Rationale:** {result.get('routing_reason', '')}")

  col_left, col_right = st.columns([1.35, 1])
  with col_left:
    st.markdown(
        '<div class="section-header">Policy-Grounded Summary</div>',
        unsafe_allow_html=True,
    )
    refs = result.get("policy_references", [])
    ref_line = (
        "<p style='margin-top:0.65rem;color:#0d3b66;font-size:0.88rem;'>"
        f"<b>Policy References:</b> {', '.join(refs)}</p>"
        if refs
        else ""
    )
    st.markdown(
        f'<div class="panel-box">{result.get("grounded_summary", "")}{ref_line}</div>',
        unsafe_allow_html=True,
    )

  with col_right:
    st.markdown(
        '<div class="section-header">Recommended Agent Actions</div>',
        unsafe_allow_html=True,
    )
    actions = result.get("recommended_actions", [])
    if actions:
      items_html = "".join(
          f"<li style='margin-bottom:0.35rem;'>{a}</li>" for a in actions
      )
      st.markdown(
          f'<div class="panel-box"><ul style="margin:0;padding-left:1.2rem;">{items_html}</ul></div>',
          unsafe_allow_html=True,
      )
    else:
      st.markdown(
          '<div class="panel-box">No specific actions returned.</div>',
          unsafe_allow_html=True,
      )

  st.markdown(
      '<div class="section-header">Retrieved Policy &amp; Q&amp;A Evidence</div>',
      unsafe_allow_html=True,
  )
  chunks = result.get("retrieved_chunks", [])
  if chunks:
    table_rows = [
        {
            "Rank": i,
            "Doc ID": ch.get("doc_id", ""),
            "Category": ch.get("category", ""),
            "Policy Ref": ch.get("policy_ref") or "—",
            "Similarity": ch.get("score", 0.0),
            "Source": ch.get("source", ""),
        }
        for i, ch in enumerate(chunks, start=1)
    ]
    st.dataframe(
        pd.DataFrame(table_rows), use_container_width=True, hide_index=True
    )

    for i, ch in enumerate(chunks, start=1):
      with st.expander(
          f"View Full Chunk {i}: {ch.get('doc_id')} ({ch.get('category')})",
          expanded=(i == 1),
      ):
        st.code(ch.get("text", ""), language="text")

if st.session_state.triage_history:
  st.markdown(
      '<div class="section-header">Session Triage Log</div>',
      unsafe_allow_html=True,
  )
  hist_df = pd.DataFrame(st.session_state.triage_history)
  st.dataframe(hist_df, use_container_width=True, hide_index=True)
  st.download_button(
      "Download Triage Log (CSV)",
      data=hist_df.to_csv(index=False).encode("utf-8"),
      file_name="banking_triage_log.csv",
      mime="text/csv",
  )
