import json
import os
from pathlib import Path
from typing import Any

import faiss
from groq import Groq
import numpy as np
from sentence_transformers import SentenceTransformer

DEFAULT_BASE_DIR = Path(
    os.environ.get(
        "BANKING_DRIVE_DIR",
        r"D:\Sasi\GUVI HCL AI-ML\AI_powered_banking_support",
    )
)

TRIAGE_JSON_SCHEMA: dict[str, Any] = {
    "name": "banking_triage_result",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "enum": [
                    "Fraud/Unauthorized",
                    "KYC/Account",
                    "Loan/Credit",
                    "Payment/Dispute",
                ],
            },
            "risk_level": {
                "type": "string",
                "enum": ["High", "Medium", "Low"],
            },
            "sentiment": {
                "type": "string",
                "enum": [
                    "Angry",
                    "Anxious",
                    "Confused",
                    "Frustrated",
                    "Neutral",
                    "Urgent",
                ],
            },
            "routing_reason": {"type": "string"},
            "grounded_summary": {"type": "string"},
            "recommended_actions": {
                "type": "array",
                "items": {"type": "string"},
            },
            "policy_references": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": [
            "intent",
            "risk_level",
            "sentiment",
            "routing_reason",
            "grounded_summary",
            "recommended_actions",
            "policy_references",
        ],
        "additionalProperties": False,
    },
}


class GroqBankingTriage:

  def __init__(
      self,
      base_dir: Path = DEFAULT_BASE_DIR,
      model: str = "openai/gpt-oss-120b",
  ) -> None:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
      raise RuntimeError("GROQ_API_KEY environment variable is not set.")

    rag_dir = base_dir / "rag_index"
    self.index = faiss.read_index(str(rag_dir / "banking_rag.index"))
    with open(rag_dir / "rag_chunks.json", "r", encoding="utf-8") as f:
      self.chunks: list[dict[str, Any]] = json.load(f)

    if self.index.ntotal != len(self.chunks):
      raise RuntimeError("FAISS vector count does not match rag_chunks.json")

    self.embed_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    self.client = Groq(api_key=api_key)
    self.model = model

  def retrieve(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
    q_emb = self.embed_model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    ).astype("float32")
    scores, indices = self.index.search(q_emb, min(top_k, len(self.chunks)))

    hits: list[dict[str, Any]] = []
    for score, idx in zip(scores[0], indices[0]):
      if idx == -1:
        continue
      item = dict(self.chunks[int(idx)])
      item["score"] = round(float(score), 4)
      hits.append(item)
    return hits

  def triage(self, query: str, top_k: int = 3) -> dict[str, Any]:
    hits = self.retrieve(query, top_k=top_k)

    context_blocks = []
    for i, h in enumerate(hits, start=1):
      context_blocks.append(
          f"[Chunk {i} | id={h.get('doc_id')} | category={h.get('category')} "
          f"| policy_ref={h.get('policy_ref')} | score={h.get('score')}]\n"
          f"{h.get('text', '')}"
      )
    context_str = "\n\n".join(context_blocks)

    system_prompt = (
        "You are a banking support and fraud triage specialist.\n"
        "Classify the customer query accurately into intent, risk_level, and sentiment.\n"
        "Distinguish KYC/Account queries (Aadhaar, PAN, re-KYC, account restrictions, "
        "profile updates) strictly from Loan/Credit queries (loans, CIBIL, EMI, interest rates).\n"
        "Ground your summary, actions, and policy references ONLY in the retrieved policy/Q&A chunks. "
        "Do not invent policy numbers or timelines not present in the context."
    )

    user_prompt = (
        f"Customer Query: {query}\n\n"
        f"Retrieved Policy & Q&A Context:\n{context_str}"
    )

    completion = self.client.chat.completions.create(
        model=self.model,
        temperature=0.1,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        response_format={
            "type": "json_schema",
            "json_schema": TRIAGE_JSON_SCHEMA,
        },
    )

    raw_content = completion.choices[0].message.content or "{}"
    parsed = json.loads(raw_content)
    parsed["query"] = query
    parsed["model"] = self.model
    parsed["retrieved_chunks"] = hits
    return parsed
