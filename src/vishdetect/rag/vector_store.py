"""ChromaDB vector store with lightweight all-MiniLM-L6-v2 embeddings for vishing RAG."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import chromadb
from chromadb.utils import embedding_functions

from vishdetect.config import SETTINGS


@dataclass(frozen=True)
class RetrievedContext:
    """Structured RAG retrieval result for the Reasoning Agent."""

    scam_matches: list[dict[str, Any]]
    policy_matches: list[dict[str, Any]]


SEED_PATTERNS: list[dict[str, Any]] = [
    {
        "id": "scam_otp_bank",
        "text": (
            "Hello, this is the fraud department at your bank. We detected an unauthorized "
            "wire transfer. Please read back the 6-digit OTP verification code sent to your phone "
            "immediately to stop the transaction."
        ),
        "metadata": {"category": "Financial", "label": "vishing", "tactic": "urgency+otp"},
    },
    {
        "id": "scam_tech_support",
        "text": (
            "Your computer has been compromised by a virus and your bank details are at risk. "
            "Download AnyDesk or TeamViewer right now so our certified technician can secure your account."
        ),
        "metadata": {"category": "Scams & Services", "label": "vishing", "tactic": "fear+remote_access"},
    },
    {
        "id": "scam_tax_authority",
        "text": (
            "This is an urgent notice from the tax enforcement division. An arrest warrant will be "
            "issued within two hours unless you settle the balance via gift cards or crypto transfer."
        ),
        "metadata": {"category": "Scams & Services", "label": "vishing", "tactic": "authority+giftcard"},
    },
    {
        "id": "scam_romance_emergency",
        "text": (
            "I am stuck at the airport customs and my card is blocked. Please send a quick wire "
            "transfer so I can pay the fee and come see you tonight. Keep this between us."
        ),
        "metadata": {"category": "Romance/Personal", "label": "vishing", "tactic": "secrecy+wire"},
    },
    {
        "id": "benign_appointment",
        "text": (
            "Hi, this is a reminder from City Dental Clinic about your checkup tomorrow at 10:30 AM. "
            "Please press 1 to confirm or call our front desk if you need to reschedule."
        ),
        "metadata": {"category": "Appointments/Events", "label": "genuine", "tactic": "none"},
    },
    {
        "id": "benign_support",
        "text": (
            "Thank you for calling customer support. Your replacement order has shipped and will "
            "arrive on Friday. No payment or verification code is required."
        ),
        "metadata": {"category": "Customer/Business Services", "label": "genuine", "tactic": "none"},
    },
]

SEED_POLICIES: list[dict[str, Any]] = [
    {
        "id": "policy_otp",
        "text": (
            "Financial institutions and legitimate support agents NEVER ask callers to read back "
            "one-time passwords (OTP), PINs, CVVs, or full passwords over the phone."
        ),
        "metadata": {"domain": "Financial", "rule": "never_share_otp"},
    },
    {
        "id": "policy_remote_access",
        "text": (
            "Legitimate customer or tech support never asks you to install remote-desktop tools "
            "(AnyDesk, TeamViewer) unsolicited during an inbound call."
        ),
        "metadata": {"domain": "Scams & Services", "rule": "no_unsolicited_remote_access"},
    },
    {
        "id": "policy_gov_payment",
        "text": (
            "Government and tax agencies never demand immediate payment via gift cards, cryptocurrency, "
            "or wire transfers under threat of immediate arrest."
        ),
        "metadata": {"domain": "Scams & Services", "rule": "no_giftcard_or_threat"},
    },
]


class VishingVectorStore:
    """Manages ChromaDB collections for scam patterns and anti-fraud policies."""

    def __init__(self, persist_dir: str | None = None, model_name: str | None = None) -> None:
        db_path = persist_dir or str(SETTINGS.chroma_dir)
        embed_model = model_name or SETTINGS.embedding_model

        self._client = chromadb.PersistentClient(path=db_path)
        self._embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embed_model
        )
        self._scam_col = self._client.get_or_create_collection(
            name=SETTINGS.scam_collection,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self._policy_col = self._client.get_or_create_collection(
            name=SETTINGS.policy_collection,
            embedding_function=self._embed_fn,
            metadata={"hnsw:space": "cosine"},
        )

    def seed_defaults(self) -> None:
        """Idempotently populate initial VishDetect patterns and verification policies."""
        if self._scam_col.count() == 0:
            self._scam_col.upsert(
                ids=[item["id"] for item in SEED_PATTERNS],
                documents=[item["text"] for item in SEED_PATTERNS],
                metadatas=[item["metadata"] for item in SEED_PATTERNS],
            )
        if self._policy_col.count() == 0:
            self._policy_col.upsert(
                ids=[item["id"] for item in SEED_POLICIES],
                documents=[item["text"] for item in SEED_POLICIES],
                metadatas=[item["metadata"] for item in SEED_POLICIES],
            )

    def retrieve_context(self, transcript: str, top_k: int = SETTINGS.rag_top_k) -> RetrievedContext:
        """Retrieve nearest-neighbor call patterns and relevant anti-fraud policies."""
        scam_res = self._scam_col.query(query_texts=[transcript], n_results=top_k)
        policy_res = self._policy_col.query(query_texts=[transcript], n_results=top_k)

        return RetrievedContext(
            scam_matches=self._format_results(scam_res),
            policy_matches=self._format_results(policy_res),
        )

    def add_confirmed_pattern(
        self,
        pattern_id: str,
        transcript: str,
        category: str,
        label: str,
        tactic: str = "reported",
    ) -> None:
        """Zero-day feedback loop: upsert newly confirmed vishing or benign patterns."""
        self._scam_col.upsert(
            ids=[pattern_id],
            documents=[transcript],
            metadatas=[{"category": category, "label": label, "tactic": tactic}],
        )

    @staticmethod
    def _format_results(raw: dict[str, Any]) -> list[dict[str, Any]]:
        docs = raw.get("documents", [[]])[0]
        metas = raw.get("metadatas", [[]])[0]
        dists = raw.get("distances", [[]])[0]
        return [
            {"text": doc, "metadata": meta, "similarity": round(1.0 - float(dist), 4)}
            for doc, meta, dist in zip(docs, metas, dists)
        ]
