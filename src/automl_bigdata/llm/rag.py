"""Qwen QA prompts, multilingual E5 retrieval, and retrieval recall."""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .splits import normalize_title, write_json

BASE_SYSTEM_PROMPT = (
    "Отвечай максимально кратко и точно на русском языке, только сам ответ без лишних пояснений."
)
RAG_SYSTEM_PROMPT = (
    "Ответь кратко и точно на русском языке, опираясь на приведённые фрагменты Википедии. "
    "Напиши только сам ответ без лишних пояснений."
)
DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"


def build_base_messages(question: str) -> list[dict[str, str]]:
    """Format a closed-book factual QA chat."""
    return [
        {"role": "system", "content": BASE_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def build_rag_messages(
    question: str, contexts: Sequence[Mapping[str, Any]], max_summary_chars: int = 900
) -> list[dict[str, str]]:
    """Format factual QA with ranked Wikipedia excerpts."""
    if max_summary_chars < 1:
        raise ValueError("max_summary_chars must be positive")
    excerpts = []
    for rank, context in enumerate(contexts, 1):
        summary = context["summary"]
        if len(summary) > max_summary_chars:
            summary = summary[: max_summary_chars - 1].rstrip() + "…"
        excerpts.append(f"[{rank}] {context['title']}\n{summary}")
    passages = "\n\n".join(excerpts)
    return [
        {"role": "system", "content": RAG_SYSTEM_PROMPT},
        {"role": "user", "content": f"Фрагменты Википедии:\n{passages}\n\nВопрос: {question}"},
    ]


class WikiFaissRetriever:
    """Exact inner-product retrieval over normalized multilingual E5 embeddings."""

    def __init__(self, model_name: str = DEFAULT_EMBEDDING_MODEL, device: str | None = None):
        self.model_name = model_name
        self.device = device
        self._encoder = None
        self._index = None
        self._documents: list[dict[str, str]] = []

    def _encode(self, texts: list[str], batch_size: int) -> Any:
        import numpy as np

        if self._encoder is None:
            import torch
            from sentence_transformers import SentenceTransformer

            options = {}
            if torch.cuda.is_available() and (self.device is None or self.device.startswith("cuda")):
                with torch.cuda.device(self.device):
                    if torch.cuda.is_bf16_supported():
                        options["model_kwargs"] = {"dtype": torch.bfloat16}
            self._encoder = SentenceTransformer(self.model_name, device=self.device, **options)
        embeddings = self._encoder.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        return np.ascontiguousarray(embeddings.float().cpu().numpy(), dtype=np.float32)

    def build_index(self, corpus_df: Any, batch_size: int = 256) -> None:
        """Build an index from corpus records, a DataFrame, or an Arrow table."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive")

        import faiss

        if hasattr(corpus_df, "to_pylist"):
            corpus_df = corpus_df.to_pylist()
        elif hasattr(corpus_df, "to_dict"):
            corpus_df = corpus_df.to_dict("records")
        documents = [
            {key: row[key] for key in ("doc_id", "title", "summary")}
            for row in corpus_df
        ]
        if not documents:
            raise ValueError("Cannot index an empty corpus")
        index = None
        for start in range(0, len(documents), batch_size):
            batch = documents[start : start + batch_size]
            passages = [f"passage: {row['title']}. {row['summary']}" for row in batch]
            embeddings = self._encode(passages, batch_size)
            if index is None:
                index = faiss.IndexFlatIP(embeddings.shape[1])
            index.add(embeddings)
        self._index = index
        self._documents = documents

    def save(self, index_dir: str | Path) -> None:
        """Persist the FAISS index and its position-aligned metadata."""
        import faiss

        if self._index is None:
            raise ValueError("Build or load the index before saving")
        directory = Path(index_dir)
        directory.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(directory / "index.faiss"))
        write_json(
            directory / "documents.json",
            {"model_name": self.model_name, "documents": self._documents},
        )

    @classmethod
    def load(
        cls, index_dir: str | Path, device: str | None = None, *, model_name: str | None = None
    ) -> "WikiFaissRetriever":
        """Restore a saved index, loading the encoder on first search."""
        import faiss

        directory = Path(index_dir)
        data = json.loads((directory / "documents.json").read_text(encoding="utf-8"))
        saved_model = data["model_name"]
        if model_name is not None and model_name != saved_model:
            raise ValueError(f"FAISS index uses {saved_model!r}, expected {model_name!r}")
        retriever = cls(model_name=saved_model, device=device)
        retriever._index = faiss.read_index(str(directory / "index.faiss"))
        retriever._documents = data["documents"]
        if retriever._index.ntotal != len(retriever._documents):
            raise ValueError("FAISS index and document metadata have different lengths")
        return retriever

    def search(
        self, questions: Sequence[str], top_k: int = 3, batch_size: int = 128
    ) -> list[list[dict[str, Any]]]:
        """Return ranked document metadata and similarity scores for each question."""
        if self._index is None:
            raise ValueError("Build or load the index before searching")
        if len(questions) == 0:
            return []
        k = min(top_k, len(self._documents))
        if k <= 0:
            return [[] for _ in questions]
        embeddings = self._encode([f"query: {question}" for question in questions], batch_size)
        scores, positions = self._index.search(embeddings, k)
        return [
            [
                {**self._documents[position], "score": float(score), "rank": rank}
                for rank, (position, score) in enumerate(zip(query_positions, query_scores, strict=True), 1)
            ]
            for query_positions, query_scores in zip(positions, scores, strict=True)
        ]


def compute_retrieval_recall(
    gold_titles: Sequence[str],
    retrieved_per_query: Sequence[Sequence[Mapping[str, Any]]],
    ks: Sequence[int] = (1, 3),
) -> dict[str, float]:
    """Compute the fraction of queries with their gold article in the first k hits."""
    if len(gold_titles) != len(retrieved_per_query):
        raise ValueError("Gold titles and retrieval results must have the same length")
    titles = [normalize_title(title) for title in gold_titles]
    hits = [[normalize_title(result["title"]) for result in row] for row in retrieved_per_query]
    return {
        f"recall@{k}": sum(title in retrieved[:k] for title, retrieved in zip(titles, hits, strict=True))
        / len(titles) if titles else 0.0
        for k in ks
    }
