"""
backend/core/reranker/cross_encoder_reranker.py

CrossEncoder(bge-reranker-v2-m3) 기반 reranker.
List[Document] → ce_score 부여 후 상위 top_n 반환.
"""
import numpy as np
from typing import List

from langchain_core.documents import Document
from langsmith import traceable
from langsmith.run_helpers import get_current_run_tree


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        top_n: int = 5,
        text_maxlen: int = 800,
    ):
        from sentence_transformers import CrossEncoder
        self.model_name  = model_name
        self.top_n       = top_n
        self.text_maxlen = text_maxlen
        self._ce         = CrossEncoder(model_name)

    @traceable(name="HybridRerank/CrossEncoder")
    def rerank(self, query: str, docs: List[Document], top_n: int | None = None) -> List[Document]:
        top_n = top_n if top_n is not None else self.top_n
        rt    = get_current_run_tree()

        if not docs:
            if rt is not None:
                rt.metadata.update({"candidates_in": 0, "top_n": top_n})
            return []

        pairs = []
        for d in docs:
            passage = (d.page_content or "")[:self.text_maxlen]
            pairs.append([query, passage])

        scores = np.asarray(self._ce.predict(pairs), dtype=float)

        for d, s in zip(docs, scores):
            d.metadata["ce_score"] = float(s)

        reranked = sorted(docs, key=lambda x: x.metadata.get("ce_score", -1e9), reverse=True)
        out      = reranked[:top_n]

        if rt is not None:
            rt.metadata.update({
                "reranker":      self.model_name,
                "candidates_in": len(docs),
                "top_n":         top_n,
                "text_maxlen":   self.text_maxlen,
                "top_docs": [
                    {
                        "source":   d.metadata.get("source"),
                        "page":     d.metadata.get("page"),
                        "chunk_id": d.metadata.get("chunk_id"),
                        "ce_score": float(d.metadata.get("ce_score", 0.0)),
                    }
                    for d in out[:5]
                ],
            })

        return out