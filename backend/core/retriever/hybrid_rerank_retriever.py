"""
backend/core/retriever/hybrid_rerank_retriever.py

BM25 + Dense(BGE-M3 script_score cosine) → RRF fusion → List[Document]
"""
from typing import Any, Dict, List

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langsmith import traceable
from pydantic import ConfigDict


# ── RRF 유틸 ─────────────────────────────────────────────────────────

def _make_key(src: dict) -> str:
    return f"{src.get('doc_id')}|{src.get('page')}|{src.get('chunk_id')}"


def _rrf_fusion(rank_a: Dict[str, int], rank_b: Dict[str, int], k: int = 60) -> Dict[str, float]:
    keys = set(rank_a) | set(rank_b)
    scores: Dict[str, float] = {}
    for key in keys:
        s = 0.0
        if key in rank_a:
            s += 1.0 / (k + rank_a[key])
        if key in rank_b:
            s += 1.0 / (k + rank_b[key])
        scores[key] = s
    return scores


# ── 검색 함수 ─────────────────────────────────────────────────────────

@traceable(name="HybridRerank/BM25")
def _bm25_search(es: Any, index_name: str, query: str, topk: int) -> List[dict]:
    res = es.search(index=index_name, size=topk, query={"match": {"text": query}})
    hits = []
    for h in res["hits"]["hits"]:
        src = h["_source"]
        hits.append({"key": _make_key(src), "score": h.get("_score"), "src": src})
    return hits


@traceable(name="HybridRerank/Dense")
def _dense_search(es: Any, bge: Any, index_name: str, query: str, topk: int) -> List[dict]:
    q_out = bge.encode(
        [query],
        batch_size=1,
        max_length=512,
        return_dense=True,
        return_sparse=False,
        return_colbert_vecs=False,
    )
    q_vec = (q_out["dense_vecs"][0] if isinstance(q_out, dict) else q_out[0]).tolist()

    res = es.search(
        index=index_name,
        size=topk,
        query={
            "script_score": {
                "query": {"match_all": {}},
                "script": {
                    "source": "cosineSimilarity(params.q, 'embedding') + 1.0",
                    "params": {"q": q_vec},
                },
            }
        },
    )
    hits = []
    for h in res["hits"]["hits"]:
        src = h["_source"]
        hits.append({"key": _make_key(src), "score": h.get("_score"), "src": src})
    return hits


@traceable(name="HybridRerank/RRF")
def _hybrid_rrf(
    es: Any,
    bge: Any,
    index_name: str,
    query: str,
    topk_bm25: int,
    topk_dense: int,
    final_topk: int,
) -> tuple[List[dict], List[dict], List[dict]]:
    bm25_hits  = _bm25_search(es, index_name, query, topk=topk_bm25)
    dense_hits = _dense_search(es, bge, index_name, query, topk=topk_dense)

    bm25_rank  = {h["key"]: i + 1 for i, h in enumerate(bm25_hits)}
    dense_rank = {h["key"]: i + 1 for i, h in enumerate(dense_hits)}
    fused      = _rrf_fusion(bm25_rank, dense_rank, k=60)

    src_map: Dict[str, dict] = {}
    for h in bm25_hits + dense_hits:
        src_map.setdefault(h["key"], h["src"])

    sorted_cut = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:final_topk]

    final = []
    for key, rrf_score in sorted_cut:
        src = src_map.get(key, {})
        final.append({
            "rrf_score": float(rrf_score),
            "doc_id":    src.get("doc_id"),
            "source":    src.get("source"),
            "page":      src.get("page"),
            "chunk_id":  src.get("chunk_id"),
            "doc_type":  src.get("doc_type"),
            "text":      src.get("text", ""),
        })

    return final, bm25_hits, dense_hits


# ── Retriever 클래스 ──────────────────────────────────────────────────

class HybridRerankRetriever(BaseRetriever):
    """BM25 + Dense RRF retriever. CrossEncoder reranking은 pipeline에서 처리."""

    es:          Any
    bge:         Any
    index_name:  str
    topk_bm25:   int = 20
    topk_dense:  int = 20
    final_topk:  int = 20   # reranker candidate 수 (pipeline에서 조정 가능)

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str) -> List[Document]:
        final, bm25_hits, dense_hits = _hybrid_rrf(
            self.es,
            self.bge,
            self.index_name,
            query,
            topk_bm25=self.topk_bm25,
            topk_dense=self.topk_dense,
            final_topk=self.final_topk,
        )

        bm25_score_map:  Dict[str, float] = {h["key"]: h["score"] for h in bm25_hits}
        dense_score_map: Dict[str, float] = {h["key"]: h["score"] for h in dense_hits}

        docs: List[Document] = []
        for r in final:
            key  = f"{r.get('doc_id')}|{r.get('page')}|{r.get('chunk_id')}"
            meta = dict(r)
            meta["key"]         = key
            meta["bm25_score"]  = bm25_score_map.get(key)
            meta["dense_score"] = dense_score_map.get(key)
            docs.append(Document(page_content=r.get("text", ""), metadata=meta))

        return docs