from elasticsearch import AsyncElasticsearch
from .base import BaseRetriever, RetrievedChunk
from backend.config import get_hybrid, get_global
from backend.core.llm.ollama_client import OllamaClient
from backend.core.llm.openai_client import OpenAIClient, build_llm_client


class ElasticHybridRetriever(BaseRetriever):
    """
    hybrid_rag 파이프라인용 Retriever.
    BM25(nori) + Dense Vector → RRF 결합.
    임베딩 모델: nomic-embed-text (기본) or 설정값.
    ES 인덱스: HYBRID_ES_INDEX (기본 financial_terms).
    """

    def __init__(self):
        cfg = get_hybrid()
        g = get_global()

        self.index = cfg.es_index
        self.top_k = cfg.top_k
        self.bm25_weight = cfg.bm25_weight
        self.vector_weight = cfg.vector_weight
        self.embed_dims = cfg.embed_dims

        self._es = AsyncElasticsearch(g.es_host)
        self._embed_client = build_llm_client(
            url=cfg.embed_url,
            model=cfg.embed_model,
            api_key=cfg.embed_api_key,
        )

    async def _embed_query(self, query: str) -> list[float]:
        vecs = await self._embed_client.embed([query])
        return vecs[0]

    async def retrieve(self, query: str, top_k: int = None) -> list[RetrievedChunk]:
        k = top_k or self.top_k
        q_vec = await self._embed_query(query)

        # RRF: BM25 + kNN 동시 실행
        body = {
            "size": k,
            "query": {
                "bool": {
                    "should": [
                        {
                            "match": {
                                "text": {
                                    "query": query,
                                    "boost": self.bm25_weight,
                                }
                            }
                        }
                    ]
                }
            },
            "knn": {
                "field": "embedding",
                "query_vector": q_vec,
                "k": k,
                "num_candidates": k * 10,
                "boost": self.vector_weight,
            },
            "_source": ["text", "source", "page", "chunk_id", "doc_type", "section", "sections"],
        }

        resp = await self._es.search(index=self.index, body=body)
        chunks = []
        for hit in resp["hits"]["hits"]:
            src = hit["_source"]
            chunks.append(
                RetrievedChunk(
                    text=src.get("text", ""),
                    score=hit["_score"],
                    source=src.get("source", ""),
                    page=src.get("page", 0),
                    chunk_id=src.get("chunk_id", 0),
                    doc_type=src.get("doc_type", ""),
                    section=src.get("section", ""),
                    sections=src.get("sections", []),
                )
            )
        return chunks

    def is_available(self) -> bool:
        try:
            import httpx
            g = get_global()
            r = httpx.get(f"{g.es_host}/{self.index}", timeout=5)
            return r.status_code == 200
        except Exception:
            return False

    async def close(self):
        await self._es.close()