import numpy as np
from elasticsearch import AsyncElasticsearch
from .base import BaseRetriever, RetrievedChunk
from backend.config import get_dense, get_global


class BgeDenseRetriever(BaseRetriever):
    """
    dense_rag 파이프라인용 Retriever (ipynb 기반).
    BAAI/bge-m3 로컬 FlagEmbedding으로 임베딩 후
    ES cosine script_score 검색.
    ES 인덱스: DENSE_ES_INDEX.
    """

    def __init__(self):
        cfg = get_dense()
        g = get_global()

        self.index = cfg.es_index
        self.top_k = cfg.top_k
        self.embed_url = cfg.embed_url
        self.embed_model = cfg.embed_model
        self.embed_device = cfg.embed_device

        self._es = AsyncElasticsearch(g.es_host)
        self._bge = None  # lazy load (모델 크기가 크므로 첫 호출 시 로드)

    def _load_bge(self):
        """BAAI/bge-m3 모델 lazy 로딩"""
        if self._bge is None:
            try:
                from FlagEmbedding import BGEM3FlagModel
                use_fp16 = self.embed_device in ("mps", "cuda")
                self._bge = BGEM3FlagModel(
                    self.embed_model,
                    use_fp16=use_fp16,
                    device=self.embed_device,
                )
            except ImportError:
                raise ImportError(
                    "FlagEmbedding 미설치. pip install FlagEmbedding --break-system-packages"
                )
        return self._bge

    def _embed_local(self, texts: list[str]) -> list[list[float]]:
        """FlagEmbedding 로컬 임베딩 """
        bge = self._load_bge()
        out = bge.encode(
            texts,
            batch_size=16,
            max_length=512,
            return_dense=True,
            return_sparse=False,
            return_colbert_vecs=False,
        )
        if isinstance(out, dict):
            vecs = out.get("dense_vecs")
            if vecs is None:
                vecs = out.get("dense_embeddings")
            if vecs is None:
                vecs = out.get("dense")
            if vecs is None:
                raise ValueError(f"Dense key not found. keys={list(out.keys())}")
        else:
            vecs = out
        return np.asarray(vecs, dtype=np.float32).tolist()

    async def _embed_query(self, query: str) -> list[float]:
        """embed_url='local'이면 FlagEmbedding, 외부 URL이면 API 호출"""
        if self.embed_url == "local":
            vecs = self._embed_local([query])
            return vecs[0]
        else:
            from backend.core.llm.openai_client import build_llm_client
            from backend.config import get_dense
            cfg = get_dense()
            client = build_llm_client(
                url=self.embed_url,
                model=self.embed_model,
                api_key=cfg.embed_api_key,
            )
            vecs = await client.embed([query])
            return vecs[0]

    async def retrieve(self, query: str, top_k: int = None) -> list[RetrievedChunk]:
        k = top_k or self.top_k
        q_vec = await self._embed_query(query)

        # cosine script_score
        body = {
            "size": k,
            "query": {
                "script_score": {
                    "query": {"match_all": {}},
                    "script": {
                        "source": "cosineSimilarity(params.q, 'embedding') + 1.0",
                        "params": {"q": q_vec},
                    },
                }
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