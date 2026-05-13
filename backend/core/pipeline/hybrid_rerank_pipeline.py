"""
backend/core/pipeline/hybrid_rerank_pipeline.py

파이프라인: BM25 + Dense RRF → CrossEncoder rerank → OpenAIClient
LangSmith: Client().create_run() / update_run() 수동 트래킹 (dense_rag 동일 패턴)
"""
import os
from uuid import uuid4

from .base import BasePipeline, PipelineResult
from backend.core.llm.openai_client import build_llm_client
from backend.core.judge.llm_judge import LLMJudge
from backend.config import get_hybrid_rerank, get_judge
from langsmith import Client


RAG_SYSTEM = """You are a Korean financial assistant. You MUST respond in Korean only.
당신은 우리은행의 친절한 금융 상담원입니다.
제공된 [참고 정보]를 바탕으로 사용자의 질문에 정확하게 답변하세요.
답변 마지막에 반드시 '근거:' 섹션을 만들고, 사용한 출처(source/page)를 적어라.
만약 참고 정보에 답이 없다면 '문서에서 확인 불가'라고 답하세요."""


def _build_prompt(query: str, contexts: list[str]) -> str:
    ctx_text = "\n\n---\n\n".join(contexts)
    return f"""[참고 정보]
{ctx_text}

[질문]
{query}

질문에 대한 답변을 참고 정보에 근거하여 작성해 주세요."""


class HybridRerankPipeline(BasePipeline):
    """
    Hybrid Rerank 파이프라인.
    검색: BM25 + Dense(BGE-M3) → RRF → CrossEncoder rerank
    Generator: OpenAIClient (dense_rag 동일 패턴)
    """

    def __init__(self):
        from backend.core.retriever.hybrid_rerank_retriever import HybridRerankRetriever
        from backend.core.reranker.cross_encoder_reranker import CrossEncoderReranker
        from elasticsearch import Elasticsearch
        from FlagEmbedding import BGEM3FlagModel

        cfg  = get_hybrid_rerank()
        jcfg = get_judge()

        # ES
        from backend.config import get_global
        g = get_global()
        self._es = Elasticsearch(g.es_host)

        # BGE-M3
        use_fp16 = cfg.embed_device in ("cuda", "mps")
        self._bge = BGEM3FlagModel(cfg.embed_model, use_fp16=use_fp16, device=cfg.embed_device)

        # Retriever
        self._retriever = HybridRerankRetriever(
            es=self._es,
            bge=self._bge,
            index_name=cfg.es_index,
            topk_bm25=cfg.topk_bm25,
            topk_dense=cfg.topk_dense,
            final_topk=cfg.candidate_k,
        )

        # Reranker
        self._reranker = CrossEncoderReranker(
            model_name=cfg.reranker_model,
            top_n=cfg.top_n,
            text_maxlen=cfg.reranker_text_maxlen,
        )

        # LLM (dense_rag와 동일 패턴)
        self._llm = build_llm_client(
            url=cfg.generator_url,
            model=cfg.generator_model,
            api_key=cfg.generator_api_key,
        )

        # Judge
        self._judge = LLMJudge() if jcfg.use else None

        
        # LangSmith 클라이언트
        if os.getenv("LANGCHAIN_TRACING_V2") == "true":
            print(f"[DEBUG] LangSmith 활성화 시도")
            print(f"[DEBUG] LANGCHAIN_PROJECT: {os.getenv('LANGCHAIN_PROJECT')}")
            print(f"[DEBUG] LANGCHAIN_API_KEY 길이: {len(os.getenv('LANGCHAIN_API_KEY', ''))}")
            self._langsmith = Client()
            print(f"[DEBUG] LangSmith Client 생성 완료")
        else:
            print(f"[DEBUG] LANGCHAIN_TRACING_V2: {os.getenv('LANGCHAIN_TRACING_V2')}")
            self._langsmith = None

        self._cfg = cfg

    async def run(self, query: str, section: str | None = None) -> PipelineResult:
        print(f"[DEBUG] run() 진입, self._langsmith={self._langsmith}")
        run_id = None
        if self._langsmith:
            run_id = uuid4()
            try:
                print(f"[LangSmith] run_id 생성: {run_id}")
                self._langsmith.create_run(
                    name="hybrid_rerank_pipeline",
                    run_type="chain",
                    inputs={"query": query, "section": section},
                    project_name=os.getenv("LANGCHAIN_PROJECT", "default"),
                    id=run_id,
                )
            except Exception as e:
                print(f"[LangSmith] create_run 실패: {e}")
                run_id = None

        try:
            # 1. Retrieve (BM25 + Dense + RRF)
            candidates = self._retriever.invoke(query)

            # section 필터 (선택적)
            if section:
                filtered = [d for d in candidates if d.metadata.get("section") == section]
                candidates = filtered if filtered else candidates

            # 2. Rerank (CrossEncoder)
            top_docs = self._reranker.rerank(query, candidates)

            contexts = [d.page_content for d in top_docs]
            sources = [
                {
                    "source":       d.metadata.get("source"),
                    "page":         d.metadata.get("page"),
                    "section":      d.metadata.get("section"),
                    "score":        round(d.metadata.get("ce_score", 0.0), 4),
                    "rrf_score":    round(d.metadata.get("rrf_score", 0.0), 6),
                    "text_preview": d.page_content[:200],
                }
                for d in top_docs
            ]

            # 3. Generate
            prompt = _build_prompt(query, contexts)
            answer = await self._llm.generate(prompt=prompt, system=RAG_SYSTEM)

            # 4. Judge (선택)
            judge_result = None
            if self._judge:
                judge_result = await self._judge.evaluate(
                    query=query,
                    answer=answer,
                    contexts=contexts,
                )

            # LangSmith 성공 기록
            if self._langsmith and run_id:
                try:
                    print(f"[LangSmith] update_run 호출 시도: {run_id}")
                    self._langsmith.update_run(
                        run_id=run_id,
                        outputs={
                            "answer":  answer,
                            "sources": sources,
                            "judge":   judge_result.__dict__ if judge_result else None,
                        },
                    )
                except Exception as e:
                    print(f"[LangSmith] update_run 실패: {e}")

            return PipelineResult(
                answer=answer,
                pipeline_type="hybrid_rerank",
                sources=sources,
                judge=judge_result,
                retrieval_scores=[d.metadata.get("ce_score", 0.0) for d in top_docs],
            )

        except Exception as e:
            if self._langsmith and run_id:
                try:
                    self._langsmith.update_run(run_id=run_id, error=str(e))
                except Exception:
                    pass

            return PipelineResult(
                answer="",
                pipeline_type="hybrid_rerank",
                error=str(e),
            )