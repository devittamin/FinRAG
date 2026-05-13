from .base import BasePipeline, PipelineResult
from backend.core.retriever.elastic_retriever import ElasticHybridRetriever
from backend.core.llm.openai_client import build_llm_client
from backend.core.judge.llm_judge import LLMJudge
from backend.config import get_hybrid, get_judge


RAG_SYSTEM = """You are a Korean financial assistant. You MUST respond in Korean only.
당신은 우리은행의 친절한 금융 상담원입니다.
반드시 아래 [참고 문서]에 있는 내용만을 근거로 답변하세요.
[참고 문서]에 없는 내용은 절대 답변하지 마시고 "제공된 문서에서 해당 정보를 찾을 수 없습니다"라고 답하세요."""


def _build_prompt(query: str, contexts: list[str]) -> str:
    ctx_text = "\n\n".join(
        f"[문서 {i+1}]\n{c}" for i, c in enumerate(contexts)
    )
    return f"""[참고 문서]
{ctx_text}

[질문]
{query}

참고 문서에 근거하여 답변하세요."""


class HybridRagPipeline(BasePipeline):
    """
    BM25 + Dense Vector → RRF → Generator → (Judge) 파이프라인.
    임베딩: nomic-embed-text (Ollama, 768차원)
    ES 인덱스: HYBRID_ES_INDEX
    """

    def __init__(self):
        cfg = get_hybrid()
        self._retriever = ElasticHybridRetriever()
        self._llm = build_llm_client(
            url=cfg.generator_url,
            model=cfg.generator_model,
            api_key=cfg.generator_api_key,
        )
        self._judge = LLMJudge() if get_judge().use else None

    async def run(self, query: str, **kwargs) -> PipelineResult:
        try:
            # 1. Retrieve
            chunks = await self._retriever.retrieve(query)
            contexts = [c.text for c in chunks]
            sources = [
                {
                    "source": c.source,
                    "page": c.page,
                    "section": c.section,
                    "score": round(c.score, 4),
                    "text_preview": c.text[:200],
                }
                for c in chunks
            ]

            # 2. Generate
            prompt = _build_prompt(query, contexts)
            answer = await self._llm.generate(prompt=prompt, system=RAG_SYSTEM)

            # 3. Judge (선택)
            judge_result = None
            if self._judge:
                judge_result = await self._judge.evaluate(
                    query=query,
                    answer=answer,
                    contexts=contexts,
                )

            return PipelineResult(
                answer=answer,
                pipeline_type="hybrid_rag",
                sources=sources,
                judge=judge_result,
                retrieval_scores=[c.score for c in chunks],
            )
        except Exception as e:
            return PipelineResult(
                answer="",
                pipeline_type="hybrid_rag",
                error=str(e),
            )