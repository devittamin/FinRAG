from .base import BasePipeline, PipelineResult
from backend.core.llm.openai_client import build_llm_client
from backend.config import get_hybrid  # plain은 hybrid Generator 설정 재사용


PLAIN_SYSTEM = """You are a Korean financial assistant. You MUST respond in Korean only.
절대 한국어 이외의 언어로 답하지 마세요.
당신은 은행의 친절한 금융 상담원입니다.
사용자의 질문에 한국어로만 정확하게 답변하세요.
모르는 내용은 솔직하게 모른다고 말씀하세요."""


class PlainPipeline(BasePipeline):
    """
    RAG 없이 LLM만 사용하는 베이스라인 파이프라인.
    비교 실험 및 ES 미연결 상태에서도 동작 가능.
    """

    def __init__(self):
        cfg = get_hybrid()
        self._llm = build_llm_client(
            url=cfg.generator_url,
            model=cfg.generator_model,
            api_key=cfg.generator_api_key,
        )

    async def run(self, query: str, **kwargs) -> PipelineResult:
        try:
            answer = await self._llm.generate(prompt=query, system=PLAIN_SYSTEM)
            return PipelineResult(
                answer=answer,
                pipeline_type="plain",
            )
        except Exception as e:
            return PipelineResult(
                answer="",
                pipeline_type="plain",
                error=str(e),
            )