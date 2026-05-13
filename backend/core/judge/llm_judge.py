import json
import re
from .base import BaseJudge, JudgeResult
from backend.core.llm.openai_client import build_llm_client
from backend.config import get_judge


JUDGE_SYSTEM = """당신은 RAG 시스템의 답변 품질을 평가하는 전문 평가자입니다.
반드시 아래 JSON 형식으로만 응답하세요. 다른 텍스트는 절대 포함하지 마세요.

{
  "faithfulness": 0.0,
  "answer_relevancy": 0.0,
  "context_precision": 0.0,
  "reason": "한 줄 요약"
}

평가 기준:
- faithfulness: 답변이 제공된 컨텍스트 문서에만 근거하는지 (1.0=완전 근거, 0.0=환각)
- answer_relevancy: 답변이 질문과 얼마나 관련 있는지 (1.0=완전 관련)
- context_precision: 검색된 문서 중 실제로 답변에 기여한 비율 (1.0=모두 기여)
"""


def _extract_json(text: str) -> dict:
    """LLM 응답에서 JSON 블록 추출 (마크다운 펜스 포함 처리)"""
    text = text.strip()
    # ```json ... ``` 블록 제거
    text = re.sub(r"```(?:json)?", "", text).strip("`").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 부분 파싱 시도: 첫 번째 { ... } 블록
        m = re.search(r"\{.*?\}", text, re.DOTALL)
        if m:
            return json.loads(m.group())
        raise


class LLMJudge(BaseJudge):
    """
    Judge LLM을 이용한 3-metric 평가.
    Judge URL/Model 설정에 따라 로컬(Ollama) or 온라인(OpenAI 등) 선택.
    """

    def __init__(self):
        cfg = get_judge()
        self._llm = build_llm_client(
            url=cfg.url,
            model=cfg.model,
            api_key=cfg.api_key,
        )
        # 가중치
        self._w_faith = 0.5
        self._w_relevancy = 0.3
        self._w_precision = 0.2

    async def evaluate(
        self,
        query: str,
        answer: str,
        contexts: list[str],
    ) -> JudgeResult:
        ctx_text = "\n\n".join(
            f"[문서 {i+1}]\n{c}" for i, c in enumerate(contexts)
        )
        prompt = f"""[질문]
{query}

[검색된 컨텍스트 문서]
{ctx_text}

[생성된 답변]
{answer}

위 내용을 평가하고 JSON으로만 응답하세요."""

        try:
            raw = await self._llm.generate(prompt=prompt, system=JUDGE_SYSTEM)
            parsed = _extract_json(raw)

            faith = float(parsed.get("faithfulness", 0.0))
            relevancy = float(parsed.get("answer_relevancy", 0.0))
            precision = float(parsed.get("context_precision", 0.0))
            reason = parsed.get("reason", "")

            score = (
                faith * self._w_faith
                + relevancy * self._w_relevancy
                + precision * self._w_precision
            )
            return JudgeResult(
                faithfulness=round(faith, 3),
                answer_relevancy=round(relevancy, 3),
                context_precision=round(precision, 3),
                score=round(score, 3),
                reason=reason,
            )
        except Exception as e:
            # Judge 실패 시 기본값 반환 (파이프라인 중단 방지)
            return JudgeResult(
                faithfulness=0.0,
                answer_relevancy=0.0,
                context_precision=0.0,
                score=0.0,
                reason=f"평가 실패: {str(e)}",
            )