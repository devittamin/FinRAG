from abc import ABC, abstractmethod
from dataclasses import dataclass


@dataclass
class JudgeResult:
    faithfulness: float       # 검색 문서 근거 충실도 (0~1)
    answer_relevancy: float   # 질문-답변 관련도 (0~1)
    context_precision: float  # 검색 문서 기여 비율 (0~1)
    score: float              # 가중 평균 최종 점수 (0~1)
    reason: str = ""          # Judge 코멘트


class BaseJudge(ABC):

    @abstractmethod
    async def evaluate(
        self,
        query: str,
        answer: str,
        contexts: list[str],
    ) -> JudgeResult:
        ...