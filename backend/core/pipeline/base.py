from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from backend.core.judge.base import JudgeResult


@dataclass
class PipelineResult:
    """모든 파이프라인이 반환하는 표준 결과 형식"""
    answer: str
    pipeline_type: str
    sources: list[dict] = field(default_factory=list)   # 출처 문서 목록
    judge: JudgeResult | None = None                     # Judge 평가 결과
    retrieval_scores: list[float] = field(default_factory=list)
    error: str = ""


class BasePipeline(ABC):

    @abstractmethod
    async def run(self, query: str, **kwargs) -> PipelineResult:
        ...