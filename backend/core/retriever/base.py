from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class RetrievedChunk:
    """검색된 청크 단위. 모든 Retriever가 이 형식으로 반환."""
    text: str
    score: float
    source: str = ""
    page: int = 0
    chunk_id: int = 0
    doc_type: str = ""
    section: str = ""
    sections: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


class BaseRetriever(ABC):
    """
    Retriever 추상 클래스.
    각 파이프라인 모듈이 독립적인 구현체를 가짐.
    """

    @abstractmethod
    async def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """쿼리에 대한 상위 top_k 청크 반환"""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """ES 연결 및 인덱스 존재 여부"""
        ...