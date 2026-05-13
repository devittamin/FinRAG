from abc import ABC, abstractmethod
from typing import AsyncGenerator


class BaseLLM(ABC):
    """
    Generator / Judge 공통 추상 클래스.
    구현체: OllamaClient, OpenAIClient
    """

    @abstractmethod
    async def generate(self, prompt: str, system: str = "") -> str:
        """단일 응답 생성"""
        ...

    @abstractmethod
    async def stream(self, prompt: str, system: str = "") -> AsyncGenerator[str, None]:
        """스트리밍 응답 생성"""
        ...

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """텍스트 임베딩 (Retriever용). 임베딩 미지원 구현체는 NotImplementedError"""
        ...

    @abstractmethod
    def is_available(self) -> bool:
        """서비스 가용 여부 확인"""
        ...