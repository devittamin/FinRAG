import httpx
import json
from typing import AsyncGenerator
from .base import BaseLLM


class OpenAIClient(BaseLLM):
    """
    OpenAI 호환 API 클라이언트.
    base_url 교체만으로 Anthropic(OpenAI 호환), Groq, Together 등 사용 가능.
    임베딩은 text-embedding-* 모델 사용 시 지원.
    """

    def __init__(self, base_url: str, model: str, api_key: str, embed_model: str = ""):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.embed_model = embed_model  # 임베딩 전용 모델 (별도 지정 시)
        self._headers = {"Content-Type": "application/json"}
        if api_key and api_key.strip():
            self._headers["Authorization"] = f"Bearer {api_key.strip()}"

    async def generate(self, prompt: str, system: str = "") -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
        }
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    async def stream(self, prompt: str, system: str = "") -> AsyncGenerator[str, None]:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
        }
        async with httpx.AsyncClient(timeout=120) as client:
            async with client.stream(
                "POST",
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=self._headers,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    data_str = line[6:]
                    if data_str.strip() == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        token = chunk["choices"][0]["delta"].get("content", "")
                        if token:
                            yield token
                    except (json.JSONDecodeError, KeyError):
                        continue

    async def embed(self, texts: list[str]) -> list[list[float]]:
        model = self.embed_model or self.model
        payload = {"model": model, "input": texts}
        async with httpx.AsyncClient(timeout=120) as client:
            resp = await client.post(
                f"{self.base_url}/embeddings",
                json=payload,
                headers=self._headers,
            )
            resp.raise_for_status()
            data = resp.json()
            # OpenAI 응답: data.data[i].embedding
            return [item["embedding"] for item in sorted(data["data"], key=lambda x: x["index"])]

    def is_available(self) -> bool:
        try:
            import httpx as _httpx
            r = _httpx.get(
                f"{self.base_url}/models",
                headers=self._headers,
                timeout=5,
            )
            return r.status_code == 200
        except Exception:
            return False


def build_llm_client(url: str, model: str, api_key: str = "", embed_model: str = ""):
    """
    URL 패턴으로 Ollama / OpenAI 클라이언트 자동 선택.
    localhost → OllamaClient
    그 외     → OpenAIClient
    """
    from .ollama_client import OllamaClient

    is_local = "localhost" in url or "127.0.0.1" in url
    if is_local and not api_key:
        return OllamaClient(base_url=url, model=model, api_key=api_key)
    else:
        return OpenAIClient(base_url=url, model=model, api_key=api_key, embed_model=embed_model)