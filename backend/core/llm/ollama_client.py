import httpx
from typing import AsyncGenerator
from .base import BaseLLM


class OllamaClient(BaseLLM):
    """
    Ollama API 클라이언트.
    base_url: GENERATOR_URL 또는 JUDGE_URL 에서 주입
    """

    def __init__(self, base_url: str, model: str, api_key: str = ""):
        self.base_url = base_url.rstrip("/")
        self.model = model
        # Ollama는 api_key 불필요하지만 인터페이스 통일을 위해 보유
        self.api_key = api_key
        self._headers = {"Content-Type": "application/json"}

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
                f"{self.base_url}/api/chat",
                json=payload,
                headers=self._headers,
            )
            resp.raise_for_status()
            data = resp.json()
            return data["message"]["content"]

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
                f"{self.base_url}/api/chat",
                json=payload,
                headers=self._headers,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    import json
                    try:
                        chunk = json.loads(line)
                        token = chunk.get("message", {}).get("content", "")
                        if token:
                            yield token
                    except json.JSONDecodeError:
                        continue

    async def embed(self, texts: list[str]) -> list[list[float]]:
        embeddings = []
        async with httpx.AsyncClient(timeout=120) as client:
            for text in texts:
                resp = await client.post(
                    f"{self.base_url}/api/embeddings",
                    json={"model": self.model, "prompt": text},
                    headers=self._headers,
                )
                resp.raise_for_status()
                embeddings.append(resp.json()["embedding"])
        return embeddings

    def is_available(self) -> bool:
        try:
            import httpx as _httpx
            r = _httpx.get(f"{self.base_url}/api/tags", timeout=5)
            return r.status_code == 200
        except Exception:
            return False