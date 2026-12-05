"""LLM routing and client abstractions for ScoutRAG.

Trade-off: ScoutRAG defaults unconditionally to local Ollama (`qwen2.5:7b`) with zero API keys.
Even when `GEMINI_API_KEY` happens to exist in the environment, Gemini is ignored unless
`SCOUTRAG_LLM=gemini` is explicitly requested — ensuring local demos and tests never silently
leak calls to a hosted API.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import httpx

from scoutrag.config import Settings, get_settings


class LLMConfigError(RuntimeError):
    """Raised when LLM provider configuration is invalid or incomplete."""


class LLMRequestError(RuntimeError):
    """Raised when an LLM backend call fails."""


class LLMClient(ABC):
    provider_name: str
    model_name: str

    @abstractmethod
    async def chat(
        self,
        system: str,
        user: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
        timeout: float = 90.0,
    ) -> str:
        """Send a single-turn system+user prompt and return raw text."""


class OllamaClient(LLMClient):
    """Local Ollama chat client (default backend)."""

    def __init__(self, base_url: str, model_name: str) -> None:
        self.provider_name = "ollama"
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name

    async def chat(
        self,
        system: str,
        user: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
        timeout: float = 90.0,
    ) -> str:
        payload: dict[str, object] = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "options": {"temperature": temperature},
        }
        if json_mode:
            payload["format"] = "json"

        url = f"{self.base_url}/api/chat"
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, json=payload)
                resp.raise_for_status()
        except httpx.ConnectError as exc:
            raise LLMRequestError(
                f"Could not connect to Ollama at {self.base_url}. "
                f"Ensure `ollama serve` is running and model `{self.model_name}` is pulled."
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMRequestError(f"Ollama request failed ({self.model_name}): {exc}") from exc

        data = resp.json()
        content = data.get("message", {}).get("content")
        if not isinstance(content, str):
            raise LLMRequestError(f"Unexpected Ollama response shape: {data!r}")
        return content.strip()


class GeminiClient(LLMClient):
    """Opt-in Google Gemini REST client (requires SCOUTRAG_LLM=gemini AND GEMINI_API_KEY)."""

    def __init__(self, api_key: str, model_name: str) -> None:
        if not api_key:
            raise LLMConfigError("SCOUTRAG_LLM=gemini requires GEMINI_API_KEY to be set.")
        self.provider_name = "gemini"
        self.api_key = api_key
        self.model_name = model_name

    async def chat(
        self,
        system: str,
        user: str,
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
        timeout: float = 90.0,
    ) -> str:
        # Use direct REST via httpx instead of pulling a heavyweight SDK dependency tree.
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.model_name}:generateContent"
        )
        gen_cfg: dict[str, object] = {"temperature": temperature}
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": gen_cfg,
        }
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                resp = await client.post(url, params={"key": self.api_key}, json=payload)
                resp.raise_for_status()
        except httpx.HTTPError as exc:
            # Never embed the API key in exception text.
            raise LLMRequestError(f"Gemini request failed ({self.model_name}): {type(exc).__name__}") from exc

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise LLMRequestError(f"Gemini returned no candidates: {data!r}")
        parts = candidates[0].get("content", {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
        return text.strip()


def get_llm_client(settings: Settings | None = None) -> LLMClient:
    """Resolve the active LLM client strictly from SCOUTRAG_LLM + GEMINI_API_KEY."""
    cfg = settings or get_settings()
    provider = cfg.llm_provider

    if provider in ("", "ollama"):
        return OllamaClient(base_url=cfg.ollama_base_url, model_name=cfg.ollama_model)

    if provider == "gemini":
        if not cfg.gemini_api_key:
            raise LLMConfigError(
                "SCOUTRAG_LLM=gemini is set, but GEMINI_API_KEY is missing or empty. "
                "Set GEMINI_API_KEY or unset SCOUTRAG_LLM to use local Ollama."
            )
        return GeminiClient(api_key=cfg.gemini_api_key, model_name=cfg.gemini_model)

    raise LLMConfigError(
        f"Unsupported SCOUTRAG_LLM={provider!r}. Expected unset/'ollama' or 'gemini'."
    )
