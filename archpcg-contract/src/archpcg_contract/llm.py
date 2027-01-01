from __future__ import annotations

import asyncio
import json
import os
import re
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Literal, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel, Field

T = TypeVar("T", bound=BaseModel)


def strip_json_fences(raw_text: str) -> str:
    """Clean ```json ... ``` or <think>...</think> wrappers from OpenAI-compatible responses."""
    txt = re.sub(r"<think>.*?</think>", "", raw_text, flags=re.S).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, flags=re.S)
    if m:
        return m.group(1).strip()
    first = txt.find("{")
    last = txt.rfind("}")
    if first != -1 and last != -1 and last > first:
        return txt[first : last + 1]
    return txt


class LLMConfig(BaseModel):
    """Unified LLM endpoint config shared across archproto and all extension packages."""

    mode: Literal["auto", "force_llm", "cpu_only"] = "auto"
    base_url: str = Field(default_factory=lambda: os.environ.get("ARCHPCG_LLM_URL", "http://127.0.0.1:11434/v1"))
    model: str = Field(default_factory=lambda: os.environ.get("ARCHPCG_LLM_MODEL", "qwen3.8:27b"))
    api_key: str = Field(default_factory=lambda: os.environ.get("ARCHPCG_LLM_API_KEY", "sk-local-no-key"))
    timeout_sec: float = 180.0
    max_concurrency: int = 2
    disable_thinking: bool = True


class LLMBackend(ABC):
    """Unified structured planning inference backend for all ArchPCG libraries."""

    name: str = "base"

    @abstractmethod
    def is_available(self) -> bool:
        """Check whether this backend is reachable/usable."""

    @abstractmethod
    def generate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 2,
    ) -> T:
        """Synchronous structured JSON generation with Pydantic validation self-healing."""

    async def agenerate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 2,
    ) -> T:
        return self.generate_structured(
            system_prompt=system_prompt,
            user_payload=user_payload,
            schema_cls=schema_cls,
            temperature=temperature,
            max_tokens=max_tokens,
            retries=retries,
        )


class OpenAICompatBackend(LLMBackend):
    """OpenAI Structured Output backend (llama-server / Ollama / vLLM / SGLang / Cloud APIs).

    Keeps static system prompt fixed in messages[0] to maximize KV Prefix Cache hit rate,
    and disables thinking mode by default for maximum JSON throughput.
    """

    name = "openai_compat"

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434/v1",
        model: str = "qwen3.8:27b",
        api_key: str = "sk-local-no-key",
        timeout_sec: float = 180.0,
        max_concurrency: int = 2,
        disable_thinking: bool = True,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_sec = timeout_sec
        self.max_concurrency = max(1, int(max_concurrency))
        self.disable_thinking = disable_thinking
        self._sem: Optional[asyncio.Semaphore] = None

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=2.0) as client:
                r = client.get(f"{self.base_url}/models", headers=self._headers())
                if r.status_code < 500:
                    return True
        except Exception:
            pass
        root = self.base_url[:-3] if self.base_url.endswith("/v1") else self.base_url
        try:
            with httpx.Client(timeout=1.5) as client:
                r = client.get(root)
                return r.status_code < 500
        except Exception:
            return False

    def _build_body(
        self,
        messages: List[Dict[str, str]],
        schema_cls: Type[BaseModel],
        temperature: float,
        max_tokens: int,
        use_json_schema: bool = True,
    ) -> Dict[str, Any]:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if use_json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_cls.__name__,
                    "strict": True,
                    "schema": schema_cls.model_json_schema(),
                },
            }
        else:
            body["response_format"] = {"type": "json_object"}

        if self.disable_thinking:
            body["think"] = False
            body["chat_template_kwargs"] = {"enable_thinking": False}
        return body

    def generate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 2,
    ) -> T:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        use_json_schema = True
        last_err: Optional[Exception] = None

        with httpx.Client(timeout=self.timeout_sec) as client:
            for attempt in range(retries + 1):
                body = self._build_body(
                    messages,
                    schema_cls,
                    temperature=temperature if attempt == 0 else 0.1,
                    max_tokens=max_tokens,
                    use_json_schema=use_json_schema,
                )
                try:
                    resp = client.post(
                        f"{self.base_url}/chat/completions",
                        headers=self._headers(),
                        json=body,
                    )
                    if resp.status_code == 400 and use_json_schema:
                        use_json_schema = False
                        continue
                    resp.raise_for_status()
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    return schema_cls.model_validate_json(strip_json_fences(content))
                except Exception as exc:
                    last_err = exc
                    messages.append(
                        {
                            "role": "user",
                            "content": f"上次输出 JSON 校验失败：{str(exc)[:220]}。请严格修正字段名、枚举ID和数值范围后重新输出完整 JSON。",
                        }
                    )
        raise RuntimeError(f"OpenAICompatBackend 结构化生成失败 ({schema_cls.__name__}): {last_err}")

    async def agenerate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 2,
    ) -> T:
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.max_concurrency)

        messages: List[Dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]
        use_json_schema = True
        last_err: Optional[Exception] = None

        async with self._sem:
            async with httpx.AsyncClient(timeout=self.timeout_sec) as client:
                for attempt in range(retries + 1):
                    body = self._build_body(
                        messages,
                        schema_cls,
                        temperature=temperature if attempt == 0 else 0.1,
                        max_tokens=max_tokens,
                        use_json_schema=use_json_schema,
                    )
                    try:
                        resp = await client.post(
                            f"{self.base_url}/chat/completions",
                            headers=self._headers(),
                            json=body,
                        )
                        if resp.status_code == 400 and use_json_schema:
                            use_json_schema = False
                            continue
                        resp.raise_for_status()
                        data = resp.json()
                        content = data["choices"][0]["message"]["content"]
                        return schema_cls.model_validate_json(strip_json_fences(content))
                    except Exception as exc:
                        last_err = exc
                        messages.append(
                            {
                                "role": "user",
                                "content": f"上次输出 JSON 校验失败：{str(exc)[:220]}。请严格修正字段后重新输出完整 JSON。",
                            }
                        )
        raise RuntimeError(f"OpenAICompatBackend 异步结构化生成失败 ({schema_cls.__name__}): {last_err}")


class CallableHeuristicBackend(LLMBackend):
    """Lightweight deterministic fallback wrapper for extension libraries."""

    name = "heuristic"

    def __init__(self, handler: Callable[[Dict[str, Any], Type[BaseModel]], BaseModel], name: str = "heuristic") -> None:
        self._handler = handler
        self.name = name

    def is_available(self) -> bool:
        return True

    def generate_structured(
        self,
        system_prompt: str,
        user_payload: Dict[str, Any],
        schema_cls: Type[T],
        temperature: float = 0.2,
        max_tokens: int = 2800,
        retries: int = 2,
    ) -> T:
        res = self._handler(user_payload, schema_cls)
        if isinstance(res, schema_cls):
            return res
        return schema_cls.model_validate(res)


def create_extension_llm_backend(
    cfg: Optional[LLMConfig],
    heuristic_fallback: LLMBackend,
) -> LLMBackend:
    """Resolve OpenAI-compatible backend or fall back cleanly to deterministic heuristic."""
    use_cfg = cfg or LLMConfig()
    if use_cfg.mode == "cpu_only":
        return heuristic_fallback
    backend = OpenAICompatBackend(
        base_url=use_cfg.base_url,
        model=use_cfg.model,
        api_key=use_cfg.api_key,
        timeout_sec=use_cfg.timeout_sec,
        max_concurrency=use_cfg.max_concurrency,
        disable_thinking=use_cfg.disable_thinking,
    )
    if backend.is_available():
        return backend
    if use_cfg.mode == "force_llm":
        raise RuntimeError(f"无法连接 OpenAI 兼容推理服务: {use_cfg.base_url}")
    return heuristic_fallback
