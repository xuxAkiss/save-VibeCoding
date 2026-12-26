"""ECNU / OpenAI-compatible HTTP client with strict JSON parsing and token accounting."""

from __future__ import annotations

import json
import re
import time
from abc import ABC, abstractmethod
from typing import Any
import httpx
from pydantic import BaseModel

from src.config import Settings
from src.schemas import UsageStats


class MissingAPIKeyError(RuntimeError):
    """Raised when DEEPSEEK_API_KEY is missing or left as template placeholder."""


class LLMClientError(RuntimeError):
    """Raised when the LLM backend fails after configured retries."""


class LLMResponse(BaseModel):
    """Parsed JSON response plus exact token and latency stats."""

    parsed_json: dict[str, Any]
    raw_text: str
    usage: UsageStats


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from raw LLM text output."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Empty LLM response text.")

    # Strip optional reasoning tags if model emits <think>...</think>.
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned, flags=re.IGNORECASE).strip()

    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = cleaned[start : end + 1]
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed

    raise ValueError(f"Could not parse valid JSON object from output: {text[:240]}")


class BaseLLMClient(ABC):
    """Abstract interface implemented by OpenAICompatClient and offline test doubles."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.total_usage = UsageStats()

    @abstractmethod
    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        role_tag: str = "generic",
        temperature: float | None = None,
    ) -> LLMResponse:
        """Send a chat completion request expecting a valid JSON object response."""

    def reset_usage(self) -> None:
        self.total_usage = UsageStats()


class OpenAICompatClient(BaseLLMClient):
    """HTTPX-based ECNU / DeepSeek OpenAI-compatible client calling /chat/completions with JSON mode."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.load()
        super().__init__(model_name=self.settings.deepseek_model)
        is_local = any(
            h in self.settings.deepseek_base_url
            for h in ("127.0.0.1", "localhost", "::1")
        )
        # Avoid local HTTP proxy interception for localhost; also allow clean direct fallback for campus API.
        self._http = httpx.Client(
            timeout=self.settings.timeout_seconds,
            trust_env=not is_local,
        )
        self._direct_http = httpx.Client(
            timeout=self.settings.timeout_seconds,
            trust_env=False,
        )

    def close(self) -> None:
        self._http.close()
        self._direct_http.close()

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        role_tag: str = "generic",
        temperature: float | None = None,
    ) -> LLMResponse:
        if not self.settings.has_valid_api_key():
            raise MissingAPIKeyError(
                "未检测到有效的 DEEPSEEK_API_KEY。请在项目根目录将 .env.example 复制为 .env 并填入 API Key（支持华师大 ECNU AI、DeepSeek 官方或任意 OpenAI 兼容接口）。"
            )

        url = f"{self.settings.deepseek_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.settings.deepseek_api_key}",
            "Content-Type": "application/json",
        }
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]
        temp = self.settings.temperature if temperature is None else temperature

        last_err: Exception | None = None
        cumulative_call_usage = UsageStats()
        client_to_use = self._http

        for attempt in range(self.settings.max_retries + 1):
            payload = {
                "model": self.settings.deepseek_model,
                "messages": messages,
                "temperature": temp,
                "response_format": {"type": "json_object"},
            }
            t0 = time.perf_counter()
            try:
                resp = client_to_use.post(url, headers=headers, json=payload)
                elapsed_ms = int((time.perf_counter() - t0) * 1000)

                if resp.status_code in (429, 500, 502, 503, 504):
                    last_err = LLMClientError(
                        f"API HTTP {resp.status_code} ({role_tag}): {resp.text[:300]}"
                    )
                    if attempt < self.settings.max_retries:
                        time.sleep(1.8 * (attempt + 1))
                        continue
                    raise last_err

                if resp.status_code >= 400:
                    raise LLMClientError(
                        f"API 请求失败 HTTP {resp.status_code}: {resp.text[:400]}"
                    )

                body = resp.json()
                raw_text = body["choices"][0]["message"]["content"]
                usage_raw = body.get("usage", {})
                call_usage = UsageStats(
                    prompt_tokens=int(usage_raw.get("prompt_tokens", 0)),
                    completion_tokens=int(usage_raw.get("completion_tokens", 0)),
                    total_tokens=int(
                        usage_raw.get(
                            "total_tokens",
                            int(usage_raw.get("prompt_tokens", 0))
                            + int(usage_raw.get("completion_tokens", 0)),
                        )
                    ),
                    llm_calls=1,
                    tool_calls=0,
                    elapsed_ms=elapsed_ms,
                )
                cumulative_call_usage.add_inplace(call_usage)
                self.total_usage.add_inplace(call_usage)

                parsed = extract_json_object(raw_text)
                return LLMResponse(
                    parsed_json=parsed,
                    raw_text=raw_text,
                    usage=cumulative_call_usage,
                )
            except httpx.RequestError as req_exc:
                last_err = req_exc
                # If system HTTP proxy failed to tunnel to campus ECNU endpoint, switch to trust_env=False direct.
                client_to_use = self._direct_http
                if attempt < self.settings.max_retries:
                    time.sleep(1.0)
                    continue
                break
            except (ValueError, KeyError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt < self.settings.max_retries:
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "上一条输出不是合法的纯 JSON 对象。请严格仅输出一个符合 schema 的 JSON 对象，"
                                f"错误原因：{exc}"
                            ),
                        }
                    )
                    continue
                break

        raise LLMClientError(f"LLM API 调用失败 ({role_tag}): {last_err}")


# Alias for backward compatibility
DeepSeekClient = OpenAICompatClient
