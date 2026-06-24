import json
import os
import re
from typing import Generator, Iterable

import requests

from config import Config


THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
DEFAULT_LLM_API_BASE = "http://10.100.1.93:12365/v1"
DEFAULT_LLM_MODEL = "/models/Qwen2.5-72B-Instruct"


def clean_think_content(text: str) -> str:
    """清理掉 <think> 或显式思考内容。"""
    if not text:
        return ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"(?i)(^|\n)\s*(think|thought|思考)\s*[:：].*?(?=\n|$)", "", text, flags=re.DOTALL)
    text = re.sub(r"<\s*思考\s*>.*?<\s*/\s*思考\s*>", "", text, flags=re.DOTALL)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


class IncrementalThinkFilter:
    """增量过滤 <think>...</think>，用于流式输出。"""

    def __init__(self) -> None:
        self.pending = ""
        self.in_think = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""

        self.pending += chunk
        output_parts = []

        while self.pending:
            if self.in_think:
                end_idx = self.pending.lower().find(THINK_CLOSE)
                if end_idx == -1:
                    keep_tail = max(0, len(self.pending) - (len(THINK_CLOSE) - 1))
                    self.pending = self.pending[keep_tail:]
                    break
                self.pending = self.pending[end_idx + len(THINK_CLOSE):]
                self.in_think = False
                continue

            start_idx = self.pending.lower().find(THINK_OPEN)
            if start_idx == -1:
                keep_tail = len(THINK_OPEN) - 1
                if len(self.pending) <= keep_tail:
                    break
                output_parts.append(self.pending[:-keep_tail])
                self.pending = self.pending[-keep_tail:]
                break

            if start_idx > 0:
                output_parts.append(self.pending[:start_idx])
            self.pending = self.pending[start_idx + len(THINK_OPEN):]
            self.in_think = True

        return "".join(output_parts)

    def finalize(self) -> str:
        if self.in_think:
            self.pending = ""
            return ""
        tail = self.pending
        self.pending = ""
        return tail.replace(THINK_OPEN, "").replace(THINK_CLOSE, "")


def _get_llm_api_base() -> str:
    base = (
        os.getenv("LLM_API_BASE")
        or getattr(Config, "LLM_API_BASE", None)
        or DEFAULT_LLM_API_BASE
    )
    return str(base).rstrip("/")


def _get_llm_model() -> str:
    model = (
        os.getenv("LLM_MODEL")
        or getattr(Config, "LLM_MODEL", None)
        or DEFAULT_LLM_MODEL
    )
    return str(model).strip()


def _build_headers() -> dict:
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv("LLM_API_KEY") or getattr(Config, "LLM_API_KEY", None)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def _debug_models_endpoint() -> None:
    try:
        resp = requests.get(
            f"{_get_llm_api_base()}/models",
            headers=_build_headers(),
            timeout=15,
        )
        print("[LLM DEBUG] models endpoint says:", resp.text)
    except Exception as exc:
        print("[LLM DEBUG] models endpoint check failed:", exc)


def _extract_text_from_content(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if item.get("type") == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif isinstance(item.get("content"), str):
                    parts.append(item["content"])
        return "".join(parts)
    if isinstance(content, dict):
        if isinstance(content.get("text"), str):
            return content["text"]
        if isinstance(content.get("content"), str):
            return content["content"]
    return str(content)


def _extract_text_from_response(data: dict) -> str:
    if not isinstance(data, dict):
        return ""
    choices = data.get("choices") or []
    if not choices:
        return ""
    choice = choices[0] or {}
    msg = choice.get("message") or {}
    text = _extract_text_from_content(msg.get("content"))
    if text:
        return text
    # 兼容少量非标准 openai 格式
    return _extract_text_from_content(choice.get("text"))


def _extract_text_from_stream_event(event: dict) -> str:
    if not isinstance(event, dict):
        return ""
    choices = event.get("choices") or []
    if not choices:
        return ""
    choice = choices[0] or {}
    delta = choice.get("delta") or {}
    if isinstance(delta, dict):
        text = _extract_text_from_content(delta.get("content"))
        if text:
            return text
        # 只取正常 content，不转发 reasoning_content
    return _extract_text_from_content(choice.get("text"))


def _chat_api_url() -> str:
    return f"{_get_llm_api_base()}/chat/completions"


def call_llm(
    messages: Iterable[dict],
    max_tokens: int = 600,
    temperature: float = 0.0,
    timeout: int = 60,
) -> str:
    payload = {
        "model": _get_llm_model(),
        "messages": list(messages),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }

    try:
        print("[LLM DEBUG] api =", repr(_chat_api_url()))
        print("[LLM DEBUG] model =", repr(payload["model"]))
        _debug_models_endpoint()

        resp = requests.post(
            _chat_api_url(),
            json=payload,
            headers=_build_headers(),
            timeout=timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        text = _extract_text_from_response(data)
        cleaned = clean_think_content(text)
        return cleaned or "(无有效内容)"
    except Exception as exc:
        print("[LLM ERROR]", exc)
        if "resp" in locals():
            print("[LLM ERROR] status:", resp.status_code)
            try:
                print("[LLM ERROR] text:", resp.text)
            except Exception:
                pass
        raise RuntimeError(f"LLM 调用失败: {exc}")


def call_llm_stream(
    messages: Iterable[dict],
    max_tokens: int = 600,
    temperature: float = 0.0,
    timeout: int = 120,
) -> Generator[str, None, None]:
    payload = {
        "model": _get_llm_model(),
        "messages": list(messages),
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
    }

    try:
        print("[LLM DEBUG] api =", repr(_chat_api_url()))
        print("[LLM DEBUG] model =", repr(payload["model"]))
        _debug_models_endpoint()

        with requests.post(
            _chat_api_url(),
            json=payload,
            headers=_build_headers(),
            timeout=timeout,
            stream=True,
        ) as resp:
            resp.raise_for_status()

            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue

                data_str = line[5:].strip()
                if not data_str:
                    continue
                if data_str == "[DONE]":
                    break

                try:
                    event = json.loads(data_str)
                except json.JSONDecodeError:
                    continue

                text = _extract_text_from_stream_event(event)
                if text:
                    yield text
    except Exception as exc:
        print("[LLM ERROR]", exc)
        if "resp" in locals():
            print("[LLM ERROR] status:", resp.status_code)
            try:
                print("[LLM ERROR] text:", resp.text)
            except Exception:
                pass
        raise RuntimeError(f"LLM 流式调用失败: {exc}")
