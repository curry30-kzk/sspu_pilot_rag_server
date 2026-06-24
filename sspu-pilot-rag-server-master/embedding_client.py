from typing import Iterable, List
import os

import numpy as np
import requests

from config import Config


DEFAULT_EMBED_API_URL = "http://10.100.1.93:12366/v1/embeddings"
DEFAULT_EMBED_MODEL = "/models/Qwen3-Embedding-8B"
DEFAULT_EMBED_TIMEOUT = 120


def _get_embed_api_url() -> str:
    url = (
        os.getenv("EMBED_API_BASE")
        or getattr(Config, "EMBED_API_BASE", None)
        or DEFAULT_EMBED_API_URL
    )
    return str(url).strip()


def _get_embed_model() -> str:
    model = (
        os.getenv("EMBED_MODEL")
        or getattr(Config, "EMBED_MODEL", None)
        or DEFAULT_EMBED_MODEL
    )
    return str(model).strip()


def _get_timeout() -> int:
    value = os.getenv("EMBED_TIMEOUT") or getattr(Config, "EMBED_TIMEOUT", None) or DEFAULT_EMBED_TIMEOUT
    try:
        return int(value)
    except Exception:
        return DEFAULT_EMBED_TIMEOUT


def _build_headers() -> dict:
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv("EMBED_API_KEY") or getattr(Config, "EMBED_API_KEY", None)
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def get_embeddings(texts: Iterable[str]) -> np.ndarray:
    """
    调用 Qwen3-Embedding-8B 向量服务。
    输入: list[str] 或 str
    返回: numpy.ndarray [n, d]
    """
    if isinstance(texts, str):
        texts = [texts]
    texts = [str(t or "") for t in texts]
    if not texts:
        return np.zeros((0, 0), dtype="float32")

    payload = {
        "model": _get_embed_model(),
        "input": texts,
    }

    try:
        print("[EMBED DEBUG] api =", repr(_get_embed_api_url()))
        print("[EMBED DEBUG] model =", repr(payload["model"]))

        resp = requests.post(
            _get_embed_api_url(),
            json=payload,
            headers=_build_headers(),
            timeout=_get_timeout(),
        )
        resp.raise_for_status()
        data = resp.json()

        if "data" not in data or not isinstance(data["data"], list):
            raise ValueError(f"Unexpected embedding response: {data}")

        sorted_items = sorted(data["data"], key=lambda x: x.get("index", 0))
        vectors: List[np.ndarray] = [
            np.array(item["embedding"], dtype="float32") for item in sorted_items
        ]

        if not vectors:
            return np.zeros((0, 0), dtype="float32")

        return np.vstack(vectors)
    except Exception as exc:
        raise RuntimeError(f"调用 embedding API 失败: {exc}")
