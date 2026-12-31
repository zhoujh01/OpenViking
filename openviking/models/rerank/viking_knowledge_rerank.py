# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Volcengine knowledge-base rerank API client."""

import json
import math
import time
from typing import List, Optional

import httpx

import openviking
from openviking.models.rerank.base import RerankBase
from openviking.pysvr.volcengine import Credential, sign_request
from openviking_cli.utils import get_logger

logger = get_logger(__name__)

DEFAULT_HOST = "api-knowledgebase.mlp.cn-beijing.volces.com"
RERANK_PATH = "/api/knowledge/service/rerank"
SERVICE = "air"
MAX_BATCH_SIZE = 200


def _normalize_host(host: Optional[str]) -> str:
    host = (host or "").strip()
    for prefix in ("https://", "http://"):
        if host.startswith(prefix):
            host = host[len(prefix) :]
            break
    host = host.rstrip("/")
    return host or DEFAULT_HOST


class VikingKnowledgeRerankClient(RerankBase):
    """Client for the Volcengine knowledge-base rerank API."""

    def __init__(
        self,
        ak: str,
        sk: str,
        host: Optional[str] = None,
        region: str = "cn-beijing",
        model_name: str = "doubao-seed-rerank",
        instruction: Optional[str] = None,
        timeout: float = 30.0,
    ):
        super().__init__()
        self.ak = ak
        self.sk = sk
        self.host = _normalize_host(host)
        self.region = region
        self.model_name = model_name
        self.instruction = instruction
        self.provider = "viking_knowledge"
        self._user_agent = f"openviking/{openviking.__version__}"
        self._client = httpx.Client(timeout=timeout)

    def rerank_batch(self, query: str, documents: List[str]) -> Optional[List[float]]:
        if not documents:
            return []

        started = time.monotonic()
        scores: List[float] = []
        total_tokens = 0
        for offset in range(0, len(documents), MAX_BATCH_SIZE):
            chunk = documents[offset : offset + MAX_BATCH_SIZE]
            result = self._rerank_chunk(query, chunk)
            if result is None:
                return None
            chunk_scores, chunk_tokens = result
            scores.extend(chunk_scores)
            total_tokens += (
                chunk_tokens
                if chunk_tokens is not None
                else self._estimate_chunk_tokens(query, chunk)
            )

        self.update_token_usage(
            model_name=self.model_name,
            provider=self.provider,
            prompt_tokens=total_tokens,
            completion_tokens=0,
            duration_seconds=time.monotonic() - started,
        )
        return scores

    def _estimate_chunk_tokens(self, query: str, documents: List[str]) -> int:
        return self._estimate_tokens(query) + sum(
            self._estimate_tokens(str(doc)) for doc in documents
        )

    def _rerank_chunk(
        self, query: str, documents: List[str]
    ) -> Optional[tuple[List[float], Optional[int]]]:
        body = {
            "rerank_model": self.model_name,
            "datas": [{"query": query, "content": doc} for doc in documents],
        }
        if self.instruction:
            body["rerank_instruction"] = self.instruction
        payload = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")

        try:
            headers = {
                "Accept": "application/json",
                "Content-Type": "application/json",
                "Host": self.host,
                "User-Agent": self._user_agent,
            }
            headers.update(
                sign_request(
                    method="POST",
                    host=self.host,
                    path=RERANK_PATH,
                    query=None,
                    headers=headers,
                    body=payload,
                    credential=Credential(self.ak, self.sk, SERVICE, self.region),
                )
            )
            response = self._client.post(
                f"https://{self.host}{RERANK_PATH}",
                content=payload,
                headers=headers,
            )
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            logger.info(
                "rerank request rejected; using vector scores http_status_code=%d degraded=true",
                e.response.status_code,
                extra={"http_status_code": e.response.status_code, "degraded": True},
            )
            return None
        except Exception as e:
            logger.info(
                "rerank failed; using vector scores error_type=%s degraded=true",
                type(e).__name__,
                extra={"error_type": type(e).__name__, "degraded": True},
            )
            return None

        try:
            result = response.json()
        except Exception:
            logger.info(
                "rerank response invalid; using vector scores http_status_code=%d degraded=true",
                response.status_code,
                extra={"http_status_code": response.status_code, "degraded": True},
            )
            return None
        if not isinstance(result, dict):
            logger.info(
                "rerank response type invalid; using vector scores http_status_code=%d degraded=true",
                response.status_code,
                extra={"http_status_code": response.status_code, "degraded": True},
            )
            return None

        code = result.get("code")
        if code != 0:
            logger.info(
                "rerank failed; using vector scores error_code=%s degraded=true",
                code,
                extra={
                    "error_code": code,
                    "request_id": result.get("request_id"),
                    "degraded": True,
                },
            )
            return None

        data = result.get("data")
        if not isinstance(data, dict):
            logger.info(
                "rerank data missing; using vector scores degraded=true",
                extra={"degraded": True},
            )
            return None

        raw_scores = data.get("scores")
        if not isinstance(raw_scores, list) or len(raw_scores) != len(documents):
            logger.info(
                "rerank result count mismatch; using vector scores total=%d returned=%d degraded=true",
                len(documents),
                len(raw_scores) if isinstance(raw_scores, list) else 0,
                extra={
                    "total": len(documents),
                    "degraded": True,
                },
            )
            return None

        scores: List[float] = []
        for score in raw_scores:
            if isinstance(score, bool) or not isinstance(score, (int, float)):
                logger.info(
                    "rerank score invalid; using vector scores degraded=true",
                    extra={"degraded": True},
                )
                return None
            value = float(score)
            if not math.isfinite(value):
                logger.info(
                    "rerank score invalid; using vector scores degraded=true",
                    extra={"degraded": True},
                )
                return None
            scores.append(value)

        token_usage = data.get("token_usage")
        tokens = (
            token_usage
            if isinstance(token_usage, int) and not isinstance(token_usage, bool) and token_usage >= 0
            else None
        )
        return scores, tokens

    def close(self):
        self._client.close()

    @classmethod
    def from_config(cls, config) -> Optional["VikingKnowledgeRerankClient"]:
        if not config or not config.is_available():
            return None
        return cls(
            ak=config.ak,
            sk=config.sk,
            host=config.host,
            region=config.region,
            model_name=config.model_name,
            instruction=config.instruction,
            timeout=config.timeout,
        )
