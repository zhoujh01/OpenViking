# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Tests for the Volcengine knowledge-base rerank client."""

import json
from unittest.mock import patch

import httpx
import pytest
from pydantic import ValidationError

from openviking.models.rerank import RerankClient
from openviking.models.rerank.viking_knowledge_rerank import VikingKnowledgeRerankClient
from openviking_cli.utils.config.rerank_config import RerankConfig

DEFAULT_HOST = "api-knowledgebase.mlp.cn-beijing.volces.com"
PATH = "/api/knowledge/service/rerank"


def _success(scores, token_usage=None):
    data = {"scores": scores}
    if token_usage is not None:
        data["token_usage"] = token_usage
    return {
        "code": 0,
        "message": "success",
        "request_id": "req-1",
        "data": data,
    }


def _install_transport(monkeypatch, responses):
    """Route real httpx calls through MockTransport and capture requests."""
    seen = []
    real_client = httpx.Client

    def handle(request):
        seen.append(request)
        item = responses[len(seen) - 1]
        if isinstance(item, Exception):
            raise item
        return item

    transport = httpx.MockTransport(handle)
    monkeypatch.setattr(
        "openviking.models.rerank.viking_knowledge_rerank.httpx.Client",
        lambda **kwargs: real_client(transport=transport, **kwargs),
    )
    return seen


@pytest.fixture
def signed(monkeypatch):
    calls = []

    def fake_sign(**kwargs):
        calls.append(kwargs)
        return {
            "X-Date": "20261231T000000Z",
            "Authorization": "HMAC-SHA256 fake",
        }

    monkeypatch.setattr(
        "openviking.models.rerank.viking_knowledge_rerank.sign_request",
        fake_sign,
    )
    return calls


def test_rerank_batch_sends_knowledge_request_and_returns_scores(monkeypatch, signed):
    seen = _install_transport(
        monkeypatch,
        [httpx.Response(200, json=_success([0.9, 0.2], token_usage=42))],
    )
    client = VikingKnowledgeRerankClient(ak="test-ak", sk="test-sk")
    with patch.object(client, "update_token_usage") as update_usage:
        scores = client.rerank_batch("query", ["doc A", "doc B"])

    assert scores == [0.9, 0.2]
    assert len(seen) == 1
    request = seen[0]
    assert request.method == "POST"
    assert str(request.url) == f"https://{DEFAULT_HOST}{PATH}"
    assert json.loads(request.content) == {
        "rerank_model": "doubao-seed-rerank",
        "datas": [
            {"query": "query", "content": "doc A"},
            {"query": "query", "content": "doc B"},
        ],
    }
    assert request.headers["Host"] == DEFAULT_HOST
    assert request.headers["Authorization"] == "HMAC-SHA256 fake"

    assert len(signed) == 1
    signed_call = signed[0]
    assert signed_call["method"] == "POST"
    assert signed_call["host"] == DEFAULT_HOST
    assert signed_call["path"] == PATH
    assert signed_call["body"] == request.content
    assert signed_call["credential"].access_key == "test-ak"
    assert signed_call["credential"].secret_key == "test-sk"
    assert signed_call["credential"].service == "air"
    assert signed_call["credential"].region == "cn-beijing"

    update_usage.assert_called_once()
    kwargs = update_usage.call_args.kwargs
    assert kwargs["model_name"] == "doubao-seed-rerank"
    assert kwargs["provider"] == "viking_knowledge"
    assert kwargs["prompt_tokens"] == 42
    assert kwargs["completion_tokens"] == 0


def test_instruction_is_forwarded_as_rerank_instruction(monkeypatch, signed):
    seen = _install_transport(monkeypatch, [httpx.Response(200, json=_success([0.5]))])
    client = VikingKnowledgeRerankClient(ak="ak", sk="sk", instruction="custom instruction")
    assert client.rerank_batch("query", ["doc"]) == [0.5]
    body = json.loads(seen[0].content)
    assert body["rerank_instruction"] == "custom instruction"


def test_proxy_host_and_region_are_used(monkeypatch, signed):
    seen = _install_transport(monkeypatch, [httpx.Response(200, json=_success([0.5]))])
    client = VikingKnowledgeRerankClient(
        ak="composite-ak",
        sk="sk",
        host="multi-cloud.byted.org",
        region="ap-southeast-1",
    )
    assert client.rerank_batch("query", ["doc"]) == [0.5]
    assert str(seen[0].url) == f"https://multi-cloud.byted.org{PATH}"
    assert seen[0].headers["Host"] == "multi-cloud.byted.org"
    assert signed[0]["host"] == "multi-cloud.byted.org"
    assert signed[0]["credential"].region == "ap-southeast-1"


def test_host_normalization(monkeypatch, signed):
    _install_transport(monkeypatch, [httpx.Response(200, json=_success([0.5]))])
    client = VikingKnowledgeRerankClient(ak="ak", sk="sk", host="https://multi-cloud.byted.org/")
    assert client.host == "multi-cloud.byted.org"


def test_empty_documents_returns_empty_without_request(monkeypatch, signed):
    seen = _install_transport(monkeypatch, [])
    client = VikingKnowledgeRerankClient(ak="ak", sk="sk")
    assert client.rerank_batch("query", []) == []
    assert seen == []
    assert signed == []


def test_documents_over_200_are_chunked_and_scores_concatenated(monkeypatch, signed):
    documents = [f"doc {index}" for index in range(450)]
    responses = [
        httpx.Response(200, json=_success([0.1] * 200, token_usage=10)),
        httpx.Response(200, json=_success([0.2] * 200, token_usage=20)),
        httpx.Response(200, json=_success([0.3] * 50, token_usage=30)),
    ]
    seen = _install_transport(monkeypatch, responses)
    client = VikingKnowledgeRerankClient(ak="ak", sk="sk")
    with patch.object(client, "update_token_usage") as update_usage:
        scores = client.rerank_batch("query", documents)

    assert scores == [0.1] * 200 + [0.2] * 200 + [0.3] * 50
    assert len(seen) == 3
    assert [len(json.loads(request.content)["datas"]) for request in seen] == [200, 200, 50]
    assert len(signed) == 3
    update_usage.assert_called_once()
    assert update_usage.call_args.kwargs["prompt_tokens"] == 60


def test_chunk_failure_degrades_whole_batch(monkeypatch, signed):
    responses = [
        httpx.Response(200, json=_success([0.1] * 200, token_usage=10)),
        httpx.Response(200, json={"code": 1000002, "message": "invalid", "request_id": "req-2"}),
    ]
    _install_transport(monkeypatch, responses)
    client = VikingKnowledgeRerankClient(ak="ak", sk="sk")
    with patch.object(client, "update_token_usage") as update_usage:
        assert client.rerank_batch("query", [f"doc {index}" for index in range(250)]) is None
    update_usage.assert_not_called()


def test_missing_token_usage_falls_back_to_estimate(monkeypatch, signed):
    _install_transport(monkeypatch, [httpx.Response(200, json=_success([0.9, 0.1]))])
    client = VikingKnowledgeRerankClient(ak="ak", sk="sk")
    with (
        patch.object(client, "_estimate_tokens", return_value=1),
        patch.object(client, "update_token_usage") as update_usage,
    ):
        assert client.rerank_batch("query", ["doc A", "doc B"]) == [0.9, 0.1]
    assert update_usage.call_args.kwargs["prompt_tokens"] == 3


@pytest.mark.parametrize(
    "payload",
    [
        {"code": 1000001, "message": "auth failed", "request_id": "req-1"},
        {"code": 1000002, "message": "invalid request", "request_id": "req-1"},
        {"code": 300004, "message": "quota exceeded", "request_id": "req-1"},
        {"code": 1000028, "message": "internal error", "request_id": "req-1"},
        {"code": 0, "message": "success"},
        {"code": 0, "data": {}},
        {"code": 0, "data": {"scores": [0.9]}},
        {"code": 0, "data": {"scores": ["bad", 0.2]}},
        {"code": 0, "data": {"scores": [True, 0.2]}},
        b'{"code":0,"data":{"scores":[NaN,0.2]}}',
        b'{"code":0,"data":{"scores":[Infinity,0.2]}}',
        ["not", "a", "dict"],
    ],
)
def test_invalid_responses_degrade_to_none(monkeypatch, signed, payload):
    response = (
        httpx.Response(200, content=payload)
        if isinstance(payload, bytes)
        else httpx.Response(200, json=payload)
    )
    _install_transport(monkeypatch, [response])
    client = VikingKnowledgeRerankClient(ak="ak", sk="sk")
    assert client.rerank_batch("query", ["doc A", "doc B"]) is None


def test_http_error_degrades_to_none(monkeypatch, signed):
    _install_transport(monkeypatch, [httpx.Response(403, json={"code": 1000001})])
    client = VikingKnowledgeRerankClient(ak="ak", sk="sk")
    assert client.rerank_batch("query", ["doc A"]) is None


def test_invalid_json_degrades_to_none(monkeypatch, signed):
    _install_transport(monkeypatch, [httpx.Response(200, content=b"not-json")])
    client = VikingKnowledgeRerankClient(ak="ak", sk="sk")
    assert client.rerank_batch("query", ["doc A"]) is None


def test_close_closes_http_client():
    with patch("openviking.models.rerank.viking_knowledge_rerank.httpx.Client") as mock_cls:
        client = VikingKnowledgeRerankClient(ak="ak", sk="sk")
        client.close()
    mock_cls.return_value.close.assert_called_once()


def test_from_config_builds_knowledge_client(monkeypatch, signed):
    seen = _install_transport(monkeypatch, [httpx.Response(200, json=_success([0.5]))])
    config = RerankConfig(
        provider="viking_knowledge",
        ak="composite-ak",
        sk="sk",
        host="multi-cloud.byted.org",
        region="ap-southeast-1",
        instruction="rank it",
        timeout=12,
    )
    client = RerankClient.from_config(config)
    assert isinstance(client, VikingKnowledgeRerankClient)
    assert client.ak == "composite-ak"
    assert client.host == "multi-cloud.byted.org"
    assert client.region == "ap-southeast-1"
    assert client.instruction == "rank it"
    assert client._client.timeout.read == 12
    assert client.rerank_batch("query", ["doc"]) == [0.5]
    assert json.loads(seen[0].content)["rerank_instruction"] == "rank it"
    client.close()


def test_viking_knowledge_requires_ak_and_sk():
    with pytest.raises(ValidationError, match="ak.*sk"):
        RerankConfig(provider="viking_knowledge", ak="ak")
    with pytest.raises(ValidationError, match="ak.*sk"):
        RerankConfig(provider="viking_knowledge", sk="sk")


def test_viking_knowledge_instruction_max_length():
    with pytest.raises(ValidationError):
        RerankConfig(provider="viking_knowledge", ak="ak", sk="sk", instruction="x" * 1025)


def test_vikingdb_auto_detection_remains_unchanged():
    config = RerankConfig(ak="test-ak", sk="test-sk")
    assert type(RerankClient.from_config(config)) is RerankClient
