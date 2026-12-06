import json
import httpx
import pytest
from types import SimpleNamespace

from agent import core
from agent.graph import SCHEMAS


@pytest.mark.parametrize("endpoint", [
    "https://sample.openai.azure.com",
    "https://sample.services.ai.azure.com",
    "https://sample.openai.azure.com/openai/v1/",
])
def test_azure_v1_url(endpoint):
    expected = endpoint.rstrip("/")
    if not expected.endswith("/openai/v1"):
        expected += "/openai/v1"
    assert core.azure_openai_base_url(endpoint) == expected + "/"


def azure_model(monkeypatch, response_handler):
    client = httpx.Client(headers={"api-key": "test-key-not-a-real-secret"},
                          transport=httpx.MockTransport(response_handler))
    monkeypatch.setattr(core, "LLM_PROVIDER", "azure_openai")
    monkeypatch.setenv("LLM_PROVIDER", "azure_openai")
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://sample.services.ai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key-not-a-real-secret")
    monkeypatch.setenv("AZURE_OPENAI_DEPLOYMENT", "gpt-5-mini-georgia")
    monkeypatch.setenv("LLM_TIMEOUT_S", "180")
    return core.create_llm(http_client=client), client


def test_azure_uses_deployment_api_key_and_parses_tool_schema(monkeypatch):
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, json={
            "id": "chatcmpl-test", "object": "chat.completion", "created": 1,
            "model": "gpt-5-mini-georgia", "choices": [{
                "index": 0, "finish_reason": "tool_calls", "message": {
                    "role": "assistant", "content": None, "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "search_service_hall", "arguments": '{"query":"passport"}'},
                    }],
                },
            }],
        })

    model, client = azure_model(monkeypatch, respond)
    result = core.invoke_or_none(model.bind_tools(SCHEMAS["law"]), "Find passport procedure")
    request = requests[0]
    assert str(request.url) == "https://sample.services.ai.azure.com/openai/v1/chat/completions"
    assert request.headers["api-key"] == "test-key-not-a-real-secret"
    body = json.loads(request.read())
    assert body["model"] == "gpt-5-mini-georgia"
    assert body["reasoning_effort"] == "minimal"
    assert "timeout" not in body
    assert "max_completion_tokens" not in body
    assert model.request_timeout == 60
    assert "test-key-not-a-real-secret" not in repr(model)
    assert result.tool_calls[0]["name"] == "search_service_hall"
    assert result.tool_calls[0]["args"] == {"query": "passport"}
    copied = core.copy_llm(model, {"num_predict": 900})
    assert "max_completion_tokens" not in copied._get_request_payload("test")
    client.close()


@pytest.mark.parametrize("failure", ["network", "timeout", "api", "json"])
def test_azure_failures_return_none_without_real_requests(monkeypatch, failure):
    def respond(request):
        if failure == "network":
            raise httpx.ConnectError("offline", request=request)
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        if failure == "api":
            return httpx.Response(503, json={"error": {"message": "unavailable", "type": "server_error"}})
        return httpx.Response(200, content=b"{")

    model, client = azure_model(monkeypatch, respond)
    assert core.invoke_or_none(model, "hello") is None
    client.close()


def test_empty_truncated_answer_is_not_reported_as_missing_information(monkeypatch):
    class EmptyModel:
        def with_config(self, **kwargs):
            return self

        def invoke(self, *args, **kwargs):
            return SimpleNamespace(content="", response_metadata={"finish_reason": "length"})

    monkeypatch.setattr(core, "same_language_hits", lambda hits, lg: hits)
    monkeypatch.setattr(core, "compress", lambda *args: "Relevant legal passage")
    monkeypatch.setitem(core.ANSWER_LLM, "en", EmptyModel())
    result = core.answer("question?", [("passage", {"title": "Article", "source": "url"}, 0.9)], "en")
    assert result["text"] == core.INCOMPLETE["en"]


def test_azure_answer_does_not_apply_local_context_budget(monkeypatch):
    budgets = []
    monkeypatch.setattr(core, "same_language_hits", lambda hits, lg: hits)
    monkeypatch.setattr(core, "compress", lambda question, hits, budget: budgets.append(budget) or "Full context")
    monkeypatch.setitem(core.ANSWER_LLM, "en", core.ChatOpenAI(model="gpt-5-mini", api_key="test-key"))
    monkeypatch.setattr(core, "invoke_or_none", lambda *args, **kwargs: SimpleNamespace(content="Answer.", response_metadata={}))
    core.answer("question?", [("passage", {"title": "Article", "source": "url"}, 0.9)], "en")
    assert budgets == [None]
