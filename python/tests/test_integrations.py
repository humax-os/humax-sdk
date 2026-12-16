from __future__ import annotations

import importlib

import humax_sdk
import pytest
from humax_sdk import HumaxError, tracing
from humax_sdk import integrations as module
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(module, "_active", {})
    monkeypatch.setattr(tracing, "_provider", None)


def memory_provider() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


class FakeInstrumentor:
    calls: list[dict] = []

    def __init__(self):
        self.is_instrumented_by_opentelemetry = False

    def instrument(self, **kwargs):
        FakeInstrumentor.calls.append(kwargs)
        self.is_instrumented_by_opentelemetry = True

    def uninstrument(self):
        self.is_instrumented_by_opentelemetry = False


@pytest.fixture
def fake(monkeypatch):
    FakeInstrumentor.calls = []
    loaded = []
    monkeypatch.setattr(module, "_load", lambda name: loaded.append(name) or FakeInstrumentor)
    return loaded


def test_instrument_uses_the_provider_from_init_and_is_idempotent(fake):
    provider, _ = memory_provider()
    tracing._provider = provider
    first = humax_sdk.instrument("langgraph")
    again = humax_sdk.instrument("LangChain")
    assert first is again and fake == ["langgraph"]
    assert FakeInstrumentor.calls[0]["tracer_provider"] is provider
    assert humax_sdk.instrumented() == ["langgraph"]


@pytest.mark.parametrize("alias", ["openai-agents", "openai_agents", "OpenAI Agents SDK", "agents"])
def test_aliases_name_the_openai_agents_sdk(fake, alias):
    provider, _ = memory_provider()
    humax_sdk.instrument(alias, tracer_provider=provider, exclusive_processor=False)
    assert fake == ["openai-agents"] and FakeInstrumentor.calls[0]["exclusive_processor"] is False


def test_instrument_needs_init_first(fake):
    with pytest.raises(HumaxError, match="humax.init"):
        humax_sdk.instrument("langgraph")
    assert fake == []


def test_unknown_framework_is_refused(fake):
    with pytest.raises(HumaxError, match="cannot instrument 'crewai'"):
        humax_sdk.instrument("crewai", tracer_provider=TracerProvider())


def test_missing_package_names_the_pip_extra(monkeypatch):
    def missing(name):
        raise ImportError("No module named 'openinference'", name="openinference")

    monkeypatch.setattr(module.importlib, "import_module", missing)
    with pytest.raises(HumaxError) as err:
        humax_sdk.instrument("openai-agents", tracer_provider=TracerProvider())
    assert 'pip install "humax-sdk[openai-agents]"' in str(err.value)
    with pytest.raises(HumaxError, match=r"humax-sdk\[langgraph\]"):
        humax_sdk.instrument("langchain", tracer_provider=TracerProvider())


def test_dependency_conflict_becomes_an_aq_error(monkeypatch):
    class DependencyConflictError(Exception):
        pass

    class Conflicting(FakeInstrumentor):
        def instrument(self, **kwargs):
            raise DependencyConflictError("langchain_core >= 0.1.0 not found")

    monkeypatch.setattr(module, "_load", lambda name: Conflicting)
    with pytest.raises(HumaxError, match="does not fit"):
        humax_sdk.instrument("langgraph", tracer_provider=TracerProvider())
    assert humax_sdk.instrumented() == []


def test_uninstrument_turns_it_off(fake):
    instrumentor = humax_sdk.instrument("langgraph", tracer_provider=TracerProvider())
    humax_sdk.uninstrument("langchain")
    assert instrumentor.is_instrumented_by_opentelemetry is False and humax_sdk.instrumented() == []


def importable(*names: str) -> bool:
    try:
        for name in names:
            importlib.import_module(name)
    except Exception:
        return False
    return True


needs_langchain = pytest.mark.skipif(not importable("openinference.instrumentation.langchain", "langgraph.graph"),
                                     reason='needs pip install "humax-sdk[langgraph]" langgraph')
needs_agents = pytest.mark.skipif(not importable("openinference.instrumentation.openai_agents", "agents"),
                                  reason='needs pip install "humax-sdk[openai-agents]"')


@needs_langchain
def test_real_langgraph_spans_reach_the_provider():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langgraph.graph import START, MessagesState, StateGraph

    provider, exporter = memory_provider()
    instrumentor = humax_sdk.instrument("langgraph", tracer_provider=provider)
    try:
        model = GenericFakeChatModel(messages=iter([AIMessage(content="hello")]))
        graph = StateGraph(MessagesState)
        graph.add_node("model", lambda state: {"messages": [model.invoke(state["messages"])]})
        graph.add_edge(START, "model")
        out = graph.compile().invoke({"messages": [HumanMessage(content="hi")]})
        assert out["messages"][-1].content == "hello"
    finally:
        humax_sdk.uninstrument("langgraph")
    spans = exporter.get_finished_spans()
    assert instrumentor.is_instrumented_by_opentelemetry is False
    assert any(s.attributes.get("openinference.span.kind") == "LLM" for s in spans)
    assert any(s.name == "LangGraph" for s in spans)


@needs_agents
def test_real_openai_agents_spans_reach_the_provider_without_an_openai_key(monkeypatch):
    import asyncio

    from agents import Agent, Runner
    from agents.items import ModelResponse
    from agents.models.interface import Model
    from agents.usage import Usage
    from openai.types.responses import ResponseOutputMessage, ResponseOutputText

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    class Canned(Model):
        async def get_response(self, *args, **kwargs):
            text = ResponseOutputText(type="output_text", text="hello", annotations=[])
            message = ResponseOutputMessage(id="m1", type="message", role="assistant", status="completed",
                                            content=[text])
            return ModelResponse(output=[message], usage=Usage(), response_id=None)

        def stream_response(self, *args, **kwargs):
            raise NotImplementedError

    provider, exporter = memory_provider()
    humax_sdk.instrument("openai-agents", tracer_provider=provider)
    try:
        result = asyncio.run(Runner.run(Agent(name="Helper", instructions="Be brief.", model=Canned()), "hi"))
        assert result.final_output == "hello"
    finally:
        humax_sdk.uninstrument("openai-agents")
    spans = {(s.name, s.attributes.get("openinference.span.kind")) for s in exporter.get_finished_spans()}
    assert {("Agent workflow", "AGENT"), ("Helper", "AGENT")} <= spans
