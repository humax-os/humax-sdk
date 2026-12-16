"""Per-node models and call receipts in the LangGraph and OpenAI Agents SDK adapters (contract version 6)."""
import asyncio
import importlib
from types import SimpleNamespace

import pytest

from humax_overrides import ENV_FLAG, CallReceipts, Node, resolve, respond

ON = {ENV_FLAG: "true"}


def importable(*names):
    try:
        for name in names:
            importlib.import_module(name)
    except Exception:
        return False
    return True


langchain = pytest.mark.skipif(not importable("langchain_core"), reason="needs langchain-core")
agents_sdk = pytest.mark.skipif(not importable("agents"), reason="needs openai-agents")


@langchain
def test_langgraph_node_model_kwargs_and_receipts_from_a_fake_chat_model():
    from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
    from langchain_core.messages import AIMessage
    from humax_overrides.langgraph import MAIN_NODE, chat_model_kwargs, receipt_callback

    nodes = {"router": Node("openai:gpt-4.1-mini", max_tokens=200), "answerer": Node("openai:gpt-5-mini")}
    r = resolve({"aq_overrides": {"nodes": {"answerer": {"model_id": "openai:o4-mini", "reasoning_effort": "low"}}}},
                env=ON, provider="auto", system_prompt="p", model_id="openai:gpt-4.1-mini",
                allowed_models=["openai:gpt-4.1-mini", "openai:o4-mini"], nodes=nodes)
    assert chat_model_kwargs(r.node("answerer")) == {"model": "o4-mini", "reasoning_effort": "low"}
    assert chat_model_kwargs(r.node("router")) == {"model": "gpt-4.1-mini", "max_tokens": 200}
    receipts = CallReceipts()
    reply = AIMessage(content="ok", usage_metadata={"input_tokens": 12, "output_tokens": 3, "total_tokens": 15})
    fake = GenericFakeChatModel(messages=iter([reply, AIMessage(content="no usage")]),
                                callbacks=[receipt_callback(receipts, "answerer", r.node("answerer"))])
    fake.invoke("hi")
    fake.invoke("again")
    calls = respond("ok", r, calls=receipts)["aq"]["calls"]
    assert [(c["node"], c["model_id"], c["tokens_in"], c["tokens_out"], c["reasoning_effort"]) for c in calls] == [
        ("answerer", "openai:o4-mini", 12, 3, "low"), ("answerer", "openai:o4-mini", None, None, "low")]
    assert MAIN_NODE == "agent"


@langchain
@pytest.mark.skipif(not importable("langchain_openai"), reason="needs langchain-openai")
def test_langgraph_chat_model_for_a_node_attaches_the_receipt_callback(monkeypatch):
    from humax_overrides.langgraph import chat_model

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    r = resolve({"prompt": "x"}, env=ON, provider="auto", system_prompt="p", model_id="openai:gpt-4.1-mini",
                allowed_models=[], nodes={"router": Node("openai:gpt-4.1-nano", max_tokens=50)})
    model = chat_model(r, node="router", receipts=CallReceipts(), timeout=5)
    assert model.model_name == "gpt-4.1-nano" and len(model.callbacks) == 1


@agents_sdk
def test_openai_agents_nodes_keep_their_instructions_and_record_each_call():
    from agents import Agent, ModelSettings
    from humax_overrides.openai_agents import apply, apply_node, describe_agent, receipt_hooks, resolve_for_agent

    billing = Agent(name="billing", instructions="billing prompt", model="gpt-4.1-mini",
                    model_settings=ModelSettings(max_tokens=300))
    triage = Agent(name="triage", instructions="triage prompt", model="gpt-4.1-mini", handoffs=[billing])
    allowed = ["gpt-4.1-mini", "gpt-5-mini"]
    payload = {"aq_overrides": {"nodes": {"billing": {"model_id": "gpt-5-mini", "reasoning_effort": "low"}}}}
    resolved = resolve_for_agent(payload, triage, allowed_models=allowed, env=ON, nodes=[billing])
    node = apply_node(billing, resolved)
    assert (node.name, node.instructions, node.model) == ("billing", "billing prompt", "gpt-5-mini")
    assert node.model_settings.max_tokens == 300 and node.model_settings.reasoning.effort == "low"
    assert billing.model == "gpt-4.1-mini" and apply(triage, resolved).model == "gpt-4.1-mini"
    described = describe_agent({"aq_describe": True}, triage, allowed_models=allowed, env=ON, nodes=[billing])
    assert described["aq"]["describe"]["nodes"] == {"billing": {"model_id": "gpt-4.1-mini", "max_tokens": 300}}

    receipts = CallReceipts()
    hooks = receipt_hooks(receipts)
    usage = SimpleNamespace(requests=1, input_tokens=40, output_tokens=9)
    asyncio.run(hooks.on_llm_end(None, apply(triage, resolved), SimpleNamespace(usage=usage)))
    asyncio.run(hooks.on_llm_end(None, node, SimpleNamespace(usage=SimpleNamespace(requests=0, input_tokens=0,
                                                                                   output_tokens=0))))
    calls = respond("ok", resolved, calls=receipts)["aq"]["calls"]
    assert [(c["node"], c["model_id"], c["tokens_in"], c["max_tokens"], c["reasoning_effort"]) for c in calls] == [
        ("triage", "gpt-4.1-mini", 40, None, None), ("billing", "gpt-5-mini", None, 300, "low")]


@agents_sdk
def test_openai_agents_refuse_an_unknown_node():
    from agents import Agent
    from humax_overrides import OverrideError
    from humax_overrides.openai_agents import resolve_for_agent

    triage = Agent(name="triage", instructions="p", model="gpt-4.1-mini")
    billing = Agent(name="billing", instructions="b", model="gpt-4.1-mini")
    with pytest.raises(OverrideError, match="Unknown node refunds"):
        resolve_for_agent({"aq_overrides": {"nodes": {"refunds": {"max_tokens": 10}}}}, triage, allowed_models=[],
                          env=ON, nodes=[billing])
    with pytest.raises(ValueError, match="Two node agents"):
        resolve_for_agent({}, triage, allowed_models=[], env=ON, nodes=[billing, billing])
