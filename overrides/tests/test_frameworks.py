"""Provider rules for reasoning effort, and the LangGraph and OpenAI Agents SDK adapters."""
import importlib

import pytest
from humax_overrides import ENV_FLAG, OverrideError, Resolved, openai_reasoning_check, provider_of, resolve

ON = {ENV_FLAG: "true"}
OPENAI = {"system_prompt": "default prompt", "model_id": "openai:gpt-4.1-mini",
          "allowed_models": ["openai:gpt-4.1-mini", "openai:o4-mini", "openai:gpt-5-mini",
                             "bedrock_converse:eu.amazon.nova-2-lite-v1:0", "anthropic:claude-sonnet-4-6",
                             "azure_openai:my-deployment"]}
ARN = "arn:aws:bedrock:eu-central-1:111122223333:inference-profile/eu.amazon.nova-lite-v1:0"


def importable(*names):
    try:
        for name in names:
            importlib.import_module(name)
    except Exception:
        return False
    return True


@pytest.mark.parametrize("model_id,expected", [
    ("openai:gpt-4.1-mini", ("openai", "gpt-4.1-mini")),
    ("openai/gpt-4.1-mini", ("openai", "gpt-4.1-mini")),
    ("azure_openai:my-deployment", ("openai", "my-deployment")),
    ("bedrock_converse:eu.amazon.nova-lite-v1:0", ("bedrock", "eu.amazon.nova-lite-v1:0")),
    ("bedrock:anthropic.claude-sonnet-4-6", ("bedrock", "anthropic.claude-sonnet-4-6")),
    ("anthropic:claude-sonnet-4-6", ("other", "claude-sonnet-4-6")),
    ("litellm/anthropic/claude-sonnet-4-6", ("other", "anthropic/claude-sonnet-4-6")),
    ("gpt-4.1-mini", ("openai", "gpt-4.1-mini")),
    ("o3", ("openai", "o3")),
    ("eu.amazon.nova-lite-v1:0", ("bedrock", "eu.amazon.nova-lite-v1:0")),
    ("openai.gpt-oss-120b-1:0", ("bedrock", "openai.gpt-oss-120b-1:0")),
    (ARN, ("bedrock", ARN)),
])
def test_provider_of_reads_the_prefix_or_the_name(model_id, expected):
    assert provider_of(model_id) == expected


@pytest.mark.parametrize("model", ["gpt-4o", "gpt-4o-mini-2024-07-18", "gpt-4.1", "openai:gpt-4.1-nano", "gpt-4",
                                   "gpt-3.5-turbo", "o1-mini", "gpt-5-chat-latest"])
def test_openai_models_without_reasoning_effort_are_refused(model):
    with pytest.raises(OverrideError, match="does not support reasoning_effort"):
        openai_reasoning_check(model, "low")


@pytest.mark.parametrize("model", ["o3", "o4-mini", "gpt-5", "gpt-5-mini", "gpt-5.1", "openai/o3-mini"])
def test_openai_reasoning_models_take_effort_but_not_sampling(model):
    openai_reasoning_check(model, "high")
    with pytest.raises(OverrideError, match="OpenAI rejects temperature with reasoning"):
        openai_reasoning_check(model, "low", temperature=0.2)
    with pytest.raises(OverrideError, match="temperature and top_p"):
        openai_reasoning_check(model, "low", temperature=0.2, top_p=0.9)


def test_unknown_openai_names_pass_through():
    openai_reasoning_check("my-azure-deployment", "medium", temperature=0.2)
    with pytest.raises(OverrideError, match="low, medium or high"):
        openai_reasoning_check("o3", "max")


def test_default_provider_stays_bedrock():
    r = resolve({"prompt": "x", "aq_overrides": {"reasoning_effort": "low", "max_tokens": 2048}}, env=ON,
                system_prompt="p", model_id="eu.amazon.nova-2-lite-v1:0", allowed_models=[])
    assert r.provider == "bedrock" and r.additional_request_fields["reasoningConfig"]["maxReasoningEffort"] == "low"
    with pytest.raises(OverrideError, match="does not support reasoning_effort"):
        resolve({"aq_overrides": {"reasoning_effort": "low"}}, env=ON, system_prompt="p", model_id="o3",
                allowed_models=[])


def test_openai_provider_sends_effort_as_a_parameter_without_a_bedrock_field():
    r = resolve({"aq_overrides": {"model_id": "openai:o4-mini", "reasoning_effort": "medium", "max_tokens": 900}},
                env=ON, provider="openai", **OPENAI)
    assert (r.model_id, r.provider, r.reasoning_effort, r.max_tokens) == ("openai:o4-mini", "openai", "medium", 900)
    assert r.additional_request_fields is None and r.overrides_applied
    assert r.aq()["reasoning_effort"] == "medium" and r.aq()["max_tokens"] == 900


def test_openai_provider_refuses_effort_on_a_model_without_it_and_with_sampling():
    with pytest.raises(OverrideError, match="does not support"):
        resolve({"aq_overrides": {"reasoning_effort": "low"}}, env=ON, provider="openai", **OPENAI)
    with pytest.raises(OverrideError, match="OpenAI rejects temperature"):
        resolve({"aq_overrides": {"model_id": "openai:gpt-5-mini", "reasoning_effort": "low"}}, env=ON,
                provider="openai", temperature=0.3, **OPENAI)


def test_auto_provider_picks_rules_per_model():
    nova = resolve({"aq_overrides": {"model_id": "bedrock_converse:eu.amazon.nova-2-lite-v1:0",
                                     "reasoning_effort": "low"}}, env=ON, provider="auto", **OPENAI)
    assert nova.provider == "bedrock" and nova.additional_request_fields == {
        "reasoningConfig": {"type": "enabled", "maxReasoningEffort": "low"}}
    o4 = resolve({"aq_overrides": {"model_id": "openai:o4-mini", "reasoning_effort": "high"}}, env=ON,
                 provider="auto", **OPENAI)
    assert o4.provider == "openai" and o4.additional_request_fields is None
    with pytest.raises(OverrideError, match="Bedrock and OpenAI models only"):
        resolve({"aq_overrides": {"model_id": "anthropic:claude-sonnet-4-6", "reasoning_effort": "low"}}, env=ON,
                provider="auto", **OPENAI)
    plain = resolve({"aq_overrides": {"model_id": "anthropic:claude-sonnet-4-6"}}, env=ON, provider="auto", **OPENAI)
    assert plain.provider == "other" and plain.overrides_applied
    assert resolve({"prompt": "x"}, provider="auto", **OPENAI).provider == "openai"


def test_unknown_provider_is_a_programming_error():
    with pytest.raises(ValueError, match="provider"):
        resolve({}, provider="azure", **OPENAI)


def test_ignored_overrides_keep_the_provider():
    r = resolve({"aq_overrides": {"model_id": "openai:o4-mini"}}, env={}, provider="auto", **OPENAI)
    assert r.overrides_ignored and r.model_id == "openai:gpt-4.1-mini" and r.provider == "openai"


# LangGraph and LangChain adapter.

langchain = pytest.mark.skipif(not importable("langchain_core.messages"), reason="needs langchain-core")


def test_langgraph_kwargs_for_openai_and_bedrock():
    from humax_overrides.langgraph import chat_model_kwargs, init_chat_model_kwargs, run_config

    r = resolve({"aq_overrides": {"model_id": "openai:o4-mini", "reasoning_effort": "low", "max_tokens": 700}},
                env=ON, provider="auto", **OPENAI)
    assert chat_model_kwargs(r) == {"model": "o4-mini", "max_tokens": 700, "reasoning_effort": "low"}
    assert init_chat_model_kwargs(r) == {"model": "openai:o4-mini", "max_tokens": 700, "reasoning_effort": "low"}
    nova = resolve({"aq_overrides": {"model_id": "bedrock_converse:eu.amazon.nova-2-lite-v1:0",
                                     "reasoning_effort": "medium"}}, env=ON, provider="auto", temperature=0.2,
                   **OPENAI)
    assert chat_model_kwargs(nova) == {
        "model": "eu.amazon.nova-2-lite-v1:0", "temperature": 0.2,
        "additional_model_request_fields": {"reasoningConfig": {"type": "enabled", "maxReasoningEffort": "medium"}}}
    bare = resolve({}, system_prompt="p", model_id="gpt-4.1-mini", allowed_models=[], provider="auto")
    assert init_chat_model_kwargs(bare) == {"model": "gpt-4.1-mini", "model_provider": "openai"}
    config = run_config(r, {"recursion_limit": 5, "metadata": {"team": "a"}})
    assert config["recursion_limit"] == 5 and config["metadata"]["team"] == "a"
    assert config["metadata"]["humax.override.model_id"] == "openai:o4-mini"
    assert config["metadata"]["humax.override.reasoning_effort"] == "low"


def test_langgraph_refuses_effort_it_cannot_map():
    from humax_overrides.langgraph import chat_model_kwargs

    odd = Resolved("p", "anthropic:claude", reasoning_effort="low", provider="other")
    with pytest.raises(OverrideError, match="cannot apply reasoning_effort"):
        chat_model_kwargs(odd)


@langchain
def test_langgraph_system_message_carries_the_override():
    from humax_overrides.langgraph import system_message

    r = resolve({"aq_overrides": {"system_prompt": "new prompt"}}, env=ON, provider="auto", **OPENAI)
    message = system_message(r)
    assert message.type == "system" and message.content == "new prompt"


@pytest.mark.skipif(not importable("langchain_openai"), reason="needs langchain-openai")
def test_langgraph_chat_model_builds_chat_openai(monkeypatch):
    from humax_overrides.langgraph import chat_model

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    r = resolve({"aq_overrides": {"model_id": "openai:o4-mini", "reasoning_effort": "high", "max_tokens": 500}},
                env=ON, provider="auto", **OPENAI)
    model = chat_model(r, timeout=5)
    assert type(model).__name__ == "ChatOpenAI"
    assert (model.model_name, model.reasoning_effort, model.max_tokens) == ("o4-mini", "high", 500)
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.openai.azure.com")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "k")
    monkeypatch.setenv("OPENAI_API_VERSION", "2024-10-21")
    azure = chat_model(resolve({"aq_overrides": {"model_id": "azure_openai:my-deployment"}}, env=ON,
                               provider="auto", **OPENAI))
    assert type(azure).__name__ == "AzureChatOpenAI" and azure.deployment_name == "my-deployment"


# OpenAI Agents SDK adapter.

agents_sdk = pytest.mark.skipif(not importable("agents"), reason="needs openai-agents")


@agents_sdk
def test_openai_agents_apply_clones_with_prompt_model_and_settings():
    from agents import Agent, ModelSettings
    from humax_overrides.openai_agents import apply, describe_agent, resolve_for_agent

    agent = Agent(name="Support", instructions="default prompt", model="gpt-4.1-mini",
                  model_settings=ModelSettings(max_tokens=800, tool_choice="auto"))
    allowed = ["gpt-4.1-mini", "o4-mini"]
    payload = {"prompt": "x", "aq_overrides": {"system_prompt": "new", "model_id": "o4-mini",
                                               "reasoning_effort": "high"}}
    resolved = resolve_for_agent(payload, agent, allowed_models=allowed, env=ON)
    assert resolved.max_tokens == 800 and resolved.provider == "openai"
    copy = apply(agent, resolved)
    assert copy is not agent and agent.instructions == "default prompt" and agent.model == "gpt-4.1-mini"
    assert (copy.instructions, copy.model) == ("new", "o4-mini")
    assert copy.model_settings.reasoning.effort == "high" and copy.model_settings.max_tokens == 800
    assert copy.model_settings.tool_choice == "auto" and agent.model_settings.reasoning is None
    described = describe_agent({"aq_describe": True}, agent, allowed_models=allowed, env=ON)
    assert described["aq"]["describe"]["system_prompt"] == "default prompt"
    assert described["aq"]["describe"]["allowed_models"] == ["gpt-4.1-mini", "o4-mini"]
    assert describe_agent({"prompt": "x"}, agent, allowed_models=allowed, env=ON) is None


@agents_sdk
def test_openai_agents_refuses_effort_with_the_agents_temperature():
    from agents import Agent, ModelSettings
    from humax_overrides.openai_agents import resolve_for_agent

    agent = Agent(name="a", instructions="p", model="gpt-5-mini", model_settings=ModelSettings(temperature=0.2))
    with pytest.raises(OverrideError, match="OpenAI rejects temperature"):
        resolve_for_agent({"aq_overrides": {"reasoning_effort": "low"}}, agent, allowed_models=[], env=ON)


@agents_sdk
def test_openai_agents_preserves_and_echoes_inherited_effort_without_mutating_the_seed():
    from agents import Agent, ModelSettings
    from openai.types.shared import Reasoning
    from humax_overrides.openai_agents import apply, resolve_for_agent

    agent = Agent(name="a", instructions="p", model="gpt-5-mini",
                  model_settings=ModelSettings(max_tokens=800, reasoning=Reasoning(effort="high")))
    allowed = ["gpt-5-mini", "gpt-5.1", "gpt-4.1-mini"]
    for payload in ({"prompt": "x"}, {"aq_overrides": {"system_prompt": "new"}},
                    {"aq_overrides": {"max_tokens": 900}}, {"aq_overrides": {"model_id": "gpt-5.1"}}):
        resolved = resolve_for_agent(payload, agent, allowed_models=allowed, env=ON)
        copy = apply(agent, resolved)
        assert resolved.aq()["reasoning_effort"] == copy.model_settings.reasoning.effort == "high"
        assert resolved.span_attributes()["humax.override.reasoning_effort"] == "high"
    with pytest.raises(OverrideError, match="does not support reasoning_effort"):
        resolve_for_agent({"aq_overrides": {"model_id": "gpt-4.1-mini"}}, agent, allowed_models=allowed, env=ON)
    resolved = resolve_for_agent({"aq_overrides": {"model_id": "gpt-5.1", "reasoning_effort": "low"}},
                                 agent, allowed_models=allowed, env=ON)
    assert apply(agent, resolved).model_settings.reasoning.effort == resolved.aq()["reasoning_effort"] == "low"
    assert agent.instructions == "p" and agent.model == "gpt-5-mini"
    assert agent.model_settings.max_tokens == 800 and agent.model_settings.reasoning.effort == "high"


@agents_sdk
@pytest.mark.parametrize("effort", ["none", "minimal", "xhigh"])
def test_openai_agents_keeps_native_default_efforts_without_remapping_them(effort):
    from agents import Agent, ModelSettings
    from openai.types.shared import Reasoning
    from humax_overrides.openai_agents import apply, resolve_for_agent

    agent = Agent(name="a", instructions="p", model="gpt-5.1",
                  model_settings=ModelSettings(reasoning=Reasoning(effort=effort)))
    allowed = ["gpt-5.1", "gpt-5-mini"]
    resolved = resolve_for_agent({"prompt": "x"}, agent, allowed_models=allowed, env=ON)
    assert resolved.reasoning_effort == apply(agent, resolved).model_settings.reasoning.effort == effort
    assert not resolved.overrides_applied
    with pytest.raises(OverrideError, match="cannot check inherited reasoning_effort"):
        resolve_for_agent({"aq_overrides": {"model_id": "gpt-5-mini"}}, agent, allowed_models=allowed, env=ON)
    resolved = resolve_for_agent({"aq_overrides": {"model_id": "gpt-5-mini", "reasoning_effort": "low"}},
                                 agent, allowed_models=allowed, env=ON)
    assert apply(agent, resolved).model_settings.reasoning.effort == "low"
    ignored = resolve_for_agent({"aq_overrides": {"model_id": "gpt-5-mini", "reasoning_effort": "low"}},
                                agent, allowed_models=allowed, env={})
    copy = apply(agent, ignored)
    assert ignored.overrides_ignored and not ignored.overrides_applied
    assert copy.model == "gpt-5.1" and copy.model_settings.reasoning.effort == ignored.reasoning_effort == effort
    assert agent.model_settings.reasoning.effort == effort


@agents_sdk
def test_openai_agents_model_objects_need_a_factory():
    from agents import Agent, OpenAIChatCompletionsModel
    from humax_overrides.openai_agents import apply, resolve_for_agent
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key="sk-test", base_url="https://example.invalid/v1")
    agent = Agent(name="a", instructions="p", model=OpenAIChatCompletionsModel(model="gpt-4.1", openai_client=client))
    same = apply(agent, resolve_for_agent({"prompt": "x"}, agent, allowed_models=[], env=ON))
    assert same.model is agent.model
    other = resolve_for_agent({"aq_overrides": {"model_id": "gpt-4.1-mini"}}, agent, allowed_models=["gpt-4.1-mini"],
                              env=ON)
    with pytest.raises(OverrideError, match="model_factory"):
        apply(agent, other)
    made = apply(agent, other, model_factory=lambda name: OpenAIChatCompletionsModel(model=name, openai_client=client))
    assert made.model.model == "gpt-4.1-mini"


@agents_sdk
def test_openai_agents_refuses_a_bedrock_resolve_with_effort():
    from humax_overrides.openai_agents import model_settings

    bedrock = resolve({"aq_overrides": {"reasoning_effort": "low"}}, env=ON, system_prompt="p",
                      model_id="eu.amazon.nova-2-lite-v1:0", allowed_models=[])
    with pytest.raises(OverrideError, match='provider="openai"'):
        model_settings(bedrock)
