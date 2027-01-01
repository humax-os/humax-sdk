"""The package name, license, deprecated aq_overrides import alias, and humax.override.* attributes."""
from __future__ import annotations

import importlib
import sys
import warnings
from pathlib import Path

import pytest

import humax_overrides

ROOT = Path(__file__).resolve().parents[1]
SUBMODULES = sorted(p.stem for p in (ROOT / "humax_overrides").glob("*.py") if p.stem != "__init__")


def fresh_aq_overrides():
    for name in [n for n in sys.modules if n == "aq_overrides" or n.startswith("aq_overrides.")]:
        del sys.modules[name]
    return importlib.import_module("aq_overrides")


def test_pyproject_name_license_and_packages():
    tomllib = pytest.importorskip("tomllib")
    data = tomllib.loads((ROOT / "pyproject.toml").read_text())
    project = data["project"]
    assert project["name"] == "humax-overrides"
    assert project["version"].startswith("0.")
    assert project["license"] == "Apache-2.0"
    assert project["license-files"] == ["LICENSE", "NOTICE"]
    assert project["readme"] == "README.md"
    assert project["urls"]["Repository"] == "https://github.com/humax-os/humax-sdk"
    assert (ROOT / "LICENSE").is_file() and (ROOT / "NOTICE").is_file()
    assert sorted(data["tool"]["setuptools"]["packages"]) == ["aq_overrides", "humax_overrides"]


def test_import_aq_overrides_warns_and_reexports_all_symbols():
    with pytest.warns(DeprecationWarning, match="aq_overrides.*deprecated.*humax_overrides"):
        legacy = fresh_aq_overrides()
    assert legacy.__all__ == humax_overrides.__all__
    for name in humax_overrides.__all__:
        assert getattr(legacy, name) is getattr(humax_overrides, name)
    assert legacy.resolve is humax_overrides.resolve
    assert legacy.Resolved is humax_overrides.Resolved


def test_every_submodule_has_deprecated_alias():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fresh_aq_overrides()
        assert sorted(p.stem for p in (ROOT / "aq_overrides").glob("*.py") if p.stem != "__init__") == SUBMODULES
        for name in SUBMODULES:
            assert importlib.import_module(f"aq_overrides.{name}") is importlib.import_module(f"humax_overrides.{name}")
        from aq_overrides.anthropic import wrap
        from aq_overrides.langgraph import run_config
        from aq_overrides.openai_agents import apply
        from aq_overrides.skills import Skill
        from aq_overrides.strands import node_model
    assert wrap is importlib.import_module("humax_overrides.anthropic").wrap
    assert run_config is importlib.import_module("humax_overrides.langgraph").run_config
    assert apply is importlib.import_module("humax_overrides.openai_agents").apply
    assert Skill is humax_overrides.Skill
    assert node_model is importlib.import_module("humax_overrides.strands").node_model


def test_span_attributes_emit_humax_override_prefix():
    r = humax_overrides.resolve(
        {"aq_overrides": {"model_id": "m2", "max_tokens": 512}},
        system_prompt="default",
        model_id="m1",
        allowed_models=["m1", "m2"],
        max_tokens=256,
        env={"AQ_NON_PRODUCTION": "true"},
    )
    attrs = r.span_attributes()
    assert attrs["humax.override.model_id"] == "m2"
    assert attrs["humax.override.applied"] is True
    assert attrs["humax.override.ignored"] is False
    assert attrs["humax.override.max_tokens"] == 512
    assert "humax.override.system_prompt_sha256" in attrs
    assert not any(k.startswith("aq.override.") for k in attrs)


def test_get_override_attribute_reads_humax_first_and_falls_back_to_legacy():
    assert humax_overrides.get_override_attribute(
        {"humax.override.model_id": "new", "aq.override.model_id": "old"}, "model_id"
    ) == "new"
    assert humax_overrides.get_override_attribute(
        {"aq.override.model_id": "old"}, "model_id"
    ) == "old"
    assert humax_overrides.get_override_attribute({}, "model_id", "fallback") == "fallback"
