"""Pinned skill overrides use host artifacts and never load on pin selection."""
import json

import pytest

from humax_overrides import OverrideError, Skill, describe, resolve, sha256

ON = {"AQ_NON_PRODUCTION": "true"}
DEFAULTS = {"system_prompt": "Use supplied facts.", "model_id": "fictional-model", "allowed_models": ["fictional-model"]}
TEXT = "Format the supplied facts as bullets."


def artifact(reader=lambda: TEXT, **changes):
    return Skill(**({"runtime_ref": "fictional-runtime", "name": "fictional-format", "version": "1",
                     "sha256": sha256(TEXT), "reader": reader} | changes))


def request(pins):
    return {"aq_overrides": {"skills": pins}}


def test_pins_apply_per_call_without_reading_or_claiming_loading():
    reads = []
    skill = artifact(lambda: reads.append(True) or TEXT)
    resolved = resolve(request([skill.pin()]), env=ON, skill_catalog=[skill], **DEFAULTS)
    assert resolved.overrides_applied is True and resolved.skills == (skill,)
    assert resolved.aq()["skills"] == [skill.pin()] and reads == []
    attributes = resolved.span_attributes()
    assert json.loads(attributes["humax.override.skills"]) == [skill.pin()]
    assert json.loads(attributes["aq.skills.catalog"]) == [skill.receipt()]
    assert not any(k.startswith("aq.skill.") for k in attributes)
    ordinary = resolve({}, env=ON, skill_catalog=[skill], **DEFAULTS)
    assert ordinary.skills is None and "skills" not in ordinary.aq()
    assert TEXT not in repr(resolved) and TEXT not in json.dumps(resolved.aq())


def test_loading_verifies_bytes_before_recording_name_version_and_hash():
    class Span:
        def __init__(self):
            self.attributes = {}

        def set_attribute(self, key, value):
            self.attributes[key] = value

    span = Span()
    skill = artifact()
    assert skill.load(span) == TEXT
    assert span.attributes == {f"aq.skill.{k}": v for k, v in skill.receipt().items()} | {"aq.skill.loaded": True}
    bad_span = Span()
    with pytest.raises(ValueError, match="could not be verified"):
        artifact(lambda: "different private instructions").load(bad_span)
    assert bad_span.attributes == {}


@pytest.mark.parametrize("pins", [None, {}, "a", [None], [{"runtime_ref": "x", "sha256": "A" * 64}],
    [{"runtime_ref": "x", "sha256": "a" * 64, "instructions": "untrusted"}],
    [{"runtime_ref": "x", "sha256": "a" * 64}], [{"runtime_ref": True, "sha256": "a" * 64}]])
def test_invalid_or_unknown_pins_never_call_a_reader(pins):
    def forbidden():
        pytest.fail("A rejected pin must not read an artifact")
    with pytest.raises(OverrideError):
        resolve(request(pins), env=ON, skill_catalog=[artifact(forbidden)], **DEFAULTS)


def test_duplicate_versions_and_duplicate_pins_refuse_instead_of_choosing_silently():
    a = artifact()
    b = artifact(version="2", sha256=sha256("v2"), reader=lambda: "v2")
    for pins in ([a.pin(), a.pin()], [a.pin(), b.pin()]):
        with pytest.raises(OverrideError):
            resolve(request(pins), env=ON, skill_catalog=[a, b], **DEFAULTS)


def test_flag_alone_does_not_enable_skills_and_empty_pins_are_an_explicit_clear():
    with pytest.raises(OverrideError, match="not enabled"):
        resolve(request([]), env=ON, **DEFAULTS)
    cleared = resolve(request([]), env=ON, skill_catalog=[], **DEFAULTS)
    assert cleared.skills == () and cleared.overrides_applied is True and cleared.aq()["skills"] == []
    ignored = resolve(request([{"reader": "private-path"}]), env={}, skill_catalog=[], **DEFAULTS)
    assert ignored.skills is None and ignored.overrides_ignored is True
    assert "private-path" not in repr(ignored) + json.dumps(ignored.aq())


def test_describe_advertises_only_host_opted_in_skill_loading_without_artifact_contents():
    plain = describe({"aq_describe": True}, env=ON, **DEFAULTS)["aq"]["describe"]
    enabled = describe({"aq_describe": True}, env=ON, skill_catalog=[artifact()], **DEFAULTS)["aq"]["describe"]
    assert plain["contract_version"] == enabled["contract_version"] == 8
    assert "skills" not in plain["supported_keys"] and "skills" in enabled["supported_keys"]
    assert TEXT not in json.dumps(enabled) and "fictional-format" not in json.dumps(enabled)


@pytest.mark.parametrize("text", [None, "", "é" * 25_001])
def test_invalid_or_excessive_artifact_bytes_do_not_become_a_loading_receipt(text):
    class Span:
        def set_attribute(self, *args):
            pytest.fail("Invalid contents must not produce a receipt")
    with pytest.raises(ValueError, match="could not be verified"):
        artifact(lambda: text).load(Span())


def test_reader_failure_does_not_disclose_private_path_or_contents():
    def failed():
        raise OSError("private-path private-contents")
    with pytest.raises(ValueError) as exc:
        artifact(failed).load()
    assert "private" not in str(exc.value)
