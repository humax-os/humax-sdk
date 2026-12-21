"""Host-owned, pinned skill loading. Requests select pins, never files or code."""
from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from . import tracing_disabled

_HASH = re.compile(r"[0-9a-f]{64}\Z")
MAX_SKILL_BYTES = 50_000


def valid_text(value: Any, limit: int = 200) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= limit


@dataclass(frozen=True)
class Skill:
    """An approved artifact. The host owns its reader and runtime reference.

    Pin selection does not read instructions or claim loading. ``load`` checks
    the bytes returned by the host's reader before recording a loading receipt.
    The host must use those returned instructions for this invocation only.
    """

    runtime_ref: str
    name: str
    version: str
    sha256: str
    reader: Callable[[], str] = field(repr=False, compare=False)

    def __post_init__(self) -> None:
        if (not all(valid_text(v) for v in (self.runtime_ref, self.name, self.version))
                or not isinstance(self.sha256, str) or not _HASH.fullmatch(self.sha256)
                or not callable(self.reader)):
            raise ValueError("The host skill catalog contains an invalid artifact.")

    def pin(self) -> dict[str, str]:
        return {"runtime_ref": self.runtime_ref, "sha256": self.sha256}

    def receipt(self) -> dict[str, str]:
        return {**self.pin(), "name": self.name, "version": self.version}

    def load(self, span: Any = None) -> str:
        try:
            instructions = self.reader()
            encoded = instructions.encode("utf-8")
            if (not instructions.strip() or len(encoded) > MAX_SKILL_BYTES
                    or hashlib.sha256(encoded).hexdigest() != self.sha256):
                raise ValueError
        except Exception:
            raise ValueError("The pinned skill contents could not be verified.") from None
        if tracing_disabled():
            return instructions
        if span is None:
            try:
                from opentelemetry import trace
                span = trace.get_current_span()
            except ImportError:
                span = None
        if span is not None:
            for key, value in {"aq.skill.runtime_ref": self.runtime_ref, "aq.skill.name": self.name,
                               "aq.skill.version": self.version, "aq.skill.sha256": self.sha256,
                               "aq.skill.loaded": True}.items():
                span.set_attribute(key, value)
        return instructions


def select_skills(pins: Any, catalog: Iterable[Skill] | None) -> tuple[Skill, ...]:
    """Resolve an ordered pin list against an explicit host catalog, without I/O."""
    if catalog is None:
        raise ValueError("This runtime has not enabled pinned skill overrides.")
    if not isinstance(pins, list) or len(pins) > 100:
        raise ValueError("Skills must be an ordered list of at most 100 pins.")
    available: dict[tuple[str, str], Skill] = {}
    for skill in catalog:
        if not isinstance(skill, Skill) or (skill.runtime_ref, skill.sha256) in available:
            raise ValueError("The host skill catalog is invalid or ambiguous.")
        available[skill.runtime_ref, skill.sha256] = skill
    selected = []
    seen = set()
    names = set()
    for pin in pins:
        if (not isinstance(pin, Mapping) or set(pin) != {"runtime_ref", "sha256"}
                or not valid_text(pin.get("runtime_ref")) or not isinstance(pin.get("sha256"), str)
                or not _HASH.fullmatch(pin["sha256"])):
            raise ValueError("Each skill pin needs an opaque runtime_ref and lowercase SHA256 digest.")
        identity = (pin["runtime_ref"], pin["sha256"])
        if identity in seen or identity not in available:
            raise ValueError("A skill pin is duplicated or unavailable in this runtime.")
        skill = available[identity]
        if (skill.runtime_ref, skill.name) in names:
            raise ValueError("Only one pinned version of a named skill can be active per runtime.")
        seen.add(identity)
        names.add((skill.runtime_ref, skill.name))
        selected.append(skill)
    return tuple(selected)
