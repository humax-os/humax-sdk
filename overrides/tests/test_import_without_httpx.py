"""Verify humax_overrides and aq_overrides import cleanly when httpx and httpx2 are unavailable."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parents[1]

PROBE = """
import importlib
import sys

BLOCKED = ("httpx", "httpx2")

def _is_blocked(name: str) -> bool:
    return any(name == pkg or name.startswith(f"{pkg}.") for pkg in BLOCKED)

class _BlockHttp:
    def find_spec(self, fullname, path, target=None):
        if _is_blocked(fullname):
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None

for name in list(sys.modules):
    if _is_blocked(name):
        del sys.modules[name]
for pkg in BLOCKED:
    sys.modules[pkg] = None
sys.meta_path.insert(0, _BlockHttp())

import humax_overrides
import aq_overrides
from humax_overrides import fail_open

assert fail_open.httpx is None
assert fail_open.httpx2 is None
assert fail_open._SyncStreamBase is not fail_open._AsyncStreamBase
assert fail_open._SyncStreamBase is not object
assert fail_open._AsyncStreamBase is not object

for mod in (
    "humax_overrides.anthropic",
    "humax_overrides.langgraph",
    "humax_overrides.openai_agents",
    "humax_overrides.skills",
    "humax_overrides.strands",
):
    importlib.import_module(mod)

for cls in (humax_overrides.FailOpenTransport, humax_overrides.AsyncFailOpenTransport):
    try:
        cls()
    except ImportError as exc:
        assert "httpx" in str(exc)
    else:
        raise AssertionError(f"{cls.__name__} should require httpx or httpx2")

wrapped = humax_overrides.wrap_fail_open(
    lambda url: f"ok:{url}",
    direct_base_url="https://provider.example/v1",
    env={},
)
assert wrapped() == "ok:https://provider.example/v1"
print("IMPORT_WITHOUT_HTTPX_OK")
"""


def test_import_without_httpx() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", PROBE],
        cwd=str(PKG_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "IMPORT_WITHOUT_HTTPX_OK" in proc.stdout
