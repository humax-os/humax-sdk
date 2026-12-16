"""The package name, the earlier aq_sdk import name and the command names."""
from __future__ import annotations

import importlib
import os
import re
import subprocess
import sys
import tomllib
import warnings
from pathlib import Path

import pytest

import humax_sdk
from humax_sdk import cli

ROOT = Path(__file__).resolve().parents[1]
SUBMODULES = sorted(p.stem for p in (ROOT / "humax_sdk").glob("*.py") if p.stem != "__init__")


def fresh_aq_sdk():
    for name in [n for n in sys.modules if n == "aq_sdk" or n.startswith("aq_sdk.")]:
        del sys.modules[name]
    return importlib.import_module("aq_sdk")


def test_import_aq_sdk_warns_and_gives_the_same_sdk():
    with pytest.warns(DeprecationWarning, match="aq_sdk is now humax_sdk"):
        aq = fresh_aq_sdk()
    assert aq.init is humax_sdk.init and aq.Client is humax_sdk.Client and aq.Eval is humax_sdk.Eval
    assert aq.AQError is humax_sdk.HumaxError and aq.HumaxError is humax_sdk.HumaxError
    assert aq.__version__ == humax_sdk.__version__ and aq.__all__ == humax_sdk.__all__
    assert aq._client is humax_sdk._client


def test_every_submodule_has_its_earlier_name():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        fresh_aq_sdk()
        assert sorted(p.stem for p in (ROOT / "aq_sdk").glob("*.py") if p.stem != "__init__") == SUBMODULES
        for name in SUBMODULES:
            assert importlib.import_module(f"aq_sdk.{name}") is importlib.import_module(f"humax_sdk.{name}")
        from aq_sdk.config import Config, set_config
        from aq_sdk.errors import AQError
    assert Config is humax_sdk.Config and set_config is humax_sdk.set_config and AQError is humax_sdk.HumaxError


def test_aq_error_still_catches_sdk_errors():
    with pytest.raises(humax_sdk.AQError):
        humax_sdk.build("p", None, "https://x")


@pytest.mark.parametrize("module", ["humax_sdk.cli", "aq_sdk.cli"])
def test_python_dash_m_runs_the_cli_under_both_names(module):
    done = subprocess.run([sys.executable, "-m", module, "--version"], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(ROOT)}, timeout=60)
    assert done.returncode == 0 and done.stdout.strip() == f"humax-sdk {humax_sdk.__version__}"
    assert "RuntimeWarning" not in done.stderr


def test_the_command_is_humax_and_aq_stays_an_alias():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["name"] == "humax-sdk" and project["version"] == humax_sdk.__version__
    assert project["license"] == "Apache-2.0"
    assert project["scripts"] == {"humax": "humax_sdk.cli:main", "aq": "humax_sdk.cli:aq_main"}
    assert cli.parser().prog == "humax"


def test_aq_cli_emits_deprecation_warning_to_stderr_only():
    import io
    import json
    import httpx

    out, err = io.StringIO(), io.StringIO()
    with pytest.raises(SystemExit) as exc:
        cli.aq_main(["--version"], out=out, err=err)
    assert exc.value.code == 0
    assert "deprecated" in err.getvalue().lower()
    assert "humax" in err.getvalue()

    # Keep stdout pure JSON when running a --json command via the deprecated `aq` entry point.
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json={"status": "ok"}))
    out_json, err_json = io.StringIO(), io.StringIO()
    cli.aq_main(["doctor", "--url", "https://humax.example.com", "--json"], out=out_json, err=err_json,
                transport=transport)
    payload = json.loads(out_json.getvalue())
    assert "checks" in payload
    assert "deprecated" in err_json.getvalue().lower()
    assert "deprecated" not in out_json.getvalue().lower()


def test_doctor_and_mcp_redact_both_humax_live_and_aq_live_keys():
    from humax_sdk import doctor, mcp

    for token in ("humax_live_abcd1234_secretvalue", "aq_live_abcd1234_legacyvalue"):
        scrubbed_doc = doctor._scrub(f"Upstream echoed {token} in error", None)
        assert scrubbed_doc is not None and token not in scrubbed_doc and "[REDACTED]" in scrubbed_doc
        scrubbed_mcp = mcp._scrub_text(f"Upstream echoed {token} in error", ())
        assert token not in scrubbed_mcp and "[REDACTED]" in scrubbed_mcp


def test_both_packages_are_in_the_wheel():
    tool = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools"]
    assert sorted(tool["packages"]) == ["aq_sdk", "humax_sdk"]


def test_visible_sdk_text_says_humax_os():
    for path in (ROOT / "humax_sdk").glob("*.py"):
        if path.name == "evidence_verify.py":
            continue  # the same bytes as the API's verifier; covered by the API test
        text = path.read_text()
        assert not re.search(r"(?<![A-Za-z_])AQ(?![A-Za-z_])", text), path.name
        assert not re.search(r"\baq (eval|evidence)|aq-sdk|import aq_sdk", text), path.name
