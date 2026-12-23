"""Public release packaging hygiene checks across humax-sdk, @humax-os/sdk, and humax-overrides."""
from __future__ import annotations

import json
import re
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path

import pytest

SDK_ROOT = Path(__file__).resolve().parents[1]
PACKAGES_ROOT = SDK_ROOT.parent
TS_ROOT = PACKAGES_ROOT / ("aq-sdk-ts" if (PACKAGES_ROOT / "aq-sdk-ts").is_dir() else "typescript")
OVERRIDES_ROOT = PACKAGES_ROOT / ("aq-overrides" if (PACKAGES_ROOT / "aq-overrides").is_dir() else "overrides")
WHEEL = (
    PACKAGES_ROOT.parent / "apps/web-ui/public/sdk/humax_sdk-0.1.4-py3-none-any.whl"
    if PACKAGES_ROOT.name == "packages"
    else None
)

REPO_URL = "https://github.com/humax-os/humax-sdk"
INTERNAL_REF_PATTERNS = (
    ("internal issue number", re.compile(r"(?<!&)#\d{2,5}\b")),
    ("internal PRD section", re.compile(r"PRD §")),
    ("internal research note", re.compile(r"\bresearch \d+\b")),
    ("internal monorepo doc path", re.compile(r"docs/(?:workbench|guide|research)/")),
)


@pytest.mark.parametrize("pkg_dir", [SDK_ROOT, TS_ROOT, OVERRIDES_ROOT], ids=["aq-sdk", "aq-sdk-ts", "aq-overrides"])
def test_apache_license_and_notice_exist(pkg_dir: Path):
    license_text = (pkg_dir / "LICENSE").read_text(encoding="utf-8")
    notice_text = (pkg_dir / "NOTICE").read_text(encoding="utf-8")
    assert "Apache License" in license_text
    assert "Version 2.0, January 2004" in license_text
    assert "Copyright 2026 Humax OS contributors" in notice_text
    assert "Apache License, Version 2.0" in notice_text


def test_served_wheel_bundles_license_and_notice():
    if WHEEL is None:
        pytest.skip("monorepo served wheel check applies only inside the monorepo")
    assert WHEEL.is_file(), f"Missing wheel {WHEEL}"
    with zipfile.ZipFile(WHEEL) as zf:
        dist_info = f"{WHEEL.name.split('-py3')[0]}.dist-info/"
        assert zf.read(dist_info + "licenses/LICENSE") == (SDK_ROOT / "LICENSE").read_bytes()
        assert zf.read(dist_info + "licenses/NOTICE") == (SDK_ROOT / "NOTICE").read_bytes()
        meta = Parser().parsestr(zf.read(dist_info + "METADATA").decode("utf-8"))
        assert meta["License-Expression"] == "Apache-2.0"
        assert sorted(meta.get_all("License-File") or []) == ["LICENSE", "NOTICE"]
        urls = dict(entry.split(", ", 1) for entry in (meta.get_all("Project-URL") or []))
        assert urls.get("Homepage") == REPO_URL
        assert urls.get("Repository") == REPO_URL
        assert urls.get("Issues") == f"{REPO_URL}/issues"


@pytest.mark.parametrize(
    ("pkg_dir", "expected_name"),
    [(SDK_ROOT, "humax-sdk"), (OVERRIDES_ROOT, "humax-overrides")],
)
def test_python_pyproject_release_metadata(pkg_dir: Path, expected_name: str):
    data = tomllib.loads((pkg_dir / "pyproject.toml").read_text(encoding="utf-8"))
    project = data["project"]
    assert project["name"] == expected_name
    assert project["version"].startswith("0.")
    assert project["license"] == "Apache-2.0"
    assert project["license-files"] == ["LICENSE", "NOTICE"]
    assert project["readme"] == "README.md"
    assert project["urls"]["Homepage"] == REPO_URL
    assert project["urls"]["Repository"] == REPO_URL
    assert project["urls"]["Issues"] == f"{REPO_URL}/issues"
    assert any(req.startswith("setuptools>=77") for req in data["build-system"]["requires"])


def test_typescript_package_json_is_publishable():
    pkg = json.loads((TS_ROOT / "package.json").read_text(encoding="utf-8"))
    assert pkg["name"] == "@humax-os/sdk"
    assert pkg["version"].startswith("0.")
    assert pkg["license"] == "Apache-2.0"
    assert not pkg.get("private", False)
    assert pkg["publishConfig"]["access"] == "public"
    assert set(["dist", "README.md", "LICENSE", "NOTICE"]).issubset(pkg["files"])
    assert pkg["homepage"] == REPO_URL
    assert pkg["repository"]["url"] == f"{REPO_URL}.git"
    assert pkg["bugs"]["url"] == f"{REPO_URL}/issues"


def test_readmes_put_registry_install_before_self_hosted():
    sdk_readme = (SDK_ROOT / "README.md").read_text(encoding="utf-8")
    assert sdk_readme.index("pip install humax-sdk") < sdk_readme.index(".whl")

    ts_readme = (TS_ROOT / "README.md").read_text(encoding="utf-8")
    assert ts_readme.index("npm install @humax-os/sdk") < ts_readme.index(".tgz")

    overrides_readme = (OVERRIDES_ROOT / "README.md").read_text(encoding="utf-8")
    assert overrides_readme.index("pip install humax-overrides") < overrides_readme.index(".whl")


@pytest.mark.parametrize(
    ("pkg_dir", "runner", "switch"),
    [(SDK_ROOT, "tool_runner", "open_telemetry=False"), (TS_ROOT, "toolRunner", "openTelemetry: false")],
    ids=["aq-sdk", "aq-sdk-ts"],
)
def test_readmes_say_that_the_anthropic_tool_runner_leaves_a_gap(pkg_dir: Path, runner: str, switch: str):
    """With only own spans sent, the runner's own span and its tool spans are left out, also for a wrapped client."""
    readme = (pkg_dir / "README.md").read_text(encoding="utf-8")
    section = readme.split("### What is sent\n", 1)[1].split("\n### ", 1)[0]
    assert f"`{runner}`" in section and f"`{switch}`" in section


def test_no_internal_references_in_public_readmes_and_sources():
    public_files: list[Path] = [
        SDK_ROOT / "README.md",
        TS_ROOT / "README.md",
        OVERRIDES_ROOT / "README.md",
        *sorted((SDK_ROOT / "humax_sdk").glob("*.py")),
        *sorted((OVERRIDES_ROOT / "humax_overrides").glob("*.py")),
        *sorted((TS_ROOT / "src").rglob("*.ts")),
    ]
    violations: list[str] = []
    for path in public_files:
        text = path.read_text(encoding="utf-8")
        for label, pattern in INTERNAL_REF_PATTERNS:
            for match in pattern.finditer(text):
                line_no = text.count("\n", 0, match.start()) + 1
                violations.append(f"{path.relative_to(PACKAGES_ROOT)}:{line_no} ({label}): {match.group(0)!r}")
    assert not violations, "Internal references found in public package files:\n" + "\n".join(violations)
