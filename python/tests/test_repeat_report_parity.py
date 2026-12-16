"""Repeat change lines match the TypeScript SDK. Both SDKs read tests/fixtures/repeat-report-parity.json."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from humax_sdk import report

CASES = json.loads((Path(__file__).parent / "fixtures" / "repeat-report-parity.json").read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=[case["name"] for case in CASES])
def test_repeat_lines_match_shared_fixture(case):
    cmp = deepcopy(case["comparison"])
    lines = report.repeat_lines(cmp)
    assert lines == case["lines"]
    assert cmp == case["comparison"]
    text = "\n".join(lines)
    assert "PRIVATE" not in text and "f" * 64 not in text


def test_shared_fixture_covers_lists_truncation_and_mismatch():
    texts = ["\n".join(case["lines"]) for case in CASES]
    assert any("First 10 shown" in text for text in texts)
    assert any("Question details unavailable." in text for text in texts)
    assert any("Repeat change lists unavailable" in text for text in texts)
