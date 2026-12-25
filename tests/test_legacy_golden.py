"""The 1.6 engine must keep producing exactly what 1.6 produced.

Someone else's TTS depends on these strings; a silent change of a stress mark is a regression even when the new
answer is "better". The golden file was produced by the 1.6 code at the commit that introduced ruaccent/legacy.

    RUACCENT_TEST_MODELS=1 RUACCENT_TEST_WORKDIR=... pytest tests/test_legacy_golden.py
"""
import json
import os
import pathlib

import pytest

GOLDEN = pathlib.Path(__file__).parent / "golden" / "legacy_tiny21.json"

pytestmark = [
    pytest.mark.models,
    pytest.mark.skipif(not os.environ.get("RUACCENT_TEST_MODELS"), reason="set RUACCENT_TEST_MODELS=1"),
    pytest.mark.skipif(not GOLDEN.exists(), reason="no golden file"),
]


@pytest.fixture(scope="module")
def legacy():
    from ruaccent import RUAccent

    a = RUAccent()
    a.load(omograph_model_size="tiny2.1", use_dictionary=True,
           workdir=os.environ.get("RUACCENT_TEST_WORKDIR"))
    return a


def test_process_all_matches_1_6(legacy):
    cases = json.load(open(GOLDEN, encoding="utf-8"))
    bad = [(c["in"], c["all"], legacy.process_all(c["in"])) for c in cases
           if legacy.process_all(c["in"]) != c["all"]]
    assert not bad, f"{len(bad)} of {len(cases)} differ, first: {bad[0]!r}"


def test_process_yo_matches_1_6(legacy):
    cases = json.load(open(GOLDEN, encoding="utf-8"))
    bad = [(c["in"], c["yo"], legacy.process_yo(c["in"])) for c in cases
           if legacy.process_yo(c["in"]) != c["yo"]]
    assert not bad, f"{len(bad)} of {len(cases)} differ, first: {bad[0]!r}"
