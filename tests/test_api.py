"""Unit tests for the public RUAccent entry point (validation, dispatch, and warnings without weights)."""
import sys
import types

import pytest

from ruaccent import RUAccent


def test_calling_before_load_raises():
    a = RUAccent()
    with pytest.raises(RuntimeError, match="load"):
        a.process_all("Привет")
    with pytest.raises(RuntimeError, match="load"):
        a.process_yo("Привет")
    with pytest.raises(RuntimeError, match="load"):
        a.analyze("Привет")


def test_load_rejects_conflicting_or_unknown_models():
    with pytest.raises(ValueError, match="not both"):
        RUAccent().load(model="small", omograph_model_size="turbo3.1")
    with pytest.raises(ValueError, match="Unknown model"):
        RUAccent().load(model="giant")
    with pytest.raises(ValueError, match="Unknown omograph_model_size"):
        RUAccent().load(omograph_model_size="nonexistent")


def test_v2_warnings_and_default_model(monkeypatch):
    seen = {}

    class DummyPipeline:
        def __init__(self, tier, **kwargs):
            seen["tier"] = tier
            seen["kwargs"] = kwargs

    import ruaccent.v2.pipeline as pmod

    monkeypatch.setattr(pmod, "Pipeline", DummyPipeline)

    # default load() selects model="small"
    a = RUAccent().load()
    assert a._kind == "v2" and seen["tier"] == "small" and seen["kwargs"]["use_dictionary"] is False

    with pytest.warns(DeprecationWarning, match="tiny_mode"):
        RUAccent().load(model="small", tiny_mode=True)
    with pytest.warns(DeprecationWarning, match="CPU"):
        RUAccent().load(model="small", device="CUDA")
    with pytest.warns(DeprecationWarning, match="custom_homographs"):
        RUAccent().load(model="small", custom_homographs={"замок": "з+амок"})
    with pytest.warns(DeprecationWarning, match="unknown_flag"):
        RUAccent().load(model="small", unknown_flag=123)


def test_legacy_dispatch_warnings_and_analyze_guard(monkeypatch):
    seen = {}

    class DummyLegacy:
        def load(self, **kwargs):
            seen.update(kwargs)

        def process_all(self, text, skip_regex=None):
            return f"legacy:{text}"

        def process_yo(self, text, skip_regex=None):
            return f"legacy_yo:{text}"

    fake_legacy = types.ModuleType("ruaccent.legacy")
    fake_legacy.LegacyRUAccent = DummyLegacy
    monkeypatch.setitem(sys.modules, "ruaccent.legacy", fake_legacy)

    with pytest.warns(DeprecationWarning, match="custom_ngrams"):
        a = RUAccent().load(omograph_model_size="turbo3.1", custom_ngrams={"дары": {"*": "дар+ы"}})
    assert a._kind == "legacy"
    assert seen["omograph_model_size"] == "turbo3.1"
    assert seen["use_dictionary"] is True
    assert a.process_all("тест") == "legacy:тест"
    assert a.process_yo("тест") == "legacy_yo:тест"
    with pytest.raises(NotImplementedError, match="v2"):
        a.analyze("тест")
