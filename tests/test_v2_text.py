"""v2 normalisation: what reaches the model, and whether offsets survive it."""
import pytest

from ruaccent.v2.text import normalize, normalize_case, homograph_key, strip_yo


@pytest.mark.parametrize("raw, clean", [
    ("Все пришли", "Все пришли"),                      # nbsp
    ("Все пришли", "Все пришли"),                      # thin space
    ("Все  пришли", "Все пришли"),                          # double space
    ("нуж­на", "нужна"),                               # soft hyphen
    ("Все﻿пришли", "Всепришли"),                       # BOM is dropped, not spaced
    ("ЗАМОК БЫЛ ЗАКРЫТ", "Замок был закрыт"),               # all caps
    ("Замок Был Закрыт На Ключ", "Замок был закрыт на ключ"),  # title case
    ("Замок был закрыт", "Замок был закрыт"),               # ordinary text is untouched
    ("<p> Все мои сестры стоят на берегу. </p>", "Все мои сестры стоят на берегу."),  # edge HTML trimmed
    ("  <p>Замок Был Закрыт На Ключ</p>  ", "Замок был закрыт на ключ"),
    ("   <p></p>   ", ""),                                  # all-junk / whitespace -> empty
])
def test_normalize(raw, clean):
    out, omap = normalize(raw)
    assert out == clean
    assert len(out) == len(omap)


@pytest.mark.parametrize("raw", [
    "Смотри https://example.ru/a?b=1 здесь",
    "Пиши на ivan@mail.ru сюда",
    "Тут <b>жирный</b> текст",
    "Читай @nash_kanal и #новости",
])
def test_junk_is_blanked_not_shifted(raw):
    clean, omap = normalize(raw)
    assert len(clean) == len(omap)
    assert "http" not in clean and "@" not in clean.replace("@nash", "") and "<b>" not in clean
    # every surviving character still points at itself in the original
    for i, ch in enumerate(clean):
        if ch != " ":
            assert raw[omap[i]] == ch


def test_offsets_map_back_to_the_original():
    raw = "Мне нуж­на такая  же сумка"
    clean, omap = normalize(raw)
    i = clean.index("такая")
    assert raw[omap[i]:omap[i + len("такая") - 1] + 1] == "такая"


def test_case_rules_do_not_touch_normal_text():
    for t in ["Замок был закрыт", "Я вижу замок", "МГУ и РАН"]:
        assert normalize_case(t) == t


def test_helpers():
    assert strip_yo("ёлка Ёж") == "елка Еж"
    assert homograph_key("Зам+ок") == "замок"
    assert homograph_key("ВСЁ") == "все"
