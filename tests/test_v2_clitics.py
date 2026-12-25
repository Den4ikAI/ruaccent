"""The clitic list: what must stay unmarked and, more importantly, what must NOT be treated as a clitic."""
import pytest

from ruaccent.v2.clitics import Clitics

C = Clitics()


@pytest.mark.parametrize("word", ["предо", "подо", "обо", "ото", "безо", "изо", "из-подо"])
def test_clitics(word):
    assert C.is_clitic(word)
    assert C.is_clitic(word.capitalize())


@pytest.mark.parametrize("word", ["через", "между", "передо", "ввиду", "промеж", "дескать", "коли"])
def test_often_unstressed_are_opt_in(word):
    """Zaliznyak calls these «часто без удар.» — a tendency, so the default keeps their stress."""
    assert not C.is_clitic(word)
    assert Clitics(level="often").is_clitic(word)


@pytest.mark.parametrize("prep, word", [("на", "ноги"), ("за", "город"), ("не", "был")])
def test_preposition_shifts_required_grade(prep, word):
    c = Clitics(shifts="required")
    assert c.shift(prep, word) == 1
    assert c.shift(prep, "столе") is None
    assert C.shift(prep, word) is None          # off unless asked for


def test_shift_grades_are_nested():
    sizes = [len(Clitics(shifts=g).shifts) for g in ("required", "usual", "all")]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]
    # «на гору» is "обычно", not "обязательно": the strict default leaves it to the model
    assert Clitics(shifts="required").shift("на", "гору") is None
    assert Clitics(shifts="usual").shift("на", "гору") == 1


@pytest.mark.parametrize("word", [
    "около", "кроме", "между", "после", "ради", "мимо", "возле", "вокруг", "вместо", "среди",
    "чтобы", "если", "когда", "однако", "только", "даже", "хотя", "зато", "тоже", "уже", "это",
])
def test_words_with_their_own_stress_are_not_clitics(word):
    assert not C.is_clitic(word), f"{word} would lose its stress"


@pytest.mark.parametrize("word", ["надо", "перед", "или"])
def test_ambiguous_are_left_to_the_model(word):
    assert not C.is_clitic(word)
    assert word in C.ambiguous
    assert not Clitics(level="often").is_clitic(word)


@pytest.mark.parametrize("word, head", [
    ("кто-нибудь", "кто"), ("какой-либо", "какой"), ("всё-таки", "всё"), ("кто-то", "кто"), ("ну-ка", "ну"),
])
def test_hyphen_tails(word, head):
    assert C.strip_tail(word) == head


def test_ordinary_words_have_no_tail():
    for w in ["замок", "молоко", "из-за"]:
        assert C.strip_tail(w) is None


def test_level_is_validated():
    with pytest.raises(ValueError):
        Clitics(level="всегда")
