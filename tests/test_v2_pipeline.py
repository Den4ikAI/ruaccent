"""v2 pipeline invariants that hold without any model: these are about text, not about linguistics.

    RUACCENT_TEST_V2_WORKDIR=<dir with homograph_small/ stress_small/> pytest tests/test_v2_pipeline.py
"""
import os
import re

import pytest

WORKDIR = os.environ.get("RUACCENT_TEST_V2_WORKDIR")
pytestmark = pytest.mark.skipif(not WORKDIR, reason="set RUACCENT_TEST_V2_WORKDIR")

CASES = [
    "", "   ", "123 456", "Hello world", "!!!", "Ё", "а", "  ",
    "Текст\nс переносом строки.",
    "Смайлик 😀 и ссылка https://example.ru/a?b=1 — вот.",
    "Мн+е уже пост+авили ударения.",
    "З+амок на горе.",
    "ЗАМОК БЫЛ ЗАКРЫТ НА КЛЮЧ",
    "Один. Два! Три?  Четыре…",
    "Все пришли домой.",
    "Он вышел из-за угла через дорогу.",
]


@pytest.fixture(scope="module")
def pipe():
    from ruaccent.v2.pipeline import Pipeline

    return Pipeline("small", workdir=WORKDIR, use_dictionary=False, threads=1)


@pytest.mark.parametrize("text", CASES)
def test_only_stress_marks_are_added(pipe, text):
    """Everything the caller wrote survives: links, spaces, casing, emoji. Only '+' may appear."""
    out = pipe.process_all(text)
    assert out.replace("+", "") == text.replace("+", "")


@pytest.mark.parametrize("text", CASES)
def test_existing_marks_are_kept_as_they_are(pipe, text):
    """A word the caller already marked is never marked twice."""
    out = pipe.process_all(text)
    assert "++" not in out
    for word in re.findall(r"[А-Яа-яЁё+]+", out):
        assert word.count("+") <= 1, word


def test_user_marked_word_is_left_alone(pipe):
    assert pipe.process_all("З+амок на горе.").startswith("З+амок")


def test_clitics_stay_unmarked(pipe):
    """Zaliznyak's «без удар.» / «нормально без удар.» words keep no stress of their own."""
    out = pipe.process_all("Обо всём подо льдом изо рта.")
    for w in ("Обо", "подо", "изо"):
        assert w in out, out


def test_often_unstressed_keep_their_mark_by_default(pipe):
    """«перед», «через», «между» are only a tendency in the dictionary, so the default still marks them."""
    out = pipe.process_all("Передо мной через двор.")
    assert "П+ередо" in out and "ч+ерез" in out, out


def test_analyze_spans_point_into_the_original_text(pipe):
    text = "Все пришли домой."
    for r in pipe.analyze(text):
        assert text[r["start"]:r["end"]] == r["word"]


def test_conservative_mode_is_off_by_default_and_costs_accuracy_when_on():
    """The switch trades accuracy for predictability, and the default must stay on the accurate side.

    Measured on the official set: conservative=0.6 gives 92.9 against 93.1 (McNemar 299:406, z=-4.0), because the
    model's unconfident MINORITY picks are right more often than the frequency prior. «Все пришли домой» is a live
    example: the model is right below the threshold and the frequent reading breaks it.
    """
    from ruaccent.v2.pipeline import Pipeline

    plain = Pipeline("small", workdir=WORKDIR, use_dictionary=False, threads=1)
    cons = Pipeline("small", workdir=WORKDIR, use_dictionary=False, threads=1, conservative=0.9)
    assert plain.conservative == 0.0
    assert plain.process_all("Все пришли домой.").startswith("Вс+е")
    assert cons.process_all("Все пришли домой.").startswith("Вс+ё")      # the documented cost, not a bug


def test_sources_are_reported(pipe):
    kinds = {r["source"] for r in pipe.analyze("Обо всём этом надо подумать через год.")}
    assert "clitic" in kinds and ("homograph" in kinds or "small" in kinds)


def test_preposition_shift_only_adds_a_mark_to_the_clitic():
    """A shift marks the preposition and takes nothing away from the notional word.

    The mark is not only prosody: it tells the consumer which vowel is stressed, and on a homograph which word it
    is at all (ног+и vs н+оги, spelled alike). A TTS without it can mispronounce an ordinary word just as easily,
    so every word keeps its own mark and the preposition gets the phrase stress on top.
    """
    from ruaccent.v2.pipeline import Pipeline

    p = Pipeline("small", workdir=WORKDIR, use_dictionary=False, threads=1, prep_shifts="usual")
    assert "н+а н+оги" in p.process_all("Он встал на ноги.")          # homograph
    assert "б+ез в+ести" in p.process_all("Он пропал без вести.")      # homograph
    assert "з+а г+ород" in p.process_all("Он поехал за город.")        # one reading only — mark still kept
    assert p.process_all("Пища идёт по нёбу.").endswith("п+о н+ёбу.")  # ё survives as well
    assert p.process_all("Самолёт летел по небу.").endswith("п+о н+ебу.")


def test_shift_never_removes_a_mark(pipe):
    """Whatever the shift does, a word that had a mark without it still has one."""
    from ruaccent.v2.pipeline import Pipeline

    p = Pipeline("small", workdir=WORKDIR, use_dictionary=False, threads=1, prep_shifts="all")
    for t in ["Он встал на ноги.", "Они шли по лесу.", "Он поехал за город.", "Взял за руку и повёл."]:
        plain = {w.replace("+", "") for w in pipe.process_all(t).split() if "+" in w}
        with_shift = {w.replace("+", "") for w in p.process_all(t).split() if "+" in w}
        assert plain <= with_shift, (plain, with_shift)


def test_preposition_shift_never_adds_a_second_mark(pipe):
    from ruaccent.v2.pipeline import Pipeline

    p = Pipeline("small", workdir=WORKDIR, use_dictionary=False, threads=1, prep_shifts="all")
    for t in ["Он встал на ноги.", "Они шли по лесу.", "Он пропал без вести.", "Взял за руку и повёл."]:
        out = p.process_all(t)
        for w in out.split():
            assert w.count("+") <= 1, out      # never two marks inside one word
        assert out.replace("+", "") == t


def test_case_pins_decide_name_vs_common_noun(pipe):
    # lowercase can never be the name: the pin answers before any model
    assert "кост+ей" in pipe.process_all("И костей не соберёшь.")
    assert "волк+ов" in pipe.process_all("Стая волков вышла к дороге.")
    # capitalized mid-sentence is the name
    assert "К+остей" in pipe.process_all("Пришёл Костей с работы.")
    assert "Т+ого" in pipe.process_all("Сборная Того сыграла вничью.")
    # sentence-initial capital carries no information: the pin stays silent
    rec = next(r for r in pipe.analyze("Костей не соберёшь.") if r["word"] == "Костей")
    assert rec["source"] != "case"
    # anaphoric «того» keeps its reading
    assert "тог+о" in pipe.process_all("Я видел того человека.")


def test_case_pins_yield_to_custom_dict():
    from ruaccent.v2.pipeline import Pipeline

    other = Pipeline("small", workdir=WORKDIR, use_dictionary=False, threads=1,
                     custom_dict={"костей": "к+остей"})
    assert "к+остей" in other.process_all("И костей не соберёшь.")


def test_case_pins_never_hold_a_homograph_or_dictionary_key(pipe):
    import gzip
    import json
    from pathlib import Path

    from ruaccent.v2.pipeline import TIERS

    root = Path(WORKDIR)
    ctx = set()
    for homo_dir, _s, _b in TIERS.values():
        c = root / homo_dir / "cands.json"
        if c.exists():
            ctx.update(k.lower().replace("ё", "е") for k in json.loads(c.read_text()))
    patch = root / "stress_patch.json.gz"
    if patch.exists():
        with gzip.open(patch, "rt") as f:
            ctx.update(json.load(f))
    bad = set(pipe.case_pins) & ctx
    assert not bad, sorted(bad)[:10]
    for k, (low, up) in pipe.case_pins.items():
        assert k == k.lower() and "ё" not in k and "+" not in k
        assert low.replace("+", "").replace("ё", "е") == k and up.replace("+", "").replace("ё", "е") == k


def test_ngram_pins_decide_by_collocation(pipe):
    # «дары»: the char model knows one reading, the shipped n-gram rules know both
    assert "Дар+ы" in pipe.process_all("Он читал «Гарри Поттер и Дары Смерти» вчера.")
    assert "Д+ары" in pipe.process_all("Священник вынес Святые Дары из алтаря.")
    assert "Д+арами" in pipe.process_all("Причастие Святыми Дарами совершается на литургии.")
    rec = next(r for r in pipe.analyze("дары волхвов") if r["word"] == "дары")
    assert rec["source"] == "ngram" and rec["out"] == "дар+ы"


def test_ngram_pins_yield_to_custom_layers():
    from ruaccent.v2.pipeline import Pipeline

    own = Pipeline("small", workdir=WORKDIR, use_dictionary=False, threads=1,
                   custom_ngrams={"дары": {"*": "д+ары"}})
    assert "д+ары" in own.process_all("дары волхвов")   # caller's entry replaces the shipped one
    via_dict = Pipeline("small", workdir=WORKDIR, use_dictionary=False, threads=1,
                        custom_dict={"дары": "д+ары"})
    assert "д+ары" in via_dict.process_all("дары волхвов")   # custom_dict silences the layer


def test_ngram_pins_hold_only_wordlike_keys(pipe):
    for k, rules in pipe.ngram_pins.items():
        assert k == k.lower() and "+" not in k and "ё" not in k
        for ng, v in rules.items():
            assert ng == "*" or k in ng.split()
            assert v.replace("+", "").replace("ё", "е") == k


def test_cascade_tier_escalates_unsure_homographs():
    from ruaccent.v2.pipeline import Pipeline

    pipe = Pipeline("cascade", workdir=WORKDIR, use_dictionary=False, threads=1)
    assert pipe.homograph_big is not None and pipe.homograph_tau == 0.9
    # the owner's canonical coin flips: small alone answers ст+оишь / вс+ё, large is sure of the opposite
    assert "сто+ишь" in pipe.process_all("Ты сколько тут стоишь?")
    assert "вс+е зн+ают" in pipe.process_all("Рассказ О. Генри «Дары волхвов» все знают.")
    # a sure sentence is not escalated: small's own answer stands
    rec = next(r for r in pipe.analyze("Все пришли домой.") if r["word"] == "Все")
    assert rec["out"] == "вс+е"


def test_small_graph_has_morph_output():
    from pathlib import Path
    from ruaccent.v2.homograph import OnePass

    d = Path(WORKDIR) / "homograph_small"
    hp = OnePass(d, threads=1)
    assert [o.name for o in hp.sess.get_outputs()] == ["c", "morph"]
    r_nom = hp("Новые учителя пришли в школу.")
    r_acc = hp("Я не видел учителя вчера.")
    assert any(x["pick"] == "учител+я" and x["source"] == "morph" for x in r_nom)
    assert any(x["pick"] == "уч+ителя" and x["source"] == "morph" for x in r_acc)


def test_use_dictionary_answers_ordinary_words_from_dict():
    from pathlib import Path
    from ruaccent.v2.pipeline import Pipeline

    if not (Path(WORKDIR) / "dictionary" / "accents.json.gz").exists():
        pytest.skip("no dictionary/accents.json.gz in weights dir")
    p = Pipeline("small", workdir=WORKDIR, use_dictionary=True, threads=1)
    recs = {r["word"]: r for r in p.analyze("На воротах висел замок, а квазиблямба осталась.")}
    assert recs["висел"]["source"] == "dict" and recs["висел"]["out"] == "вис+ел"
    assert recs["замок"]["source"] == "homograph" and recs["замок"]["out"] == "зам+ок"
    assert recs["квазиблямба"]["source"] == "small"
    # case_pins and ngram_pins still work alongside the full dictionary
    assert "Д+ары" in p.process_all("Священник вынес Святые Дары.")
    assert "кост+ей" in p.process_all("И костей не соберёшь.")


def test_custom_dict_overrides_homographs_and_custom_homographs_warns():
    from ruaccent import RUAccent

    a = RUAccent().load(model="small", workdir=WORKDIR, custom_dict={"замок": "з+амок"})
    assert a.process_all("На воротах висел замок.") == "На вор+отах вис+ел з+амок."
    rec = next(r for r in a.analyze("На воротах висел замок.") if r["word"] == "замок")
    assert rec["source"] == "custom" and rec["prob"] == 1.0

    with pytest.warns(DeprecationWarning, match="custom_homographs"):
        RUAccent().load(model="small", workdir=WORKDIR, custom_homographs={"замок": "з+амок"})


def test_process_yo_skip_regex_and_apply(pipe):
    assert pipe.process_yo("Все елки зеленые.") == "Все ёлки зелёные."
    assert "+" not in pipe.process_yo("На воротах висел замок.")
    assert pipe.process_all("<b>На воротах</b> висел замок.", skip_regex=r"<[^>]+>") == (
        "<b>На вор+отах</b> вис+ел зам+ок."
    )
    assert pipe.process_yo("<code>елки</code> и елки.", skip_regex=r"<code>.*?</code>") == (
        "<code>елки</code> и ёлки."
    )
    text = "На воротах висел замок."
    assert pipe.apply(text, pipe.analyze(text)) == pipe.process_all(text)


def test_morph_pick_end_to_end_through_pipeline(pipe):
    text = "Новые учителя пришли в школу, а прежнего учителя уже нет."
    out = pipe.process_all(text)
    assert "учител+я" in out and "уч+ителя" in out, out
    recs = [r for r in pipe.analyze(text) if r["word"].lower() == "учителя"]
    assert len(recs) == 2
    assert recs[0]["out"] == "учител+я" and recs[0]["source"] == "morph" and recs[0].get("morph_tag")
    assert recs[1]["out"] == "уч+ителя" and recs[1]["source"] == "morph" and recs[1].get("morph_tag")


@pytest.mark.parametrize("tier,subdir", [("medium", "homograph_medium"), ("large", "homograph_large")])
def test_medium_and_large_tiers_smoke(tier, subdir):
    from pathlib import Path
    from ruaccent.v2.pipeline import Pipeline

    if not (Path(WORKDIR) / subdir).exists():
        pytest.skip(f"no {subdir} in weights dir")
    p = Pipeline(tier, workdir=WORKDIR, use_dictionary=False, threads=1)
    assert p.process_all("На воротах висел замок.") == "На вор+отах вис+ел зам+ок."
    assert p.process_yo("Все елки зеленые.") == "Все ёлки зелёные."
