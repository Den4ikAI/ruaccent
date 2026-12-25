"""ё carries the stress unless it sits in a non-final element of a compound."""
import os

import pytest

from ruaccent.v2.stress import leaves_yo

WORKDIR = os.environ.get("RUACCENT_TEST_V2_WORKDIR")


def yo(w):
    return sorted(i for i, c in enumerate(w) if c == "ё")


@pytest.mark.parametrize("word,pos", [
    ("свёкла", 5),         # written ё overrides a stress prediction on the final vowel
    ("её", 0),
    ("погружённые", 4),
    ("творёны", 5),
])
def test_stress_is_moved_onto_the_yo(word, pos):
    assert not leaves_yo(word, pos, yo(word))


@pytest.mark.parametrize("word,pos", [
    ("шёлкопряд", 8),               # a whole stem between the ё and the stress
    ("вертолёторемонтный", 12),
    ("неплатёжеспособный", 13),
    ("приёмосдаточный", 9),
    ("трёхсотый", 5),               # numeral combining form: no vowel in between, still unstressed
    ("четырёхугольник", 10),
    ("потрёхсотенный", 7),
    ("тёмно-синий", 7),             # hyphenated: left to the model
    ("ёлка", 0),                    # already on the ё
    ("подъём", 4),
])
def test_the_model_keeps_its_answer(word, pos):
    assert leaves_yo(word, pos, yo(word))


@pytest.mark.skipif(not WORKDIR, reason="set RUACCENT_TEST_V2_WORKDIR")
@pytest.mark.parametrize("dirname", ["stress_small", "stress_big"])
def test_both_char_models_obey_it(dirname):
    from pathlib import Path

    from ruaccent.v2.stress import CharStress
    d = Path(WORKDIR) / dirname
    if not d.exists():
        pytest.skip(f"no {dirname}")
    m = CharStress(d, threads=1)
    words = ["свёкла", "повержённый", "её", "звёзды", "подъём", "трёхсотый", "шёлкопряд", "трёхэтажный", "четырёхугольник"]
    got = {w: (w[:p] + "+" + w[p:]) if p >= 0 else w for w, (p, _, _) in zip(words, m(words))}
    assert got["свёкла"] == "св+ёкла"
    assert got["повержённый"] == "поверж+ённый"
    assert got["её"] == "е+ё"
    assert got["звёзды"] == "зв+ёзды"
    assert got["подъём"] == "подъ+ём"
    assert got["трёхсотый"] == "трёхс+отый"          # the rule must not touch the numeral forms
    assert got["шёлкопряд"] == "шёлкопр+яд"
    assert got["трёхэтажный"] == "трёхэт+ажный"
    assert got["четырёхугольник"] == "четырёхуг+ольник"


@pytest.mark.skipif(not WORKDIR, reason="set RUACCENT_TEST_V2_WORKDIR")
def test_cache_and_bucketing_are_pure_speed():
    """Both changes exist only to go faster: the character model never sees context, so a repeated word must give
    the same answer, and splitting a batch into length buckets must match one padded batch exactly."""
    from pathlib import Path

    from ruaccent.v2.stress import CharStress, StressModel
    d = Path(WORKDIR) / "stress_small"
    m = CharStress(d, threads=1)
    words = ["я", "интернационализироваться", "слово", "полке", "ёлка", "кто-нибудь", "её"] * 20
    assert len(words) > CharStress.BUCKET
    ref = [x for i in range(0, len(words), 16) for x in m._run(words[i:i + 16])]
    assert m(words) == ref

    s = StressModel(d, threads=1)
    first = s.stress_words(words)
    assert s.stress_words(words) == first and len(s._cache) > 0


@pytest.mark.skipif(not WORKDIR, reason="set RUACCENT_TEST_V2_WORKDIR")
def test_stress_patch_is_applied_and_never_pins_a_context_word():
    """stress_patch.json.gz holds forms the character models get wrong where the audio corpus confirms the
    dictionary reading outright. Two invariants matter more than the entries themselves: the patch must actually
    reach the answer, and it must not contain a word the homograph model decides from context -- pinning one of
    those would trade a rare error for a systematic one."""
    import gzip
    import json
    from pathlib import Path

    from ruaccent.v2.pipeline import Pipeline, TIERS

    root = Path(WORKDIR)
    p = root / "stress_patch.json.gz"
    if not p.exists():
        pytest.skip("no stress_patch.json.gz in the weights directory")
    with gzip.open(p, "rt") as f:
        patch = json.load(f)
    assert patch and all("+" in v for v in patch.values())
    assert all(k == k.lower() and "ё" not in k and "+" not in k for k in patch)

    ctx = set()
    for homo_dir, _s, _b in TIERS.values():
        c = root / homo_dir / "cands.json"
        if c.exists():
            ctx.update(k.lower().replace("ё", "е") for k in json.loads(c.read_text()))
        m = root / homo_dir / "morph_pick.json.gz"
        if m.exists():
            with gzip.open(m, "rt") as f:
                ctx.update(k.lower().replace("ё", "е") for k in json.load(f))
    assert not (set(patch) & ctx), sorted(set(patch) & ctx)[:10]

    pipe = Pipeline("small", workdir=WORKDIR, threads=1)
    key, want = next(iter(patch.items()))
    pos, src, _yo, conf = pipe.stress.stress_words([key])[0]
    assert src == "dict" and conf == 1.0 and pos == want.index("+")
    # a caller's own dictionary still wins over the shipped patch
    other = Pipeline("small", workdir=WORKDIR, threads=1, custom_dict={key: key[:1] + "+" + key[1:]})
    assert other.stress.stress_words([key])[0][0] == 1
