"""Our byte-level BPE must agree with the reference tokenizer token for token.

The reference (`transformers`) is only used here, as an oracle; the package itself no longer depends on it.

    RUACCENT_TEST_TOKENIZER=<dir with tokenizer.json> pytest tests/test_v2_bpe.py
"""
import os

import pytest

TOK = os.environ.get("RUACCENT_TEST_TOKENIZER")
pytestmark = pytest.mark.skipif(not TOK, reason="set RUACCENT_TEST_TOKENIZER")

CASES = [
    "", " ", "Замок на двери замка был сломан.", "  двойной пробел", "   три", "    четыре", "a  b   c",
    "Hello, world! 123", "ЗАМОК", "кофе-брейк", "ёжик 😀 emoji", "https://example.ru/a?b=1", "тест\nперенос",
    "Всё-таки 25% и 3,5 кг.", "|||EMAIL_ADDRESS|||", " неразрывный", "\t таб", "x" * 300,
    "Он пропал без вести, а она шла по нёбу.", "1,5-2 раза", "«кавычки» и — тире",
]


@pytest.fixture(scope="module")
def pair():
    from transformers import AutoTokenizer

    from ruaccent.v2.bpe import ByteBPE

    return ByteBPE(TOK), AutoTokenizer.from_pretrained(TOK)


@pytest.mark.parametrize("text", CASES)
def test_matches_the_reference(pair, text):
    mine, ref = pair
    assert mine.encode(text) == ref(text, add_special_tokens=False)["input_ids"]


def test_special_ids(pair):
    mine, ref = pair
    assert (mine.cls_id, mine.sep_id) == (ref.cls_token_id, ref.sep_token_id)


def test_rejects_an_unsupported_tokenizer(tmp_path):
    import json

    from ruaccent.v2.bpe import ByteBPE

    bad = tmp_path / "tokenizer.json"
    json.dump({"normalizer": {"type": "NFKC"}, "pre_tokenizer": {"type": "ByteLevel"},
               "model": {"type": "BPE", "vocab": {}, "merges": []}}, open(bad, "w"))
    with pytest.raises(ValueError):
        ByteBPE(bad)


def test_vocabulary_strings_are_shared_with_the_merge_table(pair):
    """Interning makes the two tables share one string object each: ~10 MB on this vocabulary."""
    mine, _ = pair
    a, b = next(iter(mine.ranks))
    assert a is next(k for k in mine.vocab if k == a)
