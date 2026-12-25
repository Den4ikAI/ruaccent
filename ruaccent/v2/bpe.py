"""Byte-level BPE (GPT-2 style) implemented using only the Python standard library.

Reads Hugging Face ``tokenizer.json`` directly without requiring ``transformers`` or ``tokenizers``.
Validates the exact pipeline used by v2 models on load: NFC normalizer, ByteLevel pre-tokenizer
(``add_prefix_space=false``, ``use_regex=true``), and BPE without dropout.

    tok = ByteBPE("/path/to/tokenizer")
    tok.encode("Замок на двери")      # -> list[int], without special tokens
    tok.cls_id, tok.sep_id
"""
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")


@lru_cache(maxsize=1)
def _byte_table():
    """The GPT-2 byte<->unicode mapping: every byte becomes a printable character."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def _split(text):
    """GPT-2 pre-tokenizer split written procedurally because stdlib ``re`` lacks ``\\p{L}``."""
    out, i, n = [], 0, len(text)
    while i < n:
        for c in _CONTRACTIONS:
            if text.startswith(c, i):
                out.append(c)
                i += len(c)
                break
        else:
            j = i
            space = text[j] == " " and j + 1 < n and not text[j + 1].isspace()
            if space:
                j += 1
            ch = text[j] if j < n else ""
            if ch and ch.isalpha():
                k = j
                while k < n and text[k].isalpha():
                    k += 1
            elif ch and ch.isdigit():
                k = j
                while k < n and text[k].isdigit():
                    k += 1
            elif ch and not ch.isspace():
                k = j
                while k < n and not text[k].isspace() and not text[k].isalpha() and not text[k].isdigit():
                    k += 1
            else:                                    # whitespace run: the last space starts the next piece
                k = i
                while k < n and text[k].isspace():
                    k += 1
                if k < n:
                    k -= 1
                if k == i:
                    k = i + 1
                out.append(text[i:k])
                i = k
                continue
            out.append(text[i:k])
            i = k
    return out


class ByteBPE:
    def __init__(self, path):
        path = Path(path)
        f = path / "tokenizer.json" if path.is_dir() else path
        with open(f, encoding="utf-8") as fh:
            t = json.load(fh)
        norm = (t.get("normalizer") or {}).get("type")
        if norm not in (None, "NFC"):
            raise ValueError(f"unsupported normalizer {norm!r}")
        pre = t.get("pre_tokenizer") or {}
        if pre.get("type") != "ByteLevel" or pre.get("add_prefix_space") or not pre.get("use_regex", True):
            raise ValueError(f"unsupported pre_tokenizer {pre!r}")
        m = t["model"]
        if m.get("type") != "BPE" or m.get("dropout"):
            raise ValueError(f"unsupported model {m.get('type')!r}")
        self.nfc = norm == "NFC"
        # the merge table repeats the vocabulary's strings; interning makes the two share one object each and
        # saves about a third of this object's memory
        self.vocab = {sys.intern(k): v for k, v in m["vocab"].items()}
        merges = m.get("merges") or []
        pairs = (tuple(x) if isinstance(x, list) else tuple(x.split(" ")) for x in merges)
        self.ranks = {(sys.intern(a), sys.intern(b)): i for i, (a, b) in enumerate(pairs)}
        self.b2u = _byte_table()
        self.unk = m.get("unk_token")
        special = {a["content"]: a["id"] for a in t.get("added_tokens", [])}
        # added tokens are matched literally, before the pre-tokenizer: this vocabulary adds runs of spaces
        # («  » is one token, not two) and a few placeholders like |||EMAIL_ADDRESS|||
        self.added = special
        self.added_re = (re.compile("|".join(re.escape(c) for c in sorted(special, key=len, reverse=True)))
                         if special else None)
        cfg = {}
        p = (path if path.is_dir() else path.parent) / "tokenizer_config.json"
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                cfg = json.load(fh)
        self.cls_id = self._special(cfg.get("cls_token", "[CLS]"), special)
        self.sep_id = self._special(cfg.get("sep_token", "[SEP]"), special)
        self.pad_id = self._special(cfg.get("pad_token", "[PAD]"), special)
        self._cache = {}

    def _special(self, token, added):
        if token in added:
            return added[token]
        if token in self.vocab:
            return self.vocab[token]
        raise KeyError(f"special token {token!r} is not in the vocabulary")

    def _bpe(self, piece):
        """piece: the byte-level string of one pre-token -> list of sub-token strings."""
        got = self._cache.get(piece)
        if got is not None:
            return got
        word = list(piece)
        while len(word) > 1:
            best, where = None, -1
            for i in range(len(word) - 1):
                r = self.ranks.get((word[i], word[i + 1]))
                if r is not None and (best is None or r < best):
                    best, where = r, i
            if where < 0:
                break
            word[where: where + 2] = [word[where] + word[where + 1]]
        self._cache[piece] = word
        return word

    def encode(self, text):
        if not text:
            return []
        if self.nfc:
            text = unicodedata.normalize("NFC", text)
        if self.added_re is None:
            return self._encode_plain(text)
        out, pos = [], 0
        for m in self.added_re.finditer(text):
            out += self._encode_plain(text[pos:m.start()])
            out.append(self.added[m.group()])
            pos = m.end()
        return out + self._encode_plain(text[pos:])

    def _encode_plain(self, text):
        out = []
        for piece in _split(text):
            s = "".join(self.b2u[b] for b in piece.encode("utf-8"))
            for sub in self._bpe(s):
                i = self.vocab.get(sub)
                if i is None:
                    raise KeyError(f"token {sub!r} missing from the vocabulary")   # cannot happen for byte-level BPE
                out.append(i)
        return out
