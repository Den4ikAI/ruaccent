"""Character-level word stress and ё restoration for ordinary words, with an optional confidence cascade.

A compact character RoFormer (``stress_small``) predicts both the stressed vowel position and per-'е'
ё probabilities in a single pass. In cascade mode, words whose calibrated confidence falls below the
threshold are escalated to ``stress_big``.
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

LETTERS = "абвгдежзийклмнопрстуфхцчшщъыьэюя-"
PAD, CLS, SEP, UNK = 0, 1, 2, 3
C2I = {c: i + 4 for i, c in enumerate(LETTERS)}
VOWELS = "аеиоуыэюя"
MAXLEN = 40
WORD_OK = set(LETTERS) | {"ё"}


#: the only productive combining forms whose ё is unstressed on its own («трёхс+отый», «четырёхуг+ольник»)
NUM_FORMS = ("трёх", "четырёх", "трех", "четырех")


def leaves_yo(word, pos, yo):
    """Return True if stress may legally sit on a vowel other than the word's ё.

    In Russian, ё carries the stress except in non-final elements of compound words
    («шёлкопр+яд», «вертолёторем+онтный», «трёхс+отый», «тёмно-с+иний»). Otherwise
    stress is forced onto ё so the output never contradicts a written ё (e.g. «е+ё», «погруж+ённые»).
    """
    if not yo or pos in yo or pos < 0 or "-" in word:
        return True
    base = word[2:] if word.startswith(("по", "не")) else word
    if word.startswith(NUM_FORMS) or base.startswith(NUM_FORMS):
        return True
    j = min(yo)
    return pos > j and any(c in VOWELS + "ё" for c in word[j + 1:pos])


def encode(word, maxlen=MAXLEN):
    w = word.lower().replace("ё", "е").replace("+", "")
    return [CLS] + [C2I.get(c, UNK) for c in w[: maxlen - 2]] + [SEP]


class CharStress:
    """One exported character model (ids [B,T] -> stress logits [B,T] masked to vowels, ё logits [B,T])."""

    def __init__(self, path, threads=1, temperature=None):
        path = Path(path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path / "model.onnx"), so, providers=["CPUExecutionProvider"])
        meta = {}
        if (path / "meta.json").exists():
            with open(path / "meta.json", encoding="utf-8") as fh:
                meta = json.load(fh)
        self.temperature = temperature if temperature is not None else meta.get("temperature", 1.0)
        self.yo_threshold = meta.get("yo_threshold", 0.5)

    #: split large batches into length-sorted buckets to limit padding overhead
    BUCKET = 64

    def __call__(self, words):
        """-> [(stress index in the word or -1, calibrated confidence, {index of 'е' that is really ё})]"""
        if not words:
            return []
        if len(words) > self.BUCKET:
            order = sorted(range(len(words)), key=lambda i: len(words[i]))
            out = [None] * len(words)
            for a in range(0, len(order), self.BUCKET):
                idx = order[a:a + self.BUCKET]
                for i, r in zip(idx, self._run([words[i] for i in idx])):
                    out[i] = r
            return out
        return self._run(words)

    def _run(self, words):
        enc = [encode(w) for w in words]
        T = max(len(e) for e in enc)
        ids = np.zeros((len(enc), T), dtype=np.int64)
        for i, e in enumerate(enc):
            ids[i, : len(e)] = e
        st, yo = self.sess.run(None, {"ids": ids})
        out = []
        for i, w in enumerate(words):
            row = st[i, : len(enc[i])] / self.temperature
            row = row - row.max()
            p = np.exp(row)
            p /= p.sum()
            j = int(p.argmax())
            pos = j - 1                                   # ids[0] is [CLS]
            if not (0 <= pos < len(w)) or w.lower()[pos] not in VOWELS + "ё":
                pos = -1
            wl = w.lower()
            ye = {k - 1 for k in range(1, len(enc[i]) - 1)
                  if wl[k - 1] == "е" and 1 / (1 + np.exp(-yo[i, k])) > self.yo_threshold}
            conf = float(p.max())
            ys = sorted({k for k, ch in enumerate(wl) if ch == "ё"} | ye)
            if not leaves_yo(wl, pos, ys):
                # the mark belongs on the ё: pick the model's best one and renormalise over them, the same way the
                # homograph model handles a ё the caller wrote
                pos = max(ys, key=lambda k: p[k + 1])
                tot = float(sum(p[k + 1] for k in ys))
                conf = float(p[pos + 1] / tot) if tot > 0 else 1.0
            out.append((pos, conf, ye))
        return out


class StressModel:
    """Dictionary → small character model → (only when unsure) big character model."""

    #: the character models never see context, so a word's answer is a pure function of its spelling — and a good
    #: share of word occurrences in ordinary prose are repeats, which a cache removes
    CACHE_MAX = 200_000

    def __init__(self, small_dir, big_dir=None, dictionary=None, threads=1, cascade_threshold=0.9):
        self.small = CharStress(small_dir, threads)
        self.big = CharStress(big_dir, threads) if big_dir else None
        self.dict = dictionary or {}
        self.tau = cascade_threshold
        self._cache = {}

    @staticmethod
    def _can_handle(word):
        """The model's alphabet is lowercase Cyrillic and the hyphen; anything else (Latin, digits) would be all-UNK,
        and it is better to leave such a token alone than to invent a stress for it."""
        w = word.lower()
        return bool(w) and all(c in WORD_OK for c in w) and any(c in VOWELS + "ё" for c in w)

    def stress_words(self, words):
        """-> [(stress index or -1, source, {indices of 'е' that are ё}, confidence)].

        source is dict|small|big|skip; the confidence is the calibrated probability of the chosen vowel, 1.0 for a
        dictionary hit and None where the model was not asked. On a cascaded word it is the BIG model's
        confidence -- the number that belongs to the answer actually returned, not to the one that was rejected.
        """
        res = [None] * len(words)
        ask = []
        for i, w in enumerate(words):
            if not self._can_handle(w):
                res[i] = (-1, "skip", set(), None)
                continue
            d = self.dict.get(w.lower().replace("ё", "е"))
            if d is not None:
                plain = d.replace("+", "")
                res[i] = (d.index("+") if "+" in d else -1, "dict",
                          {j for j, c in enumerate(plain) if c == "ё"}, 1.0)
            else:
                hit = self._cache.get(w.lower())
                if hit is not None:
                    res[i] = hit
                else:
                    ask.append(i)
        if ask:
            got = self.small([words[i] for i in ask])
            route = []
            for i, (pos, conf, yo) in zip(ask, got):
                if self.big is not None and conf < self.tau:
                    route.append(i)
                else:
                    res[i] = (pos, "small", yo, conf)
            if route:
                for i, (pos, conf, yo) in zip(route, self.big([words[i] for i in route])):
                    res[i] = (pos, "big", yo, conf)
            if len(self._cache) < self.CACHE_MAX:
                for i in ask:
                    self._cache[words[i].lower()] = res[i]
        return res
