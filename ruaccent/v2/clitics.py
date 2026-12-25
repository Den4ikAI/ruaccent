"""Unstressed function words (proclitics) and optional preposition stress shifts.

Clitics are grouped into three levels matching Zaliznyak's grammar dictionary:
    always  — never stressed (обо, -нибудь, …)
    normal  — normally unstressed (подо, изо, предо, ото, безо, …); default level
    often   — frequently unstressed in fluent speech (перед, через, между, …); opt-in

Words that are clitics in one sense and stressed in another (надо, перед, или) are excluded
and left to the contextual models.

``prep_shifts.json`` lists combinations where phrase stress shifts onto the preposition
(н+а н+оги, з+а г+ород), graded by obligatoriness (``required``, ``usual``, ``all``).
Shifts are opt-in and only add a stress mark on the preposition without removing the noun's mark.
"""
import json
import re
from pathlib import Path

_DATA = Path(__file__).parent / "data"
LEVELS = ("always", "normal", "often")
# tails whose head keeps the stress; Zaliznyak marks -то/-ка/-де/-нибудь, the rest are the same construction
EXTRA_TAILS = ("либо", "таки")


class Clitics:
    #: which grades of the shift table are applied for each setting of `shifts`
    SHIFT_GRADES = {"required": ("обязательно",), "usual": ("обязательно", "обычно"),
                    "all": ("обязательно", "обычно", "вариативно")}

    def __init__(self, path=None, level="normal", shifts=False, shifts_path=None):
        if level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}")
        with open(path or _DATA / "clitics.json", encoding="utf-8") as fh:
            d = json.load(fh)
        keep = set(LEVELS[: LEVELS.index(level) + 1])
        self.level = level
        self.words = {x["word"] for x in d["clitics"] if x["level"] in keep and not x["word"].startswith("-")}
        self.ambiguous = {x["word"]: x for x in d.get("ambiguous", [])}
        tails = tuple(d.get("hyphen_tails", ())) + EXTRA_TAILS
        self.tail_re = re.compile(r"-(?:%s)$" % "|".join(map(re.escape, tails)))
        self._keys = {self._key(w) for w in self.words}
        self.shifts = {}
        if shifts:
            grades = self.SHIFT_GRADES[shifts if isinstance(shifts, str) else "required"]
            with open(shifts_path or _DATA / "prep_shifts.json", encoding="utf-8") as fh:
                s = json.load(fh)
            for r in s["shifts"]:
                if r.get("usage") not in grades:
                    continue
                mark = r["stress"].index("+")
                self.shifts[(self._key(r["prep"]), self._key(r["word"]))] = mark

    @staticmethod
    def _key(word):
        return word.lower().replace("ё", "е").replace("+", "")

    def is_clitic(self, word):
        return self._key(word) in self._keys

    def strip_tail(self, word):
        """«кто-нибудь» -> «кто» (the part that may carry the stress), otherwise None."""
        m = self.tail_re.search(word.lower())
        return word[: m.start()] if m else None

    def shift(self, prep, word):
        """-> index of the vowel of the PREPOSITION that takes the stress in this pair, or None."""
        return self.shifts.get((self._key(prep), self._key(word)))
