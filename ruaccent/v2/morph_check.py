"""Morphology-to-stress consistency checker for the v2 homograph model.

Compares a predicted Universal Dependencies tag (e.g. ``NOUN|Case=Gen|Gender=Fem|Number=Sing``)
against the morphological analyses stored in ``morphdict.json.gz``.

    verdict(key, label, tag, cands) -> ("ok" | "ambig" | "contra" | "nomatch" | "nodict" | "notag", compatible)
"""
import json
import sys

CASE = {"nominative": "Nom", "genitive": "Gen", "dative": "Dat", "accusative": "Acc", "instrumental": "Ins",
        "prepositional": "Loc", "locative": "Loc", "partitive": "Gen", "vocative": "Voc"}
NUM = {"singular": "Sing", "plural": "Plur"}
GEN = {"masculine": "Masc", "feminine": "Fem", "neuter": "Neut"}
PERS = {"first-person": "1", "second-person": "2", "third-person": "3"}
NOMINAL = {"noun", "name", "proper noun"}
ADJLIKE = {"adj", "det", "pron", "num", "participle"}
OTHER = {"prep": "P", "conj": "C", "particle": "R", "intj": "I"}


def kaikki_feats(pos, tags):
    """-> dict of constraint sets (cls, Case, Number, Gender, Person, Tense, Mood, VerbForm, Short)."""
    t = set(tags)
    f = {}
    if pos == "UD":
        ud = tags[0].split("|")
        p = ud[0]
        # single example tag per variant (ё-homograph dictionary): keep only the word class
        if p == "VERB" and any(kv.startswith("Case=") for kv in ud[1:]):
            p = "ADJ"  # participle
        if p == "VERB" and not any(kv.split("=")[0] in ("Tense", "Mood", "VerbForm") for kv in ud[1:]):
            return {"cls": {"V", "A"}}  # short passive participle (сохранён: VERB|Gender=Masc|Number=Sing)
        f["cls"] = {"NOUN": {"N"}, "VERB": {"V"}, "ADJ": {"A"}, "DET": {"A"}, "PRON": {"A", "N"}, "NUM": {"A"},
                    "ADV": {"D"}, "ADP": {"P"}, "CONJ": {"C"}, "SCONJ": {"C"}, "PART": {"R"}, "INTJ": {"I"}}.get(p, {p})
        return f
    if "canonical" in t:
        if pos in NOMINAL:
            return {"cls": {"N"}, "Case": {"Nom"}, "Number": {"Sing", "Plur"}}
        if pos == "verb":
            return {"cls": {"V"}, "VerbForm": {"Inf"}}
        if pos in ADJLIKE:
            return {"cls": {"A"}, "Case": {"Nom", "Acc"}}
        return {"cls": {"D" if pos == "adv" else OTHER.get(pos, pos)}}
    if pos == "verb":
        if "participle" in t and "adverbial" in t:
            f["cls"] = {"V"}
            f["VerbForm"] = {"Conv"}
        elif "participle" in t or t & set(CASE) or "short-form" in t:
            f["cls"] = {"A"}  # participle forms are often listed under the verb without the "participle" tag
        else:
            f["cls"] = {"V"}
            if "infinitive" in t:
                f["VerbForm"] = {"Inf"}
            if "imperative" in t:
                f["Mood"] = {"Imp"}
            elif t & {"past", "present", "future"}:
                f["Mood"] = {"Ind"}
                f["Tense"] = {"Past"} if "past" in t else {"Nonpast"}
            if t & set(PERS):
                f["Person"] = {PERS[x] for x in t if x in PERS}
    elif pos in NOMINAL:
        f["cls"] = {"N"}
    elif pos in ADJLIKE:
        f["cls"] = {"A"}
    elif pos == "adv":
        f["cls"] = {"D", "A"}  # kaikki lists всё/все etc. under adv too
    else:
        f["cls"] = {OTHER.get(pos, pos)}
    if t & set(CASE):
        f["Case"] = {CASE[x] for x in t if x in CASE}
        if "locative" in t or "prepositional" in t:
            f["LocKind"] = ({"loc2"} if "locative" in t else set()) | ({"prep"} if "prepositional" in t else set())
    if t & set(NUM):
        f["Number"] = {NUM[x] for x in t if x in NUM}
    if t & set(GEN) and f.get("Number") != {"Plur"}:
        f["Gender"] = {GEN[x] for x in t if x in GEN}
        f.setdefault("Number", {"Sing"})
    if "short-form" in t or "short" in t:
        f["Short"] = {"Yes"}
    return f


def ud_feats(tag):
    p, *fs = tag.split("|")
    cls = {"NOUN": "N", "PROPN": "N", "VERB": "V", "ADJ": "A", "DET": "A", "PRON": "A", "NUM": "A",
           "ADV": "D", "ADP": "P", "CONJ": "C", "SCONJ": "C", "PART": "R", "INTJ": "I"}.get(p, p)
    f = {"cls": cls}
    for kv in fs:
        if "=" not in kv:
            continue
        k, v = kv.split("=", 1)
        if k == "Tense":
            v = "Past" if v == "Past" else "Nonpast"
        if k == "Variant":
            k, v = "Short", "Yes"
        if k == "Degree":
            continue
        f[k] = v
    if p == "PRON":
        f["cls"] = "A|N"
    return f


def compatible(a, u):
    """a: analysis constraints (sets), u: tagger features (single values)."""
    ucls = set(u["cls"].split("|"))
    if not (a["cls"] & ucls):
        return False
    for k, v in u.items():
        if k == "cls":
            continue
        if k in a and v not in a[k]:
            return False
    if a.get("Short") and "Short" not in u and "A" in ucls:
        return False
    if a.get("Mood") == {"Imp"} and u.get("Mood", "Imp") != "Imp" and not (u.get("Person") == "2"):
        return False
    return True


def _pool():
    """Return an interner that shares one frozen constraint dict per distinct feature set."""
    pool = {}

    def intern_feats(f):
        k = tuple(sorted((x, tuple(sorted(v))) for x, v in f.items()))
        r = pool.get(k)
        if r is None:
            pool[k] = r = {x: frozenset(v) for x, v in f.items()}
        return r

    return intern_feats


def _entry(vs, intern_feats):
    e = {}
    for v, an in vs.items():
        real = [x for x in an if x[1] != ["canonical"]]
        e[sys.intern(v)] = tuple(intern_feats(kaikki_feats(p, t)) for p, t in (real or an))
    return e


def build(raw):
    """raw (word -> variant -> list of [pos, tags]) -> word -> variant -> tuple of constraint dicts."""
    intern_feats = _pool()
    return {sys.intern(k): _entry(vs, intern_feats) for k, vs in raw.items()}


def load(text):
    """Stream-decode ``morphdict`` JSON one key at a time to avoid peak-RSS arena bloat."""
    dec = json.JSONDecoder()
    intern_feats = _pool()
    d = {}
    i, n = text.index("{") + 1, len(text)
    while True:
        while i < n and text[i] in " \t\r\n,":
            i += 1
        if i >= n or text[i] == "}":
            return d
        k, i = dec.raw_decode(text, i)
        while text[i] in " \t\r\n":
            i += 1
        if text[i] != ":":
            raise ValueError("morphdict: ':' expected at %d" % i)
        i += 1
        while text[i] in " \t\r\n":
            i += 1
        vs, i = dec.raw_decode(text, i)
        d[sys.intern(k)] = _entry(vs, intern_feats)


class Checker:
    def __init__(self, path):
        with open(path, encoding="utf-8") as fh:
            self.d = load(fh.read())

    @classmethod
    def from_text(cls, text):
        obj = cls.__new__(cls)
        obj.d = load(text)
        return obj

    def verdict(self, key, label, tag, cands, prev_word=None):
        if not tag or tag.split("|")[0] in ("X", "None", "H", "LATN", "PUNCT", "SYM"):
            return "notag", []
        ent = self.d.get(key)
        if ent is None or any(v not in ent for v in cands):
            return "nodict", []
        u = ud_feats(tag)
        if u.get("Person") == "2" and u.get("Number") == "Plur" and u["cls"] == "V":
            u = {k: v for k, v in u.items() if k not in ("Mood", "Tense", "VerbForm")}  # -ите: tagger confuses Imp/Ind
        ok = [v for v in cands if any(compatible(a, u) for a in ent[v])]
        if u.get("Case") == "Loc" and prev_word and len(ok) > 1:
            kinds = {v: set().union(*[a.get("LocKind", set()) for a in ent[v] if compatible(a, u)]) for v in ok}
            want = "loc2" if prev_word.lower() in ("в", "во", "на") else "prep"
            if any(want in kv for kv in kinds.values()) and any(want not in kv for kv in kinds.values()):
                ok = [v for v in ok if want in kinds[v]]
        if not ok:
            return "nomatch", ok
        if label not in ok:
            return "contra", ok
        return ("ok" if len(ok) == 1 else "ambig"), ok
