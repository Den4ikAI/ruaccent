"""The v2 pipeline: text in, the same text out with ё restored and '+' before every stressed vowel.

Order of work, per sentence:
  1. normalise (links, nbsp, soft hyphens, ALL CAPS …) while keeping an offset map back to the caller's string;
  2. resolve dictionary homographs in ONE encoder pass over the sentence (ruaccent.v2.homograph);
  3. everything else: dictionary → small character model → big one only where the small is unsure
     (ruaccent.v2.stress);
  4. splice the results into the ORIGINAL text, so anything the normaliser touched (a link, a double space, the
     casing of a headline) comes back exactly as the caller wrote it.

Nothing here rewrites the user's own marks: a word that already carries '+' is left alone.
"""
import gzip
import json
import re
from pathlib import Path

from razdel import sentenize

from .clitics import Clitics
from .stress import StressModel, VOWELS
from .text import homograph_key, normalize

# "+" belongs to the word: without it «пост+авили» splits into «пост» and «авили» and the second half
# gets a stress mark of its own
WORD = re.compile(r"[А-Яа-яЁё+]+(?:-[А-Яа-яЁё+]+)*")
TIERS = {"small": ("homograph_small", "stress_small", None),
         "medium": ("homograph_medium", "stress_small", None),
         "large": ("homograph_large", "stress_big", None),
         "cascade": ("homograph_small", "stress_small", "stress_big")}
# the cascade tier escalates HOMOGRAPHS too: when the small model's calibrated top probability on any homograph
# in the sentence is below tau, the whole sentence is re-asked of the large one-pass graph. tau matches the
# character cascade's threshold; roughly a fifth of sentences escalate.
HOMOGRAPH_CASCADE = {"cascade": ("homograph_large", 0.9)}


def _put_stress(word, pos):
    return word[:pos] + "+" + word[pos:] if 0 <= pos < len(word) else word


def _apply_yo(word, yo_idx):
    if not yo_idx:
        return word
    chars = list(word)
    for i in yo_idx:
        if i < len(chars) and chars[i] in "еЕ":
            chars[i] = "ё" if chars[i] == "е" else "Ё"
    return "".join(chars)


class Pipeline:
    def __init__(self, tier="small", custom_dict=None, use_dictionary=False,
                 repo=None, workdir=None, threads=1, cascade_threshold=0.9,
                 clitic_level="normal", prep_shifts=False, conservative=0.0, custom_ngrams=None):
        """conservative: when >0, homographs whose calibrated top probability is below this threshold
        fall back to the key's most frequent reading instead of the model's pick (opt-in, default 0.0)."""
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}")
        self.tier = tier
        root = self._resolve(repo, workdir, tier, use_dictionary=use_dictionary)
        from .homograph import OnePass
        homo_dir, small_dir, big_dir = TIERS[tier]
        self.homograph = OnePass(root / homo_dir, threads=threads)
        self.homograph_big, self.homograph_tau = None, 0.0
        hc = HOMOGRAPH_CASCADE.get(tier)
        if hc:
            self.homograph_big = OnePass(root / hc[0], threads=threads)
            self.homograph_tau = hc[1]
        dictionary = {}
        if use_dictionary:
            p = root / "dictionary" / "accents.json.gz"
            if p.exists():
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    dictionary = json.load(f)
        # Load shipped single-reading stress patch (if present); custom_dict overrides everything.
        patch = root / "stress_patch.json.gz"
        if patch.exists():
            with gzip.open(patch, "rt", encoding="utf-8") as f:
                dictionary.update(json.load(f))
        self.custom_dict = {homograph_key(k): v for k, v in (custom_dict or {}).items()}
        dictionary.update(self.custom_dict)
        self.stress = StressModel(root / small_dir, (root / big_dir) if big_dir else None,
                                  dictionary=dictionary, threads=threads, cascade_threshold=cascade_threshold)
        with open(Path(__file__).parent / "data" / "case_pins.json", encoding="utf-8") as f:
            self.case_pins = json.load(f)
        with open(Path(__file__).parent / "data" / "ngram_pins.json", encoding="utf-8") as f:
            raw = json.load(f)
        raw.update(custom_ngrams or {})

        def ngkey(ng):
            return ng if ng == "*" else " ".join(homograph_key(w) for w in ng.split())

        self.ngram_pins = {homograph_key(k): {ngkey(ng): v for ng, v in rules.items()} for k, rules in raw.items()}
        self.clitics = Clitics(level=clitic_level, shifts=prep_shifts)
        self.conservative = float(conservative)

    @staticmethod
    def _resolve(repo, workdir, tier, use_dictionary=False):
        """Local directory first (offline and reproducible), the Hub only when nothing local has the files."""
        if workdir:
            root = Path(workdir)
            if (root / TIERS[tier][0]).exists() and (
                    not use_dictionary or (root / "dictionary" / "accents.json.gz").exists()):
                return root
        from .hub import download
        want = [d for d in TIERS[tier] if d]
        if tier in HOMOGRAPH_CASCADE:
            want.append(HOMOGRAPH_CASCADE[tier][0])
        patterns = [f"{d}/" for d in want] + ["stress_patch.json.gz"]
        if use_dictionary:
            patterns.append("dictionary/")
        return download(repo or "ruaccent/accentuator-v2", patterns, cache=workdir)

    def _ngram_pin(self, k, i, keys):
        """Hand-curated n-gram rules: the longest window of neighbouring word keys that matches a rule for this
        form wins; "*" answers when no window matched. A form not in the table falls through untouched, and a
        caller's custom_dict entry for the form still wins by silencing the whole layer."""
        rules = self.ngram_pins.get(k)
        if rules is None or k in self.custom_dict:
            return None
        best = None
        for ng, reading in rules.items():
            if ng == "*":
                continue
            ws = ng.split()
            for j, w in enumerate(ws):
                if w != k:
                    continue
                a = i - j
                if a >= 0 and a + len(ws) <= len(keys) and keys[a:a + len(ws)] == ws:
                    if best is None or len(ws) > best[0]:
                        best = (len(ws), reading)
        return best[1] if best else rules.get("*")

    def _case_pin(self, word, k, first):
        """Resolve unambiguous name-vs-common pairs by token casing (lowercase -> common,
        mid-sentence Title -> name; sentence-initial and ALL-CAPS fall through). Yield to custom_dict."""
        pair = self.case_pins.get(k)
        if pair is None or k in self.custom_dict:
            return None
        if word.islower():
            return pair[0]
        if not first and word[:1].isupper() and word[1:].islower():
            return pair[1]
        return None

    # --------------------------------------------------------------- one sentence

    def _sentence(self, text):
        """-> list of records: {start, end, word, out, source, prob} (+ cands/probs/morph_tag on homographs)"""
        # words are found with our own regex: razdel splits on "+", which would cut a word the caller already
        # marked («пост+авили» -> «пост», «авили») and the tail would get a second stress mark
        spans = [(m.start(), m.end(), m.group()) for m in WORD.finditer(text)]
        if not spans:
            return []
        recs = [{"start": s, "end": e, "word": w, "out": w, "source": "verbatim", "prob": None}
                for s, e, w in spans]
        todo = []                              # (word index, record)
        for i, r in enumerate(recs):
            if "+" in r["word"]:
                continue                       # the caller marked this word: never touch it
            k = homograph_key(r["word"])
            if k in self.custom_dict:
                r["out"], r["source"], r["prob"] = self.custom_dict[k], "custom", 1.0
                continue
            if self.clitics.is_clitic(r["word"]):
                r["source"] = "clitic"         # proclitic: no stress of its own
                continue
            todo.append((i, r))
        # 1. homographs, one encoder pass for the whole sentence
        keys = [homograph_key(r["word"]) for r in recs]
        homo_spans, homo_recs = [], []
        for i, r in todo:
            k = keys[i]
            if (pin := self._ngram_pin(k, i, keys)) is not None:
                r["out"], r["source"] = pin, "ngram"
            elif (pin := self._case_pin(r["word"], k, first=i == 0)) is not None:
                r["out"], r["source"] = pin, "case"
            elif len(self.homograph.cands.get(k, ())) > 1 or k in self.homograph.pick_by_tag:
                # the second case is a real homograph with no trained variant rows (учителя, цветов, волков):
                # it rides along in the same encoder pass and the morph head picks the reading
                homo_spans.append((r["start"], r["end"], k))
                homo_recs.append(r)
        if homo_spans:
            answers = self.homograph(text, spans=homo_spans)
            if self.homograph_big is not None and any(
                    g.get("probs") and g.get("source") != "morph" and max(g["probs"]) < self.homograph_tau
                    for g in answers):
                # one unsure homograph escalates the whole sentence: the one-pass graph covers it anyway
                answers = self.homograph_big(text, spans=homo_spans)
            for r, got in zip(homo_recs, answers):
                if got.get("source") == "morph":          # morph-only word: no probability to report
                    if got["pick"]:
                        r["out"], r["source"] = got["pick"], "morph"
                        r["cands"], r["morph_tag"] = got["cands"], got["morph_tag"]
                    continue                              # no tag -> fall through to the character model
                pick, p = got["pick"], max(got["probs"])
                if self.conservative and p < self.conservative:
                    freq = self.homograph.majority.get(got.get("key") or homograph_key(r["word"]))
                    if freq and freq in got["cands"] and freq != pick:
                        pick, r["source"] = freq, "frequent"
                r["out"] = pick
                r["prob"] = p
                r["cands"], r["probs"] = got["cands"], got["probs"]
                if got.get("morph_tag"):
                    r["morph_tag"] = got["morph_tag"]
                if r["source"] != "frequent":
                    r["source"] = "homograph"
        # 2. the rest: dictionary / character models
        rest = [r for _i, r in todo if r["source"] == "verbatim"]
        if rest:
            # «кто-нибудь»: only the head may carry the stress, the tail never does
            heads = [self.clitics.strip_tail(r["word"]) or r["word"] for r in rest]
            for r, head, (pos, src, yo_idx, conf) in zip(rest, heads, self.stress.stress_words(heads)):
                w = _apply_yo(r["word"], yo_idx) if src != "skip" else r["word"]
                # the whole word decides whether a mark is needed (кто-нибудь is polysyllabic even though its
                # head «кто» is not), the head decides where the mark goes
                if pos >= 0 and sum(c in VOWELS + "ё" for c in w.lower()) > 1:
                    w = _put_stress(w, pos)
                r["out"], r["source"], r["prob"] = w, src, conf
        # 3. stress that moves onto the preposition (н+а ноги, б+ез вести) — off unless asked for.
        # The shift only ADDS a mark on the clitic; it never takes one away from a notional word. A mark is not
        # only prosody — it tells the consumer which vowel the word stresses, and on a homograph which word it is
        # at all (ног+и vs н+оги). A TTS left without it can mispronounce an ordinary word just as easily, so
        # «н+а н+оги», «з+а г+ород», «п+о н+ёбу»: the preposition carries the phrase stress on top.
        if self.clitics.shifts:
            for a, b in zip(recs, recs[1:]):
                if "+" in a["word"] or "+" in b["word"]:
                    continue                      # the caller marked it: leave the pair alone
                mark = self.clitics.shift(a["word"], b["word"])
                if mark is None:
                    continue
                a["out"], a["source"] = _put_stress(a["word"], mark), "prep_shift"
        return recs

    # ------------------------------------------------------------------- public

    def analyze(self, text):
        out = []
        for s in sentenize(text):
            clean, omap = normalize(s.text)
            for r in self._sentence(clean):
                a = omap[r["start"]] + s.start if omap else r["start"] + s.start
                b = (omap[r["end"] - 1] + 1 if omap else r["end"]) + s.start
                out.append({**r, "start": a, "end": b, "word": text[a:b]})
        return out

    def apply(self, text, recs, yo_only=False):
        """Render the marked text from records analyze() returned: a caller that wants both the records and the
        string pays for one pass, not two."""
        return self._run(text, yo_only, recs)

    def _run(self, text, yo_only, recs=None):
        recs = self.analyze(text) if recs is None else recs
        parts, pos = [], 0
        for r in recs:
            word = r["word"]
            new = r["out"]
            if yo_only:
                new = new.replace("+", "")
                if new.lower().replace("ё", "е") != word.lower():
                    new = word
            if new == word:
                continue
            parts.append(text[pos:r["start"]])
            parts.append(self._match_case(word, new))
            pos = r["end"]
        parts.append(text[pos:])
        return "".join(parts)

    @staticmethod
    def _match_case(original, produced):
        """The models work on lowercase; give the caller back their own capitalisation."""
        letters = [c for c in produced if c != "+"]
        if len(letters) != len(original):
            return produced
        out, i = [], 0
        for c in produced:
            if c == "+":
                out.append(c)
                continue
            o = original[i]
            out.append(c.upper() if o.isupper() else c)
            i += 1
        return "".join(out)

    def process_all(self, text, skip_regex=None):
        return self._skip(text, skip_regex, yo_only=False)

    def process_yo(self, text, skip_regex=None):
        return self._skip(text, skip_regex, yo_only=True)

    def _skip(self, text, skip_regex, yo_only):
        if not skip_regex:
            return self._run(text, yo_only)
        out, pos = [], 0
        for m in re.finditer(skip_regex, text):
            out.append(self._run(text[pos:m.start()], yo_only))
            out.append(m.group())
            pos = m.end()
        out.append(self._run(text[pos:], yo_only))
        return "".join(out)
