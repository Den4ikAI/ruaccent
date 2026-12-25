"""Text normalization and key helpers for the v2 pipeline."""
import re
import unicodedata

STRESS = "+"

# Invisible characters and Unicode spaces that break tokenization without changing pronunciation.
INVISIBLE = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\ufeff"), None)
SPACES = {ord(c): " " for c in "\u00a0\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a"
                                "\u202f\u205f\u3000\t"}


# Things a TTS front end is handed but must not read as context: links, emails, handles, hashtags, markup.
# They are blanked (not deleted) so every offset still points into the caller's string.
JUNK = re.compile(r"""(?xi)
    (?:https?://|www\.)\S+                 # links
  | \b[\w.+-]+@[\w-]+\.[\w.-]+\b         # emails
  | (?<![\w])[@#][\w./-]{2,}              # @handles, #hashtags
  | </?[a-z][^>]{0,200}>                   # html tags
  | &[a-z]{2,10};|&#\d{2,5};               # html entities
  | \b[a-z0-9.-]+\.(?:ru|com|org|net|io|me|рф)(?:/\S*)?\b
""")

_LOW = re.compile(r"[а-яё]")
_UP = re.compile(r"[А-ЯЁ]")


def normalize_case(text: str) -> str:
    """Casing that carries no information confuses a model that has only seen ordinary prose: ALL CAPS badly,
    Title Case noticeably. Both are undone here (the length never changes, so offsets stay valid); ordinary text
    passes through untouched."""
    if _UP.search(text) and not _LOW.search(text):          # the whole sentence shouts
        text = text.lower()
        i = next((j for j, c in enumerate(text) if c.isalpha()), None)
        if i is not None:
            text = text[:i] + text[i].upper() + text[i + 1:]
        return text
    w = text.split(" ")
    alpha = [x for x in w if x[:1].isalpha()]
    if len(w) >= 4 and alpha and len([x for x in w if x[:1].isupper()]) >= 0.8 * len(alpha):   # Title Case Headline
        return " ".join([w[0]] + [x.lower() for x in w[1:]])
    return text


def normalize(text: str):
    """-> (clean text, offset map). offset[i] is the index in the ORIGINAL text of clean[i], so a span found on the
    clean text can be reported against what the caller passed in. Unicode spaces become ' ', invisible characters are
    dropped, runs of spaces collapse to one, and leading/trailing spaces (including blanked markup/links) are trimmed."""
    out, off = [], []
    text = unicodedata.normalize("NFC", text) if not text.isascii() else text
    junk = bytearray(len(text))
    for m in JUNK.finditer(text):
        for j in range(m.start(), m.end()):
            junk[j] = 1
    prev_space = True
    for i, ch in enumerate(text):
        if junk[i]:
            ch = " "
        if ord(ch) in INVISIBLE:
            continue
        c = SPACES.get(ord(ch), ch)
        if c == " ":
            if prev_space:
                continue
            prev_space = True
        else:
            prev_space = False
        out.append(c)
        off.append(i)
    if out and out[-1] == " ":
        out.pop()
        off.pop()
    return normalize_case("".join(out)), off


def strip_yo(s: str) -> str:
    return s.replace("ё", "е").replace("Ё", "Е")


def homograph_key(word: str) -> str:
    """Dictionary key of a surface word: lowercase, no stress marks, ё -> е."""
    return strip_yo(word.lower().replace(STRESS, ""))
