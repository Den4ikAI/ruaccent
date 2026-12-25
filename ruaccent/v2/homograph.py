"""One-pass bi-encoder homograph resolver for RUAccent v2.

Runs a single encoder forward pass per sentence over all homographs and scores each candidate
reading against a precomputed variant embedding table (``var_table.npy``). Includes per-slice
temperature calibration, a gated auxiliary UD morphology fallback, and tag-based disambiguation
for morphological homographs without variant rows (``morph_pick.json.gz``).

    from ruaccent.v2.homograph import OnePass
    hp = OnePass(model_dir, threads=1)
    hp("Замок на двери замка был сломан.")
"""
import gzip
import json
import re
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .bpe import ByteBPE
from .text import homograph_key, normalize, strip_yo

WORD = re.compile(r"[А-Яа-яЁё]+(?:-[А-Яа-яЁё]+)*")


def _load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _matches_written_yo(cand, surface_lower):
    plain = cand.replace("+", "")
    if len(plain) != len(surface_lower):
        return False
    return all((plain[i] == "ё") == (ch == "ё") for i, ch in enumerate(surface_lower) if ch in "её")


def _top_tag(logits, tags):
    z = logits - logits.max()
    pr = np.exp(z)
    pr /= pr.sum()
    idx = int(np.argmax(pr))
    return tags[idx], float(pr[idx])


class OnePass:
    GRAPH = "ctx_multi.onnx"

    def __init__(self, d, threads=1, onnx=None, max_tokens=512, var_dtype=np.float32):
        d = Path(d)
        if onnx is None:
            onnx = self.GRAPH
        self.tok = ByteBPE(d / "tokenizer")
        meta = _load_json(d / "meta.json")
        self.scale, self.mw, self.max_tokens = meta["scale"], meta["max_word"], max_tokens
        self.temperature = meta.get("temperature", 1.0)
        self.t_major = meta.get("temperature_majority", self.temperature)
        self.t_minor = meta.get("temperature_minority", self.temperature)
        mp = d / "majority.json"
        self.majority = _load_json(mp) if mp.exists() else {}
        self.normalize_input = meta.get("normalize_input", True)
        self.morph_tags = meta.get("morph_tags")
        g = meta.get("morph_gate") or {}
        self.mg_tag, self.mg_conf = g.get("tag_min_prob", 0.9), g.get("max_calibrated_conf", 0.0)
        self._morphdict_path = d / "morphdict.json.gz"
        self._checker = None
        self.has_morph = bool(self.morph_tags) and self._morphdict_path.exists() and self.mg_conf > 0
        pk = d / "morph_pick.json.gz"
        self.pick_by_tag = {}
        if pk.exists() and self.morph_tags:
            with gzip.open(pk, "rt", encoding="utf-8") as fh:
                self.pick_by_tag = json.load(fh)
        vt = np.load(d / "var_table.npy")
        self.vt = vt.astype(var_dtype) if vt.dtype != var_dtype else vt
        self.vid = {v: i for i, v in enumerate(_load_json(d / "variants.json"))}
        self.cands = _load_json(d / "cands.json")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(d / onnx), so, providers=["CPUExecutionProvider"])
        self.cls, self.sep = self.tok.cls_id, self.tok.sep_id

    def _enc(self, s):
        return self.tok.encode(s) if s else []

    @property
    def checker(self):
        if self._checker is None:
            from .morph_check import Checker
            with gzip.open(self._morphdict_path, "rt", encoding="utf-8") as fh:
                self._checker = Checker.from_text(fh.read())
        return self._checker

    def targets(self, text):
        out = []
        for m in WORD.finditer(text):
            k = homograph_key(m.group())
            if len(self.cands.get(k, ())) > 1 or k in self.pick_by_tag:
                out.append((m.start(), m.end(), k))
        return out

    def encode(self, text, spans):
        """Piecewise tokenisation as in training (Collator.sentence): left part without trailing spaces, then
        (' ' if it ended with a space) + word, ...; returns ids and per-target token ranges."""
        ids, rng, pos = [self.cls], [], 0
        for s, e in spans:
            chunk = text[pos:s]
            ids += self._enc(chunk.rstrip(" "))
            w = self._enc((" " if chunk.endswith(" ") else "") + text[s:e])
            rng.append((len(ids), len(ids) + min(len(w), self.mw)))
            ids += w
            pos = e
        ids += self._enc(text[pos:]) + [self.sep]
        return ids, rng

    def __call__(self, text, spans=None, prev=None):
        """spans: [(start, end, key)] (default: every dictionary homograph). prev: optional previous sentence.
        The text is normalised before the model (nbsp/soft hyphen/double spaces) and the spans reported back are
        offsets into the ORIGINAL string, so the caller can splice stress marks into its own text."""
        omap = None
        if spans is None and self.normalize_input:
            clean, omap = normalize(text)
            if clean != text:
                text = clean
        if spans is None:
            spans = self.targets(text)
        if not spans:
            return []
        off = 0
        if prev:
            text, off = prev + " " + text, len(prev) + 1
        orig = text
        text = strip_yo(text)   # training never shows ё to the model (same length: offsets unchanged)
        ids, rng = self.encode(text, [(s + off, e + off) for s, e, _ in spans])
        if len(ids) > self.max_tokens:
            ids = ids[: self.max_tokens - 1] + [self.sep]
            rng = [(min(a, self.max_tokens - 2), min(max(b, a + 1), self.max_tokens - 1)) for a, b in rng]
        wm = np.zeros((len(rng), len(ids)), dtype=np.int64)
        for j, (a, b) in enumerate(rng):
            wm[j, a:b] = 1
        outs = self.sess.run(None, {"input_ids": np.array([ids], dtype=np.int64),
                                    "attention_mask": np.ones((1, len(ids)), dtype=np.int64), "word_mask": wm})
        c = outs[0]
        mo = outs[1] if len(outs) > 1 and self.morph_tags else None
        res = []
        for j, (s, e, k) in enumerate(spans):
            if len(self.cands.get(k, ())) < 2:
                tbl = self.pick_by_tag.get(k) or {}
                tag, q = _top_tag(mo[j], self.morph_tags) if (mo is not None and tbl) else (None, 0.0)
                pick = tbl.get(tag) if q >= self.mg_tag else None
                s_o, e_o = (omap[s], omap[e - 1] + 1) if omap else (s, e)
                res.append({"start": s_o, "end": e_o, "word": orig[s + off:e + off],
                            "cands": sorted(set(tbl.values())), "probs": None, "pick": pick,
                            "morph_tag": tag, "source": "morph"})
                continue
            cs = self.cands[k]
            raw = self.vt[[self.vid[v] for v in cs]].astype(np.float32) @ c[j] * self.scale
            t = self.temperature
            if self.majority:
                t = self.t_major if cs[int(np.argmax(raw))] == self.majority.get(k) else self.t_minor
            lg = raw / t
            p = np.exp(lg - lg.max())
            p /= p.sum()
            w = orig[s + off:e + off].lower()
            if "ё" in w:
                ok = np.array([_matches_written_yo(cv, w) for cv in cs], dtype=float)
                if ok.any():
                    p = p * ok
                    p /= p.sum()
            pick = cs[int(np.argmax(p))]
            tag = None
            if mo is not None and float(p.max()) < self.mg_conf:
                cand_tag, q = _top_tag(mo[j], self.morph_tags)
                if q >= self.mg_tag:
                    tag = cand_tag
                    v, okc = self.checker.verdict(k, pick, tag, cs)
                    if v == "contra" and okc:
                        pick = max(okc, key=lambda x: p[cs.index(x)])
            s_o, e_o = (omap[s], omap[e - 1] + 1) if omap else (s, e)
            res.append({"start": s_o, "end": e_o, "word": orig[s + off:e + off], "cands": cs, "probs": p.tolist(),
                        "pick": pick, "morph_tag": tag})
        return res
