"""Public entry point: dispatches between the v2 engine and the legacy 1.6 engine by model name.

    RUAccent().load(model="small")                    # v2 engine
    RUAccent().load(omograph_model_size="turbo3.1")   # 1.6 engine (unchanged output)
"""
import warnings

LEGACY_OMOGRAPH_MODELS = (
    "big_poetry", "medium_poetry", "small_poetry",
    "turbo", "turbo2", "turbo3", "turbo3.1",
    "tiny", "tiny2", "tiny2.1",
)
V2_MODELS = ("small", "medium", "large", "cascade")


class RUAccent:
    def __init__(self):
        self._engine = None
        self._kind = None

    # ------------------------------------------------------------------ loading

    def load(self, omograph_model_size=None, use_dictionary=None, custom_dict=None, custom_homographs=None,
             device="CPU", repo=None, workdir=None, tiny_mode=False, model=None, threads=1,
             clitic_level="normal", prep_shifts=False, conservative=0.0, custom_ngrams=None, **kwargs):
        """Load an engine.

        ``model``: a v2 tier — "small", "medium", "large" or "cascade" (small with the large model as a fallback on
        low confidence). ``omograph_model_size``: a 1.x model name, which selects the 1.6 engine.
        The remaining arguments keep their 1.6 meaning; those the v2 engine does not use are reported, not ignored
        silently. ``use_dictionary`` defaults to the engine's own default: True on 1.x, which ships a word list, and
        False on v2, where ordinary stress comes from the character model.
        """
        if model is not None and omograph_model_size is not None:
            raise ValueError("pass either model= (v2) or omograph_model_size= (1.x), not both")
        if model is None and omograph_model_size is None:
            model = "small"
        if omograph_model_size is not None:
            if omograph_model_size not in LEGACY_OMOGRAPH_MODELS:
                raise ValueError(f"Unknown omograph_model_size {omograph_model_size!r}; "
                                 f"1.x models: {', '.join(LEGACY_OMOGRAPH_MODELS)}; "
                                 f"v2 tiers go through model=: {', '.join(V2_MODELS)}")
            if custom_ngrams:
                warnings.warn("custom_ngrams= is a v2 argument; the 1.x engine ignores it", DeprecationWarning,
                              stacklevel=2)
            from .legacy import LegacyRUAccent
            self._engine = LegacyRUAccent()
            self._kind = "legacy"
            self._engine.load(omograph_model_size=omograph_model_size,
                              use_dictionary=True if use_dictionary is None else use_dictionary,
                              custom_dict=custom_dict, custom_homographs=custom_homographs, device=device,
                              repo=repo or "ruaccent/accentuator", workdir=workdir, tiny_mode=tiny_mode)
            return self
        if model not in V2_MODELS:
            raise ValueError(f"Unknown model {model!r}; v2 tiers: {', '.join(V2_MODELS)}")
        if tiny_mode:
            warnings.warn("tiny_mode is a 1.x switch and does nothing in v2: use model='small'", DeprecationWarning,
                          stacklevel=2)
        if device and device.upper() != "CPU":
            warnings.warn(f"v2 runs on CPU; device={device!r} is ignored", DeprecationWarning, stacklevel=2)
        if custom_homographs:
            warnings.warn("custom_homographs= is a 1.x argument and is ignored in v2: "
                          "use custom_dict= to pin a single reading or custom_ngrams= for contextual rules",
                          DeprecationWarning, stacklevel=2)
        for name, value in kwargs.items():
            warnings.warn(f"{name}= is not a v2 argument and was ignored", DeprecationWarning, stacklevel=2)
        from .v2.pipeline import Pipeline
        self._engine = Pipeline(model, custom_dict=custom_dict,
                                use_dictionary=bool(use_dictionary), repo=repo, workdir=workdir, threads=threads,
                                clitic_level=clitic_level, prep_shifts=prep_shifts, conservative=conservative,
                                custom_ngrams=custom_ngrams)
        self._kind = "v2"
        return self

    # --------------------------------------------------------------- inference

    def _require(self):
        if self._engine is None:
            raise RuntimeError("call load() first")
        return self._engine

    def process_all(self, text, skip_regex=None):
        """Restore ё and mark stress with '+' before the stressed vowel."""
        return self._require().process_all(text, skip_regex=skip_regex)

    def process_yo(self, text, skip_regex=None):
        """Restore ё only."""
        return self._require().process_yo(text, skip_regex=skip_regex)

    # v2 extras; on the 1.6 engine they raise rather than pretend
    def analyze(self, text):
        """Return per-word analysis records with calibrated probabilities (v2 only).

        Each record contains ``{start, end, word, out, source, prob}``, plus ``{cands, probs}`` on homographs
        and ``morph_tag`` when morphology decided or adjusted the reading. ``source`` is one of:
        ``homograph``, ``morph``, ``small``, ``big``, ``dict``, ``custom``, ``ngram``, ``case``, ``clitic``,
        ``prep_shift``, ``frequent``, ``verbatim``, ``skip``.
        """
        e = self._require()
        if self._kind != "v2":
            raise NotImplementedError("analyze() needs a v2 model: load(model='small')")
        return e.analyze(text)
