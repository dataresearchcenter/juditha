"""Known-name extraction.

Builds a `shingles.PhraseMatcher` (a token trie) from all normalized name forms
in the aggregator or a patterns file, then matches it against the tokenized
text. Names and text are tokenized with the same `shingles.FOLD_V1` profile.
The saved automaton holds its output, so a change to `FOLD_V1` requires
rebuilding the automaton (`juditha build`).
"""

from __future__ import annotations

import json
from array import array
from typing import Iterable

import numpy as np
import numpy.typing as npt
from anystore.io import smart_read, smart_stream, smart_write
from anystore.logging import get_logger
from anystore.types import Uri
from anystore.util import Took, join_uri
from shingles.match import PhraseMatcher, PhraseMatcherBuilder, load_array, save_array
from shingles.tokenize import FOLD_V1, tokenize, tokenize_forms

from juditha.model import Doc, Mention, get_common_schema
from juditha.settings import settings

log = get_logger(__name__)

# Only multi-token names with sufficient total normalized length are
# indexed. The total-length floor is derived from
# `settings.min_token_length` (env `JUDITHA_MIN_TOKEN_LENGTH`, default 4)
# so the Aho-Corasick automaton and the percolator's blocking field share
# the same notion of "too-short token". The floor is computed as
# `min_token_length * MIN_TOKEN_COUNT` (default 4 × 2 = 8, matching the
# historic `MIN_PATTERN_LENGTH`).
#
# Docs carrying the `Address` schema (places, e.g. from `load-geonames`)
# are exempt from the token-count floor: "Berlin", "Paris" or "Iran" must
# be extractable, so their floor is a single token of `min_token_length`
# characters. Noise control for places happens in the geonames loader
# (population and length floors), not here.
MIN_TOKEN_COUNT = 2
ADDRESS_SCHEMA = "Address"
DEFAULT_SCHEMA = "LegalEntity"

# Files of a saved automaton, next to the `PhraseMatcher` arrays
CODES = "codes.npy"
METAS = "metas.json"


def _normalize_for_extraction(name: str) -> str:
    """Normalize a name for extraction matching.

    Token forms of `FOLD_V1` joined by single spaces, the pattern format of
    `shingles.PhraseMatcher`.
    """
    return " ".join(tokenize_forms(name, FOLD_V1))


# Build state per code: (schemata, topics) unioned over the docs of a pattern
_Meta = tuple[frozenset[str], frozenset[str]]


class AhoExtractor:
    """Known-name extractor over a `shingles.PhraseMatcher`.

    Saved as a directory: the matcher's arrays, `codes.npy` (meta code per
    pattern) and `metas.json` (schema and topics per code).
    """

    def __init__(self) -> None:
        self._ac: PhraseMatcher | None = None
        # pattern index -> code into `_metas`
        self._codes: npt.NDArray[np.int32] = np.empty(0, np.int32)
        # code -> (schema, topics)
        self._metas: list[tuple[str, tuple[str, ...]]] = []
        # Temporary state for incremental building: the matcher builder and,
        # per added pattern, the interned (schemata, topics) code of its doc
        self._builder = PhraseMatcherBuilder()
        self._meta: dict[_Meta, int] = {}
        self._added = array("i")

    def _intern(self, meta: _Meta) -> int:
        return self._meta.setdefault(meta, len(self._meta))

    def _add(self, pattern: str, code: int) -> None:
        self._builder.add(pattern)
        self._added.append(code)

    def build(self, docs: Iterable[Doc]) -> None:
        """Build the automaton from an iterable of Docs (convenience wrapper)."""
        for i, doc in enumerate(docs):
            self.add_doc(i, doc)
        self.finalize()

    def build_patterns(self, uri: Uri) -> None:
        """Build the automaton from a patterns file (any anystore uri): one
        name per line, optionally followed by tab-separated schema (default
        `LegalEntity`) and topics. Names are normalized here, no length
        floors apply."""
        for line in smart_stream(uri, mode="r"):
            name, *rest = line.rstrip("\r\n").split("\t")
            norm = _normalize_for_extraction(name)
            if norm:
                schema = rest[0] if rest and rest[0] else DEFAULT_SCHEMA
                meta = (frozenset((schema,)), frozenset(t for t in rest[1:] if t))
                self._add(norm, self._intern(meta))
        self.finalize()

    def add_doc(self, idx: int, doc: Doc) -> None:
        """Add a single doc during incremental build (`idx` is unused)."""
        code = self._intern((frozenset(doc.schemata), frozenset(doc.topics)))
        # Derive the per-pattern floor from the shared min_token_length setting.
        min_tokens = 1 if ADDRESS_SCHEMA in doc.schemata else MIN_TOKEN_COUNT
        min_pattern_length = settings.min_token_length * min_tokens
        for name in doc.names | doc.aliases:
            norm = _normalize_for_extraction(name)
            tokens = norm.split()
            if len(tokens) >= min_tokens and len(norm) >= min_pattern_length:
                self._add(norm, code)

    def finalize(self) -> None:
        """Finalize the automaton after all docs have been added."""
        with Took() as t:
            log.info("Building automaton ...", names=len(self._added))
            self._ac, kept = self._builder.finish()
            self._builder = PhraseMatcherBuilder()
            codes = np.frombuffer(self._added, np.int32)
            added = codes.size
            # distinct (kept pattern, meta code) pairs
            order = np.lexsort((codes, kept))
            kept, codes = kept[order], codes[order]
            del order
            self._added = array("i")
            new = np.ones(kept.size, bool)
            new[1:] = (kept[1:] != kept[:-1]) | (codes[1:] != codes[:-1])
            kept, codes = kept[new], codes[new]
            first = np.ones(kept.size, bool)
            first[1:] = kept[1:] != kept[:-1]
            starts = np.flatnonzero(first)
            patterns = kept[starts]
            final = codes[starts]
            sizes = np.diff(np.append(starts, kept.size))
            # A pattern shared by docs of different meta gets their union.
            metas = list(self._meta)
            for g in np.flatnonzero(sizes > 1).tolist():
                group = [metas[c] for c in codes[starts[g] : starts[g] + sizes[g]]]
                final[g] = self._intern(
                    (
                        frozenset().union(*(m[0] for m in group)),
                        frozenset().union(*(m[1] for m in group)),
                    )
                )
            del kept, codes, first, starts, sizes, new

            # Resolve schema and topics per pattern from collected doc state.
            # Schemata reduce to their common ancestor; topics are unioned,
            # a shared name is flagged if any cluster carrying it is.
            # Resolved once per distinct (schemata, topics) combination.
            resolved: dict[tuple[str, tuple[str, ...]], int] = {}
            remap = np.empty(len(self._meta), np.int32)
            for code, (all_schemata, all_topics) in enumerate(self._meta):
                schema = (
                    get_common_schema(*all_schemata) if all_schemata else DEFAULT_SCHEMA
                )
                meta = (schema, tuple(sorted(all_topics)))
                remap[code] = resolved.setdefault(meta, len(resolved))
            self._metas = list(resolved)
            self._meta = {}
            # by pattern index (= position among added names); only kept
            # patterns are ever matched
            self._codes = np.zeros(added, np.int32)
            self._codes[patterns] = remap[final]
        log.info("Automaton built.", patterns=patterns.size, took=t.took.seconds)

    def save(self, uri: Uri) -> None:
        """Save the automaton into directory `uri` (any anystore uri)."""
        if self._ac is None:
            raise ValueError("Automaton not built.")
        self._ac.save(uri)
        save_array(join_uri(uri, CODES), self._codes)
        smart_write(join_uri(uri, METAS), json.dumps(self._metas), mode="w")

    def load(self, uri: Uri) -> bool:
        """Load an automaton saved at `uri` (local ones are memory-mapped).
        False if there is none."""
        with Took() as t:
            log.info("Loading automaton ...", uri=str(uri))
            try:
                metas = json.loads(smart_read(join_uri(uri, METAS), mode="r"))
            except FileNotFoundError:  # anystore's DoesNotExist subclasses it
                return False
            self._metas = [(schema, tuple(topics)) for schema, topics in metas]
            self._codes = load_array(join_uri(uri, CODES))
            self._ac = PhraseMatcher.load(uri)
        log.info("Automaton loaded.", patterns=self._codes.size, took=t.took.seconds)
        return True

    def extract(self, text: str) -> list[Mention]:
        """Extract entity mentions from text."""
        if self._ac is None:
            return []

        tokens = tokenize(text, FOLD_V1)
        seen: set[tuple[int, int]] = set()
        mentions: list[Mention] = []
        for match in self._ac.find(tokens):
            # Dedup: skip if we already have a mention at this span
            span_key = (match.start, match.end)
            if span_key in seen:
                continue
            seen.add(span_key)

            # Surface: join the original-case forms of just the matched
            # tokens with single spaces, rather than slicing the raw
            # original text. The slice picks up whatever punctuation the
            # tokenizer stripped between tokens (e.g. `text[i:j]` for a
            # matched ["men", "so"] over `'men". So'` returns the noisy
            # `'men". So'`). Joining `t.original` reflects what was
            # actually matched. `start` / `end` still cover the
            # raw span for callers that need the original slice.
            surface = " ".join(t.original for t in tokens[match.first : match.last + 1])

            schema, topics = self._metas[int(self._codes[match.pattern])]
            mentions.append(
                Mention(
                    text=surface,
                    start=match.start,
                    end=match.end,
                    schema=schema,
                    topics=set(topics),
                )
            )

        return mentions
