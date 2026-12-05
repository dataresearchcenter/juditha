"""Aho-Corasick based entity extraction.

Builds a `shingles.PhraseMatcher` from all normalized name forms in the
aggregator, then matches against the tokenized text in a single O(n) pass.
Names and text are tokenized with the same `shingles.FOLD_V1` profile.
`automaton.txt` stores its output, so a change to `FOLD_V1` requires
rebuilding the automaton (`juditha build`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

from anystore.io import smart_stream, smart_write
from anystore.logging import get_logger
from anystore.types import Uri
from anystore.util import Took
from shingles.match import PhraseMatcher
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


def _normalize_for_extraction(name: str) -> str:
    """Normalize a name for extraction matching.

    Token forms of `FOLD_V1` joined by single spaces, the pattern format of
    `shingles.PhraseMatcher`.
    """
    return " ".join(tokenize_forms(name, FOLD_V1))


# Per-pattern build state: (schemata, topics) unioned over its docs.
_Meta = tuple[frozenset[str], frozenset[str]]


class AhoExtractor:
    """Aho-Corasick entity extractor."""

    def __init__(self) -> None:
        self._ac: PhraseMatcher | None = None
        self._patterns: list[str] = []
        # pattern index -> best schema
        self._pattern_schema: list[str] = []
        # pattern index -> union of FTM topics across the docs carrying it
        self._pattern_topics: list[tuple[str, ...]] = []
        # Temporary state for incremental building: pattern -> meta,
        # interned via `_meta` (few distinct combinations)
        self._pattern_meta: dict[str, _Meta] = {}
        self._meta: dict[_Meta, _Meta] = {}

    def _intern(self, meta: _Meta) -> _Meta:
        return self._meta.setdefault(meta, meta)

    def build(self, docs: Iterable[Doc]) -> None:
        """Build the automaton from an iterable of Docs (convenience wrapper)."""
        for i, doc in enumerate(docs):
            self.add_doc(i, doc)
        self.finalize()

    def add_doc(self, idx: int, doc: Doc) -> None:
        """Add a single doc during incremental build (`idx` is unused)."""
        doc_meta = self._intern((frozenset(doc.schemata), frozenset(doc.topics)))
        # Derive the per-pattern floor from the shared min_token_length setting.
        min_tokens = 1 if ADDRESS_SCHEMA in doc.schemata else MIN_TOKEN_COUNT
        min_pattern_length = settings.min_token_length * min_tokens
        for name in doc.names | doc.aliases:
            norm = _normalize_for_extraction(name)
            tokens = norm.split()
            if len(tokens) >= min_tokens and len(norm) >= min_pattern_length:
                meta = self._pattern_meta.get(norm)
                if meta is None:
                    self._pattern_meta[norm] = doc_meta
                elif meta is not doc_meta:
                    self._pattern_meta[norm] = self._intern(
                        (meta[0] | doc_meta[0], meta[1] | doc_meta[1])
                    )

    def finalize(self) -> None:
        """Finalize the automaton after all docs have been added."""
        with Took() as t:
            patterns = sorted(self._pattern_meta)
            log.info("Finalizing extraction patterns ...", patterns=len(patterns))

            # Resolve schema and topics per pattern from collected doc state.
            # Schemata reduce to their common ancestor; topics are unioned,
            # a shared name is flagged if any cluster carrying it is.
            # Resolved once per distinct (schemata, topics) combination.
            resolved: dict[_Meta, tuple[str, tuple[str, ...]]] = {}
            for meta in self._meta:
                all_schemata, all_topics = meta
                schema = (
                    get_common_schema(*all_schemata) if all_schemata else "LegalEntity"
                )
                resolved[meta] = (schema, tuple(sorted(all_topics)))
            pattern_schema: list[str] = []
            pattern_topics: list[tuple[str, ...]] = []
            for pattern in patterns:
                schema, topics = resolved[self._pattern_meta[pattern]]
                pattern_schema.append(schema)
                pattern_topics.append(topics)

            # Free temporary build state before building the automaton (peak memory)
            self._pattern_meta = {}
            self._meta = {}
            del resolved

            self._patterns = patterns
            self._pattern_schema = pattern_schema
            self._pattern_topics = pattern_topics

            log.info("Building Aho-Corasick automaton ...", patterns=len(patterns))
            self._ac = PhraseMatcher(patterns)
        log.info("Aho-Corasick automaton built.", took=t.took.seconds)

    def save(self, path: Path) -> None:
        """Save patterns, schema and topics as a tab-delimited text file.

        One line per pattern: `<pattern>\\t<schema>[\\t<topic>...]`. Topics
        are optional trailing columns, so a file written before topics
        existed still loads (with empty topics).
        """
        content = "".join(
            "\t".join((p, s, *t)) + "\n"
            for p, s, t in zip(
                self._patterns, self._pattern_schema, self._pattern_topics
            )
        )
        smart_write(str(path), content, mode="w")

    def load(self, uri: Uri) -> bool:
        """Load patterns from a text file (any anystore uri, local or remote)
        and rebuild the automaton. False if there is no such file."""
        with Took() as t:
            log.info("Loading Aho-Corasick patterns ...", uri=str(uri))
            patterns: list[str] = []
            schemas: list[str] = []
            topics: list[tuple[str, ...]] = []
            try:
                for line in smart_stream(uri, mode="r"):
                    line = line.strip()
                    if "\t" in line:
                        pattern, schema, *pattern_topics = line.split("\t")
                        patterns.append(pattern)
                        schemas.append(schema)
                        topics.append(tuple(pattern_topics))
            except FileNotFoundError:  # anystore's DoesNotExist subclasses it
                return False
            self._patterns = patterns
            self._pattern_schema = schemas
            self._pattern_topics = topics
            self._ac = PhraseMatcher(patterns)
        log.info(
            "Aho-Corasick automaton loaded.",
            patterns=len(self._patterns),
            took=t.took.seconds,
        )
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

            mentions.append(
                Mention(
                    text=surface,
                    start=match.start,
                    end=match.end,
                    schema=self._pattern_schema[match.pattern],
                    topics=set(self._pattern_topics[match.pattern]),
                )
            )

        return mentions
