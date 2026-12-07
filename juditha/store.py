"""Tantivy-backed name lookup store.

Replaces the previous sparse-matrix index. The schema uses
`tokenizer_name="raw"` on every name field so multi-word names index as a
single term — FuzzyTermQuery then matches against the whole normalized
name without splitting on whitespace.

Query shape (per refactor plan):
    BooleanQuery:
      should: term(name_keys,  clean_q)                   * 10.0
      should: fuzzy(key,       clean_q, d=2, transp=1) * 3.0
      should: fuzzy(name_keys, clean_q, d=2, transp=1) * 2.0
      should: fuzzy(aliases,   clean_q, d=2, transp=1) * 1.0
      should: bool(should=[term(phonetic, c) for c in metaphone(clean_q)]) * 0.5
      [must: symbols ⊇ extracted_symbols]
      [must: qid = qid_hint]
      [must: schemata ∈ requested_schemata]
      [must: topics ∈ requested_topics]

`names` and `aliases` hold raw surface forms while `clean_q` is a
`name_key()`, so a fuzzy clause on them only fires when the surface form
happens to be within edit distance of the normalized query. There is none
on `names`: it was the most expensive clause (about half the query time on
a 1M-name corpus) and changed no result that `name_keys` doesn't already
find. The one on `aliases` stays, it is cheap. `name_keys`
holds the `name_key()` of every name and alias: the exact term clause is
what puts the cluster at rank 1 when the query is one of its aliases
("Bayern" for Bavaria, "Free State of Thuringia" for Thuringia), the fuzzy
one covers normalized near-misses ("Thuringen" vs "Thueringen").

Rerank: tantivy returns top-K → jaro on hit.key, rapidfuzz over the
name_key() of hit.names ∪ hit.aliases when that falls short → best score
above the threshold wins. Phonetic-only hits that are semantically wrong
get filtered by the rerank stage.
"""

import multiprocessing
import time
from abc import ABC, abstractmethod
from functools import cache, lru_cache
from typing import Iterable, Self

import jellyfish
import tantivy
from anystore.io import logged_items
from anystore.logging import get_logger
from anystore.types import Uri
from anystore.util import join_uri, path_from_uri, rm_rf
from rapidfuzz import process
from rigour.names import Name, NameTypeTag, SymbolCategory, analyze_names
from shingles.tokenize import FOLD_V1, tokenize_forms

from juditha.aggregator import Aggregator
from juditha.extraction import AhoExtractor
from juditha.model import Doc, Mention, Result
from juditha.normalizer import name_key
from juditha.percolator import MIN_TOKEN_CHARS, percolate
from juditha.settings import settings

NUM_CPU = multiprocessing.cpu_count()
INDEX = "tantivy.db"
NAMES = "names.db"
AHO = "automaton"
# URI scheme that routes `get_store` to the gRPC client instead of a local index
GRPC_SCHEME = "grpc://"


log = get_logger(__name__)


@cache
def make_schema() -> tantivy.Schema:
    """Build the tantivy schema for name lookup.

    Every name field uses `tokenizer_name="raw"` so multi-word names are
    indexed as a single term — that's what makes FuzzyTermQuery work
    across the whole name without splitting on whitespace.
    """
    b = tantivy.SchemaBuilder()
    # primary normalized form — fuzzy target, BM25 anchor
    b.add_text_field("key", tokenizer_name="raw", stored=True)
    # surface forms (multi-value)
    b.add_text_field("names", tokenizer_name="raw", stored=True)
    b.add_text_field("aliases", tokenizer_name="raw", stored=True)
    # narrowing / pushdown filters
    b.add_text_field("schemata", tokenizer_name="raw", stored=True)
    b.add_text_field("countries", tokenizer_name="raw", stored=True)
    # FTM topics (role.pep, sanction, …); stored so search / percolate can
    # surface them, not used for narrowing
    b.add_text_field("topics", tokenizer_name="raw", stored=True)
    b.add_text_field("qid", tokenizer_name="raw", stored=True)
    b.add_text_field("symbols", tokenizer_name="raw", stored=True)
    # phonetic blocking for names unreachable by fuzzy distance 2;
    # index-only, not stored
    b.add_text_field("phonetic", tokenizer_name="raw", stored=False)
    # percolator blocking: per-token inverted index over names + aliases
    b.add_text_field("tokens", tokenizer_name="raw", stored=False)
    # name_key() of every name and alias, the form `search` queries in;
    # `names` / `aliases` are raw surface forms. Index-only, not stored.
    b.add_text_field("name_keys", tokenizer_name="raw", stored=False)
    return b.build()


def ensure_db_path(uri: Uri) -> str:
    path = path_from_uri(uri) / NAMES
    path.parent.mkdir(exist_ok=True, parents=True)
    return str(path)


def ensure_index_path(uri: Uri) -> str:
    path = path_from_uri(uri) / INDEX
    path.mkdir(exist_ok=True, parents=True)
    return str(path)


# ----- Index-time feature extractors (rigour 2.x) -----


@lru_cache(maxsize=100_000)
def _phonetic_codes(name: str) -> tuple[str, ...]:
    """Dedup metaphone codes per name part, for phonetic blocking.

    Cached because the same names recur across docs/aliases and across
    percolate calls; rigour's `Name(name).parts` parse is the cost.
    """
    codes: set[str] = set()
    for p in Name(name).parts:
        if p.metaphone:
            codes.add(p.metaphone)
    return tuple(sorted(codes))


@lru_cache(maxsize=100_000)
def _name_features(name: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Run rigour analyze_names and split symbols into (qids, other_symbols).

    NAME-category symbols (rigour's person-name cluster IDs) go to `qids`;
    everything else (ORG_CLASS, NICK, SYMBOL, DOMAIN, LOCATION, …) goes to
    `symbols` as f"{category.name}:{symbol.id}" so categories don't collide.

    Cached: rigour runs both PER and ORG analyzers on the name (two
    Rust round-trips). With 10M-name corpora the same surface forms
    recur often enough to make memoization worthwhile.
    """
    qids: set[str] = set()
    symbols: set[str] = set()
    for type_tag in (NameTypeTag.ORG, NameTypeTag.PER):
        for n in analyze_names(type_tag, [name]):
            for s in n.symbols:
                if s.category == SymbolCategory.NAME:
                    qids.add(s.id)
                else:
                    # SymbolCategory is rigour's Rust enum; .value is the
                    # short label (e.g. "ORG_CLASS", "SYMBOL", "NICK").
                    symbols.add(f"{s.category.value}:{s.id}")
    return tuple(sorted(qids)), tuple(sorted(symbols))


# ----- Query construction -----


def build_query(
    schema: tantivy.Schema,
    clean_q: str,
    *,
    symbols: set[str] | None = None,
    qid_hint: str | None = None,
    schemata: set[str] | None = None,
    topics: set[str] | None = None,
    phonetic_codes: Iterable[str] | None = None,
) -> tantivy.Query:
    """Build the BooleanQuery per the refactor plan."""
    Occur = tantivy.Occur
    Q = tantivy.Query

    clauses: list[tuple[tantivy.Occur, tantivy.Query]] = []

    # tier 0: the query is exactly one of the cluster's normalized names or
    # aliases. Boosted above every fuzzy clause so an alias match ranks
    # first instead of somewhere in the fuzzy long tail beyond `limit`.
    exact = Q.term_query(schema, "name_keys", clean_q)
    clauses.append((Occur.Should, Q.boost_query(exact, 10.0)))

    # tier 1: fuzzy across name fields with juditha's boost scheme
    for field, boost in (
        ("key", 3.0),
        # no `names`: raw surface forms, covered by `name_keys` (see the
        # module docstring), and the most expensive fuzzy clause
        ("name_keys", 2.0),
        ("aliases", 1.0),
    ):
        fq = Q.fuzzy_term_query(
            schema,
            field,
            clean_q,
            distance=2,
            transposition_cost_one=True,
            prefix=False,
        )
        clauses.append((Occur.Should, Q.boost_query(fq, boost)))

    # tier 2: phonetic blocking — OR across tokens at lower boost
    codes = [c for c in (phonetic_codes or []) if c]
    if codes:
        phon = Q.boolean_query(
            [(Occur.Should, Q.term_query(schema, "phonetic", c)) for c in codes]
        )
        clauses.append((Occur.Should, Q.boost_query(phon, 0.5)))

    # narrowing (hard filters via posting-list intersection)
    if symbols:
        sym = Q.boolean_query(
            [(Occur.Should, Q.term_query(schema, "symbols", s)) for s in symbols]
        )
        clauses.append((Occur.Must, sym))

    if qid_hint:
        clauses.append((Occur.Must, Q.term_query(schema, "qid", qid_hint)))

    if schemata:
        sch = Q.boolean_query(
            [(Occur.Should, Q.term_query(schema, "schemata", s)) for s in schemata]
        )
        clauses.append((Occur.Must, sch))

    if topics:
        top = Q.boolean_query(
            [(Occur.Should, Q.term_query(schema, "topics", t)) for t in topics]
        )
        clauses.append((Occur.Must, top))

    return Q.boolean_query(clauses)


class BaseStore(ABC):
    """Read-only store surface: the part that can live behind a network hop.

    `Store` implements it against a local tantivy index, `ApiStore`
    (`juditha.rpc.client`) against a remote juditha gRPC server. The build
    half is deliberately absent here — loading and indexing are local-only
    and live on `BuildStore`.
    """

    uri: str

    @abstractmethod
    def search(
        self,
        q: str,
        threshold: float | None = None,
        limit: int | None = None,
        schemata: Iterable[str] | None = None,
        topics: Iterable[str] | None = None,
    ) -> Result | None:
        """Best canonical match for `q`, or None below `threshold`.

        `schemata` / `topics` narrow to clusters carrying any of the given
        values.
        """

    def search_many(
        self,
        queries: Iterable[str],
        threshold: float | None = None,
        limit: int | None = None,
        schemata: Iterable[str] | None = None,
        topics: Iterable[str] | None = None,
    ) -> list[Result | None]:
        """`search` for every query, results in query order.

        Repeated queries are searched once. `ApiStore` overrides this to send
        the batch in as few round trips as possible.
        """
        queries = list(queries)
        schemata = set(schemata) if schemata else None
        topics = set(topics) if topics else None
        found = {
            q: self.search(q, threshold, limit, schemata, topics)
            for q in dict.fromkeys(queries)
        }
        return [found[q] for q in queries]

    @abstractmethod
    def extract(self, text: str) -> list[Mention]:
        """Known-name mentions in `text`, via the Aho-Corasick automaton."""

    @abstractmethod
    def percolate(self, text: str, slop: int = 0) -> list[Mention]:
        """Known-name mentions in `text`, via tantivy reverse-search."""

    # B027: deliberately concrete, not abstract. A local read store holds
    # nothing that needs releasing; BuildStore and ApiStore override it.
    def close(self) -> None:  # noqa: B027
        """Release implementation-held resources. No-op unless overridden."""

    def __enter__(self) -> Self:
        return self

    # B027: same. BuildStore overrides this to flush pending writes, for a
    # read-only store leaving the block has nothing to do.
    def __exit__(self, *_args: object) -> None:  # noqa: B027
        pass


class Store(BaseStore):
    """Local read-only store: tantivy index + Aho-Corasick automaton.

    Deliberately does not open the LevelDB aggregator — plyvel takes an
    exclusive lock per path, so opening it here would cap the host at one
    juditha reader process. Anything that writes uses `BuildStore`.
    """

    def __init__(self, uri: str | None):
        self.uri = uri or settings.uri
        self._schema = make_schema()
        # Tantivy mmap on disk so the OS page cache is shared across all
        # procrastinate workers on the host (memory footprint is 1×, not N×).
        self.index = tantivy.Index(self._schema, ensure_index_path(self.uri))
        self._extractor: AhoExtractor | None = None
        self.index.reload()
        log.info("👋", store=self.uri)

    @property
    def extractor(self) -> AhoExtractor:
        if self._extractor is None:
            self._extractor = AhoExtractor()
            aho_path = path_from_uri(self.uri) / AHO
            self._extractor.load(aho_path)
        return self._extractor

    def search(
        self,
        q: str,
        threshold: float | None = None,
        limit: int | None = None,
        schemata: Iterable[str] | None = None,
        topics: Iterable[str] | None = None,
    ) -> Result | None:
        t0 = time.perf_counter()
        threshold = threshold if threshold is not None else settings.fuzzy_threshold
        limit = limit if limit is not None else settings.limit
        clean_q = name_key(q)
        if not clean_q or len(clean_q) < settings.min_length:
            return None

        schemata_set = set(schemata) if schemata else None
        topics_set = set(topics) if topics else None
        phon_codes = _phonetic_codes(q)
        query = build_query(
            self._schema,
            clean_q,
            schemata=schemata_set,
            topics=topics_set,
            phonetic_codes=phon_codes,
        )

        searcher = self.index.searcher()
        hits = searcher.search(query, limit).hits

        # Rerank: jaro on the cluster key, rapidfuzz over the normalized
        # names and aliases when that falls short. The best score above
        # the threshold wins, not the first: tantivy's order is BM25 over
        # fuzzy matches, so at a low threshold the first hit over it can be
        # a near-miss ranked above the exact match.
        best: tuple[float, Doc] | None = None
        for _, addr in hits:
            tdoc = searcher.doc(addr)
            data = tdoc.to_dict()
            doc = Doc(
                key=tdoc.get_first("key") or "",
                names=set(data.get("names", [])),
                aliases=set(data.get("aliases", [])),
                countries=set(data.get("countries", [])),
                schemata=set(data.get("schemata", [])),
                topics=set(data.get("topics", [])),
            )
            score = jellyfish.jaro_similarity(clean_q, doc.key)
            if score <= threshold:
                # alias-driven match that doesn't rank on `key`
                forms = [name_key(n) for n in doc.names | doc.aliases]
                res = process.extractOne(clean_q, forms)
                if res is not None:
                    score = max(score, res[1] / 100)
            if score > threshold and (best is None or score > best[0]):
                best = (score, doc)
                if score >= 1.0:
                    break

        if best is None:
            return None
        score, doc = best
        took = (time.perf_counter() - t0) * 1000
        return Result.from_doc(doc, q, score, took=took)

    def extract(self, text: str) -> list[Mention]:
        return self.extractor.extract(text)

    def percolate(self, text: str, slop: int = 0) -> list[Mention]:
        """Reverse-search the names index for mentions in `text`.

        Thin wrapper around `juditha.percolator.percolate`. See that
        module for the algorithm.
        """
        return percolate(self._schema, self.index, text, slop=slop)


class BuildStore(Store):
    """Local read/write store: adds the LevelDB aggregator and tantivy writer.

    Local-only by definition — the API surface never exposes the write
    path. Inherits the read methods so `build()` can be followed by a
    `search()` on the same object.
    """

    def __init__(self, uri: str | None):
        super().__init__(uri)
        self.aggregator = Aggregator(ensure_db_path(self.uri))

        self.buffer: list[tantivy.Document] = []
        # Lazy persistent writer: tantivy IndexWriter is heavy
        # (heap_size × num_threads bytes); reuse across flush() calls
        # instead of allocating one per batch.
        self._writer: tantivy.IndexWriter | None = None

    def _get_writer(self) -> tantivy.IndexWriter:
        if self._writer is None:
            self._writer = self.index.writer(
                heap_size=15_000_000 * NUM_CPU, num_threads=NUM_CPU
            )
        return self._writer

    def _release_writer(self) -> None:
        """Wait for in-flight merges and drop the writer reference."""
        if self._writer is not None:
            self._writer.wait_merging_threads()
            self._writer = None

    def put(self, doc: Doc) -> None:
        """Buffer a Doc for tantivy indexing; flushes every 100k."""
        names_all = doc.names | doc.aliases
        qids: set[str] = set()
        symbols: set[str] = set()
        phonetic: set[str] = set()
        # tokens powers the percolator blocker: every normalized token
        # of every name / alias with `len >= MIN_TOKEN_CHARS` (hardcoded
        # at 2 in juditha.percolator). Symmetric with the percolator's
        # query-time `blocking_set` filter. The
        # `minimum_number_should_match` cut at query time
        # (`Settings.percolate_min_should_match`) does the rest of the
        # noise reduction.
        tokens: set[str] = set()
        # name_keys powers the exact / fuzzy alias clauses of `search`: the
        # same `name_key()` form the query is normalized to.
        name_keys: set[str] = set()
        for n in names_all:
            q_n, s_n = _name_features(n)
            qids.update(q_n)
            symbols.update(s_n)
            phonetic.update(_phonetic_codes(n))
            for t in tokenize_forms(n, FOLD_V1):
                if len(t) >= MIN_TOKEN_CHARS:
                    tokens.add(t)
            if nk := name_key(n):
                name_keys.add(nk)

        fields: dict[str, str | list[str]] = {
            "key": doc.key,
            "names": sorted(doc.names),
            "aliases": sorted(doc.aliases),
            "schemata": sorted(doc.schemata),
            "countries": sorted(doc.countries),
            "topics": sorted(doc.topics),
            "qid": sorted(qids),
            "symbols": sorted(symbols),
            "phonetic": sorted(phonetic),
            "tokens": sorted(tokens),
            "name_keys": sorted(name_keys),
        }
        self.buffer.append(tantivy.Document(**fields))
        if len(self.buffer) >= 100_000:
            self.flush()

    def flush(self) -> None:
        if not self.buffer:
            return
        writer = self._get_writer()
        for d in self.buffer:
            writer.add_document(d)
        writer.commit()
        # NOTE: wait_merging_threads() intentionally NOT called here —
        # background merges can run while we accumulate the next batch.
        # close() drains them at shutdown.
        self.index.reload()
        self.buffer = []

    def build(self) -> None:
        """Rebuild tantivy index + AhoExtractor from the aggregator.

        Single iteration through the aggregator — both consumers see each
        doc as it streams through.
        """
        uri = join_uri(self.uri, INDEX)
        log.info("Cleaning up outdated store ...", uri=uri)
        # The persistent writer (if any) is tied to the about-to-be-deleted
        # index. Drain its merges and drop it before recreating the index.
        self._release_writer()
        rm_rf(uri)
        self.index = tantivy.Index(self._schema, ensure_index_path(self.uri))

        self._extractor = AhoExtractor()
        count = self.aggregator.count
        with self as store:
            for j, doc in enumerate(
                logged_items(
                    self.aggregator,
                    "Indexing",
                    item_name="Doc",
                    logger=log,
                    total=count,
                )
            ):
                store.put(doc)
                self._extractor.add_doc(j, doc)

        # Drain merges from the build so the index is fully quiescent
        # before subsequent searches.
        self._release_writer()
        self._extractor.finalize()
        aho_path = path_from_uri(self.uri) / AHO
        self._extractor.save(aho_path)
        # A read-only Store cached for this uri still holds a handle on the
        # index directory we just rm_rf'd and would keep serving its deleted
        # segments. functools.cache has no per-key eviction, so drop the whole
        # read registry — those stores are cheap to recreate lazily.
        _store_for_uri.cache_clear()

    def build_automaton(self, patterns: Uri | None = None) -> None:
        """Rebuild only the AhoExtractor, keep the index: from the aggregator,
        or from a patterns file (see `AhoExtractor.build_patterns`)."""
        self._extractor = AhoExtractor()
        if patterns is not None:
            self._extractor.build_patterns(patterns)
        else:
            self._extractor.build(
                logged_items(
                    self.aggregator,
                    "Building automaton",
                    item_name="Doc",
                    logger=log,
                    total=self.aggregator.count,
                )
            )
        self._extractor.save(path_from_uri(self.uri) / AHO)
        # cached read Stores hold the old automaton
        _store_for_uri.cache_clear()

    def close(self) -> None:
        """Flush pending writes and release tantivy writer + LevelDB handles.

        Call this in one-shot scripts that want a deterministic shutdown
        (the cached Store registry otherwise keeps refs alive until
        process exit). Long-running workers don't need to call it
        explicitly.
        """
        self.flush()
        self._release_writer()
        self.aggregator.close()

    def __exit__(self, *_args: object) -> None:
        # Context-manager exit flushes pending writes but does NOT close —
        # build() uses `with self as store:` and we still want lookup /
        # percolate to work afterwards.
        self.flush()


@cache
def _store_for_uri(uri: str) -> BaseStore:
    """Cache one read-only store per resolved URI."""
    if uri.startswith(GRPC_SCHEME):
        # Local import: juditha.rpc.client imports BaseStore from this module.
        from juditha.rpc.client import ApiStore

        return ApiStore(uri)
    return Store(uri)


def get_store(uri: Uri | None = None) -> BaseStore:
    """Return the cached read-only store for `uri` (or the env-resolved URI).

    A `grpc://` URI yields an `ApiStore` that proxies to a remote juditha
    server, anything else a local `Store`. The scheme check has to happen
    here: `path_from_uri` happily turns `grpc://host:50051` into the local
    path `/host:50051` instead of raising.

    `uri=None` resolves to `settings.uri`.
    """
    return _store_for_uri(str(uri) if uri is not None else settings.uri)


# Backward-compat alias for code (and tests) that calls
# `get_store.cache_clear()`. Clears the underlying per-URI registry.
get_store.cache_clear = _store_for_uri.cache_clear  # type: ignore[attr-defined]


@cache
def _build_store_for_uri(uri: str) -> BuildStore:
    """Cache one BuildStore per resolved URI.

    plyvel only allows one open handle per LevelDB path, so the registry
    is effectively a per-URI singleton.
    """
    return BuildStore(uri)


def get_build_store(uri: Uri | None = None) -> BuildStore:
    """Return the cached BuildStore for `uri` (or for the env-resolved URI).

    Loading and building are local-only, so a remote URI is an error here
    rather than something to proxy.
    """
    uri = str(uri) if uri is not None else settings.uri
    if uri.startswith(GRPC_SCHEME):
        raise ValueError(f"Cannot build or write to a remote store: `{uri}`")
    return _build_store_for_uri(uri)


get_build_store.cache_clear = _build_store_for_uri.cache_clear  # type: ignore[attr-defined]


@lru_cache(100_000)
def lookup(
    q: str,
    threshold: float | None = None,
    uri: Uri | None = None,
    schemata: tuple[str, ...] | None = None,
    topics: tuple[str, ...] | None = None,
) -> Result | None:
    store = get_store(uri) if uri is not None else get_store()
    return store.search(
        q,
        threshold,
        schemata=set(schemata) if schemata else None,
        topics=set(topics) if topics else None,
    )
