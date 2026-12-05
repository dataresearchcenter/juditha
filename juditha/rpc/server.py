"""gRPC server exposing the read-only store surface.

No authentication and no TLS: this is meant to sit on a private network or
behind something that does terminate both. `Settings.rpc_host` therefore
defaults to `localhost`, not `0.0.0.0`.
"""

from concurrent import futures

import grpc
from anystore.logging import get_logger
from anystore.types import Uri
from anystore.util import join_uri

from juditha.extraction import AhoExtractor
from juditha.rpc import juditha_pb2 as pb
from juditha.rpc import juditha_pb2_grpc as pb_grpc
from juditha.rpc.client import channel_options
from juditha.rpc.convert import to_pb_mention, to_pb_result
from juditha.settings import settings
from juditha.store import AHO, BaseStore, get_store

log = get_logger(__name__)


class JudithaServicer(pb_grpc.JudithaServicer):
    def __init__(self, store: BaseStore, workers: int) -> None:
        self.store = store
        # Fans a `SearchMany` batch out over threads. Separate from the gRPC
        # request pool, whose threads would otherwise wait on themselves.
        # tantivy releases the GIL while searching, and the fuzzy clauses are
        # most of a search's cost, so a batch scales with this pool.
        self.batch_pool = futures.ThreadPoolExecutor(max_workers=workers)

    def Search(
        self, request: pb.SearchRequest, context: grpc.ServicerContext
    ) -> pb.SearchResponse:
        return self._search(request)

    def SearchMany(
        self, request: pb.SearchManyRequest, context: grpc.ServicerContext
    ) -> pb.SearchManyResponse:
        # `map` keeps request order.
        return pb.SearchManyResponse(
            responses=list(self.batch_pool.map(self._search, request.requests))
        )

    def _search(self, request: pb.SearchRequest) -> pb.SearchResponse:
        result = self.store.search(
            request.q,
            threshold=request.threshold if request.HasField("threshold") else None,
            limit=request.limit if request.HasField("limit") else None,
            schemata=list(request.schemata) or None,
            topics=list(request.topics) or None,
        )
        if result is None:
            # An unset `result` field is how "no match" crosses the wire.
            return pb.SearchResponse()
        return pb.SearchResponse(result=to_pb_result(result))

    def Extract(
        self, request: pb.ExtractRequest, context: grpc.ServicerContext
    ) -> pb.MentionsResponse:
        mentions = self.store.extract(request.text)
        return pb.MentionsResponse(mentions=[to_pb_mention(m) for m in mentions])

    def Percolate(
        self, request: pb.PercolateRequest, context: grpc.ServicerContext
    ) -> pb.MentionsResponse:
        mentions = self.store.percolate(request.text, slop=request.slop)
        return pb.MentionsResponse(mentions=[to_pb_mention(m) for m in mentions])


class ExtractServicer(pb_grpc.JudithaServicer):
    """Serves `Extract` only, every other rpc answers `UNIMPLEMENTED`."""

    def __init__(self, extractor: AhoExtractor) -> None:
        self.extractor = extractor

    def Extract(
        self, request: pb.ExtractRequest, context: grpc.ServicerContext
    ) -> pb.MentionsResponse:
        mentions = self.extractor.extract(request.text)
        return pb.MentionsResponse(mentions=[to_pb_mention(m) for m in mentions])

    # The generated base raises NotImplementedError, which gRPC logs with a
    # traceback per call; `abort` doesn't.
    def _unimplemented(self, request: object, context: grpc.ServicerContext) -> None:
        context.abort(
            grpc.StatusCode.UNIMPLEMENTED, "This server only serves `Extract`."
        )

    Search = SearchMany = Percolate = _unimplemented


def _make_server(
    servicer: pb_grpc.JudithaServicer, host: str, port: int, workers: int
) -> tuple[grpc.Server, int]:
    server = grpc.server(
        futures.ThreadPoolExecutor(max_workers=workers), options=channel_options()
    )
    pb_grpc.add_JudithaServicer_to_server(servicer, server)
    return server, server.add_insecure_port(f"{host}:{port}")


def make_server(
    store: BaseStore, host: str, port: int, workers: int
) -> tuple[grpc.Server, int]:
    """Build a started-but-not-serving server, and the port it bound.

    Split out of `serve` so tests can bind port 0 and read back the
    ephemeral port instead of guessing a free one.
    """
    # Warm the Aho-Corasick automaton before accepting traffic: the lazy
    # `Store.extractor` property is not synchronized, so two concurrent first
    # requests would each load the whole patterns file.
    store.extract("")
    return _make_server(JudithaServicer(store, workers), host, port, workers)


def load_automaton(uri: Uri | None = None) -> AhoExtractor:
    """Load an automaton file from `uri` (local or remote), without the
    tantivy index. Defaults to `automaton.txt` of the store at `settings.uri`."""
    uri = uri or join_uri(settings.uri, AHO)
    extractor = AhoExtractor()
    if not extractor.load(uri):
        raise FileNotFoundError(f"No automaton at `{uri}`, run `juditha build`.")
    return extractor


def make_automaton_server(
    extractor: AhoExtractor, host: str, port: int, workers: int
) -> tuple[grpc.Server, int]:
    """Like `make_server`, but serving only `Extract` from `extractor`."""
    return _make_server(ExtractServicer(extractor), host, port, workers)


def serve(
    uri: Uri | None = None,
    host: str | None = None,
    port: int | None = None,
    workers: int | None = None,
) -> None:
    """Serve the store at `uri` over gRPC until the process is terminated."""
    host = host if host is not None else settings.rpc_host
    port = port if port is not None else settings.rpc_port
    workers = workers if workers is not None else settings.rpc_workers

    store = get_store(uri)
    server, bound = make_server(store, host, port, workers)
    server.start()
    log.info("🚀 Serving ...", host=host, port=bound, store=store.uri, workers=workers)
    server.wait_for_termination()


def serve_automaton(
    uri: Uri | None = None,
    host: str | None = None,
    port: int | None = None,
    workers: int | None = None,
) -> None:
    """Serve only `Extract` over gRPC from the automaton file at `uri` (see
    `load_automaton`) until the process is terminated."""
    host = host if host is not None else settings.rpc_host
    port = port if port is not None else settings.rpc_port
    workers = workers if workers is not None else settings.rpc_workers

    extractor = load_automaton(uri)
    server, bound = make_automaton_server(extractor, host, port, workers)
    server.start()
    log.info("🚀 Serving automaton ...", host=host, port=bound, workers=workers)
    server.wait_for_termination()
