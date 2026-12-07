import shutil
from pathlib import Path

import grpc
import pytest
from anystore.io import smart_write

from juditha import io
from juditha.rpc.client import ApiStore
from juditha.rpc.server import load_automaton, make_automaton_server, make_server
from juditha.settings import settings
from juditha.store import AHO, Store, get_build_store, get_store

TEXT = "The European Parliament met the European Commission today."


@pytest.fixture()
def served(fixtures_path, tmp_path):
    """A built store, a gRPC server on an ephemeral port, and a client for it.

    Yields `(local, remote)` so every test can assert wire parity against the
    same corpus. Port 0 lets the OS pick, so parallel runs can't collide.
    """
    uri = str(tmp_path / "juditha")
    build = get_build_store(uri)
    io.load_proxies(fixtures_path / "eu_authorities.ftm.json", build)
    build.build()

    local = Store(uri)
    server, port = make_server(local, "localhost", 0, 2)
    server.start()
    remote = get_store(f"grpc://localhost:{port}")
    try:
        yield local, remote
    finally:
        remote.close()
        server.stop(0).wait()
        get_store.cache_clear()
        get_build_store.cache_clear()


def unpack(result):
    """Everything but `took`, which is a server-side timing and never matches."""
    return result.model_dump(exclude={"took"})


def test_rpc_search_parity(served):
    local, remote = served
    name = "European Parliament"
    res = remote.search(name)
    assert res is not None
    assert res.query == name
    assert name in res.names
    assert "PublicBody" in res.schemata
    assert res.common_schema == "PublicBody"
    assert res.caption == name
    assert unpack(res) == unpack(local.search(name))


def test_rpc_search_not_found(served):
    _, remote = served
    assert remote.search("xyzzyplugh gibberish") is None


def test_rpc_search_threshold(served):
    local, remote = served
    # unset optional fields mean "use the server's Settings default"
    assert remote.search("European Parlment") is None
    res = remote.search("European Parlment", threshold=0.5)
    assert res is not None
    assert 0.5 < res.score < 1
    assert unpack(res) == unpack(local.search("European Parlment", threshold=0.5))


def test_rpc_search_schemata(served):
    _, remote = served
    assert remote.search("European Parliament", schemata=("PublicBody",)) is not None
    assert remote.search("European Parliament", schemata=("Person",)) is None


def test_rpc_search_limit(served):
    local, remote = served
    res = remote.search("European Parliament", limit=1)
    assert res is not None
    assert unpack(res) == unpack(local.search("European Parliament", limit=1))


def test_rpc_extract_parity(served):
    local, remote = served
    mentions = remote.extract(TEXT)
    assert "European Parliament" in [m.text for m in mentions]
    assert mentions == local.extract(TEXT)
    # schema_ survives the pydantic alias round-trip
    assert {m.schema_ for m in mentions} == {"PublicBody"}


def test_rpc_extract_no_match(served):
    _, remote = served
    assert remote.extract("Nothing to see here.") == []


def test_rpc_percolate_parity(served):
    local, remote = served
    mentions = remote.percolate(TEXT)
    assert "European Parliament" in [m.text for m in mentions]
    assert mentions == local.percolate(TEXT)


def test_rpc_percolate_slop(served):
    local, remote = served
    text = "The European (sic) Parliament met today."
    assert remote.percolate(text) == local.percolate(text)
    assert remote.percolate(text, slop=1) == local.percolate(text, slop=1)


def test_rpc_get_store_dispatch(served):
    _, remote = served
    assert isinstance(remote, ApiStore)
    assert remote.uri.startswith("grpc://")
    assert remote.target == remote.uri.removeprefix("grpc://")


def test_rpc_build_store_rejects_remote():
    with pytest.raises(ValueError):
        get_build_store("grpc://localhost:50051")


def test_rpc_search_many_parity(served, monkeypatch):
    local, remote = served
    queries = [
        "European Parliament",
        "xyzzyplugh gibberish",
        "European Central Bank",
        "European Parliament",  # repeated: searched once, returned twice
    ]
    expected = [local.search(q) for q in queries]
    assert expected[0] is not None and expected[1] is None
    # chunk size 1 forces one round trip per unique query
    for size in (1, 10000):
        monkeypatch.setattr(settings, "rpc_batch_size", size)
        results = remote.search_many(queries)
        assert [r and unpack(r) for r in results] == [e and unpack(e) for e in expected]
    assert [r and unpack(r) for r in local.search_many(queries)] == [
        e and unpack(e) for e in expected
    ]
    assert remote.search_many([]) == []


def test_rpc_search_many_filters(served):
    _, remote = served
    names = ["European Parliament", "European Central Bank"]
    assert all(remote.search_many(names, schemata=("PublicBody",)))
    assert remote.search_many(names, schemata=("Person",)) == [None, None]
    assert all(remote.search_many(["European Parlment"], threshold=0.5))


def test_rpc_serve_automaton(served, tmp_path):
    local, _ = served
    # the automaton alone, without index or aggregator, under any name
    automaton = tmp_path / "patterns"
    shutil.copytree(Path(local.uri) / AHO, automaton)
    server, port = make_automaton_server(load_automaton(automaton), "localhost", 0, 2)
    server.start()
    remote = ApiStore(f"grpc://localhost:{port}")
    try:
        mentions = remote.extract(TEXT)
        assert "European Parliament" in [m.text for m in mentions]
        assert mentions == local.extract(TEXT)
        assert remote.extract("Nothing to see here.") == []
        for call in (
            lambda: remote.search("European Parliament"),
            lambda: remote.search_many(["European Parliament"]),
            lambda: remote.percolate(TEXT),
        ):
            with pytest.raises(grpc.RpcError) as exc:
                call()
            assert exc.value.code() == grpc.StatusCode.UNIMPLEMENTED
            assert "only serves `Extract`" in exc.value.details()
    finally:
        remote.close()
        server.stop(0).wait()


def test_rpc_load_automaton(served, monkeypatch):
    local, _ = served
    # default: automaton of the store at JUDITHA_URI
    monkeypatch.setattr(settings, "uri", local.uri)
    assert load_automaton().extract(TEXT) == local.extract(TEXT)
    # any anystore uri, not only local paths
    uri = "memory://juditha-test/automaton"
    for path in (Path(local.uri) / AHO).iterdir():
        smart_write(f"{uri}/{path.name}", path.read_bytes())
    assert load_automaton(uri).extract(TEXT) == local.extract(TEXT)


def test_rpc_load_automaton_missing(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        load_automaton(tmp_path / "missing.txt")
    with pytest.raises(FileNotFoundError):
        load_automaton("memory://juditha-test/missing.txt")
    monkeypatch.setattr(settings, "uri", str(tmp_path))
    with pytest.raises(FileNotFoundError):
        load_automaton()
