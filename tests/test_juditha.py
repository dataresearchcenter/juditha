from pathlib import Path

import pytest
from ftmq.util import make_entity
from typer.testing import CliRunner

from juditha import io
from juditha.cli import cli
from juditha.settings import settings
from juditha.store import get_build_store, get_store, lookup

runner = CliRunner()


@pytest.fixture()
def loaded_store(fixtures_path, tmp_path, monkeypatch):
    """Store with EU authorities loaded and built."""
    get_store.cache_clear()
    get_build_store.cache_clear()
    monkeypatch.setattr(settings, "uri", str(tmp_path / "juditha"))
    store = get_build_store()
    io.load_proxies(fixtures_path / "eu_authorities.ftm.json", store)
    store.build()
    return store


def test_lookup_exact(loaded_store):
    name = "European Parliament"
    res = loaded_store.search(name)
    assert res is not None
    assert res.score > 0.97
    assert res.query == name
    assert name in res.names
    assert "PublicBody" in res.schemata


def test_lookup_case_insensitive(loaded_store):
    name = "European Parliament"
    res = loaded_store.search(name.lower())
    assert res is not None
    assert res.query == name.lower()


def test_lookup_fuzzy(loaded_store):
    res = loaded_store.search("European Parlament")
    assert res is not None
    assert res.score < 1


def test_lookup_low_threshold(loaded_store):
    assert loaded_store.search("European Parlment") is None
    res = loaded_store.search("European Parlment", threshold=0.5)
    assert res is not None
    assert 0.5 < res.score < 1


def test_lookup_not_found(loaded_store):
    assert loaded_store.search("xyzzyplugh gibberish") is None


def test_extract(loaded_store):
    mentions = loaded_store.extract("The European Parliament met today.")
    texts = [m.text for m in mentions]
    assert "European Parliament" in texts


# --- Aggregator-access tests ---


def test_lookup_with_entity(fixtures_path, store):
    io.load_proxies(fixtures_path / "eu_authorities.ftm.json", store)
    jane = make_entity(
        {
            "id": "j",
            "schema": "Person",
            "properties": {
                "name": ["Jane Doe"],
                "nationality": ["mt"],
                "alias": ["jani"],
            },
        }
    )
    store.aggregator.put(jane)
    store.aggregator.flush()
    store.build()

    res = store.search("Jane Doe")
    assert res is not None
    assert "mt" in res.countries
    assert "jani" in res.aliases

    assert store.search("Jane Doe", schemata=("Person",)) is not None
    assert store.search("Jane Doe", schemata=("Company",)) is None

    # fuzzy jane
    res = store.search("Jane Dae", threshold=0)
    assert res is not None
    assert res.names == {"Jane Doe"}
    assert res.score < 1

    # alias: nothing like the key "doe jane", found via name_keys
    res = store.search("jani")
    assert res is not None
    assert res.names == {"Jane Doe"}
    assert res.score == 1


def test_lookup_best_match(store):
    """The best candidate above the threshold wins, not the first one."""
    for name in ("Munich", "Manch", "Munchen"):
        store.aggregator.put(
            make_entity(
                {"id": name, "schema": "Address", "properties": {"name": [name]}}
            )
        )
    store.aggregator.flush()
    store.build()
    for threshold in (0.97, 0.5):
        res = store.search("Munich", threshold=threshold)
        assert res is not None
        assert res.names == {"Munich"}
        assert res.score == 1
    # a near-miss still resolves to the closest cluster
    res = store.search("Munchn", threshold=0.5)
    assert res is not None
    assert res.names == {"Munchen"}
    assert res.score < 1


def test_juditha_cli(monkeypatch, fixtures_path: Path, tmp_path):
    # Need to clear cache to pick up the new uri
    get_store.cache_clear()
    get_build_store.cache_clear()
    lookup.cache_clear()
    # Point the default store at tmp_path
    monkeypatch.setattr(settings, "uri", str(tmp_path))

    # Run CLI commands
    # Note: Each invoke creates/reuses a cached Store with the same LevelDB connection
    runner.invoke(cli, ["load-names", "-i", str(fixtures_path / "names.txt")])
    runner.invoke(cli, ["build"])

    res = runner.invoke(cli, ["lookup", "Jane Doe"])
    assert res.exit_code == 0
    assert "Jane Doe" in res.output

    # name_key is order-independent, so "doe, jane" also matches "Jane Doe"
    res = runner.invoke(cli, ["lookup", "doe, jane"])
    assert res.exit_code == 0
    assert "Jane Doe" in res.output

    res = runner.invoke(
        cli,
        ["load-entities", "-i", str(fixtures_path / "eu_authorities.ftm.json")],
    )
    assert res.exit_code == 0
    res = runner.invoke(cli, ["build"])
    assert res.exit_code == 0


def test_store_env(monkeypatch, tmp_path):
    # Need to clear cache to pick up the new uri
    get_store.cache_clear()
    monkeypatch.setattr(settings, "uri", str(tmp_path))
    store = get_store()
    assert store.uri == str(tmp_path)


def test_cli_build_automaton(fixtures_path, tmp_path, monkeypatch):
    get_store.cache_clear()
    get_build_store.cache_clear()
    uri = tmp_path / "juditha"
    monkeypatch.setattr(settings, "uri", str(uri))
    io.load_proxies(fixtures_path / "eu_authorities.ftm.json", get_build_store())
    automaton = uri / "automaton"
    assert not automaton.exists()

    res = runner.invoke(cli, ["build-automaton"])
    assert res.exit_code == 0, res.output
    assert (automaton / "metas.json").exists()
    # the index is not built, only the automaton
    assert get_store().search("European Parliament") is None
    mentions = get_store().extract("The European Parliament met today.")
    assert "European Parliament" in {m.text for m in mentions}


def test_cli_build_automaton_patterns(tmp_path, monkeypatch):
    get_store.cache_clear()
    get_build_store.cache_clear()
    monkeypatch.setattr(settings, "uri", str(tmp_path / "juditha"))
    patterns = tmp_path / "patterns.txt"
    patterns.write_text("Jane Doe Example\tPerson\tsanction\nAcme Holdings\n")

    res = runner.invoke(cli, ["build-automaton", "-i", str(patterns)])
    assert res.exit_code == 0, res.output
    mentions = get_store().extract("Jane Doe Example works for ACME Holdings.")
    assert [(m.text, m.schema_, m.topics) for m in mentions] == [
        ("Jane Doe Example", "Person", {"sanction"}),
        ("ACME Holdings", "LegalEntity", set()),
    ]
