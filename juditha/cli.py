from typing import Annotated, Optional

import typer
from anystore.cli import ErrorHandler
from anystore.io import smart_read, smart_write_models
from anystore.logging import configure_logging
from rich import print

from juditha import __version__, geonames, io
from juditha.rpc.server import serve, serve_automaton
from juditha.settings import settings
from juditha.store import get_build_store, get_store, lookup

cli = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=settings.debug)


@cli.callback(invoke_without_command=True)
def cli_juditha(
    version: Annotated[Optional[bool], typer.Option(..., help="Show version")] = False,
    show_settings: Annotated[
        Optional[bool],
        typer.Option("--settings/--no-settings", help="Show current settings"),
    ] = False,
):
    if version:
        print(__version__)
        raise typer.Exit()
    if show_settings:
        print(settings)
        raise typer.Exit()
    configure_logging()


@cli.command("load-entities")
def cli_load_entities(
    uri: Annotated[str, typer.Option("-i", help="Input uri, default stdin")] = "-",
):
    """Load FollowTheMoney entities (newline-delimited JSON)."""
    with ErrorHandler():
        io.load_proxies(uri)


@cli.command("load-geonames")
def cli_load_geonames(
    uri: Annotated[
        str,
        typer.Option(
            "-i", help="GeoNames dump uri: allCountries.zip, a country zip or .txt"
        ),
    ] = geonames.GEONAMES_DUMP_URI,
):
    """Load places from a GeoNames dump as `Address` entities."""
    with ErrorHandler():
        io.load_geonames(uri)


@cli.command("load-names")
def cli_load_names(
    uri: Annotated[str, typer.Option("-i", help="Input uri, default stdin")] = "-",
):
    """Load a plain list of names, one per line."""
    with ErrorHandler():
        io.load_names(uri)


@cli.command("load-dataset")
def cli_load_dataset(
    uri: Annotated[str, typer.Option("-i", help="Dataset uri, default stdin")] = "-",
):
    """Load all entities of a FollowTheMoney dataset (index.json)."""
    with ErrorHandler():
        io.load_dataset(uri)


@cli.command("load-catalog")
def cli_load_catalog(
    uri: Annotated[str, typer.Option("-i", help="Catalog uri, default stdin")] = "-",
):
    """Load every dataset of a FollowTheMoney catalog (catalog.json)."""
    with ErrorHandler():
        io.load_catalog(uri)


@cli.command("lookup")
def cli_lookup(
    value: str,
    threshold: Annotated[
        float, typer.Option(..., help="Fuzzy threshold")
    ] = settings.fuzzy_threshold,
    schemata: Annotated[
        Optional[list[str]],
        typer.Option(
            "--schemata", help="Only match clusters with any of these FTM schemata"
        ),
    ] = None,
    topics: Annotated[
        Optional[list[str]],
        typer.Option("--topics", help="Only match clusters with any of these topics"),
    ] = None,
):
    """Look up the best matching known name for a query string."""
    with ErrorHandler():
        # `lookup` is lru_cached, so the narrowing args have to be hashable
        result = lookup(
            value,
            threshold=threshold,
            schemata=tuple(schemata) if schemata else None,
            topics=tuple(topics) if topics else None,
        )
        if result is not None:
            print(result)
        else:
            print("[red]not found[/red]")


@cli.command("iterate")
def cli_iterate(
    output_uri: Annotated[
        str, typer.Option("-o", help="Output uri, default stdout")
    ] = "-",
):
    """Iterate through names.db"""
    with ErrorHandler():
        store = get_build_store()
        smart_write_models(output_uri, store.aggregator.iterate())


@cli.command("extract")
def cli_extract(
    input_uri: Annotated[
        str, typer.Option("-i", help="Input uri, default stdin")
    ] = "-",
    output_uri: Annotated[
        str, typer.Option("-o", help="Output uri, default stdout")
    ] = "-",
):
    """Extract known entity mentions from text."""
    with ErrorHandler():
        store = get_store()
        text = smart_read(input_uri, mode="r")
        mentions = store.extract(text)
        smart_write_models(output_uri, iter(mentions))


@cli.command("percolate")
def cli_percolate(
    input_uri: Annotated[
        str, typer.Option("-i", help="Input uri, default stdin")
    ] = "-",
    output_uri: Annotated[
        str, typer.Option("-o", help="Output uri, default stdout")
    ] = "-",
    slop: Annotated[
        int,
        typer.Option("--slop", help="Allowed intervening tokens between name parts"),
    ] = 0,
):
    """Percolate text against all stored names (reverse search)."""
    with ErrorHandler():
        store = get_store()
        text = smart_read(input_uri, mode="r")
        mentions = store.percolate(text, slop=slop)
        smart_write_models(output_uri, iter(mentions))


@cli.command("build")
def cli_build():
    """Build the search index and the extraction automaton from loaded data."""
    with ErrorHandler():
        store = get_build_store()
        store.build()


@cli.command("build-automaton")
def cli_build_automaton(
    patterns: Annotated[
        Optional[str],
        typer.Option(
            "-i",
            help="Patterns file uri (name[<tab>schema[<tab>topic...]] per line) "
            "[default: the loaded data]",
        ),
    ] = None,
) -> None:
    """Build only the extraction automaton (keeps the index)."""
    with ErrorHandler():
        store = get_build_store()
        store.build_automaton(patterns)


@cli.command("serve")
def cli_serve(
    host: Annotated[str, typer.Option(..., help="Bind host")] = settings.rpc_host,
    port: Annotated[int, typer.Option(..., help="Bind port")] = settings.rpc_port,
    workers: Annotated[
        int, typer.Option(..., help="Server thread pool size")
    ] = settings.rpc_workers,
) -> None:
    """Serve the store over gRPC (read-only, no authentication)."""
    with ErrorHandler():
        serve(host=host, port=port, workers=workers)


@cli.command("serve-automaton")
def cli_serve_automaton(
    uri: Annotated[
        Optional[str],
        typer.Option(
            "-i",
            help="Automaton directory uri, local or remote "
            "[default: <JUDITHA_URI>/automaton]",
        ),
    ] = None,
    host: Annotated[str, typer.Option(..., help="Bind host")] = settings.rpc_host,
    port: Annotated[int, typer.Option(..., help="Bind port")] = settings.rpc_port,
    workers: Annotated[
        int, typer.Option(..., help="Server thread pool size")
    ] = settings.rpc_workers,
) -> None:
    """Serve only `extract` from the automaton over gRPC (no index, no auth)."""
    with ErrorHandler():
        serve_automaton(uri, host=host, port=port, workers=workers)
