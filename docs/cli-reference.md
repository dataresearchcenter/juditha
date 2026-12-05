# CLI reference

Complete reference for every `juditha` subcommand. For high-level workflow, see [Usage / CLI](usage/cli.md).

Every command honours the global `JUDITHA_*` environment variables documented in [Usage / CLI / Environment variables](usage/cli.md#environment-variables).

`lookup`, `extract` and `percolate` also work against a remote store: point `JUDITHA_URI` at `grpc://host:port`. The `load-*` commands, `build` and `iterate` need the local LevelDB aggregator and are local-only.

## Top-level

```text
juditha [OPTIONS] COMMAND [ARGS]...
```

| Option | Description |
| --- | --- |
| `--version` | Print the installed version and exit. |
| `--settings` | Print the resolved settings (URI, thresholds, …) and exit. |
| `--install-completion` | Install shell completion for the current shell. |
| `--show-completion` | Print shell completion script to stdout. |
| `--help` | Show top-level help and exit. |

## load-entities

Ingest [FollowTheMoney](https://followthemoney.tech) entities (newline-delimited JSON) into the LevelDB aggregator.

```text
juditha load-entities [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i` | `-` | Input URI (file, HTTP, S3, stdin). |

Does not build the index. Run `juditha build` afterwards.

## load-names

Ingest a flat list of names (one per line). Each line is wrapped into a `LegalEntity` proxy.

```text
juditha load-names [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i` | `-` | Input URI (file, HTTP, S3, stdin). |

Does not build the index. Run `juditha build` afterwards.

## load-dataset

Ingest a [nomenklatura](https://github.com/opensanctions/nomenklatura)-style dataset (a JSON config that points at one or more entity resources).

```text
juditha load-dataset [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i` | `-` | Dataset URI. |

Does not build the index. Run `juditha build` afterwards.

## load-catalog

Ingest a [nomenklatura](https://github.com/opensanctions/nomenklatura)-style catalog (a JSON config that points at multiple datasets). Walks every dataset and loads it.

```text
juditha load-catalog [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i` | `-` | Catalog URI. |

Does not build the index. Run `juditha build` afterwards.

## load-geonames

Ingest places from a [GeoNames](https://www.geonames.org/) dump as `Address` entities. Needs the `geonames` extra (`pip install "juditha[geonames]"`). See [Load data / GeoNames](load-data/geonames.md) for the row and name filters.

```text
juditha load-geonames [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i` | `https://download.geonames.org/export/dump/allCountries.zip` | Dump URI: `allCountries.zip`, a per-country zip such as `DE.zip`, or the unpacked `.txt`. |

Does not build the index. Run `juditha build` afterwards.

## build

Rebuild the tantivy index and the Aho-Corasick extractor from the aggregator. Deletes the existing index directory first; safe to rerun.

```text
juditha build [OPTIONS]
```

No options beyond `--help`.

## build-automaton

Rebuild only the Aho-Corasick extractor (`automaton.txt`) from the aggregator, leaving the tantivy index untouched. Useful after changing a setting that only affects extraction, such as `JUDITHA_MIN_TOKEN_LENGTH`.

```text
juditha build-automaton [OPTIONS]
```

No options beyond `--help`.

## lookup

Single-best-match search of the names index.

```text
juditha lookup [OPTIONS] VALUE
```

| Argument / Option | Default | Description |
| --- | --- | --- |
| `VALUE` | (required) | The query string. |
| `--threshold` | `0.97` | Minimum Jaro similarity for a match. Lower it for noisier inputs. |
| `--schemata` | (none) | Only match clusters carrying any of these FTM schemata. Repeat for several: `--schemata Person --schemata Company`. |
| `--topics` | (none) | Only match clusters carrying any of these FTM topics, e.g. `--topics role.pep --topics sanction`. |

Prints the `Result` (rich-formatted) on a hit, `not found` otherwise.

## iterate

Stream every aggregated cluster in the LevelDB aggregator as newline-delimited JSON. Useful for inspecting / dumping the loaded corpus.

```text
juditha iterate [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-o` | `-` | Output URI (file, HTTP, S3, stdout). |

## extract

Run the Aho-Corasick automaton over a fulltext and emit one JSON `Mention` per line. See [Extract](extras/extract.md).

```text
juditha extract [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i` | `-` | Input URI (the document to scan). |
| `-o` | `-` | Output URI (the mention stream). |

## percolate

Reverse-search the names index against a fulltext via tantivy phrase queries. Output shape matches `extract`. See [Percolate](extras/percolate.md).

```text
juditha percolate [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i` | `-` | Input URI (the document to scan). |
| `-o` | `-` | Output URI (the mention stream). |
| `--slop` | `0` | Allowed intervening tokens between name parts. `0` = exact phrase. |

## serve

Serve the read-only store surface (`search`, `extract`, `percolate`) over gRPC. No authentication, no TLS. See [Usage / gRPC api](usage/api.md).

```text
juditha serve [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `--host` | `localhost` | Bind host. `JUDITHA_RPC_HOST`. |
| `--port` | `50051` | Bind port. `JUDITHA_RPC_PORT`. |
| `--workers` | `10` | Server thread pool size. `JUDITHA_RPC_WORKERS`. |

Serves the store at `JUDITHA_URI`. Runs until terminated.

## serve-automaton

Serve only `extract` over gRPC, from an Aho-Corasick automaton file alone: no tantivy index is opened. `search`, `search_many` and `percolate` answer `UNIMPLEMENTED`. No authentication, no TLS. See [Usage / gRPC api](usage/api.md#serving-only-the-automaton).

```text
juditha serve-automaton [OPTIONS]
```

| Option | Default | Description |
| --- | --- | --- |
| `-i` | `<JUDITHA_URI>/automaton.txt` | Automaton file uri, read via anystore: a local path or a remote uri (`s3://`, `https://`, `putfs://`; needs the `remote` extra, `pip install "juditha[remote]"`). |
| `--host` | `localhost` | Bind host. `JUDITHA_RPC_HOST`. |
| `--port` | `50051` | Bind port. `JUDITHA_RPC_PORT`. |
| `--workers` | `10` | Server thread pool size. `JUDITHA_RPC_WORKERS`. |

Fails at startup if the automaton file is missing. Runs until terminated.
