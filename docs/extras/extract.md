# Extract

`juditha extract` walks a fulltext and returns every stored name that appears in it. The mechanism is an [Aho-Corasick automaton](https://en.wikipedia.org/wiki/Aho%E2%80%93Corasick_algorithm) built at index time over every multi-token normalized name in the corpus (and every single-token place name, see below).

Use this when:

- You need exact (post-normalization) matches with maximum speed.
- Your corpus fits comfortably in memory at build time.
- You don't need fuzzy / phonetic / variant tolerance during extraction (those still apply to `juditha lookup`).

For variant-tolerant extraction (or for corpora large enough that the automaton would blow up at build time) see [Percolate](percolate.md).

## CLI

```bash
echo "The European Parliament met today." > /tmp/doc.txt
juditha extract -i /tmp/doc.txt
# {"text":"European Parliament","start":4,"end":23,"schema":"PublicBody","topics":[]}
```

`-i` reads input from a file / URL / stdin. `-o` writes the mention list to a file / URL / stdout, one JSON object per line.

```bash
# Pipe straight from a document store
curl -s https://example.org/report.txt | juditha extract -o mentions.json
```

## Python

```python
from juditha import get_store

store = get_store()
text = "The European Parliament met today, and the European Council convened later."
mentions = store.extract(text)
for m in mentions:
    print(m.text, m.start, m.end, m.schema_)
# European Parliament 4 23 PublicBody
# European Council    44 60 PublicBody
```

`store.extract` returns `list[Mention]`. `Mention.text` is the original surface form (the slice `text[m.start:m.end]`), `Mention.schema_` is the [FollowTheMoney](https://followthemoney.tech) schema label (use `Mention.schema_` in Python; the JSON surface uses `"schema"` via Pydantic alias). `Mention.topics` is the union of the FTM `topics` (`role.pep`, `sanction`, …) of every cluster carrying the matched name, see [Topics](../usage/python.md#topics).

## How it works

1. At `build` time every name in every cluster is ICU-normalized (NFKC casefold + Latin transliteration via rigour) and tokenized. Names with fewer than 2 tokens or with a total normalized length under 8 characters are dropped (filters out "EU", "ag", and similar noise). Clusters carrying the `Address` schema (places, see [GeoNames](../load-data/geonames.md)) are exempt from the token floor: a single token of at least 4 characters is a pattern, so "Berlin" and "Iran" are extractable.
2. The surviving patterns form a token trie: one edge per normalized token, so a match always starts and ends on whole tokens ("Berlin" never matches inside "Berliner").
3. At extraction time the input text is tokenized with the same normalization and the trie is walked from every token at once. Per start token the longest pattern wins, then the next match starts after it (leftmost-longest, non-overlapping), so adjacent names both match ("Berlin, Hamburg, Kiel").
4. Matches are token ranges, mapped to the tokens' original-text offsets, so `Mention.start` and `Mention.end` index into the *original* text. Tokenizing and matching are provided by [shingles](https://github.com/dataresearchcenter/shingles) (`FOLD_V1` profile, `PhraseMatcher`).

## Persistence

The automaton is persisted alongside the tantivy index as the directory `automaton/` (numpy `.npy` arrays of the token trie plus the schema and topics per pattern). The first `extract` call after a process start memory-maps it; processes on the same host share it through the OS page cache.

`juditha build` regenerates it in the same pass that rebuilds the tantivy index. `juditha build-automaton` regenerates only the automaton and leaves the index as it is. `juditha build-automaton -i patterns.txt` builds it from your own name list instead (`name[<TAB>schema[<TAB>topic...]]` per line, see [CLI reference](../cli-reference.md#build-automaton)).

## Limits

- Exact post-normalization match only. "Müller" and "muller" match (ICU folding), but "Jane Doe" and "Jane M. Doe" do not (the intervening token breaks the match).
- Single-token names ("EU", "Britta") are dropped to keep noise low, except for places ([GeoNames](../load-data/geonames.md) `Address` clusters). If you need to surface the others, [percolate](percolate.md) doesn't change that floor either, by design.
- Build-time memory scales with corpus size. For multi-million-name corpora `juditha percolate` is the more sustainable choice.
