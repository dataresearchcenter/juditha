"""Canonical name keys. Text tokenization lives in `shingles`."""

from __future__ import annotations

from functools import lru_cache

from rigour.names import (
    Name,
    remove_obj_prefixes,
    remove_org_prefixes,
    remove_person_prefixes,
    replace_org_types_compare,
)


@lru_cache(maxsize=100_000)
def name_key(name: str) -> str:
    """Generate an order-independent canonical key for a name.

    Applies prefix stripping, org type canonicalization, then sorts
    comparable tokens for order independence. Returns the joined
    canonical string (e.g. "doe jane") used as both the aggregator
    cluster key and the tantivy fuzzy target.

    Cached: same name strings recur heavily across aggregator clustering,
    search rerank, and percolation setup; rigour's Name parsing is the
    hot cost.
    """
    # Strip common prefixes (Mr., Dr., The, etc.)
    cleaned = remove_person_prefixes(name)
    cleaned = remove_org_prefixes(cleaned)
    cleaned = remove_obj_prefixes(cleaned)
    # Replace org type suffixes with canonical comparable form
    cleaned = replace_org_types_compare(cleaned)
    # Parse into parts via rigour, use comparable form (accent-stripped)
    parts = Name(cleaned).parts
    # Sort comparable tokens for order independence ("Jane Doe" == "Doe, Jane")
    tokens = sorted(p.comparable for p in parts if p.comparable)
    return " ".join(tokens)
