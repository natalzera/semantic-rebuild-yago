"""Cobertura das descrições e labels sobre os nós de taxonomy utilizando o método:

|                           Field                           |               Coverage            |
|-----------------------------------------------------------|-----------------------------------|
| QID resolved                                              | 130,196 / 131,441 (99.1%)         |
| Wikidata description                                      | 113,236 / 131,441 (86.1%)         |
| Label                                                     | 127,031 / 131,441 (96.6%)         |
| Extract fallback (new)                                    | +2,234 nodes (327 new this run)   |
| **Some form of description** (Wikidata desc *or* extract) | **115,470 / 131,441 (87.9%)**     |
"""

from __future__ import annotations

import re
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Set

import requests
from rdflib import Graph, RDFS, URIRef

try:
    from tqdm import tqdm
except ImportError:  # tqdm is optional, only used for progress bars
    def tqdm(x):
        return x


class DescriptionGetter:
    """Resolves YAGO taxonomy nodes to Wikidata QIDs and fetches their
    English descriptions."""

    SCHEMA_SUBCLASS = URIRef("http://schema.org/subClassOf")
    QID_RE = re.compile(r"_(Q\d+)$")
    # Defensive fallback: some YAGO-derived files encode reserved characters as
    # literal "_u0028_"-style text instead of a real Turtle \uXXXX escape.
    # rdflib will already have decoded genuine escapes by the time we see the
    # string, so this only fires on the literal-text form.
    LITERAL_ESCAPE_RE = re.compile(r"_u([0-9a-fA-F]{4,6})_")

    @classmethod
    def _normalize_local_name(cls, name: str) -> str:
        return cls.LITERAL_ESCAPE_RE.sub(lambda m: chr(int(m.group(1), 16)), name)

    WIKIPEDIA_API = "https://en.wikipedia.org/w/api.php"
    WIKIDATA_API = "https://www.wikidata.org/w/api.php"

    def __init__(
        self,
        batch_size: int = 50,          # MediaWiki API's default limit per request
        sleep_between_calls: float = 0.5,  # be polite to the public, shared APIs
        max_retries: int = 6,
        checkpoint_every: int = 10,    # save progress every N batches
        user_agent: str = "yago-taxonomy-description-fetcher/1.0 (contact: you@example.com)",
    ):
        self.batch_size = batch_size
        self.sleep_between_calls = sleep_between_calls
        self.max_retries = max_retries
        self.checkpoint_every = checkpoint_every
        self.headers = {"User-Agent": user_agent}

        self.session = requests.Session()
        self.session.headers.update(self.headers)

        # populated as the pipeline runs, useful for inspection/debugging
        self.nodes: Set[str] = set()
        self.with_qid: Dict[str, str] = {}
        self.without_qid: List[str] = []
        self.resolved_qids: Dict[str, str] = {}
        self.descriptions_by_qid: Dict[str, str] = {}
        self.labels_by_qid: Dict[str, str] = {}
        self.extracts_by_node: Dict[str, str] = {}
        self.result: Dict[str, Dict[str, Optional[str]]] = {}

    # -----------------------------------------------------------------
    # HTTP helper: retries on 429 / 5xx with backoff, honoring Retry-After
    # -----------------------------------------------------------------

    def _get_with_retry(self, url: str, params: dict) -> requests.Response:
        backoff = 1.0
        last_resp = None
        for attempt in range(1, self.max_retries + 1):
            resp = self.session.get(url, params=params, timeout=30)
            last_resp = resp
            if resp.status_code == 429 or resp.status_code >= 500:
                retry_after = resp.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else backoff
                print(f"  got HTTP {resp.status_code}, waiting {wait:.1f}s "
                      f"(retry {attempt}/{self.max_retries}) ...")
                time.sleep(wait)
                backoff = min(backoff * 2, 60)
                continue
            resp.raise_for_status()
            return resp

        # exhausted retries -- surface the last error
        last_resp.raise_for_status()
        return last_resp

    @staticmethod
    def _load_checkpoint(cache_path: Optional[str]) -> dict:
        if cache_path and Path(cache_path).exists():
            return json.loads(Path(cache_path).read_text(encoding="utf-8"))
        return {}

    @staticmethod
    def _save_checkpoint(cache_path: Optional[str], data: dict) -> None:
        if cache_path:
            Path(cache_path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    # -----------------------------------------------------------------
    # Step 1: parse the taxonomy file
    # -----------------------------------------------------------------

    def load_nodes(self, ttl_path: str) -> Set[str]:
        """Parse the taxonomy file and return the set of local names
        (subjects and objects) involved in any subClassOf triple."""
        g = Graph()
        g.parse(ttl_path, format="turtle")

        nodes: Set[str] = set()
        for s, p, o in g:
            if p == RDFS.subClassOf or p == self.SCHEMA_SUBCLASS:
                for term in (s, o):
                    if isinstance(term, URIRef):
                        local = str(term).rsplit("/", 1)[-1]
                        local = self._normalize_local_name(local)
                        nodes.add(local)

        self.nodes = nodes
        return nodes

    def split_nodes(self, nodes: Set[str]):
        """Separate nodes that already carry a Wikidata QID suffix from
        those that don't (the latter are plain Wikipedia titles)."""
        with_qid: Dict[str, str] = {}
        without_qid: List[str] = []

        for n in nodes:
            m = self.QID_RE.search(n)
            if m:
                with_qid[n] = m.group(1)
            else:
                without_qid.append(n)

        self.with_qid = with_qid
        self.without_qid = without_qid
        return with_qid, without_qid

    @staticmethod
    def _chunked(seq: List[str], size: int):
        for i in range(0, len(seq), size):
            yield seq[i:i + size]

    # -----------------------------------------------------------------
    # Step 2: resolve plain-title nodes to QIDs via Wikipedia
    # -----------------------------------------------------------------

    def resolve_titles_to_qids(
        self, local_names: List[str], cache_path: Optional[str] = None
    ) -> Dict[str, str]:
        """For nodes with no QID suffix, the local name IS the Wikipedia
        title (underscores -> spaces). Look up each title's Wikidata item
        via the Wikipedia API's pageprops, in batches.

        If cache_path is given, previously-resolved names are loaded from
        it and skipped, and progress is written back to it periodically --
        so a crash or interruption partway through doesn't lose work."""
        resolved: Dict[str, str] = self._load_checkpoint(cache_path)
        if resolved:
            print(f"  loaded {len(resolved)} already-resolved titles from {cache_path}")

        remaining = [n for n in local_names if n not in resolved]
        batches = list(self._chunked(remaining, self.batch_size))

        for i, batch in enumerate(tqdm(batches, desc="Resolving titles -> QIDs"), start=1):
            titles = [n.replace("_", " ") for n in batch]
            params = {
                "action": "query",
                "format": "json",
                "prop": "pageprops",
                "ppprop": "wikibase_item",
                "redirects": 1,
                "titles": "|".join(titles),
            }
            resp = self._get_with_retry(self.WIKIPEDIA_API, params)
            data = resp.json()

            # Map normalized/redirected titles back to the title we originally
            # queried, so results can be matched back to the original local_name.
            norm_map: Dict[str, str] = {}
            for n in data.get("query", {}).get("normalized", []):
                norm_map[n["to"]] = n["from"]
            for r in data.get("query", {}).get("redirects", []):
                norm_map[r["to"]] = norm_map.get(r["from"], r["from"])

            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                title = page.get("title")
                qid = page.get("pageprops", {}).get("wikibase_item")
                if not qid:
                    continue
                original_title = norm_map.get(title, title)
                local_name = original_title.replace(" ", "_")
                resolved[local_name] = qid

            if cache_path and i % self.checkpoint_every == 0:
                self._save_checkpoint(cache_path, resolved)

            time.sleep(self.sleep_between_calls)

        self._save_checkpoint(cache_path, resolved)
        self.resolved_qids = resolved
        return resolved

    # -----------------------------------------------------------------
    # Step 3: batch-fetch descriptions / labels from Wikidata
    # -----------------------------------------------------------------

    def _fetch_wikidata_field(
        self,
        qids: List[str],
        wb_prop: str,       # "descriptions" or "labels"
        progress_desc: str,
        cache_path: Optional[str] = None,
    ) -> Dict[str, str]:
        """Generic batched fetch of a single-valued, language-tagged Wikidata
        field (descriptions or labels) for a list of QIDs, with the same
        checkpoint/resume behavior as the rest of the pipeline."""
        values: Dict[str, str] = self._load_checkpoint(cache_path)
        if values:
            print(f"  loaded {len(values)} already-fetched {wb_prop} from {cache_path}")

        remaining = [q for q in qids if q not in values]
        batches = list(self._chunked(remaining, self.batch_size))

        for i, batch in enumerate(tqdm(batches, desc=progress_desc), start=1):
            params = {
                "action": "wbgetentities",
                "format": "json",
                "ids": "|".join(batch),
                "props": wb_prop,
                "languages": "en",
            }
            resp = self._get_with_retry(self.WIKIDATA_API, params)
            data = resp.json()

            for qid, entity in data.get("entities", {}).items():
                val = entity.get(wb_prop, {}).get("en", {}).get("value")
                if val:
                    values[qid] = val

            if cache_path and i % self.checkpoint_every == 0:
                self._save_checkpoint(cache_path, values)

            time.sleep(self.sleep_between_calls)

        self._save_checkpoint(cache_path, values)
        return values

    def fetch_descriptions(
        self, qids: List[str], cache_path: Optional[str] = None
    ) -> Dict[str, str]:
        """Batch-fetch English descriptions for a list of QIDs from Wikidata.

        If cache_path is given, previously-fetched QIDs are loaded from it
        and skipped, and progress is written back to it periodically."""
        descriptions = self._fetch_wikidata_field(
            qids, "descriptions", "Fetching descriptions", cache_path
        )
        self.descriptions_by_qid = descriptions
        return descriptions

    def fetch_labels(
        self, qids: List[str], cache_path: Optional[str] = None
    ) -> Dict[str, str]:
        """Batch-fetch English labels for a list of QIDs from Wikidata.

        Uses the exact same caching/resume mechanism as fetch_descriptions,
        in its own cache file -- so this can be added on top of an existing
        run without re-fetching (or losing) any already-cached descriptions."""
        labels = self._fetch_wikidata_field(
            qids, "labels", "Fetching labels", cache_path
        )
        self.labels_by_qid = labels
        return labels

    # -----------------------------------------------------------------
    # Step 4 (fallback): Wikipedia intro extracts for nodes with a QID
    # but no Wikidata description
    # -----------------------------------------------------------------

    def _title_from_node(self, node: str) -> str:
        """Reconstruct the likely Wikipedia title for a taxonomy node: strip
        a trailing _Q<digits> suffix if present, then turn underscores back
        into spaces."""
        stripped = self.QID_RE.sub("", node)
        return stripped.replace("_", " ")

    def fetch_wikipedia_extracts(
        self, nodes: List[str], cache_path: Optional[str] = None
    ) -> Dict[str, str]:
        """Fallback for nodes that have a QID but no Wikidata description:
        pull the intro extract from the node's Wikipedia article instead.
        Keyed by node name, with the same checkpoint/resume behavior as the
        rest of the pipeline -- so it can be layered on top of an existing
        run without touching the descriptions/labels caches already saved.

        Note: MediaWiki's "extracts" prop only returns a result for a single
        page per request even when multiple titles are given, so this makes
        one request per node instead of batching -- expect it to be slower,
        per item, than the label/description steps."""
        extracts: Dict[str, str] = self._load_checkpoint(cache_path)
        if extracts:
            print(f"  loaded {len(extracts)} already-fetched extracts from {cache_path}")

        remaining = [n for n in nodes if n not in extracts]

        for i, node in enumerate(tqdm(remaining, desc="Fetching Wikipedia extracts"), start=1):
            title = self._title_from_node(node)
            params = {
                "action": "query",
                "format": "json",
                "prop": "extracts",
                "exintro": 1,
                "explaintext": 1,
                "redirects": 1,
                "titles": title,
            }
            resp = self._get_with_retry(self.WIKIPEDIA_API, params)
            data = resp.json()

            pages = data.get("query", {}).get("pages", {})
            for page in pages.values():
                extract = page.get("extract")
                if extract:
                    extracts[node] = extract

            if cache_path and i % self.checkpoint_every == 0:
                self._save_checkpoint(cache_path, extracts)

            time.sleep(self.sleep_between_calls)

        self._save_checkpoint(cache_path, extracts)
        self.extracts_by_node = extracts
        return extracts

    # -----------------------------------------------------------------
    # End-to-end pipeline
    # -----------------------------------------------------------------

    def run(
        self,
        ttl_path: str,
        out_path: Optional[str] = None,
        titles_cache_path: Optional[str] = None,
        descriptions_cache_path: Optional[str] = None,
        labels_cache_path: Optional[str] = None,
        extracts_cache_path: Optional[str] = None,
        fetch_extract_fallback: bool = True,
        overwrite: bool = False,
    ) -> Dict[str, Dict[str, Optional[str]]]:
        """Run the full pipeline: parse -> resolve QIDs -> fetch descriptions
        and labels -> (optionally) fall back to Wikipedia intro extracts for
        nodes with a QID but no Wikidata description. If out_path is given,
        also writes the final result there as JSON.

        titles_cache_path / descriptions_cache_path / labels_cache_path /
        extracts_cache_path checkpoint the network-heavy steps to disk. If
        not given, they default to "<out_path>.titles_cache.json",
        "<out_path>.descriptions_cache.json", "<out_path>.labels_cache.json"
        and "<out_path>.extracts_cache.json" (when out_path is set), so
        re-running after a crash -- or after adding a new field -- picks up
        where it left off instead of re-fetching everything from scratch."""
        if out_path and not overwrite and Path(out_path).exists():
            print(f"Output file {out_path} already exists; "
                  f"considering the run finished and skipping. "
                  f"(pass overwrite=True to re-run)")
            self.result = json.loads(Path(out_path).read_text(encoding="utf-8"))
            return self.result

        if out_path:
            if titles_cache_path is None:
                titles_cache_path = f"{out_path}.titles_cache.json"
            if descriptions_cache_path is None:
                descriptions_cache_path = f"{out_path}.descriptions_cache.json"
            if labels_cache_path is None:
                labels_cache_path = f"{out_path}.labels_cache.json"
            if extracts_cache_path is None:
                extracts_cache_path = f"{out_path}.extracts_cache.json"

        print(f"Parsing {ttl_path} ...")
        nodes = self.load_nodes(ttl_path)
        print(f"Found {len(nodes)} distinct taxonomy nodes.")

        with_qid, without_qid = self.split_nodes(nodes)
        print(f"  {len(with_qid)} nodes already carry a QID in their name.")
        print(f"  {len(without_qid)} nodes need a Wikipedia -> QID lookup.")

        resolved = (
            self.resolve_titles_to_qids(without_qid, cache_path=titles_cache_path)
            if without_qid else {}
        )
        print(f"  Resolved {len(resolved)}/{len(without_qid)} titles to QIDs.")

        all_qid_map: Dict[str, str] = dict(with_qid)
        all_qid_map.update(resolved)

        unique_qids = sorted(set(all_qid_map.values()))

        print(f"Fetching descriptions for {len(unique_qids)} unique QIDs ...")
        descriptions_by_qid = (
            self.fetch_descriptions(unique_qids, cache_path=descriptions_cache_path)
            if unique_qids else {}
        )

        print(f"Fetching labels for {len(unique_qids)} unique QIDs ...")
        labels_by_qid = (
            self.fetch_labels(unique_qids, cache_path=labels_cache_path)
            if unique_qids else {}
        )

        result: Dict[str, Dict[str, Optional[str]]] = {}
        for node in nodes:
            qid = all_qid_map.get(node)
            result[node] = {
                "qid": qid,
                "label": labels_by_qid.get(qid) if qid else None,
                "description": descriptions_by_qid.get(qid) if qid else None,
                "extract": None,
            }

        if fetch_extract_fallback:
            needs_extract = [
                node for node, v in result.items()
                if v["qid"] is not None and v["description"] is None
            ]
            print(f"Fetching Wikipedia extracts for {len(needs_extract)} "
                  f"nodes with a QID but no Wikidata description ...")
            extracts_by_node = (
                self.fetch_wikipedia_extracts(needs_extract, cache_path=extracts_cache_path)
                if needs_extract else {}
            )
            for node in needs_extract:
                result[node]["extract"] = extracts_by_node.get(node)

        self.result = result

        if out_path:
            Path(out_path).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Saved to {out_path}")

        missing_desc = sum(1 for v in result.values() if v["description"] is None)
        missing_label = sum(1 for v in result.values() if v["label"] is None)
        has_extract = sum(1 for v in result.values() if v["extract"] is not None)
        print(f"Done. {len(result) - missing_desc}/{len(result)} nodes have a Wikidata description.")
        print(f"      {len(result) - missing_label}/{len(result)} nodes have a label.")
        print(f"      {has_extract} additional nodes have a Wikipedia extract fallback.")

        return result
