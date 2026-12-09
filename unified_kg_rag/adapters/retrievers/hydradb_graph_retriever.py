# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""Graph expansion over a HydraDB server (``providers.graph.kind: hydradb``).

The walk and the filters are the SQLite retriever's (client-side
breadth-first, both directions). Ranking, de-duplication and the cut come
from ``GraphExpansionRetriever``.

This retriever does not implement ``GraphQueryPort``. The ``structured``
strategy then raises ``ConfigurationError``: "search strategy 'structured'
needs a graph store that answers structured queries (GraphQueryPort)".
"""

from __future__ import annotations

import asyncio
from typing import Any, ClassVar

from unified_kg_rag.adapters.local.hydradb import HydraDBGraphStore
from unified_kg_rag.adapters.retrieval.base import seed_shares
from unified_kg_rag.adapters.retrievers.graph_expansion import (
    GraphExpansionRetriever,
    edge_source_kinds,
)
from unified_kg_rag.adapters.retrievers.sqlite_graph_retriever import vertex_filter
from unified_kg_rag.domain.ingestion.seed_graph import SOURCE_KINDS_FIELD
from unified_kg_rag.domain.models import Config, GraphEdge, SearchQuery
from unified_kg_rag.domain.retrieval.filters import KindsRule
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.utils import safe_float_parse

logger = get_logger(__name__)


class HydraDBGraphRetriever(GraphExpansionRetriever):
    """Graph expansion from seed entities over ``HydraDBGraphStore``.

    The traversal runs in a worker thread. Its errors are already typed by
    the store. Neighbourhood edges are read off every incident edge of the
    set (HydraDB cannot ask for both endpoints in one indexed predicate), so
    ``scans_incident_edges`` is set and a strategy that can uses the
    relationships index for that read instead.
    """

    _store_name: ClassVar[str] = "HydraDB graph"
    scans_incident_edges: ClassVar[bool] = True

    def __init__(
        self,
        config: Config,
        store: HydraDBGraphStore | None = None,
        **kwargs: Any,
    ) -> None:
        """Args:
        config: Framework config; ``providers.graph.hydradb_uri`` is the
            server unless ``store`` is given.
        store: The store to read (shared with an indexer).
        """
        super().__init__(config, **kwargs)
        self._store = store or HydraDBGraphStore.from_config(config)

    def close(self) -> None:
        self._store.close()

    async def aclose(self) -> None:
        await asyncio.to_thread(self._store.close)

    async def _traverse(
        self, seed_ids: list[Any], query: SearchQuery
    ) -> list[dict[str, Any]]:
        entity_label = self._get_label(
            self._neptune_config.entity_label_prefix, query.suffix
        )
        hops = query.max_hops or self._max_hops
        logger.info(
            "Traversing from entities with label: '%s', seed_count: %s, max_hops: %s",
            entity_label,
            len(seed_ids),
            hops,
        )
        filters = self._scope_filters_to_label(entity_label, query.filters)
        return await asyncio.to_thread(
            self._store.traverse,
            entity_label,
            [str(seed) for seed in seed_ids],
            max_hops=hops,
            max_results_per_hop=self._max_results_per_hop,
            per_seed_limit=seed_shares(
                query, self._expansion.traversal_fetch_multiplier, seed_ids
            ),
            keep=vertex_filter(filters),
            with_degree=self._expansion.entity_importance_source == "degree",
        )

    async def _edges_within(
        self,
        ids: list[str],
        label: str,
        per_vertex: int,
        kinds: KindsRule | None,
    ) -> list[GraphEdge]:
        rows = await asyncio.to_thread(self._store.edges_within, label, ids)
        edges = [
            GraphEdge(
                id=str(props.get("id") or edge_id),
                source_id=source,
                target_id=target,
                weight=safe_float_parse(props.get("weight")) or 1.0,
                source_kinds=edge_source_kinds(props.get(SOURCE_KINDS_FIELD)),
            )
            for edge_id, source, target, props in rows
        ]
        return [
            edge for edge in edges if kinds is None or kinds.passes(edge.source_kinds)
        ]
