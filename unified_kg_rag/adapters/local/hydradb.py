# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""HydraDB knowledge-graph client (``providers.graph.kind: hydradb``).

HydraDB is a server the process talks to over Bolt. It is not a Neptune
stand-in and not a Neo4j stand-in: Bolt plus the OpenCypher subset HydraDB
accepts (one directed relationship type per hop, no ``RETURN *``, no ``IN`` /
``CONTAINS`` / ``IS NULL``, scalar properties, no Bolt transactions). This
module is the client. ``adapters.storage.hydradb_graph_indexer`` writes
through it and ``adapters.retrievers.hydradb_graph_retriever`` reads through
it. The ``neo4j`` driver is imported on connect; without it the error names
the ``hydradb`` extra.

The stored shape is one node label ``UKRVertex`` and one relationship type
``UKR_EDGE``. The framework's namespace label (``Entity-<suffix>``, which may
not be a legal label) is the property ``store_label``. The semantic edge type
is ``edge_type``. The framework's string ids are ``item_id`` / ``edge_id``.
The Bolt ``id`` is a non-negative integer derived from those, checked for a
collision before a write. Every other property of a vertex or an edge is one
JSON string ``props`` (HydraDB properties are int, float, bool or string, and
a vertex write replaces the stored JSON the way the SQLite store replaces its
row). Lists live inside that JSON.

Statements are auto-commit (``session.run``). A crash between them can leave
a partial write; ``MERGE`` makes a retry idempotent and the next full build's
sweep drops what that build did not write. A batch is at most 1024 rows.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import textwrap
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from typing import Any, NamedTuple, NoReturn

from unified_kg_rag.domain.models import Config
from unified_kg_rag.shared import get_logger
from unified_kg_rag.shared.exceptions import (
    StoreAccessDeniedError,
    StoreConfigurationError,
    StoreConnectionError,
    StoreTimeoutError,
)
from unified_kg_rag.shared.extras import extra_hint
from unified_kg_rag.shared.utils.common import error_name

logger = get_logger(__name__)

# HydraDB rejects a batch above this (USING-HYDRADB / the batch service).
BATCH_SIZE = 1024
VERTEX_LABEL = "UKRVertex"
EDGE_TYPE = "UKR_EDGE"
# Keep the high bit clear: HydraDB node ids are non-negative integers.
_ID_MASK = 2**63 - 1

# The vertex properties a traversal row projects (the same set the SQLite
# store projects into ``GraphExpansionRetriever`` documents).
_NODE_KEYS = (
    "id",
    "name",
    "type",
    "description",
    "rank",
    "text_unit_ids",
    "community_ids",
    "iri",
    "source_kinds",
)

# Driver error class names. The driver is optional, so these are matched by
# name rather than by importing it.
_TIMEOUT_NAMES = frozenset(
    {
        "ConnectionAcquisitionTimeoutError",
        "TransactionTimedOut",
        "ReadTimeout",
        "WriteTimeout",
    }
)
_AUTH_NAMES = frozenset({"AuthError"})
_CONFIG_NAMES = frozenset(
    {"ConfigurationError", "CypherSyntaxError", "ClientError", "DatabaseError"}
)
_CONNECTION_NAMES = frozenset(
    {"ServiceUnavailable", "SessionExpired", "ConnectionResetError"}
)

VertexFilter = Callable[[dict[str, Any]], bool]


def _cypher(text: str) -> str:
    """One statement, dedented, no leading or trailing blank lines."""
    return textwrap.dedent(text).strip()


# Edgeless vertices only exist through this MERGE form (a lone-node MERGE
# is rejected). The pattern is the id; other properties are SET.
Q_VERTEX_UPSERT = _cypher("""
    UNWIND $rows AS row
    MERGE (n {id: row.vertex})
    SET n:UKRVertex, n.store_label = row.store_label,
        n.item_id = row.item_id, n.props = row.props
    """)
# UNWIND ... MATCH ... RETURN is rejected by HydraDB 0.5 ("not a supported
# batch shape"). Reads that key on an id are one statement per id. UNWIND
# stays for MERGE and DELETE, which the server accepts.
Q_VERTEX_COLLISION = _cypher("""
    MATCH (n {id: $vertex})
    RETURN n.id AS vertex, n.store_label AS store_label, n.item_id AS item_id
    """)
Q_VERTEX_READ = _cypher("""
    MATCH (n:UKRVertex {id: $vertex})
    RETURN n.id AS vertex, n.store_label AS store_label,
           n.item_id AS item_id, n.props AS props
    """)
Q_VERTEX_DELETE = _cypher("""
    UNWIND $rows AS row
    MATCH (n {id: row.vertex})
    DETACH DELETE n
    """)
Q_VERTEX_PAGE = _cypher("""
    MATCH (n:UKRVertex)
    WHERE n.store_label = $label
    RETURN n.item_id AS item_id, n.props AS props
    ORDER BY item_id
    SKIP $skip
    LIMIT $limit
    """)
Q_VERTEX_DROP = _cypher("""
    MATCH (n:UKRVertex)
    WHERE n.store_label = $label
    DETACH DELETE n
    """)
Q_VERTEX_HOLDS = _cypher("""
    MATCH (n:UKRVertex)
    WHERE n.store_label = $label
    RETURN n.item_id AS item_id
    LIMIT 1
    """)
Q_EDGE_UPSERT = _cypher("""
    UNWIND $rows AS row
    MATCH (s:UKRVertex {id: row.source}), (d:UKRVertex {id: row.target})
    MERGE (s)-[r:UKR_EDGE {id: row.edge}]->(d)
    SET r.store_label = row.store_label, r.edge_id = row.edge_id,
        r.edge_type = row.edge_type, r.props = row.props
    """)
# An UNWIND whose relationship pattern carries properties is rejected unless
# the statement is a MERGE or a DELETE. Reads by relationship id are one
# statement per id.
# Do not project ``r.id``. HydraDB rejects that property access on a
# relationship (the variable is reported unbound). Node ``id`` is fine.
Q_EDGE_COLLISION = _cypher("""
    MATCH ()-[r:UKR_EDGE {id: $edge}]->()
    RETURN r.store_label AS store_label, r.edge_id AS edge_id
    """)
Q_EDGE_READ = _cypher("""
    MATCH (s:UKRVertex)-[r:UKR_EDGE {id: $edge}]->(t:UKRVertex)
    RETURN r.store_label AS store_label, r.edge_id AS edge_id,
           r.edge_type AS edge_type, r.props AS props,
           s.item_id AS source_id, t.item_id AS target_id,
           s.id AS source, t.id AS target,
           s.store_label AS source_label, t.store_label AS target_label
    """)
Q_EDGE_DELETE = _cypher("""
    UNWIND $rows AS row
    MATCH ()-[r:UKR_EDGE {id: row.edge}]->()
    DELETE r
    """)
Q_EDGE_PAGE = _cypher("""
    MATCH (s:UKRVertex)-[r:UKR_EDGE]->(t:UKRVertex)
    WHERE r.store_label = $label
    RETURN r.edge_id AS edge_id, r.edge_type AS edge_type, r.props AS props,
           s.item_id AS source_id, t.item_id AS target_id,
           s.id AS source, t.id AS target
    ORDER BY edge_id
    SKIP $skip
    LIMIT $limit
    """)
Q_EDGE_DROP = _cypher("""
    MATCH ()-[r:UKR_EDGE]->()
    WHERE r.store_label = $label
    DELETE r
    """)
Q_EDGE_HOLDS = _cypher("""
    MATCH ()-[r:UKR_EDGE]->()
    WHERE r.store_label = $label
    RETURN r.edge_id AS edge_id
    LIMIT 1
    """)
# Both directions, as Gremlin ``both()``. An undirected pattern is rejected,
# so each direction is its own statement. ``LIMIT`` is the first neighbours
# by id in that direction; the caller merges them.
Q_NEIGHBORS_OUT = _cypher("""
    MATCH (s:UKRVertex {id: $vertex})-[r:UKR_EDGE]->(t:UKRVertex)
    WHERE s.store_label = $label AND r.store_label = $label
          AND t.store_label = $label
    RETURN t.item_id AS n
    ORDER BY n
    LIMIT $limit
    """)
Q_NEIGHBORS_IN = _cypher("""
    MATCH (t:UKRVertex)-[r:UKR_EDGE]->(s:UKRVertex {id: $vertex})
    WHERE s.store_label = $label AND r.store_label = $label
          AND t.store_label = $label
    RETURN t.item_id AS n
    ORDER BY n
    LIMIT $limit
    """)
# ``UNWIND MATCH`` takes no WHERE, so the label is filtered by the caller.
Q_INCIDENT_OUT = _cypher("""
    MATCH (src:UKRVertex {id: $vertex})-[r:UKR_EDGE]->(dst:UKRVertex)
    RETURN src.item_id AS source_id, src.store_label AS source_label,
           dst.item_id AS target_id, dst.store_label AS target_label,
           r.edge_id AS edge_id, r.edge_type AS edge_type, r.props AS props,
           r.store_label AS edge_label, src.id AS source, dst.id AS target
    """)
Q_INCIDENT_IN = _cypher("""
    MATCH (src:UKRVertex)-[r:UKR_EDGE]->(dst:UKRVertex {id: $vertex})
    RETURN src.item_id AS source_id, src.store_label AS source_label,
           dst.item_id AS target_id, dst.store_label AS target_label,
           r.edge_id AS edge_id, r.edge_type AS edge_type, r.props AS props,
           r.store_label AS edge_label, src.id AS source, dst.id AS target
    """)


def _stable_id(prefix: str, store_label: str, item_id: str) -> int:
    """Non-negative integer id of ``(prefix, store_label, item_id)``.

    Eight bytes of SHA-256, with the high bit cleared so the id fits a
    non-negative integer. A collision (the same integer, another identity)
    is rejected at write time.
    """
    raw = f"{prefix}\x1f{store_label}\x1f{item_id}".encode()
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big") & _ID_MASK


def vertex_key(store_label: str, item_id: str) -> int:
    """The Bolt node id of one framework vertex."""
    return _stable_id("v", store_label, item_id)


def edge_key(store_label: str, edge_id: str) -> int:
    """The Bolt relationship-property id of one framework edge."""
    return _stable_id("e", store_label, edge_id)


def batches(items: Sequence[Any], size: int = BATCH_SIZE) -> Iterator[list[Any]]:
    """``items`` in slices of at most ``size`` (HydraDB's batch cap)."""
    for start in range(0, len(items), size):
        yield list(items[start : start + size])


class EdgeWrite(NamedTuple):
    """One edge to store: framework ids, the semantic type, the props object."""

    edge_id: str
    edge_type: str
    source_id: str
    target_id: str
    props: dict[str, Any]


class StoredEdge(NamedTuple):
    """One edge read back, with the Bolt ids of its endpoints."""

    edge_id: str
    edge_type: str
    source_id: str
    target_id: str
    props: dict[str, Any]
    source: int
    target: int


def _password(token: Any) -> str:
    """The Bolt password: a ``SecretStr``'s value, or the string itself."""
    if token is None:
        return ""
    reveal = getattr(token, "get_secret_value", None)
    if reveal is not None:
        return str(reveal())
    return str(token)


class HydraDBGraphStore:
    """One HydraDB graph, over a Bolt driver.

    ``driver`` is for tests: a stand-in with ``session(database=)`` /
    ``run`` / ``verify_connectivity``. Without one, the ``neo4j`` driver is
    imported on first use. Every statement is auto-commit. Errors are the
    store errors (a missing driver or a refused statement is
    :class:`StoreConfigurationError`, an auth failure
    :class:`StoreAccessDeniedError`, a timeout :class:`StoreTimeoutError`,
    an unreachable server :class:`StoreConnectionError`).
    """

    def __init__(
        self,
        uri: str | None,
        *,
        user: str = "neo4j",
        token: Any = None,
        graph: str = "default",
        timeout_seconds: float = 30.0,
        driver: Any | None = None,
    ) -> None:
        """Args:
        uri: Bolt URI (``providers.graph.hydradb_uri``). Required unless
            ``driver`` is given.
        user: Bolt username. HydraDB accepts any non-empty name.
        token: Bolt password (the server token). A ``SecretStr`` is read
            here and not logged.
        graph: Bolt database name, the HydraDB graph id.
        timeout_seconds: How long opening a connection, or a write on it,
            may take. HydraDB has no transaction deadline.
        driver: An open driver to use instead of connecting.
        """
        if not uri and driver is None:
            raise StoreConfigurationError(
                "Graph store: HydraDB needs providers.graph.hydradb_uri "
                "(env UKR__PROVIDERS__GRAPH__HYDRADB_URI)."
            )
        self.uri = uri or ""
        self.user = user
        self.graph = graph
        self.timeout_seconds = timeout_seconds
        self._token = token
        self._driver = driver

    @classmethod
    def from_config(cls, config: Config) -> HydraDBGraphStore:
        """The store ``providers.graph`` selects."""
        graph = config.providers.graph
        return cls(
            graph.hydradb_uri,
            user=graph.hydradb_user,
            token=graph.hydradb_token,
            graph=graph.hydradb_graph,
            timeout_seconds=config.search.store_timeout_seconds,
        )

    def close(self) -> None:
        """Close the driver (a no-op when there is none)."""
        driver, self._driver = self._driver, None
        if driver is not None:
            close = getattr(driver, "close", None)
            if close is not None:
                close()

    def initialize(self) -> None:
        """Open the driver and check that the server answers."""
        driver = self._ensure_driver()
        verify = getattr(driver, "verify_connectivity", None)
        if verify is None:
            return
        try:
            verify()
        except Exception as exc:  # noqa: BLE001 - optional driver, re-raised typed
            self._reraise("connect", exc)

    def run(
        self, operation: str, cypher: str, parameters: Mapping[str, Any]
    ) -> list[dict[str, Any]]:
        """Run one auto-commit statement and return its records as dicts.

        ``operation`` names the failure (it is not sent to the server).
        """
        try:
            driver = self._ensure_driver()
            with driver.session(database=self.graph) as session:
                # No ``timeout=`` here: the neo4j 6 driver folds unknown
                # keywords into the Cypher parameters. The connect timeouts
                # are set on the driver. HydraDB has no Bolt transactions,
                # so there is no transaction deadline to set.
                result = session.run(cypher, dict(parameters))
                rows = [dict(record.data()) for record in result]
                result.consume()
            return rows
        except Exception as exc:  # noqa: BLE001 - optional driver, re-raised typed
            self._reraise(operation, exc)

    # --- writes --------------------------------------------------------------

    def upsert_vertices(
        self, label: str, items: list[tuple[str, dict[str, Any]]]
    ) -> None:
        """Create or replace each vertex. The last write of an id wins.

        ``items`` is ``(item id, value map)``. The value map is stored as
        JSON, which replaces the previous properties.
        """
        last: dict[str, dict[str, Any]] = {}
        for item_id, value_map in items:
            last[str(item_id)] = value_map
        rows = [
            {
                "vertex": vertex_key(label, item_id),
                "store_label": label,
                "item_id": item_id,
                "props": json.dumps(value_map),
            }
            for item_id, value_map in last.items()
        ]
        self._check_collisions(
            "write vertices", rows, Q_VERTEX_COLLISION, "vertex", "item_id"
        )
        self._unwind("write vertices", Q_VERTEX_UPSERT, rows)

    def delete_vertices(self, label: str, item_ids: Iterable[str]) -> None:
        """Drop those vertices of ``label`` and the edges that touch them."""
        rows = self._owned_vertices(label, item_ids)
        self._unwind("delete vertices", Q_VERTEX_DELETE, rows)

    def drop_label(self, label: str) -> None:
        """Drop every vertex of ``label`` and every edge stored under it."""
        self.run("drop edges", Q_EDGE_DROP, {"label": label})
        self.run("drop vertices", Q_VERTEX_DROP, {"label": label})

    def upsert_edges(self, label: str, edges: Sequence[EdgeWrite]) -> None:
        """Replace each edge by id (delete, then ``MERGE``).

        Plain ``CREATE`` of a relationship duplicates on a re-run, so the
        write is ``MERGE`` on the relationship id. Deleting first is what
        lets a rewrite point the same id at different endpoints. The caller
        has already checked that both endpoints exist.
        """
        last: dict[str, EdgeWrite] = {}
        for edge in edges:
            last[edge.edge_id] = edge
        rows = [
            {
                "edge": edge_key(label, edge.edge_id),
                "store_label": label,
                "edge_id": edge.edge_id,
                "edge_type": edge.edge_type,
                "source": vertex_key(label, edge.source_id),
                "target": vertex_key(label, edge.target_id),
                "props": json.dumps(edge.props),
            }
            for edge in last.values()
        ]
        self._check_collisions(
            "write relationships", rows, Q_EDGE_COLLISION, "edge", "edge_id"
        )
        self._unwind(
            "delete relationships",
            Q_EDGE_DELETE,
            [{"edge": row["edge"]} for row in rows],
        )
        self._unwind("write relationships", Q_EDGE_UPSERT, rows)

    def delete_edges(self, label: str, edge_ids: Iterable[str]) -> None:
        """Drop those edges of ``label`` (an id of another label stays)."""
        owned = self.read_edges(label, edge_ids)
        rows = [
            {"edge": edge_key(label, edge_id)}
            for edge_id in dict.fromkeys(str(i) for i in edge_ids)
            if edge_id in owned
        ]
        self._unwind("delete relationships", Q_EDGE_DELETE, rows)

    # --- reads ---------------------------------------------------------------

    def read_vertices(
        self, label: str, item_ids: Iterable[str]
    ) -> dict[str, dict[str, Any]]:
        """``{item id: value map}`` of the stored vertices of ``label``."""
        wanted = list(dict.fromkeys(str(i) for i in item_ids))
        found: dict[str, dict[str, Any]] = {}
        for item_id in wanted:
            for record in self.run(
                "read vertices",
                Q_VERTEX_READ,
                {"vertex": vertex_key(label, item_id)},
            ):
                if (
                    record.get("store_label") != label
                    or record.get("item_id") != item_id
                ):
                    continue
                found[item_id] = self._object(record.get("props"), "read vertices")
        return found

    def read_edges(self, label: str, edge_ids: Iterable[str]) -> dict[str, StoredEdge]:
        """The stored edges of ``label`` among ``edge_ids``, by id."""
        wanted = list(dict.fromkeys(str(i) for i in edge_ids))
        found: dict[str, StoredEdge] = {}
        for edge_id in wanted:
            records = self.run(
                "read relationships",
                Q_EDGE_READ,
                {"edge": edge_key(label, edge_id)},
            )
            for record in records:
                edge = self._edge_from(record, label, "read relationships")
                if edge is not None and edge.edge_id == edge_id:
                    found[edge.edge_id] = edge
        return found

    def iter_vertices(
        self, label: str, page_size: int
    ) -> Iterator[list[tuple[str, dict[str, Any]]]]:
        """Pages of ``(item id, value map)`` of ``label``, by item id."""
        yield from self._pages(
            "read vertices",
            Q_VERTEX_PAGE,
            label,
            page_size,
            lambda record: (
                str(record["item_id"]),
                self._object(record.get("props"), "read vertices"),
            ),
        )

    def iter_edges(self, label: str, page_size: int) -> Iterator[list[StoredEdge]]:
        """Pages of the edges of ``label``, by edge id."""
        yield from self._pages(
            "read relationships",
            Q_EDGE_PAGE,
            label,
            page_size,
            lambda record: self._edge_from(record, label, "read relationships"),
        )

    def holds_vertex(self, label: str) -> bool:
        """Whether ``label`` has a vertex."""
        return bool(self.run("holds any item", Q_VERTEX_HOLDS, {"label": label}))

    def holds_edge(self, label: str) -> bool:
        """Whether ``label`` has an edge."""
        return bool(self.run("holds any relationship", Q_EDGE_HOLDS, {"label": label}))

    def neighbors(self, label: str, vertex_id: str, limit: int) -> list[str]:
        """The first ``limit`` neighbours of a vertex, by id.

        One entry per incident edge, in both directions: a vertex two edges
        connect appears twice. ``limit`` below 1 reads nothing.
        """
        if limit < 1:
            return []
        parameters = {
            "vertex": vertex_key(label, vertex_id),
            "label": label,
            "limit": int(limit),
        }
        names = [
            str(record["n"])
            for statement in (Q_NEIGHBORS_OUT, Q_NEIGHBORS_IN)
            for record in self.run("read neighbours", statement, parameters)
            if record.get("n") is not None
        ]
        names.sort()
        return names[:limit]

    def degrees(self, label: str, item_ids: Iterable[str]) -> dict[str, int]:
        """Incident edges of each vertex (both directions; a self-loop twice)."""
        wanted = list(dict.fromkeys(str(i) for i in item_ids))
        counts = dict.fromkeys(wanted, 0)
        for edge in self._incident(label, wanted, incoming=False):
            if edge.source_id in counts:
                counts[edge.source_id] += 1
        for edge in self._incident(label, wanted, incoming=True):
            if edge.target_id in counts:
                counts[edge.target_id] += 1
        return counts

    def edges_within(
        self, label: str, item_ids: Iterable[str]
    ) -> list[tuple[str, str, str, dict[str, Any]]]:
        """``(id, source id, target id, props)`` of edges of ``label`` whose
        endpoints are both in ``item_ids``.

        HydraDB has no ``IN`` and no index that answers "both ends in this
        set", so the outgoing edges of the set are read and the target is
        checked here. A hub's other edges are in that read.
        """
        members = list(dict.fromkeys(str(i) for i in item_ids))
        if not members:
            return []
        member_set = set(members)
        return [
            (edge.edge_id, edge.source_id, edge.target_id, edge.props)
            for edge in self._incident(label, members, incoming=False)
            if edge.target_id in member_set
        ]

    def incident(self, label: str, item_ids: Iterable[str]) -> list[StoredEdge]:
        """Edges of ``label`` that touch ``item_ids``, each edge once."""
        wanted = list(dict.fromkeys(str(i) for i in item_ids))
        found: dict[tuple[str, str, str], StoredEdge] = {}
        for incoming in (False, True):
            for edge in self._incident(label, wanted, incoming=incoming):
                found[(edge.edge_id, edge.source_id, edge.target_id)] = edge
        return list(found.values())

    def traverse(
        self,
        label: str,
        seed_ids: list[str],
        *,
        max_hops: int,
        max_results_per_hop: int,
        per_seed_limit: int | Mapping[str, int],
        keep: VertexFilter | None = None,
        with_degree: bool = False,
    ) -> list[dict[str, Any]]:
        """Rows of the seeds and of the vertices a walk from each one reaches.

        The walk matches the SQLite store's, which matches the Gremlin
        traversal: per seed, a breadth-first walk of ``max_hops``, taking
        each vertex's first ``max_results_per_hop`` neighbours by id, skipping
        the seeds and the vertices this seed already reached, and stopping
        after ``per_seed_limit`` vertices. ``keep`` filters the rows, seeds
        included, and does not change the walk.
        """
        seeds = list(dict.fromkeys(str(s) for s in seed_ids))
        seed_set = set(seeds)
        stored_seeds = self.read_vertices(label, seeds)
        walks: list[list[str]] = []
        for seed in seeds:
            if seed not in stored_seeds:
                continue
            limit = (
                per_seed_limit.get(seed, 0)
                if isinstance(per_seed_limit, Mapping)
                else per_seed_limit
            )
            walks.append([seed])
            walks.extend(
                self._walk(label, seed, seed_set, max_hops, max_results_per_hop, limit)
            )
        maps = self.read_vertices(label, [vertex for walk in walks for vertex in walk])
        walks = [walk for walk in walks if walk[-1] in maps]
        walks = [walk for walk in walks if keep is None or keep(maps[walk[-1]])]
        degree = (
            self.degrees(label, [walk[-1] for walk in walks]) if with_degree else {}
        )
        rows = []
        for walk in walks:
            node = maps[walk[-1]]
            row: dict[str, Any] = {
                "node": {key: node[key] for key in _NODE_KEYS if key in node},
                "path": [
                    {
                        "id": [vertex],
                        **(
                            {"name": maps[vertex]["name"]}
                            if "name" in maps[vertex]
                            else {}
                        ),
                    }
                    for vertex in walk
                    if vertex in maps
                ],
                "node_type": label,
            }
            if with_degree:
                row["degree"] = degree.get(walk[-1], 0)
            rows.append(row)
        return rows

    # --- internals -----------------------------------------------------------

    def _walk(
        self,
        label: str,
        seed: str,
        seeds: set[str],
        max_hops: int,
        max_results_per_hop: int,
        limit: int,
    ) -> list[list[str]]:
        """Paths (seed first) to the vertices one seed's walk reaches."""
        reached: set[str] = set()
        paths: list[list[str]] = []
        frontier = [[seed]]
        for _ in range(max_hops):
            next_frontier: list[list[str]] = []
            for path in frontier:
                for neighbor in self.neighbors(label, path[-1], max_results_per_hop):
                    if neighbor in seeds or neighbor in reached:
                        continue
                    if len(paths) >= limit:
                        return paths
                    reached.add(neighbor)
                    extended = [*path, neighbor]
                    paths.append(extended)
                    next_frontier.append(extended)
            if not next_frontier:
                break
            frontier = next_frontier
        return paths

    def _incident(
        self, label: str, item_ids: list[str], *, incoming: bool
    ) -> list[StoredEdge]:
        """Edges of ``label`` leaving (or, ``incoming``, entering) ``item_ids``."""
        if not item_ids:
            return []
        statement = Q_INCIDENT_IN if incoming else Q_INCIDENT_OUT
        edges: list[StoredEdge] = []
        for item_id in item_ids:
            records = self.run(
                "read incident edges",
                statement,
                {"vertex": vertex_key(label, item_id)},
            )
            for record in records:
                edge = self._edge_from(record, label, "read incident edges")
                if edge is not None:
                    edges.append(edge)
        return edges

    def _owned_vertices(
        self, label: str, item_ids: Iterable[str]
    ) -> list[dict[str, Any]]:
        """Bolt ids of ``item_ids`` that are actually stored under ``label``."""
        found = self.read_vertices(label, item_ids)
        return [{"vertex": vertex_key(label, item_id)} for item_id in found]

    def _unwind(self, operation: str, cypher: str, rows: list[dict[str, Any]]) -> None:
        for batch in batches(rows):
            if batch:
                self.run(operation, cypher, {"rows": batch})

    def _reject_duplicate_ids(
        self,
        rows: list[dict[str, Any]],
        operation: str,
        id_field: str,
        name_field: str,
    ) -> None:
        """Raise when two rows of one write hash to one Bolt id."""
        seen: dict[int, dict[str, Any]] = {}
        for row in rows:
            bolt_id = int(row[id_field])
            previous = seen.get(bolt_id)
            if previous is not None and (
                previous["store_label"] != row["store_label"]
                or previous[name_field] != row[name_field]
            ):
                raise StoreConfigurationError(
                    f"Graph store: HydraDB id collision on {operation}: "
                    f"'{row['store_label']}' '{row[name_field]}' and "
                    f"'{previous['store_label']}' '{previous[name_field]}' "
                    "hash to the same id."
                )
            seen[bolt_id] = row

    def _check_collisions(
        self,
        operation: str,
        rows: list[dict[str, Any]],
        cypher: str,
        id_field: str,
        name_field: str,
    ) -> None:
        """Raise when a Bolt id is already another (label, framework id)."""
        self._reject_duplicate_ids(rows, operation, id_field, name_field)
        # One statement per id: UNWIND MATCH RETURN is not a batch HydraDB runs.
        for row in rows:
            for existing in self.run(operation, cypher, {id_field: int(row[id_field])}):
                if existing.get(name_field) is None:
                    continue
                if (
                    existing.get("store_label") == row["store_label"]
                    and existing.get(name_field) == row[name_field]
                ):
                    continue
                raise StoreConfigurationError(
                    f"Graph store: HydraDB id collision on {operation}: "
                    f"'{row['store_label']}' '{row[name_field]}' hashes to an id "
                    f"held by '{existing.get('store_label')}' "
                    f"'{existing.get(name_field)}'."
                )

    def _pages(
        self,
        operation: str,
        cypher: str,
        label: str,
        page_size: int,
        decode: Callable[[dict[str, Any]], Any],
    ) -> Iterator[list[Any]]:
        """Pages of ``label`` in id order (``SKIP`` / ``LIMIT`` parameters)."""
        size = min(max(int(page_size), 1), BATCH_SIZE)
        skip = 0
        previous: Any = None
        while True:
            records = self.run(
                operation, cypher, {"label": label, "skip": skip, "limit": size}
            )
            if not records:
                return
            first = records[0].get("item_id", records[0].get("edge_id"))
            if first == previous:
                raise StoreConfigurationError(
                    f"Graph store: could not {operation} on HydraDB '{self.uri}' "
                    f"graph '{self.graph}': paging did not advance (SKIP/LIMIT)."
                )
            previous = first
            page = []
            for record in records:
                decoded = decode(record)
                if decoded is not None:
                    page.append(decoded)
            if page:
                yield page
            if len(records) < size:
                return
            skip += len(records)

    def _edge_from(
        self, record: Mapping[str, Any], label: str, operation: str
    ) -> StoredEdge | None:
        """A record as an edge of ``label``, or None when it is another label.

        A page query already filtered ``store_label`` and does not project
        it again (no arithmetic, and the column would be constant). A read
        that does project the labels is checked here.
        """
        if "edge_label" in record or "store_label" in record:
            edge_label = record.get("edge_label", record.get("store_label"))
            if edge_label != label:
                return None
        if "source_label" in record and record.get("source_label") != label:
            return None
        if "target_label" in record and record.get("target_label") != label:
            return None
        edge_id = record.get("edge_id")
        source_id = record.get("source_id")
        target_id = record.get("target_id")
        if edge_id is None or source_id is None or target_id is None:
            return None
        if record.get("source") is None or record.get("target") is None:
            return None
        edge_type = record.get("edge_type")
        return StoredEdge(
            edge_id=str(edge_id),
            edge_type="" if edge_type is None else str(edge_type),
            source_id=str(source_id),
            target_id=str(target_id),
            props=self._object(record.get("props"), operation),
            source=int(record["source"]),
            target=int(record["target"]),
        )

    def _object(self, text: Any, operation: str) -> dict[str, Any]:
        """The JSON object stored in ``props``."""
        if not isinstance(text, str):
            raise StoreConfigurationError(
                f"Graph store: could not {operation} on HydraDB '{self.uri}' "
                f"graph '{self.graph}': a properties value is not text."
            )
        try:
            value = json.loads(text)
        except json.JSONDecodeError as exc:
            raise StoreConfigurationError(
                f"Graph store: could not {operation} on HydraDB '{self.uri}' "
                f"graph '{self.graph}': stored properties are not JSON "
                f"({error_name(exc)})."
            ) from exc
        if not isinstance(value, dict):
            raise StoreConfigurationError(
                f"Graph store: could not {operation} on HydraDB '{self.uri}' "
                f"graph '{self.graph}': stored properties are not an object."
            )
        return value

    def _ensure_driver(self) -> Any:
        if self._driver is None:
            self._driver = self._connect()
        return self._driver

    def _connect(self) -> Any:
        try:
            neo4j = importlib.import_module("neo4j")
        except ImportError as exc:
            raise StoreConfigurationError(
                "Graph store: HydraDB needs the neo4j driver, which is not "
                f"installed. Install {extra_hint('hydradb')}."
            ) from exc
        logger.info("Graph store: HydraDB '%s' graph '%s'", self.uri, self.graph)
        try:
            driver = neo4j.GraphDatabase.driver(
                self.uri,
                auth=(self.user, _password(self._token)),
                connection_timeout=self.timeout_seconds,
                connection_write_timeout=self.timeout_seconds,
            )
            driver.verify_connectivity()
        except Exception as exc:  # noqa: BLE001 - optional driver, re-raised typed
            self._reraise("connect", exc)
        return driver

    def _reraise(self, operation: str, exc: Exception) -> NoReturn:
        """Raise ``exc`` as the store error it is. Always raises."""
        if isinstance(
            exc, (StoreConnectionError, StoreConfigurationError, StoreAccessDeniedError)
        ):
            raise exc
        name = type(exc).__name__
        where = (
            f"Graph store: could not {operation} on HydraDB '{self.uri}' "
            f"graph '{self.graph}': {error_name(exc)}."
        )
        if name in _TIMEOUT_NAMES or isinstance(exc, TimeoutError):
            raise StoreTimeoutError(
                f"{where} No answer within {self.timeout_seconds}s."
            ) from exc
        if name in _AUTH_NAMES:
            raise StoreAccessDeniedError(
                f"{where} The Bolt token was refused "
                "(providers.graph.hydradb_token)."
            ) from exc
        if name in _CONFIG_NAMES:
            raise StoreConfigurationError(where) from exc
        if name in _CONNECTION_NAMES or isinstance(exc, OSError):
            raise StoreConnectionError(
                f"{where} The server did not answer " "(providers.graph.hydradb_uri)."
            ) from exc
        raise StoreConnectionError(where) from exc
