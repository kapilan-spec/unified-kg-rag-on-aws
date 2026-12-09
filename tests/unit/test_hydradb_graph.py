# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0
"""HydraDB graph store (``providers.graph.kind: hydradb``) against a fake driver.

The fake records each statement and answers it from dicts, the way a Bolt
session would. The cases mirror the SQLite graph store's where the same
write rules apply. Nothing here talks to a server.
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest

from unified_kg_rag.adapters.local.hydradb import (
    BATCH_SIZE,
    Q_VERTEX_UPSERT,
    HydraDBGraphStore,
    vertex_key,
)
from unified_kg_rag.adapters.provider_registry import (
    ProviderRole,
    provider_endpoint,
    provider_requirement,
)
from unified_kg_rag.adapters.providers import Providers
from unified_kg_rag.adapters.retrievers.hydradb_graph_retriever import (
    HydraDBGraphRetriever,
)
from unified_kg_rag.adapters.storage.hydradb_graph_indexer import HydraDBGraphIndexer
from unified_kg_rag.application.config import ConfigLoader
from unified_kg_rag.domain.ingestion.names import compact_name_key
from unified_kg_rag.domain.ingestion.seed_graph import SEED_ONLY_SOURCE_KINDS
from unified_kg_rag.domain.models import (
    Community,
    Config,
    Entity,
    Relationship,
    RetrieverRole,
    SearchQuery,
)
from unified_kg_rag.ports.graph_query import GraphQueryPort
from unified_kg_rag.shared.exceptions import (
    StoreAccessDeniedError,
    StoreConfigurationError,
    StoreConnectionError,
    StoreTimeoutError,
)

pytestmark = pytest.mark.unit

LABEL = "Entity-default"


class _Record:
    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def data(self) -> dict[str, Any]:
        return dict(self._data)


class _Result:
    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = [_Record(row) for row in rows]

    def __iter__(self) -> Any:
        return iter(self._rows)

    def consume(self) -> None:
        return None


class FakeHydraDriver:
    """A Bolt driver that stores vertices and edges in dicts.

    ``calls`` is ``(cypher, parameters)`` in order. ``fail`` is raised from
    the next ``run`` or ``verify_connectivity``. ``ignore_skip`` returns the
    first page forever, so a caller that pages with ``SKIP`` can tell.
    """

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.nodes: dict[int, dict[str, Any]] = {}
        self.rels: dict[int, dict[str, Any]] = {}
        self.fail: BaseException | None = None
        self.ignore_skip = False
        self.databases: list[Any] = []

    def verify_connectivity(self) -> None:
        if self.fail is not None:
            raise self.fail

    def close(self) -> None:
        return None

    def session(self, database: str | None = None) -> _FakeSession:
        self.databases.append(database)
        return _FakeSession(self)


class _FakeSession:
    def __init__(self, driver: FakeHydraDriver) -> None:
        self._driver = driver

    def __enter__(self) -> _FakeSession:
        return self

    def __exit__(self, *exc: object) -> bool:
        return False

    def run(
        self,
        cypher: str,
        parameters: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> _Result:
        if self._driver.fail is not None:
            raise self._driver.fail
        params = dict(parameters or {})
        self._driver.calls.append((cypher, params))
        return _Result(self._driver.execute(cypher, params))


def _node(driver: FakeHydraDriver, bolt_id: int) -> dict[str, Any] | None:
    return driver.nodes.get(bolt_id)


def _execute(
    driver: FakeHydraDriver, cypher: str, params: dict[str, Any]
) -> list[dict[str, Any]]:
    """Answer one statement the store sends. Unknown statements fail the test."""
    from unified_kg_rag.adapters.local import hydradb as statements

    if cypher == statements.Q_VERTEX_UPSERT:
        for row in params["rows"]:
            driver.nodes[int(row["vertex"])] = {
                "store_label": row["store_label"],
                "item_id": row["item_id"],
                "props": row["props"],
            }
        return []
    if cypher == statements.Q_VERTEX_COLLISION:
        bolt_id = int(params["vertex"])
        node = _node(driver, bolt_id)
        if node is None:
            return []
        return [
            {
                "vertex": bolt_id,
                "store_label": node["store_label"],
                "item_id": node["item_id"],
            }
        ]
    if cypher == statements.Q_VERTEX_READ:
        bolt_id = int(params["vertex"])
        node = _node(driver, bolt_id)
        if node is None:
            return []
        return [
            {
                "vertex": bolt_id,
                "store_label": node["store_label"],
                "item_id": node["item_id"],
                "props": node["props"],
            }
        ]
    if cypher == statements.Q_VERTEX_DELETE:
        for row in params["rows"]:
            _drop_vertex(driver, int(row["vertex"]))
        return []
    if cypher == statements.Q_VERTEX_DROP:
        for bolt_id, node in list(driver.nodes.items()):
            if node["store_label"] == params["label"]:
                _drop_vertex(driver, bolt_id)
        return []
    if cypher == statements.Q_VERTEX_HOLDS:
        for node in driver.nodes.values():
            if node["store_label"] == params["label"]:
                return [{"item_id": node["item_id"]}]
        return []
    if cypher == statements.Q_VERTEX_PAGE:
        return _page_vertices(driver, params)
    if cypher == statements.Q_EDGE_UPSERT:
        for row in params["rows"]:
            source, target = int(row["source"]), int(row["target"])
            if source not in driver.nodes or target not in driver.nodes:
                continue
            driver.rels[int(row["edge"])] = {
                "store_label": row["store_label"],
                "edge_id": row["edge_id"],
                "edge_type": row["edge_type"],
                "props": row["props"],
                "source": source,
                "target": target,
            }
        return []
    if cypher == statements.Q_EDGE_COLLISION:
        bolt_id = int(params["edge"])
        rel = driver.rels.get(bolt_id)
        if rel is None:
            return []
        return [
            {
                "edge": bolt_id,
                "store_label": rel["store_label"],
                "edge_id": rel["edge_id"],
            }
        ]
    if cypher == statements.Q_EDGE_READ:
        bolt_id = int(params["edge"])
        if bolt_id not in driver.rels:
            return []
        record = _edge_record(driver, bolt_id)
        return [] if record is None else [record]
    if cypher == statements.Q_EDGE_DELETE:
        for row in params["rows"]:
            driver.rels.pop(int(row["edge"]), None)
        return []
    if cypher == statements.Q_EDGE_DROP:
        driver.rels = {
            bolt_id: rel
            for bolt_id, rel in driver.rels.items()
            if rel["store_label"] != params["label"]
        }
        return []
    if cypher == statements.Q_EDGE_HOLDS:
        for rel in driver.rels.values():
            if rel["store_label"] == params["label"]:
                return [{"edge_id": rel["edge_id"]}]
        return []
    if cypher == statements.Q_EDGE_PAGE:
        return _page_edges(driver, params)
    if cypher == statements.Q_NEIGHBORS_OUT:
        return _neighbors(driver, params, outgoing=True)
    if cypher == statements.Q_NEIGHBORS_IN:
        return _neighbors(driver, params, outgoing=False)
    if cypher == statements.Q_INCIDENT_OUT:
        return _incident(
            driver, {"rows": [{"vertex": params["vertex"]}]}, incoming=False
        )
    if cypher == statements.Q_INCIDENT_IN:
        return _incident(
            driver, {"rows": [{"vertex": params["vertex"]}]}, incoming=True
        )
    raise AssertionError(f"fake driver has no answer for: {cypher}")


def _drop_vertex(driver: FakeHydraDriver, bolt_id: int) -> None:
    driver.nodes.pop(bolt_id, None)
    driver.rels = {
        edge_id: rel
        for edge_id, rel in driver.rels.items()
        if rel["source"] != bolt_id and rel["target"] != bolt_id
    }


def _page_vertices(
    driver: FakeHydraDriver, params: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = [
        node for node in driver.nodes.values() if node["store_label"] == params["label"]
    ]
    rows.sort(key=lambda node: node["item_id"])
    skip = 0 if driver.ignore_skip else int(params["skip"])
    limit = int(params["limit"])
    return [
        {"item_id": node["item_id"], "props": node["props"]}
        for node in rows[skip : skip + limit]
    ]


def _page_edges(
    driver: FakeHydraDriver, params: dict[str, Any]
) -> list[dict[str, Any]]:
    rows = []
    for rel in driver.rels.values():
        if rel["store_label"] != params["label"]:
            continue
        record = _edge_record(driver, None, rel)
        if record is not None:
            rows.append(record)
    rows.sort(key=lambda record: record["edge_id"])
    skip = 0 if driver.ignore_skip else int(params["skip"])
    limit = int(params["limit"])
    page = rows[skip : skip + limit]
    return [
        {
            "edge_id": record["edge_id"],
            "edge_type": record["edge_type"],
            "props": record["props"],
            "source_id": record["source_id"],
            "target_id": record["target_id"],
            "source": record["source"],
            "target": record["target"],
        }
        for record in page
    ]


def _edge_record(
    driver: FakeHydraDriver, bolt_id: int | None, rel: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    if rel is None:
        if bolt_id is None:
            return None
        rel = driver.rels[bolt_id]
        edge_bolt = bolt_id
    else:
        edge_bolt = next(key for key, value in driver.rels.items() if value is rel)
    source = driver.nodes.get(rel["source"])
    target = driver.nodes.get(rel["target"])
    if source is None or target is None:
        return None
    return {
        "edge": edge_bolt,
        "store_label": rel["store_label"],
        "edge_id": rel["edge_id"],
        "edge_type": rel["edge_type"],
        "props": rel["props"],
        "source_id": source["item_id"],
        "target_id": target["item_id"],
        "source": rel["source"],
        "target": rel["target"],
        "source_label": source["store_label"],
        "target_label": target["store_label"],
        "edge_label": rel["store_label"],
    }


def _neighbors(
    driver: FakeHydraDriver, params: dict[str, Any], *, outgoing: bool
) -> list[dict[str, Any]]:
    vertex = int(params["vertex"])
    label = params["label"]
    node = driver.nodes.get(vertex)
    if node is None or node["store_label"] != label:
        return []
    names = []
    for rel in driver.rels.values():
        if rel["store_label"] != label:
            continue
        other_id = rel["target"] if outgoing else rel["source"]
        own_id = rel["source"] if outgoing else rel["target"]
        if own_id != vertex:
            continue
        other = driver.nodes.get(other_id)
        if other is not None and other["store_label"] == label:
            names.append(other["item_id"])
    names.sort()
    return [{"n": name} for name in names[: int(params["limit"])]]


def _incident(
    driver: FakeHydraDriver, params: dict[str, Any], *, incoming: bool
) -> list[dict[str, Any]]:
    wanted = {int(row["vertex"]) for row in params["rows"]}
    found = []
    for bolt_id, rel in driver.rels.items():
        end = rel["target"] if incoming else rel["source"]
        if end not in wanted:
            continue
        record = _edge_record(driver, bolt_id)
        if record is not None:
            found.append(record)
    return found


# Bind the executor onto the driver without a lambda the type checker dislikes.
FakeHydraDriver.execute = _execute  # type: ignore[attr-defined, method-assign]


def _config(tmp_path: Any, **graph_expansion: Any) -> Config:
    return Config.model_validate(
        {
            "providers": {
                "graph": {
                    "kind": "hydradb",
                    "hydradb_uri": "bolt://127.0.0.1:7687",
                    "hydradb_token": "synthetic-token",
                }
            },
            "search": {"graph_expansion": graph_expansion},
        }
    )


def _entity(entity_id: str, suffix: str | None = None, **fields: Any) -> Entity:
    attributes = dict(fields.pop("attributes", None) or {})
    if suffix:
        attributes["index"] = suffix
    fields.setdefault("name", entity_id.upper())
    return Entity(id=entity_id, attributes=attributes or None, **fields)


def _rel(
    rel_id: str, source: str, target: str, suffix: str | None = None, **fields: Any
) -> Relationship:
    attributes = dict(fields.pop("attributes", None) or {})
    if suffix:
        attributes["index"] = suffix
    return Relationship(
        id=rel_id,
        source_id=source,
        target_id=target,
        attributes=attributes or None,
        **fields,
    )


def _community(comm_id: str, members: list[str] | None, **fields: Any) -> Community:
    fields.setdefault("level", "0")
    fields.setdefault("parent", "-1")
    fields.setdefault("children", [])
    return Community(id=comm_id, name=comm_id, entity_ids=members, **fields)


@pytest.fixture
def driver() -> FakeHydraDriver:
    return FakeHydraDriver()


@pytest.fixture
def indexer(tmp_path: Any, driver: FakeHydraDriver) -> Any:
    store = HydraDBGraphStore(
        "bolt://127.0.0.1:7687", token="synthetic-token", driver=driver
    )
    graph = HydraDBGraphIndexer(_config(tmp_path), store=store)
    yield graph
    graph.close()


def _graph(indexer: HydraDBGraphIndexer, edges: list[tuple[str, str]]) -> None:
    ids = sorted({end for edge in edges for end in edge})
    indexer.upsert_entities([_entity(item_id) for item_id in ids])
    stats = indexer.upsert_relationships(
        [_rel(f"{source}-{target}", source, target) for source, target in edges]
    )
    assert stats.failed_items == 0


def _paths(
    indexer: HydraDBGraphIndexer, seeds: list[str], **kwargs: Any
) -> list[tuple[str, ...]]:
    options: dict[str, Any] = {
        "max_hops": 3,
        "max_results_per_hop": 50,
        "per_seed_limit": 100,
    }
    options.update(kwargs)
    rows = indexer.store.traverse(LABEL, seeds, **options)
    return [tuple(step["name"][0].lower() for step in row["path"]) for row in rows]


# --- connection ------------------------------------------------------------


def test_empty_calls_and_the_defensive_branches(
    indexer: HydraDBGraphIndexer, driver: FakeHydraDriver, tmp_path: Any
) -> None:
    from pydantic import SecretStr

    from unified_kg_rag.adapters.local.hydradb import _password

    assert _password(None) == ""
    assert _password(SecretStr("synthetic-token")) == "synthetic-token"
    store = HydraDBGraphStore.from_config(_config(tmp_path))
    assert store.uri == "bolt://127.0.0.1:7687"
    assert store.graph == "default"
    assert indexer.upsert_entities([]).total_items == 0
    assert indexer.upsert_relationships([]).total_items == 0
    assert indexer.upsert_communities([]).total_items == 0
    assert indexer.update_relationship_ranks([]).total_items == 0
    assert indexer.write_schema_annotations("entities", {}).total_items == 0
    assert indexer.delete_by_id([]).total_items == 0
    assert indexer.read_entities([]) == []
    assert indexer.read_communities([]) == []
    assert indexer.read_relationships([]) == []
    assert indexer.read_neighbor_ids([]) == {}
    assert indexer.find_incident_relationship_ids([]) == []
    indexer.initialize()
    label = indexer._entity_label(None)
    assert indexer.store.neighbors(label, "nobody", 0) == []
    assert indexer.store.edges_within(label, []) == []
    assert indexer.store.degrees(label, []) == {}
    indexer.begin_rebuild(["default"])
    assert indexer.update_relationship_ranks([]).total_items == 0
    bolt_id = vertex_key(label, "e1")
    driver.nodes[bolt_id] = {"store_label": label, "item_id": "other", "props": "{}"}
    assert indexer.read_entities(["e1"]) == []
    driver.nodes[bolt_id]["item_id"] = "e1"
    driver.nodes[bolt_id]["props"] = "{}"
    assert indexer.read_entities(["e1"]) == []
    assert (
        indexer.store._edge_from(
            {
                "edge_label": "other",
                "edge_id": "e",
                "source_id": "a",
                "target_id": "b",
                "source": 1,
                "target": 2,
                "props": "{}",
            },
            label,
            "read relationships",
        )
        is None
    )
    assert (
        indexer.store._edge_from(
            {
                "source_label": "other",
                "edge_id": "e",
                "source_id": "a",
                "target_id": "b",
                "source": 1,
                "target": 2,
                "props": "{}",
            },
            label,
            "read relationships",
        )
        is None
    )
    with pytest.raises(StoreConfigurationError, match="not an object"):
        indexer.store._object("[]", "read vertices")
    with pytest.raises(StoreConfigurationError, match="not text"):
        indexer.store._object(1, "read vertices")
    with pytest.raises(StoreConfigurationError, match="already"):
        indexer.store._reraise("read vertices", StoreConfigurationError("already"))

    class _Bare:
        def close(self) -> None:
            return None

    bare = HydraDBGraphStore("bolt://127.0.0.1:7687", driver=_Bare())
    bare.initialize()
    retriever = HydraDBGraphRetriever(_config(tmp_path), store=indexer.store)
    retriever.close()


def test_a_missing_uri_is_a_configuration_error() -> None:
    with pytest.raises(StoreConfigurationError, match="hydradb_uri"):
        HydraDBGraphStore(None)


def test_connect_opens_the_driver_with_its_timeouts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: dict[str, Any] = {}

    class _Driver:
        def verify_connectivity(self) -> None:
            created["verified"] = created.get("verified", 0) + 1

        def close(self) -> None:
            created["closed"] = True

        def session(self, database: str | None = None) -> Any:
            raise AssertionError(database)

    class _GraphDatabase:
        @staticmethod
        def driver(uri: str, *, auth: Any = None, **config: Any) -> _Driver:
            created["uri"] = uri
            created["auth"] = auth
            created["config"] = config
            return _Driver()

    class _Neo4j:
        GraphDatabase = _GraphDatabase

    real = importlib.import_module

    def wrapped(name: str, package: str | None = None) -> Any:
        if name == "neo4j":
            return _Neo4j()
        return real(name, package)

    monkeypatch.setattr(
        "unified_kg_rag.adapters.local.hydradb.importlib.import_module", wrapped
    )
    store = HydraDBGraphStore(
        "bolt://127.0.0.1:7687",
        user="neo4j",
        token="synthetic-token",
        graph="graphs",
        timeout_seconds=4,
    )
    store.initialize()
    assert created["uri"] == "bolt://127.0.0.1:7687"
    assert created["auth"] == ("neo4j", "synthetic-token")
    assert created["config"] == {
        "connection_timeout": 4,
        "connection_write_timeout": 4,
    }
    assert created["verified"] == 2
    store.close()
    assert created["closed"] is True

    class _Down(Exception):
        pass

    _Down.__name__ = "ServiceUnavailable"

    def refuse(uri: str, *, auth: Any = None, **config: Any) -> Any:
        raise _Down("down")

    _GraphDatabase.driver = staticmethod(refuse)  # type: ignore[method-assign]
    store = HydraDBGraphStore("bolt://127.0.0.1:7687", token="synthetic-token")
    with pytest.raises(StoreConnectionError, match="hydradb_uri"):
        store.initialize()


def test_a_missing_driver_names_the_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    real = importlib.import_module

    def wrapped(name: str, package: str | None = None) -> Any:
        if name == "neo4j":
            raise ImportError("no module named neo4j")
        return real(name, package)

    monkeypatch.setattr(
        "unified_kg_rag.adapters.local.hydradb.importlib.import_module", wrapped
    )
    store = HydraDBGraphStore("bolt://127.0.0.1:7687", token="synthetic-token")
    with pytest.raises(StoreConfigurationError, match="hydradb"):
        store.initialize()


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        (type("ServiceUnavailable", (Exception,), {})("down"), StoreConnectionError),
        (type("AuthError", (Exception,), {})("no"), StoreAccessDeniedError),
        (type("CypherSyntaxError", (Exception,), {})("bad"), StoreConfigurationError),
        (TimeoutError("slow"), StoreTimeoutError),
        (RuntimeError("other"), StoreConnectionError),
    ],
)
def test_driver_errors_are_typed(
    driver: FakeHydraDriver, error: BaseException, kind: type[Exception]
) -> None:
    store = HydraDBGraphStore("bolt://127.0.0.1:7687", driver=driver)
    driver.fail = error
    with pytest.raises(kind):
        store.run("read vertices", Q_VERTEX_UPSERT, {"rows": []})


def test_initialize_checks_the_server(driver: FakeHydraDriver) -> None:
    store = HydraDBGraphStore("bolt://127.0.0.1:7687", driver=driver, graph="graphs")
    store.initialize()
    driver.fail = type("ServiceUnavailable", (Exception,), {})("down")
    with pytest.raises(StoreConnectionError, match="graphs"):
        store.initialize()


def test_paging_that_does_not_advance_is_a_configuration_error(
    indexer: HydraDBGraphIndexer, driver: FakeHydraDriver
) -> None:
    indexer.upsert_entities([_entity("a"), _entity("b")])
    driver.ignore_skip = True
    with pytest.raises(StoreConfigurationError, match="paging did not advance"):
        list(indexer.store.iter_vertices(indexer._entity_label(None), 1))


# --- writes and reads ------------------------------------------------------


def test_entity_and_relationship_round_trip(indexer: HydraDBGraphIndexer) -> None:
    entity = _entity(
        "e1",
        type="ORG",
        description="desc",
        rank=3,
        text_unit_ids=["t2", "t1"],
        community_ids=["c1"],
    )
    indexer.upsert_entities([entity, _entity("e2")])
    rel = _rel(
        "r1",
        "e1",
        "e2",
        type="SUPPLIES",
        weight=2.0,
        description="supplies",
        rank=4,
        text_unit_ids=["t1", "t1", "t3"],
    )
    assert indexer.upsert_relationships([rel]).successful_items == 1
    (read,) = indexer.read_entities(["e1"])
    assert read.description == "desc"
    assert read.type == "ORG"
    assert sorted(read.text_unit_ids or []) == ["t1", "t2"]
    (read_rel,) = indexer.read_relationships(["r1"])
    assert read_rel.source_id == "e1"
    assert read_rel.target_id == "e2"
    assert read_rel.type == "SUPPLIES"
    assert read_rel.description == "supplies"
    assert indexer.holds_any_item() is True
    assert indexer.holds_any_relationship() is True
    assert indexer.holds_any_item("empty") is False


def test_upsert_replaces_the_properties_and_lists(indexer: HydraDBGraphIndexer) -> None:
    indexer.upsert_entities(
        [_entity("e1", description="kept", text_unit_ids=["a", "a", "b"])]
    )
    (read,) = indexer.read_entities(["e1"])
    assert sorted(read.text_unit_ids or []) == ["a", "b"]
    indexer.upsert_entities([_entity("e1", text_unit_ids=["c"])])
    (read,) = indexer.read_entities(["e1"])
    assert read.description is None
    assert read.text_unit_ids == ["c"]
    indexer.upsert_entities([_entity("e1", text_unit_ids=[])])
    (read,) = indexer.read_entities(["e1"])
    assert not read.text_unit_ids


def test_property_max_length_truncates_strings(
    tmp_path: Any, driver: FakeHydraDriver
) -> None:
    config = _config(tmp_path)
    config.indexing.neptune.property_max_length = 4
    indexer = HydraDBGraphIndexer(
        config, store=HydraDBGraphStore("bolt://127.0.0.1:7687", driver=driver)
    )
    indexer.upsert_entities([_entity("e1", description="abcdefgh")])
    (read,) = indexer.read_entities(["e1"])
    assert read.description == "abcd"


def test_edge_with_a_missing_endpoint_keeps_the_stored_copy(
    indexer: HydraDBGraphIndexer,
) -> None:
    indexer.upsert_entities([_entity("a"), _entity("b")])
    indexer.upsert_relationships([_rel("r1", "a", "b", description="old")])
    stats = indexer.upsert_relationships(
        [_rel("r1", "a", "ghost", description="new"), _rel("r2", "a", "a")]
    )
    assert stats.failed_ids == ["r1"]
    assert stats.successful_items == 1
    (kept,) = indexer.read_relationships(["r1"])
    assert (kept.source_id, kept.target_id, kept.description) == ("a", "b", "old")
    assert [rel.id for rel in indexer.read_relationships(["r2"])] == ["r2"]


def test_readding_an_edge_replaces_it(indexer: HydraDBGraphIndexer) -> None:
    indexer.upsert_entities([_entity("a"), _entity("b")])
    indexer.upsert_relationships([_rel("r1", "a", "b", description="old")])
    indexer.upsert_relationships([_rel("r1", "b", "a", description="new")])
    (rel,) = indexer.read_relationships(["r1"])
    assert (rel.source_id, rel.target_id, rel.description) == ("b", "a", "new")
    assert indexer.find_incident_relationship_ids(["a"]) == ["r1"]


def test_index_entities_replaces_the_suffix_and_its_edges(
    indexer: HydraDBGraphIndexer,
) -> None:
    _graph(indexer, [("a", "b")])
    indexer.upsert_entities([_entity("x", "other")])
    indexer.index_entities([_entity("c")])
    assert indexer.read_entity_names() == [("c", "C")]
    assert indexer.read_relationships(["a-b"]) == []
    indexer.index_entities([], suffixes=["other"])
    assert indexer.read_entity_names("other") == []
    assert indexer.read_entity_names() == [("c", "C")]


def test_suffixes_and_additional_suffix_isolate(
    tmp_path: Any, driver: FakeHydraDriver
) -> None:
    store = HydraDBGraphStore("bolt://127.0.0.1:7687", driver=driver)
    config = _config(tmp_path)
    tenant = HydraDBGraphIndexer(config, store=store)
    versioned_config = config.model_copy(deep=True)
    versioned_config.indexing.additional_suffix = "v2"
    versioned = HydraDBGraphIndexer(versioned_config, store=store)
    tenant.upsert_entities([_entity("e1", description="t"), _entity("e1", "s1")])
    versioned.upsert_entities([_entity("e1", description="v")])
    assert [entity.description for entity in tenant.read_entities(["e1"])] == ["t"]
    assert [entity.description for entity in versioned.read_entities(["e1"])] == ["v"]
    assert [entity.id for entity in tenant.read_entities(["e1"], suffix="s1")] == ["e1"]
    assert tenant.read_entities(["e1"], suffix="s2") == []
    tenant.close()


def test_communities_index_clears_and_upsert_merges(
    indexer: HydraDBGraphIndexer,
) -> None:
    indexer.upsert_entities([_entity("a"), _entity("b")])
    indexer.index_communities([_community("c1", ["a"]), _community("c2", ["b"])])
    indexer.upsert_communities([_community("c1", ["b"]), _community("c3", [])])
    assert [comm.id for comm in indexer.read_communities(["c1", "c2", "c3"])] == [
        "c1",
        "c2",
        "c3",
    ]
    indexer.index_communities([_community("c9", ["a"])])
    assert [comm.id for comm in indexer.read_communities(["c1", "c9"])] == ["c9"]
    indexer.index_communities([], suffixes=["default"])
    assert indexer.read_communities(["c9"]) == []


def test_delete_by_id_drops_edges_and_stays_in_one_suffix(
    indexer: HydraDBGraphIndexer,
) -> None:
    _graph(indexer, [("a", "b"), ("b", "c")])
    indexer.upsert_communities([_community("c1", ["a", "b"])])
    stats = indexer.delete_by_id(["b"])
    assert stats.successful_items == 1
    assert indexer.read_entity_names() == [("a", "A"), ("c", "C")]
    assert indexer.find_incident_relationship_ids(["a", "c"]) == []
    indexer.upsert_entities([_entity("e1"), _entity("e1", "s1")])
    indexer.delete_by_id(["e1"], suffix="s1")
    assert [entity.id for entity in indexer.read_entities(["e1"])] == ["e1"]
    assert indexer.read_entities(["e1"], suffix="s1") == []
    indexer.clear([])
    indexer.clear(["default"])
    assert indexer.read_entity_names() == []
    assert indexer.read_entities(["e1"], suffix="s1") == []


def test_neighbor_reads_and_document_backed_edges(indexer: HydraDBGraphIndexer) -> None:
    _graph(indexer, [("a", "b"), ("c", "a"), ("a", "a")])
    indexer.upsert_entities([_entity("x", "s1"), _entity("a", "s1")])
    indexer.upsert_relationships([_rel("s-r", "a", "x", "s1")])
    assert indexer.read_neighbor_ids(["a", "ghost", "b"]) == {
        "a": ["a", "b", "c"],
        "b": ["a"],
    }
    assert indexer.count_neighbors(["a", "ghost", "b"]) == {"a": 3, "b": 1}
    assert indexer.read_neighbor_ids(["a"], suffix="s1") == {"a": ["x"]}
    indexer.upsert_relationships([_rel("a-b", "a", "b", source_kinds=["seed_graph"])])
    (seed_edge,) = indexer.read_relationships(["a-b"])
    assert seed_edge.source_kinds == ["seed_graph"]
    # The only a-b edge is seed-only, so a document-backed read skips it.
    # c-a and the a-a loop are not.
    assert "b" not in indexer.read_neighbor_ids(["a"], document_backed=True)["a"]
    assert "b" in indexer.read_neighbor_ids(["a"])["a"]
    assert SEED_ONLY_SOURCE_KINDS == '["seed_graph"]'


def test_citing_name_key_annotations_and_ranks(indexer: HydraDBGraphIndexer) -> None:
    indexer.upsert_entities(
        [
            _entity("a", type="ORG", text_unit_ids=["t1", "t2"], description="kept"),
            _entity("b", text_unit_ids=["t9"]),
        ]
    )
    indexer.upsert_communities([_community("c1", ["a"], text_unit_ids=["t1"])])
    indexer.upsert_relationships(
        [_rel("ab", "a", "b", type="SUPPLIES", text_unit_ids=["t2"], description="d")]
    )
    assert indexer.find_ids_citing([]) == {}
    assert set(indexer.find_ids_citing(["t1"])) == {"a"}
    assert set(indexer.find_ids_citing(["t1"], communities=True)) == {"c1"}
    assert set(indexer.find_relationship_ids_citing(["t2"])) == {"ab"}
    assert indexer.find_relationship_ids_citing([]) == {}
    assert indexer.find_entity_ids_by_name_key([compact_name_key("A")]) == ["a"]
    assert indexer.find_entity_ids_by_name_key([]) == []

    stats = indexer.write_schema_annotations(
        "entities", {"a": (True, "urn:a"), "gone": (False, None)}
    )
    assert stats.failed_items == 0
    (read,) = indexer.read_entities(["a"])
    assert read.in_schema is True
    assert read.type_iri == "urn:a"
    assert read.description == "kept"
    listed = indexer.read_schema_annotations("entities")
    assert listed["a"].iri == "urn:a"
    indexer.write_schema_annotations("relationships", {"ab": (False, "urn:p")})
    (rel,) = indexer.read_relationships(["ab"])
    assert rel.in_schema is False
    assert rel.predicate_iri == "urn:p"
    assert rel.description == "d"

    stats = indexer.update_relationship_ranks(
        [_rel("ab", "a", "b", rank=7), _rel("missing", "a", "b", rank=1)]
    )
    assert stats.failed_ids == ["missing"]
    (rel,) = indexer.read_relationships(["ab"])
    assert rel.rank == 7
    assert rel.description == "d"


def test_census_pages_by_id(indexer: HydraDBGraphIndexer) -> None:
    indexer.upsert_entities(
        [
            _entity("b", type="ORG", rank=1, text_unit_ids=["t1"]),
            _entity("a", type="PERSON", rank=2, description="d"),
        ]
    )
    indexer.upsert_relationships([_rel("ab", "a", "b", type="SUPPLIES", weight=1.5)])
    pages = list(indexer.scan_census_rows("entities", page_size=1))
    assert [row.id for page in pages for row in page] == ["a", "b"]
    edge_pages = list(indexer.scan_census_rows("relationships", page_size=10))
    assert [row.id for page in edge_pages for row in page] == ["ab"]
    assert edge_pages[0][0].weight == 1.5


def test_a_rebuild_sweeps_what_it_did_not_write(indexer: HydraDBGraphIndexer) -> None:
    indexer.index_entities([_entity("a"), _entity("b"), _entity("old")])
    indexer.index_relationships([_rel("r-ab", "a", "b"), _rel("r-old", "a", "old")])
    indexer.index_communities([_community("c-old", ["a"], text_unit_ids=["t"])])
    assert indexer.begin_rebuild(["default"]) is True
    indexer.index_entities([_entity("a", name="A2"), _entity("b"), _entity("new")])
    assert {entity.id for entity in indexer.read_entities(["a", "old"])} == {"a", "old"}
    indexer.index_relationships([_rel("r-ab", "a", "b"), _rel("r-new", "b", "new")])
    indexer.index_communities([_community("c-new", ["a"], text_unit_ids=["t"])])
    indexer.end_rebuild(["default"])
    assert {
        entity.id for entity in indexer.read_entities(["a", "b", "old", "new"])
    } == {
        "a",
        "b",
        "new",
    }
    assert indexer.read_entities(["a"])[0].name == "A2"
    assert {
        rel.id for rel in indexer.read_relationships(["r-ab", "r-old", "r-new"])
    } == {
        "r-ab",
        "r-new",
    }
    assert set(indexer.find_ids_citing(["t"], communities=True) or {}) == {"c-new"}

    indexer.index_entities([_entity("a"), _entity("old")])
    indexer.begin_rebuild(["default"])
    indexer.index_entities([_entity("a")])
    indexer.end_rebuild(["default"], sweep=False)
    assert {entity.id for entity in indexer.read_entities(["a", "old"])} == {"a", "old"}


def test_batches_stay_at_or_under_1024(
    indexer: HydraDBGraphIndexer, driver: FakeHydraDriver
) -> None:
    count = BATCH_SIZE + 1
    indexer.upsert_entities([_entity(f"e{i}") for i in range(count)])
    upserts = [params for cypher, params in driver.calls if cypher == Q_VERTEX_UPSERT]
    assert len(upserts) == 2
    assert max(len(params["rows"]) for params in upserts) == BATCH_SIZE
    for _cypher, params in driver.calls:
        rows = params.get("rows")
        if isinstance(rows, list):
            assert len(rows) <= BATCH_SIZE
    assert len(indexer.read_entities([f"e{i}" for i in range(count)])) == count


def test_a_vertex_id_collision_is_refused(
    indexer: HydraDBGraphIndexer, driver: FakeHydraDriver
) -> None:
    label = indexer._entity_label(None)
    bolt_id = vertex_key(label, "e1")
    driver.nodes[bolt_id] = {
        "store_label": "Other-label",
        "item_id": "other",
        "props": "{}",
    }
    with pytest.raises(StoreConfigurationError, match="collision"):
        indexer.upsert_entities([_entity("e1")])
    assert driver.nodes[bolt_id]["item_id"] == "other"
    assert indexer.read_entities(["e1"]) == []


def test_stored_properties_that_are_not_json_are_a_configuration_error(
    indexer: HydraDBGraphIndexer, driver: FakeHydraDriver
) -> None:
    indexer.upsert_entities([_entity("e1")])
    label = indexer._entity_label(None)
    driver.nodes[vertex_key(label, "e1")]["props"] = "not-json"
    with pytest.raises(StoreConfigurationError, match="not JSON"):
        indexer.read_entities(["e1"])


# --- traversal -------------------------------------------------------------


def test_traversal_walks_breadth_first(indexer: HydraDBGraphIndexer) -> None:
    _graph(indexer, [("s", "b"), ("s", "a"), ("a", "c"), ("c", "d"), ("d", "e")])
    assert _paths(indexer, ["s", "ghost"]) == [
        ("s",),
        ("s", "a"),
        ("s", "b"),
        ("s", "a", "c"),
        ("s", "a", "c", "d"),
    ]
    assert _paths(indexer, ["s"], max_hops=1) == [("s",), ("s", "a"), ("s", "b")]


def test_traversal_caps_each_hop_and_counts_edges(indexer: HydraDBGraphIndexer) -> None:
    _graph(indexer, [("z", "a"), ("z", "b"), ("z", "c"), ("a", "x"), ("a", "y")])
    assert _paths(indexer, ["z"], max_results_per_hop=1) == [
        ("z",),
        ("z", "a"),
        ("z", "a", "x"),
    ]
    indexer.clear(["default"])
    _graph(indexer, [("s", "a"), ("s", "b")])
    indexer.upsert_communities([_community("c1", ["s"])])
    rows = indexer.store.traverse(
        LABEL,
        ["s"],
        max_hops=1,
        max_results_per_hop=50,
        per_seed_limit=10,
        with_degree=True,
    )
    assert {row["node"]["id"][0]: row["degree"] for row in rows} == {
        "s": 2,
        "a": 1,
        "b": 1,
    }


async def test_retriever_ranks_and_filters(
    tmp_path: Any, driver: FakeHydraDriver
) -> None:
    store = HydraDBGraphStore("bolt://127.0.0.1:7687", driver=driver)
    config = _config(tmp_path)
    indexer = HydraDBGraphIndexer(config, store=store)
    _graph(indexer, [("s", "a"), ("a", "b")])
    indexer.upsert_entities(
        [
            _entity("s", type="org"),
            _entity("a", type="person"),
            _entity("b", type="org"),
        ]
    )
    # Re-add the edges: the entity replace above did not clear them (upsert).
    retriever = HydraDBGraphRetriever(config, store=store)
    results = await retriever.aretrieve(SearchQuery(query="q", filters={"id": ["s"]}))
    assert [result.source for result in results] == ["s", "a", "b"]
    assert results[0].score > results[1].score > results[2].score
    filtered = await retriever.aretrieve(
        SearchQuery(query="q", filters={"id": ["s"], "type": "org"})
    )
    assert sorted(result.source for result in filtered) == ["b", "s"]
    assert await retriever.aretrieve(SearchQuery(query="q")) == []
    edges = await retriever._edges_within(["s", "a", "b"], LABEL, 10, None)
    assert {(edge.source_id, edge.target_id) for edge in edges} == {
        ("s", "a"),
        ("a", "b"),
    }
    assert not isinstance(retriever, GraphQueryPort)
    assert getattr(indexer, "in_process", False) is not True
    await retriever.aclose()


def test_hydradb_kind_is_registered_with_its_endpoint() -> None:
    import unified_kg_rag.adapters.providers  # noqa: F401

    endpoint = ("providers.graph.hydradb_uri", "UKR__PROVIDERS__GRAPH__HYDRADB_URI")
    for role in (ProviderRole.GRAPH_INDEXER, ProviderRole.GRAPH_RETRIEVER):
        assert provider_endpoint(role, "hydradb") == endpoint
        requirement = provider_requirement(role, "hydradb")
        assert requirement is not None
        assert requirement[0] == "neo4j"
        assert "hydradb" in requirement[1]


def test_the_provider_builds_both_roles(
    tmp_path: Any, driver: FakeHydraDriver, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = HydraDBGraphStore("bolt://127.0.0.1:7687", driver=driver)

    def same_store(_cls: type, config: Config) -> HydraDBGraphStore:
        return store

    monkeypatch.setattr(HydraDBGraphStore, "from_config", classmethod(same_store))
    config = _config(tmp_path)
    providers = Providers(config)
    indexer = providers.build_graph_indexer()
    retriever = providers.build_retriever(RetrieverRole.GRAPH)
    assert isinstance(indexer, HydraDBGraphIndexer)
    assert isinstance(retriever, HydraDBGraphRetriever)
    assert indexer.store is store
    assert retriever._store is store
    indexer.close()


def test_settings_load_from_the_environment(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "config.yaml"
    path.write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("UKR__PROVIDERS__GRAPH__KIND", "hydradb")
    monkeypatch.setenv("UKR__PROVIDERS__GRAPH__HYDRADB_URI", "bolt://127.0.0.1:7687")
    monkeypatch.setenv("UKR__PROVIDERS__GRAPH__HYDRADB_TOKEN", "synthetic-token")
    monkeypatch.setenv("UKR__PROVIDERS__GRAPH__HYDRADB_GRAPH", "graphs")
    config = ConfigLoader(path).load_config()
    assert config.providers.graph.kind == "hydradb"
    assert config.providers.graph.hydradb_uri == "bolt://127.0.0.1:7687"
    assert config.providers.graph.hydradb_user == "neo4j"
    assert config.providers.graph.hydradb_graph == "graphs"
    token = config.providers.graph.hydradb_token
    assert token is not None
    assert token.get_secret_value() == "synthetic-token"
    assert "synthetic-token" not in repr(config.providers.graph)
